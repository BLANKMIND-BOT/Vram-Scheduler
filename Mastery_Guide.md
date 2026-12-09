# Mastery Guide: Workflow-Graph-Aware VRAM Scheduling

A from-zero, code-grounded walkthrough of the project — concept,
literature, engineering decisions, code, bugs found, and honest results
(**Tier 1**) — extended with a formal/theoretical treatment: an offline
Oracle upper bound, a proof of exactly how close the proposed policy gets
to it, a queueing-theory derivation, real PCIe/CUDA physics, and two more
bugs found live while building this tier (**Tier 2**) — then closed out
by actually testing Tier 2's own stated open prediction instead of
leaving it as a guess, with a genuine, dramatic result (**Tier 3**).
Companion to `Project_Summary.md` (the academic report) and
`vram_scheduler.zip` (the code itself).

---
# TIER 1 — FOUNDATIONS
---

## Part 1: The Problem, From Absolute Zero

**VRAM** is the memory on your GPU. An LLM's weights have to sit in VRAM
for the GPU to run inference on them. A 7B parameter model, quantized to
4-bit (AWQ/GPTQ), takes roughly 4-5GB of VRAM just for weights — plus
overhead for activations and KV-cache.

Your target hardware (RTX 4050) has **6GB total**. Now imagine an AI
agent that isn't one model — it's several specialists: a small **router**
model that decides what to do, a **coder** model for writing code, a
**reasoner** model for multi-step thinking.

**The problem:** router (1.2GB) + coder (4.4GB) = 5.6GB. Add reasoner
(4.4GB) and you're at 10GB — doesn't fit in 6GB. So when the agent's
workflow goes `router → reasoner → coder`, the GPU has to **evict** the
reasoner and **load** the coder. That load takes real wall-clock time
(~3.6 seconds), during which the agent is just... waiting. This is a
**cold swap** — pure latency tax with zero benefit to the user.

The question this whole project answers: **can you reduce how much of
that swap latency the user actually feels?**

### Two ways to attack this

1. **Make the swap itself faster** (a *mechanism* question)
2. **Decide better when to start swapping** (a *policy* question)

This project is about #2, but #2's payoff depends on #1 — see Part 6 and,
more rigorously, Part 8.

### What "graph-aware" means

If your agent code says `router → reasoner → coder`, that's fixed
*before* execution starts — a **DAG** (Directed Acyclic Graph): nodes are
model calls, edges are "this must finish before that starts."

**The core idea, in one sentence:** *if you already know the DAG before
execution starts, you already know which model will be needed next — so
why wait for it to actually be needed before you start loading it?*

---

## Part 2: The Literature, As a Family Tree

Three lineages of ideas, not 16 isolated papers.

### Lineage A: "How do you swap a model cheaply?" (mechanism)

```
Gandiva (2018) → Salus (2019) → PipeSwitch (2020) → Aegaeon (2025)
"cheapest        "persistent/     "overlap transfer    "production-grade:
 moment to        ephemeral        with compute"         97% overhead cut"
 evict"           memory split"
```

- **Gandiva**: exploit predictable memory cycles to evict cheaply. The
  *principle* survives even though LLM inference has no such cycle.
- **Salus**: persistent (weights) vs. ephemeral (activations) memory
  zones — ancestor of `ModelSpec.pinned`.
- **PipeSwitch**: transfer weights for layer *k+1* while layer *k*
  computes — the actual trick that makes "prefetch" possible.
- **Aegaeon**: makes swapping fast enough (component reuse, self-managed
  VRAM, CUDA-event sync) that *token*-granularity scheduling becomes
  worthwhile. 97% overhead cut.

**This project doesn't reinvent the mechanism** — `reload_latency_s`
represents "cost after the mechanism is applied." The question asked is
*when* to trigger it.

### Lineage B: "How do multiple models share one GPU?" (residency)

```
Clockwork (2020) → vLLM/PagedAttention (2023) → MuxServe (2024) → ServerlessLLM (2024)
"one controller     "paged KV-cache,              "colocate by        "fast checkpoint
 decides admission"   no waste"                     popularity"         loading + migration"
```

- **MuxServe's real finding that matters here**: hits a hard ceiling of
  ~2-3 co-resident models — **a physics problem, not a tuning problem.**
  This exact ceiling reappears in this project's own results (Part 8).
- **ServerlessLLM**: fast cold-starts, but still **reactive** — only
  starts loading once a request has arrived.

### Lineage C: "How do you predict what's needed next?" (the gap)

```
Aegaeon (SOSP '25): reactive, but PROVES the flaw mathematically
   Theorem: E[m] = M·(1 − e^(−λT))   [derived properly in Part 10]
         ↓
    ┌────┴────┐
    ↓         ↓
WarmServe   SwarmX
(aggregate  (per-call,
 traffic)    no DAG)
         ↓
    Maestro (workflow-aware, but cluster-scale)
         ↓
    >>> THIS PROJECT <<<
    single-GPU, exact DAG, fixed swap-cost constant (Yildiz et al.)
```

**The one empirical fact the whole cost model rests on** (Yildiz et al.,
2026): reload time dominates preemption overhead (>98-99%) and is
roughly **constant regardless of when you interrupt the job**. This is
why `reload_latency_s` is a flat lookup constant, not a learned function.

### The gap, precisely

Nobody combines **exact DAG knowledge** with **a fixed, grounded
swap-cost model** at **single-GPU scale**. Maestro is close but
cluster-scale. Aegaeon has the fast mechanism but no DAG. SwarmX predicts
per-call but ignores graph structure.

---

## Part 3: The Thinking Process

### Decision 1: Simulate first

No profiled numbers from real hardware exist yet. A discrete-event
simulator validates the **policy logic** cheaply, before paying for
hardware integration time.

### Decision 2: Binary resident/evicted, not partial-layer offload

Matches Aegaeon/PipeSwitch's model of residency, and matches how
Ollama/vLLM actually behave (no easy fine-grained partial-layer control).

### Decision 3: A real DAG, not a fake linear chain

A genuine branch+join template exists specifically so "graph-aware"
means more than "sequence-aware."

### Decision 4: Single-tenant, serial execution, VRAM persists across workflows

Matches the local-agent deployment target exactly — and creates a subtle
consequence caught the hard way (Part 5, Bug 2).

### Decision 5: One shared interface, one seeded stream, four policies

Only the *policy* differs between schedulers — not the plumbing. This is
what makes the comparison legitimate instead of rigged.

---

## Part 4: The Code, File by File

### `models.py`

```python
@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    vram_gb: float
    reload_latency_s: float   # Yildiz et al.'s fixed-constant finding, encoded directly
    tokens_per_s: float
    pinned: bool = False      # router: always resident
```

`GPU.settle()` is what makes "prefetch" *mean* something computationally
— a load becomes "done" purely as a function of simulated time elapsed,
whether or not anyone's watching:

```python
def settle(self, model_id, sim_time):
    s = self.state[model_id]
    if s.loading and sim_time >= s.load_finish_at:
        s.loading = False
        s.resident = True
```

### `cost_model.py`

```python
def hidden_reload_remainder(reload_latency_s, lead_time_s):
    return max(0.0, reload_latency_s - lead_time_s)
```

The whole game in one line: enough lead time → 0 remainder → the user
never notices.

### `schedulers/graph_aware.py`

Belady-style eviction (evict whichever resident model is needed
*furthest* in the future), made exact rather than estimated because the
DAG is genuinely known:

```python
@staticmethod
def _next_use_index(order, from_idx, model_id):
    for j in range(from_idx + 1, len(order)):
        if order[j].model_id == model_id:
            return j
    return float("inf")
```

Prefetch, triggered the instant a step begins:

```python
def on_step_start(self, wf, order, idx, sim_time, exec_time_s):
    if any(s.loading for s in self.gpu.state.values()):
        return  # one prefetch stream at a time, per Aegaeon
    target_idx = self._find_next_swap(order, idx)
    ...
    self.gpu.start_load(target.model_id, sim_time)
```

### The three baselines

- **`reactive`**: one step of lookahead, starts *late* (last 20% of the
  current step) — Aegaeon's real limitation, modeled honestly.
- **`lru`**: no prefetch at all.
- **`static_partition`**: fixed resident set decided once, offline —
  MuxServe's ceiling, reproduced directly.

---

## Part 5: The Two Bugs Found Building Tier 1

### Bug 1: Fully-hidden swaps were invisible in the metrics

`settle()` flips `loading → resident` the instant the deadline passes.
Checking `s.resident` *after* calling `settle()` can no longer
distinguish "always resident" from "a prefetch juuust finished" — both
read as a plain **hit**. `fully_hidden_rate` read ~0% even when
prefetching clearly worked (stall times were already low). Latency
numbers were unaffected — only the diagnostic breakdown was blind.

**Fix**: capture `was_loading` *before* calling `settle()`.

### Bug 2: Evicting something needed sooner to prefetch something needed later

Workflow `router → reasoner → coder`. At the router step, the scheduler
looked ahead, found `coder` as the next not-yet-resident model (skipping
past an already-resident `reasoner`), and prefetched it — **by evicting
`reasoner`**, needed at the very next step. A self-inflicted cold miss,
caught by noticing a suspicious `fully_cold` event in a per-step trace.

**Fix**: a safety invariant — never evict a model whose next use precedes
the prefetch target's first use.

**Lesson worth keeping**: "lookahead" and "safe" are not the same
property — structurally the same mistake as unsafe speculative
execution.

---
# TIER 2 — ADVANCED
---

## Part 6: The Result, and the Question It Doesn't Answer

**Headline comparison (6GB, 3.6s reload):**

| Scheduler | Mean latency | Total stall | Fully-cold rate |
|---|---|---|---|
| **graph_aware** | **35.13s** | **1191.96s** | **17.7%** |
| lru | 35.68s | 1278.00s | 42.0% |
| static_partition | 35.67s | 1274.40s | 41.8% |
| reactive | 35.57s | 1260.79s | 17.7% |

~5-7% stall reduction. Real, but modest — and it raises a question Tier 1
never answered: **is 5-7% close to the best this mechanism could ever do
here, or is there a lot more on the table that a smarter policy could
still capture?** Tier 1 has no way to answer that — there's no ceiling to
measure against. That's what Part 8 builds.

---

## Part 8: The Theoretical Ceiling — Building an Oracle

`GraphAwareScheduler` only sees the DAG of the *current* workflow — the
realistic constraint. What if a scheduler could see the **entire future
stream of workflows**, not just the one currently running? That's not a
deployable policy (no real system knows the future), but it's a valid,
standard technique: an **Oracle** — full information, same physical
mechanism, used purely to measure a ceiling.

### Building it

`OracleScheduler` (`schedulers/oracle.py`) is handed the whole
`workflow_stream` at construction and flattens it into one global
execution order, spanning workflow boundaries:

```python
def __init__(self, gpu, specs, workflow_stream):
    super().__init__(gpu, specs)
    self._global_order = []
    for wf in workflow_stream:
        self._global_order.extend(wf.graph.topo_order())
    self._cursor = -1
```

It reuses the *exact same* Belady eviction and safety-guard logic as
`GraphAwareScheduler` — the only change is that "next use" is computed
against `_global_order` instead of resetting at each workflow's
boundary. This isolates one variable: **how much of the remaining gap is
caused specifically by not seeing past the current workflow?**

This needed a small, honest change to `Simulator`, since `OracleScheduler`
doesn't fit the uniform `Scheduler(gpu, specs)` construction every other
policy uses:

```python
self.scheduler = scheduler_cls(gpu, specs) if isinstance(scheduler_cls, type) else scheduler_cls
```

### Running it — the result was not what was expected

```
                      mean_latency_s   total_stall_s   swap_events
graph_aware                   35.125         1191.96           355
oracle (ceiling)              35.125         1191.96           355
```

**Bit-for-bit identical.** Not close — identical, at every value tested
across a full VRAM sweep from 5.6GB to 9.9GB. The honest reaction to a
result like this is not "great, ship it" — it's "prove this isn't a bug
in the Oracle before believing it."

### Proving it's real, not a bug

**Claim:** at this project's capacity regime (pinned router + exactly one
specialist slot, i.e. a cache of size 1), *no amount of extra lookahead
can ever help* — `graph_aware` is provably, not just empirically, equal
to the Oracle.

**Proof sketch:** to prefetch any model beyond the very next one needed,
a scheduler must free VRAM for it. With only one non-pinned slot
available, the only thing occupying that slot is whatever specialist is
*currently executing* — and evicting the actively-executing model is
never legal (you cannot rip out the weights a computation is mid-flight
on). So the only evictable candidate for any prefetch attempt is
`{currently-executing model}`, which is always excluded (see the safety
guard in Part 5, Bug 2, and the `protect` set in `_make_room`). Since no
eviction is ever possible until the *current* step ends, the maximum
achievable prefetch lead time is bounded by exactly one step's worth of
compute — a bound that holds **regardless of how far into the future the
scheduler can see.** `graph_aware` already starts its one legal prefetch
at the earliest possible instant (the beginning of the current step). The
Oracle, bound by the identical physical constraint, cannot start any
earlier. Hence equality — not by luck of the random seed, but as a
structural consequence of cache-size-1.

**Empirical confirmation this is the actual mechanism, not a coincidence:**
total *swap event counts* (not just stall time) were checked directly
across all four real schedulers:

| Scheduler | swap_events | hit_rate |
|---|---|---|
| graph_aware | 355 | 0.580 |
| lru | 355 | 0.580 |
| reactive | 355 | 0.580 |
| static_partition | 354 | 0.582 |

**The number of forced reloads is (almost) policy-independent.** With a
cache of size 1, there is no *choice* in eviction — the only resident,
non-pinned model is always the only evictable one — so *every* policy is
forced to reload exactly whenever the requested specialist differs from
whichever one is currently resident. That count is a property of the
**workload sequence**, not the **scheduling algorithm**. The one-event
discrepancy for `static_partition` is fully explained, not a loose end:
its partition is warmed *before* the simulated clock starts (`__init__`
marks `coder` resident at construction), so it skips the one "very first
cold load" every other scheduler must still pay for at t=0 — a different
initial condition, not a different policy.

**What this means for the whole project's claim:** the entire achievable
optimization space, given this mechanism, collapses to exactly one lever
— *how much of each unavoidable reload's latency gets hidden by prefetch
timing.* `graph_aware` already captures 100% of that lever's value in
this regime. The honest framing for a report is therefore not "beats
baselines by 5-7%" — it's **"provably optimal given the mechanism; the
5-7% number is small because the mechanism (one swap slot) leaves little
room for any policy to improve on, not because the policy is weak."**
That is a *stronger*, more defensible claim, and it's exactly the kind of
result Part 9 explains in general (not just project-specific) terms.

### The capacity sweep — the ceiling itself moves

```
vram_gb= 5.6   graph_aware=1192.0s   (== oracle across the entire 5.6–9.9 range)
vram_gb= 9.9   graph_aware=1192.0s
vram_gb=10.0   graph_aware=   6.7s   <- both specialists now fit: the phase transition
vram_gb=10.5   graph_aware=   6.7s
```

A discrete jump at exactly 10.0GB (`1.2 + 4.4 + 4.4`), not a gradual
slope — the classic signature of a **capacity phase transition**. Below
it: cache-size-1, miss count is fixed, only hiding matters (Part 8's
proof applies). At/above it: cache-size-2, nothing ever needs to be
evicted again after the first load of each specialist, and the problem
this whole project is about **disappears**. `static_partition` actually
wins outright here (0.0s stall — its "ceiling" static set now covers
everything), which is worth stating plainly: **static partitioning is
the *correct* choice once capacity clears the phase transition** —
graph-aware scheduling is a solution to a capacity-constrained regime
specifically, not a universally better policy.

---

## Part 9: Formalizing It — Belady's Theorem and What It Does (and Doesn't) Promise

The eviction rule used throughout — "evict whichever resident item is
needed furthest in the future" — is **Belady's algorithm** (also called
**MIN**), and it isn't a heuristic that happens to work well here; it's
a *proven-optimal* algorithm for the classical offline paging problem.

**Theorem (Belady, 1966).** For a cache of fixed size *k* and any known
sequence of item requests, evicting the item whose next request is
furthest in the future (or never occurs again) minimizes the total number
of cache misses, among all eviction policies with full knowledge of the
future sequence.

**Proof sketch (exchange argument, the standard technique for this class
of theorem):** take any optimal offline policy OPT and any point where it
evicts a different item than Belady/MIN would. Show OPT can be modified
to evict MIN's choice instead without ever causing *more* future misses
than before — by induction, this modification can be applied
repeatedly until OPT's decisions coincide with MIN's everywhere, without
increasing the miss count. Since OPT was assumed optimal, MIN must be
optimal too. (This is the same proof family used for exchange arguments
in scheduling theory generally — e.g. proving shortest-job-first is
optimal for minimizing average completion time on one machine.)

### The distinction this project's Oracle result depends on

Belady's theorem is a promise about **miss count**. It says *nothing*
about **miss latency** — whether a miss stalls the critical path or is
hidden behind other work is an entirely separate question, answered by
*when* you start the reload relative to *when* you need it (Part
1's "two ways to attack this," made precise). This project's contribution
combines both: Belady eviction (minimizes *which* misses are unavoidable)
plus earliest-safe-prefetch (minimizes how much of each unavoidable
miss's *latency* is exposed). Part 8's proof is really a proof about the
second lever, not the first — at cache-size 1, the first lever is moot
(there's no eviction *choice* to make), which is exactly why the two
numbers came out identical.

---

## Part 10: Deriving Aegaeon's Theorem, Not Just Citing It

Aegaeon's SOSP '25 paper states, without much derivation in the summary
most reviews quote:

$$E[m] = M \cdot (1 - e^{-\lambda T})$$

*("expected number of simultaneously-active models, given M total models,
each with Poisson-arriving requests at rate λ and mean service duration
T.")* It's worth actually deriving this, because the derivation is what
explains *why* the formula has that exact shape — and it's a clean,
famous piece of queueing theory.

**Setup.** Requests for a single model arrive as a Poisson process with
rate λ. Each request, once it starts, keeps its model "active" for a
duration (mean *T*, any distribution — this matters, see below). This is
precisely an **M/G/∞ queue**: infinitely many servers, so no request ever
waits — it just occupies "active" status for its own service time,
independent of every other request.

**The classical result.** In steady state, the number of *simultaneously
active* requests in an M/G/∞ queue is **Poisson-distributed with mean
λT** — and this holds for *any* service-time distribution with mean T,
not just exponential (this "insensitivity to the shape of the
distribution" is itself a famous, slightly surprising property of
infinite-server queues). Intuition: think of each arrival as "lighting
up" for a random duration; whether a fixed point in time falls inside
some arrival's lit-up window is what's being counted; by the
independent-thinning property of Poisson processes, the count of
simultaneously-lit windows at any instant is itself Poisson, with mean
equal to the *arrival rate* times the *mean window length* — exactly λT.

**Applying it.** For one model:
$$P(\text{model has zero active requests right now}) = P(\text{Poisson}(\lambda T) = 0) = e^{-\lambda T}$$
$$P(\text{model must stay resident right now}) = 1 - e^{-\lambda T}$$

With *M* independent, identically-distributed models, linearity of
expectation gives:
$$E[\text{active models}] = \sum_{i=1}^{M} P(\text{model }i\text{ active}) = M(1 - e^{-\lambda T})$$

**Exactly Aegaeon's formula.** Now the *interpretation* becomes obvious
from the derivation rather than needing to be taken on faith: $e^{-\lambda
T}$ decays slowly unless $\lambda T$ is small — and for LLM serving, *T*
(a full request's generation time) is seconds to tens of seconds, wildly
larger than the millisecond-scale service times of a typical web
microservice. That's *why* even modest request rates keep a large
fraction of models "active" simultaneously under request-level
scheduling, forcing more models resident than the GPU pool can hold. This
is the mathematical content behind Aegaeon's motivation for moving to
*token*-level scheduling instead of request-level — and it's also,
precisely, why a workflow-graph-aware, *anticipatory* scheduler is
attacking a different, complementary axis of the same underlying problem
(WHEN to load), not competing with Aegaeon's axis (HOW FAST to load).

---

## Part 11: The Physical Layer — Is 3.6 Seconds Even a Reasonable Number?

`reload_latency_s = 3.6` was stated as an "illustrative placeholder" in
Tier 1. Advanced mastery means actually checking that against physics
instead of leaving it as an assumption.

### What pure data transfer would cost

PCIe Gen4 x16 has a **theoretical** aggregate bandwidth around 31.5 GB/s
(16 lanes × ~1.97 GB/s/lane after 128b/130b encoding overhead). Real,
*practically observed* host-to-device throughput for large transfers
using **pinned** host memory is commonly in the 20-25 GB/s range; using
ordinary **pageable** memory (the default unless you explicitly allocate
pinned buffers) it's often only 3-6 GB/s, because the driver has to stage
through an internal pinned bounce buffer first.

For a 4.4GB specialist:

| Path | Bandwidth | Pure transfer time |
|---|---|---|
| Pinned memory, PCIe4 x16 | ~20 GB/s | **~0.22s** |
| Pageable memory | ~4 GB/s | **~1.1s** |

### So where do the other ~2.5-3.4 seconds go?

They're not transfer time at all — they're **framework and engine
overhead**, and this is *exactly* what Aegaeon's paper measured and
optimized:

1. **Disk → host RAM**, if the checkpoint isn't already OS-cached (NVMe
   sequential read is fast, ~2-7 GB/s, but this is a real cost on a true
   cold start).
2. **Deserialization** — parsing the checkpoint format (safetensors/
   pickle), reconstructing tensor objects, dtype/shape bookkeeping.
3. **CUDA context and kernel setup** — AWQ/GPTQ quantized inference often
   depends on custom CUDA kernels that need selecting or JIT-compiling
   the first time they're invoked in a process.
4. **Framework bookkeeping** — HuggingFace `from_pretrained` does
   substantial Python-level work (config parsing, weight-name remapping,
   device-placement logic) that has nothing to do with moving bytes.
5. **Engine reinitialization**, if the swap involves tearing down and
   recreating a serving process (a new vLLM/Ollama engine instance,
   fresh CUDA context, freshly-allocated KV-cache pool).

**This precisely matches Aegaeon's own finding**: their "component
reuse" optimization — caching the model-independent parts of engine
initialization (executor, profiler, tokenizer) across switches — removed
**over 80%** of a naive switch's overhead *before touching the actual
weight transfer at all*. `3.6s` for an *unoptimized* engine is
plausible-to-conservative; it's also precisely the number Objective 3
("Implement Fast Swap Mechanism") is meant to drive down toward the
~0.2-1.1s pure-transfer floor — which is exactly why Part 6 of Tier 1's
sensitivity sweep showed the graph-aware policy's advantage growing
sharply as `reload_latency_s` drops.

### Real concurrency: why a Python thread alone doesn't give you this overlap

If implementing the real "prefetch overlapped with compute" mechanism on
actual hardware, a natural first instinct is to spin up a
`threading.Thread` to do the weight load in the background. That's
*necessary but not sufficient*, and worth understanding precisely:

- Python's GIL serializes *Python bytecode* execution across threads —
  so any thread doing CPU-bound Python work (deserialization, dict
  manipulation) genuinely blocks other Python threads while it holds the
  GIL.
- However, PyTorch's C++ extensions typically **release the GIL** during
  long-running CUDA/CPU operations (including `cudaMemcpyAsync` calls),
  so a background thread issuing an async device copy doesn't fully
  block the main thread's Python execution either.
- The mechanism that gives *true* hardware-level overlap is a **separate
  CUDA stream**: launch the prefetch's host-to-device copy
  (`tensor.to(device, non_blocking=True)`, source in pinned memory) on a
  non-default `torch.cuda.Stream`, while the currently-active model's
  inference kernels continue running on the default stream. The GPU's
  DMA engine and its compute units (SMs) are genuinely separate hardware
  resources — the driver can interleave a memory copy on one with kernel
  execution on the other, which is *why* PipeSwitch/Aegaeon's overlap
  claims are physically real, not just a scheduling fiction.
- `torch.cuda.Event` (recorded on the prefetch stream, waited on before
  the model is used) is the real-hardware equivalent of this project's
  `GPU.settle()` — "is the background operation actually done yet?" —
  and is literally what Aegaeon's paper cites as their synchronization
  mechanism (Sec. 5.2/5.3: "fine-grained KV-cache synchronization via
  CUDA events").

A background thread is still useful — it keeps the *Python control flow*
of the serving loop from blocking while waiting on the (slow) I/O and
deserialization portions — but the actual compute/transfer overlap that
makes prefetching worthwhile happens at the CUDA-stream level, not the
Python-thread level. Conflating the two is a common and costly mistake
when moving from this kind of simulation to a real implementation.

---

## Part 12: Two More Bugs, Found Live While Building Tier 2

Advanced work finds advanced bugs. Both of these were caught *while
building this very section* — left in, because seeing the actual process
is more valuable than a polished result that hides it.

### Bug 3: The float-epsilon boundary crash

Running the VRAM capacity sweep (Part 8) at `vram_gb=5.6` — exactly
`router (1.2) + one specialist (4.4)`, zero slack — crashed:

```
RuntimeError: Cannot free enough VRAM: no evictable (non-pinned,
non-protected) resident models remain.
```

**Cause**: `5.6 - 1.2` doesn't equal exactly `4.4` in IEEE 754 float64
(it lands a few ULPs below), so `free_gb() < needed_gb` reads `True` even
at an intended *exact* fit — triggering a spurious eviction attempt with
no legal victim available.

**First fix, in `_make_room` (`schedulers/base.py`)**: add an epsilon
tolerance: `while self.gpu.free_gb() < needed_gb - 1e-9`.

### Bug 4: The same bug class, twice more, because the fix wasn't at the source

Re-running the sweep *past* the fix produced a second anomaly: at exactly
`vram_gb=10.0` (`1.2+4.4+4.4`, again zero slack), `graph_aware` scored
**worse** than `lru` (10.3s vs. 7.2s) — backwards from every other point
in the sweep. Investigating: `graph_aware.py`'s `on_step_start` and
`oracle.py`'s `on_step_start` each **re-implement the same capacity
check inline** (`if self.gpu.free_gb() < needed_gb:`) rather than calling
through `_make_room` — so patching the bug in one place left it live in
two others. Same bug class, same root cause, simply not yet visited by
the grep.

**The actual fix — at the source, not per-callsite**: added one method
that every capacity check now goes through, instead of three ad hoc
inline comparisons:

```python
def has_room_for(self, needed_gb: float, eps: float = 1e-9) -> bool:
    return self.free_gb() >= needed_gb - eps
```

**The lesson, which generalizes well beyond this project**: the first
fix was *correct* but *incomplete* — it solved one symptom without
asking "is this comparison written elsewhere?" `grep -rn "free_gb() <"`
found exactly two more occurrences immediately. **Duplicated logic
reliably produces duplicated bugs**, and the fix that actually closes a
bug *class* — rather than a bug *instance* — moves the check to one
place everything shares, not the first place the crash happened to
surface. A regression test now pins the exact boundary that exposed this
(`test_graph_aware_prefetch_check_handles_exact_capacity_boundary`).
53/53 tests passing as of Tier 3 (Part 15 adds two more).

---

## Part 13: What Remains Unproven — Honest Limits of This Tier

Being rigorous includes being precise about what *wasn't* shown.

- **Part 8's optimality proof is regime-specific, not general.** It
  applies exactly because capacity forces a cache of size 1. It says
  nothing about capacity regimes with 2+ specialist slots, or about
  workloads with 3+ specialist types where some genuine *eviction choice*
  exists — in that regime, Belady eviction is still optimal for miss
  *count* (Part 9's theorem is general), but the Oracle-vs-graph_aware
  *equality* specifically would very likely break, since multi-step
  lookahead across workflow boundaries would then have room to matter.
  That's a real, concrete next experiment (rerun `run_advanced.py`'s
  Oracle comparison with three specialist types sized to allow exactly
  two co-resident) — not yet done here.
- **No adversarial (worst-case) competitive-ratio proof exists for
  `graph_aware`** — only an empirical demonstration that it equals the
  offline optimum on this specific, realistic-looking synthetic workload
  distribution across a parameter sweep. A fully rigorous treatment (in
  the style of MELL's proven 4/3-competitive bound, cited in the
  literature review) would need to construct or rule out an adversarial
  workflow sequence where `graph_aware`'s per-workflow-only visibility
  *does* cost something relative to the Oracle — plausible in the 2+ slot
  regime noted above, and the natural next theoretical step if this work
  continues toward a paper rather than a course project.
- **Everything in Part 11 is order-of-magnitude reasoning from public
  PCIe/CUDA specifications, not a hardware measurement.** It's enough to
  sanity-check that `3.6s` is physically plausible and to explain
  *where* the time likely goes — it is not a substitute for actually
  profiling the target RTX 4050.

---

## Part 14: If the Guide Asks the Hard Version of the Question

Tier 1 ended with *"why should I believe your policy is better?"* — now
answerable with a regression test and a sensitivity trend. Advanced
mastery means being ready for the follow-up:

*"You said the ceiling is exactly zero headroom above what your policy
already achieves — doesn't that mean your project has nothing left to
improve?"*

Answer: it means the *policy* has nothing left to improve **given this
specific capacity regime and this specific mechanism** — which is a
precise, provable, and narrower claim than "the project is done." Three
concrete axes remain open, directly motivated by Part 13: (1) the 2+
specialist-slot regime, where genuine eviction choice reappears and the
Oracle gap is expected to reopen; (2) the mechanism itself (Objective 3)
— Part 11 shows real hardware likely sits well above the ~0.2-1.1s
physical floor, and closing that gap is orthogonal to (and compounds
with, per Part 6/10) the scheduling policy; (3) a genuine adversarial
competitive-ratio proof, which is the theoretically rigorous version of
what's currently only shown empirically. That's a sharper, truer
statement of the project's actual contribution than either "we beat the
baselines" or "we're already optimal" alone.

---
# TIER 3 — CLOSING THE OPEN LOOP
---

## Part 15: Does the Gap Actually Reopen? (Yes — and by a Lot)

Part 13 predicted the 2+ specialist-slot regime would break Part 8's
equality but left it as an untested prediction: *"a real, concrete next
experiment... not yet done here."* A prediction you haven't tested is
still just a guess dressed up in confident language. Here's the test.

### The probe

`experiments/run_three_specialist_probe.py` builds a narrow, deliberately
different regime: three interchangeable-looking specialist types
(`spec_a`, `spec_b`, `spec_c`, 3.0GB each) plus a pinned 1.0GB router, on
a 7.0GB GPU — exactly enough room for the router plus **two** of the
three specialists at once. Whenever a workflow's next step needs the
third type, the scheduler faces a genuine choice for the first time in
this project: evict A or evict B? Five short templates cycle through the
three types in different orders across a 300-workflow stream (same
think-time regime as everywhere else in this project).

### The result

```
                      mean_latency_s   total_stall_s   swap_events
graph_aware                   51.460          268.84            425
oracle (ceiling)              48.923            3.09            471
```

**The gap reopens, sharply — graph_aware pays 98.8% more total stall than
the oracle.** Not a rounding difference this time: 268.84s vs. 3.09s.
Notice the oracle actually performs *more* swaps (471 vs. 425) while
paying almost none of their cost — it isn't avoiding work, it's timing
work far enough in advance that essentially none of it lands on the
critical path. `graph_aware` cannot do that, structurally: it only ever
sees the DAG of the workflow currently executing, so when it has to
choose which of A or B to evict, it has no way to know that (say) three
workflows from now, the stream needs A again — that information belongs
to a workflow that hasn't arrived yet.

**First divergence:** at the 5th workflow of the run (`wf-0004`), a
`spec_b → spec_c → spec_a → spec_b` step sequence forces an eviction
choice `graph_aware` gets wrong relative to the oracle — by workflow #4,
graph_aware has already accumulated more than double the oracle's stall
(6.32s vs. 3.09s). It doesn't take long for myopia to cost something once
there's an actual choice to get wrong.

### Why this doesn't contradict Part 8 — it completes it

Part 8's proof rests on one specific structural fact: *with only one
evictable slot, the only evictable model is always whichever specialist
is currently resident, and evicting the actively-executing model is
never legal — so there is never more than one legal eviction candidate,
meaning there is never a real choice.* That proof was airtight **for that
regime**, and it still is — nothing here reruns or challenges the
6GB/2-specialist result. This probe changes the regime specifically to
remove that structural fact (two evictable slots, three competing
tenants), and the moment genuine choice exists, foresight starts to
matter. **Part 8 and Part 15 are the same theorem, tested on both sides
of its own stated boundary condition.** That's a stronger position than
either result alone: it's not "graph-aware is optimal" or "graph-aware
has a gap" as a blanket claim — it's a precise map of *exactly* which
capacity regime each claim holds in, backed by a proof on one side and a
reproducible counter-example on the other.

### What this actually means for the project

The target hardware (RTX 4050, 6GB, router + two specialist types) sits
**inside** Part 8's provably-optimal regime — so for the project's actual
stated scope, "provably optimal given the mechanism" is the correct,
defensible claim, not the weaker "beats baselines by 5-7%." But Part 15
shows that claim doesn't generalize for free: the instant the deployment
target changes (more VRAM, more specialist types, a bigger agent with
more than two tools), the myopia `graph_aware` accepted by design (only
looking within the current workflow) stops being free, and a real
follow-up project exists — extending lookahead across workflow
boundaries using *predicted* future workflows (exactly what Maestro and
SwarmX attempt, per Part 2's Lineage C) rather than the oracle's
*actual* future knowledge, which no real deployment has.

### One more honest limit

This probe uses hand-built templates and specs sized specifically to
force the eviction choice, not the same generator as the rest of the
project (see the module docstring in `run_three_specialist_probe.py` for
why). It answers "does a gap exist in principle, in this kind of regime"
— a yes/no question — convincingly. It is not a claim about *how large*
the gap would be for any particular real 3+-tool agent's actual usage
pattern; that would need real workload data, same caveat as everywhere
else in this project. Guarded against silently rotting into a false
claim by `tests/test_three_specialist_probe.py`, which fails the build
if the gap ever shrinks to less than 2x or disappears.
