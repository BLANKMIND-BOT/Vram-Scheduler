# Workflow-Graph-Aware VRAM Scheduling for Multi-Model LLM Agent Serving on Single-GPU Systems

BCS 554 Mini Project — Group 57 — Himanshu Kapoor (2400321530087), Pranav Sharma (2400321530145)
Dept. of CSE-AIML, ABES Engineering College · Guide: Dr. Dhyanander Jain

This is a working Python simulation framework that implements and evaluates
the scheduler proposed in the project slides — a policy that uses an
agent's known workflow (execution) graph to prefetch and evict LLM weights
on a single, VRAM-constrained consumer GPU — against three baselines drawn
directly from the literature review: **LRU**, **static partitioning**
(MuxServe-style), and **reactive prefetch** (Aegaeon-style). It also
includes a real-hardware integration skeleton for when you move from
simulation to the actual RTX 4050 prototype.

**Everything in this repo runs and is tested (`49/49` passing).** See
[Honest results](#honest-results-what-the-numbers-actually-show) before you
cite any number from this framework in your report — it explains exactly
what the simulation does and doesn't prove, and includes a real, undoctored
finding about *why* the advantage is small in the default configuration and
how it grows once you (per Objective 3) build a fast swap mechanism.

## Why this design, in one paragraph

The lit review's own "Putting it together" section identifies the gap: no
existing system combines (a) exact knowledge of a workflow DAG with (b) a
fixed, empirically-grounded swap-cost model to make *anticipatory* GPU
residency decisions at single-GPU scale. This codebase operationalizes
exactly that: `reload_latency_s` is a fixed constant per model, per
**Yildiz et al. (MAIN '26)**'s finding that reload time dominates
preempt-resume overhead and is roughly constant regardless of interruption
point; prefetching is pipelined behind ongoing compute, per **PipeSwitch
(OSDI '20)** and **Aegaeon (SOSP '25)**; and eviction uses an exact
Belady-style "furthest next use" rule made possible only because the DAG is
known, echoing (but making exact) **Maestro**'s (arXiv 2606.12950)
minimum-impact degradation heuristic.

## Repository layout

```
vram_scheduler/
├── vram_scheduler/                 # the library
│   ├── models.py                   # ModelSpec, GPU/VRAM state
│   ├── cost_model.py                # exec-time + reload-hiding math
│   ├── workflow.py                  # WorkflowGraph (DAG) + synthetic workload generator
│   ├── simulator.py                  # discrete-event simulator
│   ├── metrics.py                    # summary stats, comparison table
│   ├── backends.py                   # real-hardware integration seam (Ollama/vLLM skeletons)
│   └── schedulers/
│       ├── base.py                   # Scheduler ABC + shared eviction/residency helpers
│       ├── graph_aware.py            # the project's proposed policy
│       ├── lru.py                    # baseline 1
│       ├── static_partition.py       # baseline 2 (MuxServe-style)
│       └── reactive.py               # baseline 3 (Aegaeon-style)
├── experiments/
│   ├── run_comparison.py            # headline 4-way comparison + chart
│   └── run_sensitivity.py           # reload-latency sweep + chart (Objective 2 x 3)
├── tests/                            # pytest suite, 49 tests
└── results/                          # generated CSVs + PNGs (not checked in)
```

## Quickstart

```bash
pip install -r requirements.txt
python3 -m pytest tests/ -q                       # 49 passed
python3 experiments/run_comparison.py --n 300      # headline comparison
python3 experiments/run_sensitivity.py --n 300     # reload-latency sweep
```

Both experiment scripts print a table to the console and write a CSV +
PNG chart to `results/`.

## How the simulation works

- **Workload**: `WorkflowFactory` generates synthetic agent invocations
  using five DAG templates matching the project's router/coder/reasoner
  framing (`simple_code`, `simple_reason`, `reason_then_code`,
  `iterative_refine`, and a genuine branch+join `branch_join` template —
  not just a linear chain, since the whole premise is "graph-aware"). Each
  workflow is a `WorkflowGraph`; the simulator executes its topological
  order (a single GPU only runs one model at a time regardless of DAG
  shape), but schedulers get to *see* the graph structure, not just the
  linear order, which is what the eviction logic uses.
- **VRAM**: `GPU` tracks resident/loading state per model on a configurable
  capacity (default 6 GB, matching the target RTX 4050). The router is
  pinned (always resident, per the project's design); the two 7B
  AWQ/GPTQ-4bit specialists (`coder`, `reasoner`, ~4.4 GB each) cannot both
  fit alongside it, so the scheduler must actively manage which one is
  resident — this is the whole problem the project is about.
- **Scheduling policies** (`vram_scheduler/schedulers/`):
  | Policy | Prefetch | Eviction | Maps to |
  |---|---|---|---|
  | `graph_aware` | Full-DAG lookahead, starts at the beginning of the current step | Belady: evict whichever resident model is needed furthest in the future (or never again) | proposed policy |
  | `reactive` | One step ahead only, starts late (last 20% of the current step) | LRU | Aegaeon (SOSP '25) |
  | `lru` | None | LRU | naive caching baseline |
  | `static_partition` | None | Fixed swap slot, decided once offline | MuxServe (ICML '24) |
- **Metrics**: every model-call resolves to one of four categories — `hit`
  (already resident), `fully_hidden` (prefetch finished before it was
  needed), `partially_hidden` (prefetch started but didn't finish in time),
  or `fully_cold` (no prefetch at all, full reload exposed). Total/mean
  workflow latency, P50/P95 latency, and total stall time are aggregated
  across a full workflow stream and compared head-to-head — same seeded
  stream for every scheduler, so only the policy differs.

## Honest results: what the numbers actually show

Running `experiments/run_comparison.py` at the default 6 GB / 3.6 s-reload
configuration gives a **real but modest** result:

```
       scheduler | mean_latency_s | p95_latency_s | total_stall_s | fully_cold_rate
     graph_aware |         35.13 |         71.96 |       1191.96 |           17.7%
             lru |         35.68 |         72.49 |       1278.00 |           42.0%
static_partition |         35.67 |         72.49 |       1274.40 |           41.8%
        reactive |         35.57 |         72.18 |       1260.79 |           17.7%
```

Graph-aware reduces total cold-swap stall by **~5–7%** and mean latency by
**~1–2%** against the baselines. That is a real, reproducible effect — not
noise (see `tests/test_simulator.py::test_graph_aware_beats_all_baselines_on_total_stall`,
which fails the build if it ever regresses) — but it is **not** the
dramatic 90%+ win you might expect, and the reason why is itself a useful
finding for your report, not something to hide:

**With only 6 GB of VRAM, router (1.2 GB) + one 4.4 GB specialist already
uses 5.6 GB, leaving no room to hold a second specialist at the same time.**
That means the *only* place any policy can hide a swap is during the short
router step immediately before a specialist call — and a router call
(15–40 output tokens) finishes in roughly 0.3–2 s, well under the 3.6 s
reload latency. There simply isn't enough lead time available for **any**
policy to fully hide most swaps at this VRAM budget; graph-aware only wins
by getting the *most* of the (small) lead time that exists (it starts
prefetching at the very start of the router step; reactive waits until the
router step is almost done).

**This is exactly the capacity-ceiling problem the lit review documents for
MuxServe** ("hard-limited to ~2–3 co-resident models... a structural
ceiling, not a tuning problem") — it shows up here too, just one level
down, at the single-GPU/single-workflow scale instead of cluster scale.

### The result that actually validates the project's five objectives together

`experiments/run_sensitivity.py` sweeps `reload_latency_s` — i.e. it asks
"what if Objective 3 (fast swap mechanism) succeeds?" — and the answer is
a clean, monotonic trend:

| Swap latency | Graph-aware total-stall reduction vs. reactive |
|---|---|
| 10.0 s (unoptimized) | 2.0% |
| 3.6 s (default) | 5.6% |
| 1.8 s | 11.4% |
| 1.0 s | 21.0% |
| 0.5 s (PipeSwitch/Aegaeon-grade) | 41.7% |

**The faster the underlying swap mechanism gets, the more the graph-aware
policy's lookahead advantage matters**, because a fixed prefetch lead time
covers a shrinking reload almost completely, while a reactive scheduler's
shorter, later-starting lead time increasingly falls short. This is a
genuine, testable connection between Objective 2 (the scheduling policy)
and Objective 3 (the fast swap mechanism) — and it's a much stronger,
more defensible claim for a project report than an inflated headline
number would be: *"graph-awareness and a fast swap mechanism are
complements, not substitutes — you need both."*

If you want a bigger headline number for a single fixed configuration,
run `--reload-s 1.0` or lower once you've actually implemented
component-reuse/pipelined loading (Aegaeon cuts non-reload overhead by
>80%; a well-optimized loader easily gets under 1–2 s for a 4-bit 7B
model over PCIe4) — but do that *after* you've profiled real hardware,
not before, or the "win" is manufactured rather than earned.

## Advanced analysis: is graph_aware actually optimal, or just better than the baselines?

Beyond the headline 4-way comparison, three more scripts probe *how good*
`graph_aware` really is, not just whether it beats LRU/static/reactive.
Full derivations and honest scoping for all of this are in
`Mastery_Guide.md` (Tiers 2-3, Parts 8-15) — the summary:

```bash
python3 experiments/run_advanced.py                   # Oracle ceiling + VRAM phase-transition sweep
python3 experiments/run_three_specialist_probe.py      # does the oracle gap reopen with real eviction choice?
```

- **`schedulers/oracle.py`** gives `graph_aware` full cross-workflow
  future knowledge (not deployable — a benchmark-only upper bound) using
  the exact same Belady eviction + safety-guard mechanics, just applied
  to the whole stream instead of resetting at each workflow boundary.
- At the project's actual target regime (6GB, router + 2 specialist
  types = a cache of size 1), **`graph_aware` is bit-for-bit identical to
  the oracle** — provably so, not just empirically (Part 8-9's proof: with
  only one evictable slot, there is never more than one legal eviction
  candidate, so there is never a real choice to get wrong). The honest
  framing for this project's actual scope is therefore *"provably optimal
  given the mechanism,"* not *"beats baselines by 5-7%."*
- That equality is regime-specific, not universal — `run_three_specialist_probe.py`
  deliberately breaks the size-1-cache assumption (3 specialist types,
  capacity for exactly 2) and the gap reopens sharply: `graph_aware` pays
  **98.8% more total stall** than the oracle once genuine eviction choice
  exists. This is the concrete boundary of the project's current claim,
  and the natural next research direction (cross-workflow *predicted*
  lookahead — what Maestro/SwarmX attempt — rather than the oracle's
  *actual* future knowledge).
- `experiments/run_advanced.py`'s VRAM sweep also finds a sharp **capacity
  phase transition** at exactly 10.0GB (router + both specialist types
  fit simultaneously): below it, every policy is forced into the same
  number of reloads and only *prefetch timing* matters; at/above it, the
  whole scheduling problem this project is about disappears, and
  `static_partition` becomes the objectively correct (not just simpler)
  choice.

## Numbers you should replace before treating this as a hardware result

Everything in `experiments/run_comparison.py::build_model_specs()` is an
**illustrative placeholder**, not a measurement:

| Field | Default | Replace with |
|---|---|---|
| `vram_gb` | 1.2 (router) / 4.4 (specialists) | `nvidia-smi` / your quant config's actual footprint |
| `reload_latency_s` | 3.6 s | profiled cold-load time on your RTX 4050 (see `backends.py`) |
| `tokens_per_s` | 30–70 | measured decode throughput per model |
| workload token ranges | `workflow.py`'s `WorkflowFactory` | your actual router/coder/reasoner prompt/response length distributions |

## From simulation to the real prototype

`vram_scheduler/backends.py` defines `ModelBackend`, the interface your
`GraphAwareScheduler` would call in a live deployment instead of the
simulated `GPU` class — `MockBackend` is a working in-process stand-in for
integration-testing the scheduler's call sequence; `OllamaBackend` and
`VLLMBackend` are deliberate skeletons (each method raises
`NotImplementedError` until you wire it up) with design notes on Ollama's
lack of an explicit prefetch primitive and vLLM's one-engine-per-model
constraint. This is the seam Objective 4 ("Build Instrumented Prototype")
plugs into — the scheduling *policy* code in `schedulers/` does not need
to change at all when you move from simulation to hardware.

## Literature → code map

| Paper | What we took from it | Where |
|---|---|---|
| Yildiz et al., MAIN '26 | Reload-dominated, near-fixed swap cost | `ModelSpec.reload_latency_s`, `cost_model.py` |
| PipeSwitch, OSDI '20 | Pipeline weight transfer behind compute | `Scheduler.on_step_start`, `hidden_reload_remainder` |
| Aegaeon, SOSP '25 | Reactive, one-step, late-starting prefetch as the baseline to beat; single prefetch stream | `schedulers/reactive.py`; `on_step_start`'s "one load in flight" guard |
| MuxServe, ICML '24 | Fixed colocation set, capacity ceiling | `schedulers/static_partition.py` |
| Maestro, arXiv 2606.12950 | Minimum-impact eviction using future workflow knowledge | `GraphAwareScheduler._belady_victim` (made exact, not estimated, since the DAG is known) |
| vLLM/PagedAttention, SOSP '23 | Whole-model swap unit is the right level of abstraction for this problem (not partial-layer offload) | `models.py` module docstring |

## Running your own scenarios

```bash
# Bigger VRAM budget (see if/when the effect grows once 2 specialists can coexist)
python3 experiments/run_comparison.py --vram-gb 10.0

# Faster swap mechanism (see the sensitivity finding above)
python3 experiments/run_comparison.py --reload-s 1.0

# More workflows for tighter confidence intervals
python3 experiments/run_comparison.py --n 1000
```

## Tests

```bash
python3 -m pytest tests/ -v
```

49 tests across cost model, VRAM/GPU state, workflow DAG construction,
each scheduler's policy logic (including a regression test for a real
eviction-safety bug this project's own development caught and fixed —
see the comment in `GraphAwareScheduler.on_step_start`), end-to-end
simulation sanity, the headline comparison claim, and the sensitivity
trend.
