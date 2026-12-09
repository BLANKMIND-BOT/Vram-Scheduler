"""
GPU / VRAM state model.

Design notes (traced to the literature review):

- Models are swapped as whole units (fully resident or fully evicted), the
  same binary residency model used by PipeSwitch, Aegaeon and ServerlessLLM.
  Partial-layer CPU offloading (Yildiz et al.'s first experiment) is treated
  as a possible future extension, not modelled here, since Yildiz et al.
  Sec. IV also show offload throughput degrades non-linearly and is
  model-dependent, favouring a "swap the whole model fast" strategy over
  "partially offload" for latency-sensitive single-agent workloads.

- `reload_latency_s` is treated as a fixed, precomputable constant per
  (model, hardware) pair. This is a direct, deliberate application of
  Yildiz et al.'s empirical finding (MAIN '26, Sec. V / Table II) that
  preempt-resume overhead is dominated (>98-99%) by model reload time and is
  essentially constant regardless of how far into generation a job is
  interrupted — i.e. it does NOT need to be estimated live. This is exactly
  the simplification the project's Gap Analysis slide calls out.

- Loading is asynchronous and can overlap with GPU compute on another
  resident model, mirroring PipeSwitch's intra-batch pipelining and
  Aegaeon's prefetch-into-a-separate-CUDA-stream mechanism (SOSP '25,
  Sec. 5.2). The scheduler decides *when* to start a load; the GPU class
  only tracks *whether* a load has completed by a given simulated time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional


class ModelRole(str, Enum):
    ROUTER = "router"
    CODER = "coder"
    REASONER = "reasoner"
    TOOL = "tool"


@dataclass(frozen=True)
class ModelSpec:
    """Static description of one swappable model.

    All numeric defaults are illustrative placeholders sized to roughly
    match the project's stated target hardware (RTX 4050, 6 GB VRAM,
    PCIe Gen4; router + 7B AWQ/GPTQ 4-bit specialists). Replace them with
    numbers profiled on your own machine (see `backends.py`) before citing
    results from this framework as hardware measurements rather than
    simulation.
    """

    model_id: str
    role: ModelRole
    vram_gb: float
    reload_latency_s: float
    tokens_per_s: float
    prefill_s_per_1k_tokens: float = 0.15
    pinned: bool = False  # router is always resident, per the project's design

    def __post_init__(self):
        if self.vram_gb <= 0:
            raise ValueError(f"{self.model_id}: vram_gb must be > 0")
        if self.reload_latency_s < 0:
            raise ValueError(f"{self.model_id}: reload_latency_s must be >= 0")
        if self.tokens_per_s <= 0:
            raise ValueError(f"{self.model_id}: tokens_per_s must be > 0")
        if self.pinned and self.reload_latency_s != 0:
            # Pinned models never reload after warm-up; keep the invariant explicit.
            object.__setattr__(self, "reload_latency_s", 0.0)


@dataclass
class ModelRuntimeState:
    spec: ModelSpec
    resident: bool = False
    loading: bool = False
    load_started_at: Optional[float] = None
    load_finish_at: Optional[float] = None
    last_used_at: float = 0.0


class GPU:
    """Tracks which models currently occupy VRAM on a single GPU."""

    def __init__(self, capacity_gb: float, specs: Dict[str, ModelSpec]):
        self.capacity_gb = capacity_gb
        self.state: Dict[str, ModelRuntimeState] = {
            mid: ModelRuntimeState(spec=spec) for mid, spec in specs.items()
        }
        # Pinned models (the router) are resident from t=0 and never evicted.
        for s in self.state.values():
            if s.spec.pinned:
                s.resident = True

        pinned_gb = sum(s.spec.vram_gb for s in self.state.values() if s.spec.pinned)
        if pinned_gb > capacity_gb:
            raise ValueError(
                f"Pinned models alone ({pinned_gb:.2f} GB) exceed GPU capacity "
                f"({capacity_gb:.2f} GB)."
            )

    def resident_gb(self) -> float:
        return sum(s.spec.vram_gb for s in self.state.values() if s.resident)

    def free_gb(self) -> float:
        return self.capacity_gb - self.resident_gb()

    def has_room_for(self, needed_gb: float, eps: float = 1e-9) -> bool:
        """`free_gb() >= needed_gb`, with float-epsilon tolerance.

        Without this, a capacity sized to fit its contents with exactly
        zero slack (e.g. 10.0 GB for a 1.2+4.4+4.4 GB set of models) can
        have `free_gb()` land a few ULPs below the true value purely from
        float subtraction order, making an exact fit look like it's
        (very slightly) short — which triggers a spurious, unnecessary
        eviction+reload cycle. Every capacity check in this codebase goes
        through this method rather than comparing `free_gb()` directly, so
        the fix lives in one place instead of being re-patched at every
        call site that happens to need it (see Mastery_Guide.md Part 8 for
        why the first fix only in `_make_room` wasn't enough on its own).
        """
        return self.free_gb() >= needed_gb - eps

    def resident_ids(self):
        return [mid for mid, s in self.state.items() if s.resident]

    def evict(self, model_id: str) -> None:
        s = self.state[model_id]
        if s.spec.pinned:
            raise ValueError(f"Cannot evict pinned model '{model_id}'")
        s.resident = False
        s.loading = False
        s.load_started_at = None
        s.load_finish_at = None

    def start_load(self, model_id: str, sim_time: float) -> None:
        s = self.state[model_id]
        if s.resident or s.loading:
            return
        s.loading = True
        s.load_started_at = sim_time
        s.load_finish_at = sim_time + s.spec.reload_latency_s

    def settle(self, model_id: str, sim_time: float) -> None:
        """Mark a load complete if enough simulated time has elapsed."""
        s = self.state[model_id]
        if s.loading and s.load_finish_at is not None and sim_time >= s.load_finish_at:
            s.loading = False
            s.resident = True

    def reset(self) -> None:
        """Return the GPU to its t=0 state (pinned models resident, rest evicted)."""
        for s in self.state.values():
            s.resident = bool(s.spec.pinned)
            s.loading = False
            s.load_started_at = None
            s.load_finish_at = None
            s.last_used_at = 0.0
