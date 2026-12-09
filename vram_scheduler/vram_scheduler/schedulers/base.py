"""
Scheduler interface.

Every scheduler is asked the same three questions by the simulator, in this
order, once per workflow step:

  1. on_workflow_arrival(wf, sim_time)  — called once, when a new workflow
     is dispatched. Only GraphAwareScheduler actually uses the full DAG
     here; the baselines ignore it (they have no such signal in real
     systems either — see the Gap Analysis slide).

  2. ensure_ready(model_id, sim_time)   — must guarantee `model_id` is
     resident by the time this call returns, evicting other models if
     necessary. Returns the *stall* (seconds exposed on the critical path
     waiting for a cold or partially-loaded model).

  3. on_step_start(wf, idx, sim_time, exec_time_s) — called right as a step
     begins executing; this is the scheduler's chance to kick off a
     background prefetch that overlaps with the current step's compute,
     mirroring PipeSwitch/Aegaeon's pipelined weight transfer.

Keeping this interface identical across all four schedulers is what makes
the comparison in `experiments/run_comparison.py` fair: every scheduler is
handed the exact same simulated GPU, the exact same workflow stream, and
the exact same cost model — the only thing that differs is the scheduling
*policy*.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional

from ..models import GPU, ModelSpec
from ..workflow import WorkflowInstance


@dataclass
class StepOutcome:
    """Result of one `ensure_ready` call.

    `stall_s` is the only number that feeds latency metrics directly.
    `was_prefetched` distinguishes *why* the outcome looked the way it did,
    which the four outcome categories below are derived from:

      stall_s == 0, not prefetched  -> plain cache hit (model was already resident)
      stall_s == 0,     prefetched  -> fully-hidden swap (prefetch finished in time)
      stall_s  > 0,     prefetched  -> partially-hidden swap (prefetch started too late)
      stall_s  > 0, not prefetched  -> fully-cold load (no prefetch attempted at all)
    """

    stall_s: float
    was_prefetched: bool

    @property
    def category(self) -> str:
        if self.stall_s == 0.0:
            return "hit" if not self.was_prefetched else "fully_hidden"
        return "partially_hidden" if self.was_prefetched else "fully_cold"


class Scheduler(ABC):
    name: str = "base"

    def __init__(self, gpu: GPU, specs: Dict[str, ModelSpec]):
        self.gpu = gpu
        self.specs = specs

    def on_workflow_arrival(self, wf: WorkflowInstance, sim_time: float) -> None:
        """Optional hook. Default: no-op (baselines ignore workflow structure)."""
        return

    @abstractmethod
    def ensure_ready(self, model_id: str, sim_time: float) -> StepOutcome:
        ...

    def _resolve_residency(self, model_id: str, sim_time: float) -> Optional[StepOutcome]:
        """Shared resident/loading resolution logic for the three schedulers
        that support background prefetch (LRU never has a `loading` state to
        resolve, but sharing this costs it nothing).

        Whether a completed background load counts as a plain cache hit or a
        *fully-hidden swap* depends on whether the model was still marked
        `loading` immediately before `GPU.settle()` runs — settle() itself
        flips `loading` -> `resident` the instant the deadline has passed,
        so that transition has to be captured here, before it's overwritten.

        Returns None if the model is genuinely cold (not resident, not
        loading); the caller is then responsible for eviction + a blocking
        load, since eviction policy is scheduler-specific.
        """
        s = self.gpu.state[model_id]
        was_loading = s.loading
        self.gpu.settle(model_id, sim_time)

        if s.resident:
            s.last_used_at = sim_time
            return StepOutcome(stall_s=0.0, was_prefetched=was_loading)

        if s.loading:
            remaining = max(0.0, (s.load_finish_at or sim_time) - sim_time)
            s.resident = True
            s.loading = False
            s.last_used_at = sim_time + remaining
            return StepOutcome(stall_s=remaining, was_prefetched=True)

        return None

    def on_step_start(self, wf: WorkflowInstance, order, idx: int, sim_time: float,
                       exec_time_s: float) -> None:
        """Optional hook. Default: no background prefetch."""
        return

    # -- shared helpers -------------------------------------------------------
    def _make_room(self, needed_gb: float, protect: Optional[set] = None,
                    pick_victim=None) -> None:
        """Evict resident, non-pinned, non-protected models until `needed_gb`
        is free. `pick_victim(candidates) -> model_id` selects which model to
        evict next; if None, an arbitrary (dict-order) candidate is used.
        """
        protect = protect or set()
        while not self.gpu.has_room_for(needed_gb):
            candidates = [
                mid for mid, s in self.gpu.state.items()
                if s.resident and not s.spec.pinned and mid not in protect
            ]
            if not candidates:
                raise RuntimeError(
                    "Cannot free enough VRAM: no evictable (non-pinned, "
                    "non-protected) resident models remain. Check that "
                    "capacity_gb is large enough for pinned models plus at "
                    "least one specialist."
                )
            victim = pick_victim(candidates) if pick_victim else candidates[0]
            self.gpu.evict(victim)
