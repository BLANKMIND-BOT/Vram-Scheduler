"""
Oracle scheduler — the theoretical ceiling, not a deployable policy.

`GraphAwareScheduler` only sees the DAG of the *current* workflow — that's
the realistic constraint (you don't know what the user will ask next).
`OracleScheduler` is given the entire workflow stream up front and applies
the *same* physical mechanism (one background prefetch stream, whole-model
swap unit, the eviction-safety invariant) but computes next-use distance
and prefetch targets against the full, cross-workflow future — not just
the remaining steps of the workflow currently executing.

This isolates a single variable: how much of the gap between graph_aware
and "as good as this mechanism can possibly do" is caused specifically by
*workflow-boundary myopia*, versus caused by the physical constraints
themselves (VRAM capacity, one swap unit, one prefetch stream at a time).
See Mastery_Guide.md Part 8 for why this is exactly Belady's MIN
algorithm applied to the whole trace, and why "optimal" here means
"minimum swap count," not "zero latency."

Deliberately NOT registered in `schedulers.REGISTRY`: unlike the other
three schedulers, it needs the full `workflow_stream` at construction
time (a real deployment cannot construct this — this is the whole point),
so it does not fit the uniform `Scheduler(gpu, specs)` construction
pattern the fair 4-way comparison relies on.
"""

from __future__ import annotations

from typing import List, Optional

from .base import Scheduler, StepOutcome
from ..workflow import WorkflowInstance, WorkflowNode


class OracleScheduler(Scheduler):
    name = "oracle"

    def __init__(self, gpu, specs, workflow_stream: List[WorkflowInstance]):
        super().__init__(gpu, specs)
        self._global_order: List[WorkflowNode] = []
        for wf in workflow_stream:
            self._global_order.extend(wf.graph.topo_order())
        self._cursor = -1  # incremented to 0 on the first ensure_ready() call

    @staticmethod
    def _next_use_index(order: List[WorkflowNode], from_idx: int, model_id: str) -> float:
        for j in range(from_idx + 1, len(order)):
            if order[j].model_id == model_id:
                return j
        return float("inf")

    def _belady_victim(self, from_idx: int, candidates):
        return max(
            candidates,
            key=lambda mid: self._next_use_index(self._global_order, from_idx, mid),
        )

    def ensure_ready(self, model_id: str, sim_time: float) -> StepOutcome:
        # ensure_ready is called exactly once per executed step, in exact
        # global execution order -- this is what keeps _cursor in sync
        # with _global_order without the simulator needing to know Oracle
        # exists.
        self._cursor += 1

        outcome = self._resolve_residency(model_id, sim_time)
        if outcome is not None:
            return outcome

        s = self.gpu.state[model_id]
        self._make_room(
            s.spec.vram_gb,
            protect={model_id},
            pick_victim=lambda cands: self._belady_victim(self._cursor, cands),
        )
        stall = s.spec.reload_latency_s
        s.resident = True
        s.last_used_at = sim_time + stall
        return StepOutcome(stall_s=stall, was_prefetched=False)

    def on_step_start(self, wf, order, idx, sim_time, exec_time_s) -> None:
        # NOTE: `order`/`idx` are the *per-workflow* values the simulator
        # passes to every scheduler for interface uniformity -- Oracle
        # deliberately ignores them and uses its own global cursor instead.
        if any(s.loading for s in self.gpu.state.values()):
            return

        target_idx = self._find_next_swap(self._cursor)
        if target_idx is None:
            return
        target = self._global_order[target_idx]
        needed_gb = self.specs[target.model_id].vram_gb
        current_model_id = self._global_order[self._cursor].model_id

        if not self.gpu.has_room_for(needed_gb):
            candidates = [
                mid for mid, s in self.gpu.state.items()
                if s.resident and not s.spec.pinned
                and mid not in {current_model_id, target.model_id}
            ]
            if not candidates:
                return
            victim = self._belady_victim(self._cursor, candidates)
            if self._next_use_index(self._global_order, self._cursor, victim) <= target_idx:
                return  # same safety invariant as GraphAwareScheduler, applied globally
            self.gpu.evict(victim)

        self.gpu.start_load(target.model_id, sim_time)

    def _find_next_swap(self, idx: int) -> Optional[int]:
        for j in range(idx + 1, len(self._global_order)):
            mid = self._global_order[j].model_id
            s = self.gpu.state[mid]
            if not s.resident and not s.loading:
                return j
        return None
