"""
Graph-aware scheduler — the policy this project proposes.

Two mechanisms, both directly justified in the literature review:

1. Prefetch driven by DAG lookahead, not reactive signals. At the start of
   *every* step, the scheduler scans forward through the workflow's
   topological order (the full DAG is known up front — this is the "core
   signal" from the Abstract slide) for the next node whose model is not
   yet resident, and starts loading it immediately, pipelined behind the
   current step's compute (PipeSwitch, OSDI '20; Aegaeon's prefetch-into-a-
   separate-CUDA-stream, SOSP '25 Sec. 5.2). Because the lookahead can skip
   past several nodes that reuse an already-resident model (e.g. two router
   calls either side of a branch), the accumulated lead time can span
   multiple steps, not just one — something a reactive, one-step-ahead
   scheduler structurally cannot do.

2. Belady-style eviction: when VRAM must be freed, evict the resident,
   non-pinned model whose *next use in this workflow* is furthest away (or
   not used again at all), rather than a recency heuristic. This is the
   same "minimum-impact" idea behind Maestro's degradation algorithm
   (arXiv 2606.12950, Sec. III-C, Algorithm 2), except here it is exact
   rather than estimated, because the DAG makes future use a known
   quantity, not a prediction.

Only one background prefetch is kept in flight at a time, matching
Aegaeon's single prefetch pipeline/stream assumption (SOSP '25 Sec. 5.2) —
this scheduler does not claim unlimited PCIe bandwidth.
"""

from __future__ import annotations

from typing import List, Optional

from .base import Scheduler, StepOutcome
from ..workflow import WorkflowNode


class GraphAwareScheduler(Scheduler):
    name = "graph_aware"

    # -- eviction --------------------------------------------------------------
    @staticmethod
    def _next_use_index(order: List[WorkflowNode], from_idx: int, model_id: str) -> float:
        for j in range(from_idx + 1, len(order)):
            if order[j].model_id == model_id:
                return j
        return float("inf")  # not needed again in this workflow -> cheapest to evict

    def _belady_victim(self, order: List[WorkflowNode], from_idx: int, candidates):
        return max(
            candidates,
            key=lambda mid: self._next_use_index(order, from_idx, mid),
        )

    # -- required interface ------------------------------------------------------
    def ensure_ready(self, model_id: str, sim_time: float) -> StepOutcome:
        outcome = self._resolve_residency(model_id, sim_time)
        if outcome is not None:
            return outcome

        # Should be rare under this policy (e.g. the very first specialist
        # call of a freshly-arrived workflow, before any prefetch had a
        # chance to run). No DAG-position context is available inside
        # ensure_ready, so fall back to a simple safe eviction rather than
        # risk evicting something still needed.
        s = self.gpu.state[model_id]
        self._make_room(
            s.spec.vram_gb,
            protect={model_id},
            pick_victim=lambda cands: min(
                cands, key=lambda mid: self.gpu.state[mid].last_used_at
            ),
        )
        stall = s.spec.reload_latency_s
        s.resident = True
        s.last_used_at = sim_time + stall
        return StepOutcome(stall_s=stall, was_prefetched=False)

    def on_step_start(self, wf, order, idx, sim_time, exec_time_s) -> None:
        # Only one background load in flight at a time (single prefetch
        # stream, per Aegaeon).
        if any(s.loading for s in self.gpu.state.values()):
            return

        target_idx = self._find_next_swap(order, idx)
        if target_idx is None:
            return
        target = order[target_idx]
        needed_gb = self.specs[target.model_id].vram_gb
        current_model_id = order[idx].model_id

        if not self.gpu.has_room_for(needed_gb):
            candidates = [
                mid for mid, s in self.gpu.state.items()
                if s.resident and not s.spec.pinned
                and mid not in {current_model_id, target.model_id}
            ]
            if not candidates:
                return  # nothing evictable right now; try again next step
            victim = self._belady_victim(order, idx, candidates)
            # Safety invariant: never evict a model needed *before* the
            # prefetch target would even be used. Doing so would just
            # trade a guaranteed-avoidable cold miss (on the victim) for a
            # speculative multi-step prefetch — the exact bug this guard
            # closes. Defer instead; a safe opportunity reappears once the
            # workflow advances past the victim's next use.
            if self._next_use_index(order, idx, victim) <= target_idx:
                return
            self.gpu.evict(victim)

        self.gpu.start_load(target.model_id, sim_time)

    def _find_next_swap(self, order: List[WorkflowNode], idx: int) -> Optional[int]:
        for j in range(idx + 1, len(order)):
            mid = order[j].model_id
            s = self.gpu.state[mid]
            if not s.resident and not s.loading:
                return j
        return None
