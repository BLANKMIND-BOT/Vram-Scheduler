"""
Reactive-prefetch baseline (Aegaeon-style).

Aegaeon (SOSP '25, Sec. 5.2) proves that fast, pipelined model swapping
is achievable, and it does prefetch — but its own paper states this
prefetching is "opportunistic," guided only by the immediate token-level
schedule one step ahead, with zero notion of a multi-agent workflow graph.
It cannot pre-position a model several steps in advance the way a
graph-aware scheduler can, because in a real deployment it doesn't know
whether/what will be called after the *current* call, only very late in
that call's execution once queueing/SLO signals firm up.

This baseline reuses Aegaeon's fast-swap mechanism (full-latency-hiding is
possible in principle) but restricts the *decision* to a short reactive
lead window (`REACTIVE_LEAD_FRACTION` of the current step's execution
time, starting near the end of the step rather than at its start) and to
exactly one step of lookahead — no DAG traversal. Eviction is LRU, since a
reactive scheduler has no structural basis for anything smarter.
"""

from __future__ import annotations

from ..models import GPU, ModelSpec
from .base import Scheduler, StepOutcome

# Fraction of the *current* step's execution time available as prefetch lead
# time for the *next* step's model, reflecting a late, low-confidence signal
# rather than full upfront knowledge. Tunable; see README for sensitivity.
REACTIVE_LEAD_FRACTION = 0.20


class ReactiveScheduler(Scheduler):
    name = "reactive"

    def ensure_ready(self, model_id: str, sim_time: float) -> StepOutcome:
        outcome = self._resolve_residency(model_id, sim_time)
        if outcome is not None:
            return outcome

        # Fully cold, no prefetch was in flight.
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
        if idx + 1 >= len(order):
            return  # no one-step-ahead signal available (workflow ending)
        nxt = order[idx + 1]
        s = self.gpu.state[nxt.model_id]
        if s.resident or s.loading:
            return

        lead_time = exec_time_s * REACTIVE_LEAD_FRACTION
        # The prefetch "starts" late (near the end of the current step), so
        # only `lead_time` seconds of the current step's compute are left to
        # overlap with by the time step idx+1 actually begins.
        start_at = sim_time + (exec_time_s - lead_time)

        needed = s.spec.vram_gb
        current_model_id = order[idx].model_id
        try:
            self._make_room(needed, protect={current_model_id, nxt.model_id})
        except RuntimeError:
            return  # no room to prefetch into; fall back to a cold load later
        self.gpu.start_load(nxt.model_id, start_at)
