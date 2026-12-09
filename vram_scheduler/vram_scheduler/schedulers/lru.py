"""
LRU baseline.

Represents the naive "cache the last-used models, load on demand" strategy
that MuxServe/ServerlessLLM-style systems fall back to when they have no
lookahead signal. No prefetching happens at all: every cold model incurs its
full `reload_latency_s` as a blocking stall on the critical path. This is
the weakest baseline and is expected to have the worst tail latency in the
comparison.
"""

from __future__ import annotations

from .base import Scheduler, StepOutcome


class LRUScheduler(Scheduler):
    name = "lru"

    def ensure_ready(self, model_id: str, sim_time: float) -> StepOutcome:
        # LRU never prefetches, so in practice this only ever resolves to a
        # plain hit — but sharing the helper keeps behaviour consistent if
        # that ever changes.
        outcome = self._resolve_residency(model_id, sim_time)
        if outcome is not None:
            return outcome

        s = self.gpu.state[model_id]
        needed = s.spec.vram_gb
        self._make_room(
            needed,
            protect={model_id},
            pick_victim=lambda cands: min(
                cands, key=lambda mid: self.gpu.state[mid].last_used_at
            ),
        )
        self.gpu.start_load(model_id, sim_time)
        stall = s.spec.reload_latency_s
        finish_time = sim_time + stall
        s.resident = True
        s.loading = False
        s.last_used_at = finish_time
        return StepOutcome(stall_s=stall, was_prefetched=False)
