"""
Static-partition baseline.

Represents MuxServe-style fixed colocation: a subset of models is decided
*once*, offline, and kept resident; the paper's own related-work section
documents this approach topping out at roughly 2-3 co-resident models per
GPU purely due to memory capacity (see Aegaeon SOSP '25's critique of
MuxServe). On a 6 GB consumer GPU with a pinned router plus two 7B 4-bit
specialists, the partition can typically only fit one specialist alongside
the router — so whichever specialist is *not* in the partition becomes a
permanent "guest" that must displace a partition member on every single
call, and the displaced member must in turn be reloaded the next time it's
needed. Nothing here is adaptive: the same swap slot is displaced every
time, regardless of actual usage patterns.
"""

from __future__ import annotations

from typing import Dict

from ..models import GPU, ModelSpec
from .base import Scheduler, StepOutcome


class StaticPartitionScheduler(Scheduler):
    name = "static_partition"

    def __init__(self, gpu: GPU, specs: Dict[str, ModelSpec]):
        super().__init__(gpu, specs)
        self.partition = self._decide_partition()
        # Warm the partition before the measurement window starts, matching
        # how a real static-placement system is already running in steady
        # state (placement is decided offline, not during the benchmark).
        for mid in self.partition:
            self.gpu.state[mid].resident = True
        # Deterministic swap-slot priority for eviction when a non-partition
        # model needs to run: evict the lowest-priority *non-pinned*
        # partition member first.
        self._priority = [mid for mid in self.partition if not self.specs[mid].pinned]

    def _decide_partition(self):
        pinned = [mid for mid, s in self.specs.items() if s.pinned]
        others = sorted(
            (mid for mid, s in self.specs.items() if not s.pinned),
            key=lambda mid: self.specs[mid].vram_gb,
        )
        chosen = list(pinned)
        used = sum(self.specs[mid].vram_gb for mid in chosen)
        for mid in others:
            gb = self.specs[mid].vram_gb
            if used + gb <= self.gpu.capacity_gb:
                chosen.append(mid)
                used += gb
        return set(chosen)

    def ensure_ready(self, model_id: str, sim_time: float) -> StepOutcome:
        s = self.gpu.state[model_id]
        if s.resident:
            s.last_used_at = sim_time
            return StepOutcome(stall_s=0.0, was_prefetched=False)

        # Cold: either a partition member that got displaced, or a
        # permanent non-partition guest. Either way: no prefetching, evict
        # the fixed-priority swap slot, pay the full reload cost.
        self._make_room(
            s.spec.vram_gb,
            protect={model_id},
            pick_victim=lambda cands: next(
                (mid for mid in self._priority if mid in cands), cands[0]
            ),
        )
        stall = s.spec.reload_latency_s
        s.resident = True
        s.loading = False
        s.last_used_at = sim_time + stall
        return StepOutcome(stall_s=stall, was_prefetched=False)
