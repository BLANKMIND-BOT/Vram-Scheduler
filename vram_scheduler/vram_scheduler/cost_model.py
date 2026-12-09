"""
Timing/cost model.

Two costs matter for a swap-based scheduler:

1. Reload (swap-in) cost — modelled as `ModelSpec.reload_latency_s`, a fixed
   constant, per Yildiz et al. (MAIN '26): they decompose preempt-resume
   overhead into KV-transfer, unload, and reload, and find reload dominates
   (>98-99%) and is roughly constant regardless of interruption point. This
   is the single biggest simplification this project's methodology leans on
   (see Gap Analysis slide, row 5) and is why we don't attempt to model a
   live, input-dependent reload-cost estimator.

2. Inference (compute) cost — split into a prefill term (proportional to
   input tokens) and a decode term (proportional to output tokens at the
   model's steady-state decode throughput). This is a standard
   prefill/decode split, the same one MuxServe (ICML '24) uses to separate
   colocation-friendly decode steps from compute-heavy prefill steps.

The key mechanism this module supports is *hiding* reload cost behind
compute: PipeSwitch (OSDI '20) and Aegaeon (SOSP '25) both pipeline weight
transfer with ongoing GPU compute, so if a scheduler starts a reload
`lead_time_s` seconds before the model is actually needed, only the
uncovered remainder is exposed on the critical path.
"""

from __future__ import annotations

from .models import ModelSpec


def exec_time_s(spec: ModelSpec, input_tokens: int, output_tokens: int) -> float:
    """Wall-clock time to run one step on `spec`, assuming it is resident."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("token counts must be non-negative")
    prefill = spec.prefill_s_per_1k_tokens * (input_tokens / 1000.0)
    decode = output_tokens / spec.tokens_per_s
    return prefill + decode


def hidden_reload_remainder(reload_latency_s: float, lead_time_s: float) -> float:
    """Portion of a reload that is still exposed after `lead_time_s` of overlap.

    A lead time >= reload_latency_s fully hides the swap (as in Aegaeon's
    "near-instantaneous scaling ~50% of the time via prefetching", SOSP '25
    Sec. 5.2/7.2). A lead time of 0 (no prefetch at all, e.g. the LRU
    baseline) exposes the full reload latency as a blocking stall.
    """
    if reload_latency_s < 0 or lead_time_s < 0:
        raise ValueError("latencies must be non-negative")
    return max(0.0, reload_latency_s - lead_time_s)
