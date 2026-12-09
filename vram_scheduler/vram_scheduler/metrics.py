"""Aggregate per-workflow results into summary statistics for comparison."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Dict, List

from .simulator import WorkflowResult


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


@dataclass
class SchedulerSummary:
    scheduler_name: str
    n_workflows: int
    mean_latency_s: float
    p50_latency_s: float
    p95_latency_s: float
    mean_stall_s: float
    total_stall_s: float
    total_swap_events: int
    hit_rate: float
    fully_hidden_rate: float
    fully_cold_rate: float

    def as_row(self) -> Dict[str, str]:
        return {
            "scheduler": self.scheduler_name,
            "mean_latency_s": f"{self.mean_latency_s:.3f}",
            "p50_latency_s": f"{self.p50_latency_s:.3f}",
            "p95_latency_s": f"{self.p95_latency_s:.3f}",
            "mean_stall_s": f"{self.mean_stall_s:.3f}",
            "total_stall_s": f"{self.total_stall_s:.2f}",
            "swap_events": str(self.total_swap_events),
            "hit_rate": f"{self.hit_rate:.1%}",
            "fully_hidden_rate": f"{self.fully_hidden_rate:.1%}",
            "fully_cold_rate": f"{self.fully_cold_rate:.1%}",
        }


def summarize(scheduler_name: str, results: List[WorkflowResult]) -> SchedulerSummary:
    if not results:
        raise ValueError("No results to summarize")
    latencies = [r.latency_s for r in results]
    stalls = [r.total_stall_s for r in results]
    total_steps = sum(r.num_steps for r in results)
    total_hits = sum(r.hits for r in results)
    total_hidden = sum(r.fully_hidden for r in results)
    total_cold = sum(r.fully_cold for r in results)
    total_swaps = sum(r.swap_events for r in results)

    return SchedulerSummary(
        scheduler_name=scheduler_name,
        n_workflows=len(results),
        mean_latency_s=mean(latencies),
        p50_latency_s=_percentile(latencies, 0.50),
        p95_latency_s=_percentile(latencies, 0.95),
        mean_stall_s=mean(stalls),
        total_stall_s=sum(stalls),
        total_swap_events=total_swaps,
        hit_rate=total_hits / total_steps if total_steps else 0.0,
        fully_hidden_rate=total_hidden / total_steps if total_steps else 0.0,
        fully_cold_rate=total_cold / total_steps if total_steps else 0.0,
    )


def print_comparison_table(summaries: List[SchedulerSummary]) -> None:
    cols = ["scheduler", "mean_latency_s", "p50_latency_s", "p95_latency_s",
            "mean_stall_s", "total_stall_s", "swap_events", "hit_rate",
            "fully_hidden_rate", "fully_cold_rate"]
    rows = [s.as_row() for s in summaries]
    widths = {c: max(len(c), *(len(r[c]) for r in rows)) for c in cols}

    def fmt_row(vals: Dict[str, str]) -> str:
        return " | ".join(vals[c].rjust(widths[c]) for c in cols)

    header = {c: c for c in cols}
    print(fmt_row(header))
    print("-+-".join("-" * widths[c] for c in cols))
    for r in rows:
        print(fmt_row(r))


def relative_improvement(baseline: SchedulerSummary, proposed: SchedulerSummary) -> Dict[str, float]:
    """% reduction of `proposed` vs `baseline` on the metrics that matter
    most for the project's stated goal ("reduce cold-swap latency")."""
    def pct(base, new):
        return 0.0 if base == 0 else (base - new) / base * 100.0

    return {
        "mean_latency_reduction_pct": pct(baseline.mean_latency_s, proposed.mean_latency_s),
        "p95_latency_reduction_pct": pct(baseline.p95_latency_s, proposed.p95_latency_s),
        "mean_stall_reduction_pct": pct(baseline.mean_stall_s, proposed.mean_stall_s),
        "total_stall_reduction_pct": pct(baseline.total_stall_s, proposed.total_stall_s),
    }
