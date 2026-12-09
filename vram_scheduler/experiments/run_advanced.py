#!/usr/bin/env python3
"""
Two advanced experiments beyond the headline 4-way comparison:

1. Oracle ceiling: how much of graph_aware's remaining gap is caused by
   only seeing the DAG of the *current* workflow (realistic) vs. having
   full-stream, cross-workflow knowledge (unrealistic, but a valid
   theoretical upper bound)? See Mastery_Guide.md Part 8.

2. VRAM capacity phase transition: the headline 6 GB result is dominated
   by a hard structural fact -- only one specialist fits. This sweeps
   vram_gb to show the discrete jump once a second specialist fits, and
   the point at which the whole scheduling problem disappears.

Usage:
    python experiments/run_advanced.py [--n 300] [--seed 7]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from run_comparison import build_model_specs  # noqa: E402
from vram_scheduler.models import GPU  # noqa: E402
from vram_scheduler.workflow import WorkflowFactory  # noqa: E402
from vram_scheduler.simulator import Simulator  # noqa: E402
from vram_scheduler.metrics import summarize, relative_improvement  # noqa: E402
from vram_scheduler.schedulers import REGISTRY, OracleScheduler  # noqa: E402


def oracle_ceiling(n: int, seed: int, vram_gb: float, think_time, reload_latency_s: float):
    specs = build_model_specs(reload_latency_s=reload_latency_s)
    factory = WorkflowFactory(specs, seed=seed)
    stream = factory.stream(n, think_time_s=think_time)

    gpu = GPU(vram_gb, specs)
    graph_aware_results = Simulator(gpu, specs, REGISTRY["graph_aware"]).run(stream)

    gpu2 = GPU(vram_gb, specs)
    oracle = OracleScheduler(gpu2, specs, stream)  # needs the full stream up front
    oracle_results = Simulator(gpu2, specs, oracle).run(stream)

    ga = summarize("graph_aware", graph_aware_results)
    orc = summarize("oracle", oracle_results)
    gap = relative_improvement(ga, orc)  # how much MORE the oracle saves vs graph_aware
    return ga, orc, gap


def vram_sweep(n: int, seed: int, vram_grid, think_time, reload_latency_s: float):
    rows = []
    for vram_gb in vram_grid:
        specs = build_model_specs(reload_latency_s=reload_latency_s)
        factory = WorkflowFactory(specs, seed=seed)
        stream = factory.stream(n, think_time_s=think_time)

        summaries = {}
        for name, cls in REGISTRY.items():
            gpu = GPU(vram_gb, specs)
            results = Simulator(gpu, specs, cls).run(stream)
            summaries[name] = summarize(name, results)

        row = {"vram_gb": vram_gb}
        for name in REGISTRY:
            row[f"{name}_total_stall_s"] = summaries[name].total_stall_s
            row[f"{name}_mean_latency_s"] = summaries[name].mean_latency_s
        rows.append(row)
        print(f"vram_gb={vram_gb:5.1f}  " + "   ".join(
            f"{name}={summaries[name].total_stall_s:8.1f}s" for name in REGISTRY
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--vram-gb", type=float, default=6.0)
    ap.add_argument("--think-min", type=float, default=25.0)
    ap.add_argument("--think-max", type=float, default=70.0)
    ap.add_argument("--reload-s", type=float, default=3.6)
    ap.add_argument("--outdir", type=str,
                     default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = ap.parse_args()
    think_time = (args.think_min, args.think_max)

    print("=" * 70)
    print("EXPERIMENT 1: Oracle ceiling (full-stream vs. per-workflow lookahead)")
    print("=" * 70)
    ga, orc, gap = oracle_ceiling(args.n, args.seed, args.vram_gb, think_time, args.reload_s)
    print(f"{'':20s} {'mean_latency_s':>15s} {'total_stall_s':>15s} {'swap_events':>12s}")
    print(f"{'graph_aware':20s} {ga.mean_latency_s:15.3f} {ga.total_stall_s:15.2f} {ga.total_swap_events:12d}")
    print(f"{'oracle (ceiling)':20s} {orc.mean_latency_s:15.3f} {orc.total_stall_s:15.2f} {orc.total_swap_events:12d}")
    print(f"\nRemaining headroom: oracle saves a further "
          f"{gap['total_stall_reduction_pct']:.1f}% total stall and "
          f"{gap['mean_latency_reduction_pct']:.1f}% mean latency beyond what "
          f"graph_aware already achieves.")
    print(f"graph_aware is already within "
          f"{100 - gap['total_stall_reduction_pct']:.1f}% of the theoretical ceiling "
          f"on total stall, given this mechanism (one prefetch stream, whole-model swap).\n")

    print("=" * 70)
    print("EXPERIMENT 2: VRAM capacity phase transition")
    print("=" * 70)
    # 5.6 = router+1 specialist exactly; 10.0 = router+2 specialists exactly.
    vram_grid = [5.6, 6.0, 7.0, 8.0, 9.0, 9.9, 10.0, 10.5, 12.0]
    rows = vram_sweep(args.n, args.seed, vram_grid, think_time, args.reload_s)

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "oracle_ceiling.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scheduler", "mean_latency_s", "total_stall_s", "swap_events"])
        w.writerow(["graph_aware", ga.mean_latency_s, ga.total_stall_s, ga.total_swap_events])
        w.writerow(["oracle", orc.mean_latency_s, orc.total_stall_s, orc.total_swap_events])
    with open(os.path.join(args.outdir, "vram_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved -> {args.outdir}/oracle_ceiling.csv, {args.outdir}/vram_sweep.csv")


if __name__ == "__main__":
    main()
