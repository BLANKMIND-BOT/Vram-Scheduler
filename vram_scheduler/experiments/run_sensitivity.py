#!/usr/bin/env python3
"""
Sensitivity sweep: how much does the graph-aware policy's advantage depend
on `reload_latency_s` (i.e. on how good the underlying fast-swap mechanism
is)?

This directly connects two of the project's five objectives:

  - Objective 2 (Design Graph-Aware Policy) is what this whole framework
    evaluates.
  - Objective 3 (Implement Fast Swap Mechanism: "pipelined weight loading
    with standby workers to make prefetching worthwhile") sets the
    `reload_latency_s` a real deployment would actually see.

At the default 6 GB VRAM budget, only one specialist (coder/reasoner) fits
alongside the pinned router, so within a single router->specialist step the
only lead time available to hide a swap is the router step's own (short)
execution time. Whether that's enough depends entirely on how fast the
underlying swap mechanism is:

  - With a slow, unoptimized reload (naive HF `from_pretrained` cold load,
    tens of seconds), no scheduler can hide much of it, and the policy
    (graph-aware vs. reactive vs. LRU) barely matters.
  - With a fast, pipelined reload (PipeSwitch/Aegaeon-style: 1-4 s), the
    router step's lead time starts to meaningfully cover it, AND
    multi-step workflows (reason_then_code, iterative_refine, branch_join)
    get a second source of lead time: a long specialist decode step
    overlapping a downstream swap. Graph-aware is the only policy that can
    exploit that multi-step lookahead safely (see graph_aware.py's Belady
    eviction guard) - which is exactly why its advantage should *grow*,
    not shrink, as `reload_latency_s` drops.

This script sweeps `reload_latency_s` and plots the graph-aware
scheduler's % reduction in *total cold-swap stall* vs. each baseline at
each point, i.e. it turns "build a fast swap mechanism" from an
assumed-good idea into a testable claim.

Note on which metric to read here: total-cold-swap-stall reduction (%) is
the cleanest signal for this specific question, and it *shrinks* as
reload_latency_s grows (a fixed prefetch lead time covers a shrinking
fraction of an ever-larger reload). Overall mean-workflow-latency
reduction (%) moves the other way over this same sweep - not a
contradiction, just a different denominator: as reload_latency_s grows,
stall eats a bigger share of *every* scheduler's total latency (including
the baselines'), so even a shrinking relative-stall advantage still nudges
the overall-latency percentage up. `results/sensitivity.csv` has both
columns if you want to report either.

Usage:
    python experiments/run_sensitivity.py [--n 300] [--seed 7]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from run_comparison import run  # noqa: E402
from vram_scheduler.metrics import relative_improvement  # noqa: E402

RELOAD_GRID_S = [0.5, 1.0, 1.8, 2.6, 3.6, 5.0, 7.0, 10.0]
BASELINES = ["lru", "static_partition", "reactive"]


def sweep(n: int, seed: int, vram_gb: float, think_time):
    rows = []
    for reload_s in RELOAD_GRID_S:
        summaries, _, _ = run(
            n=n, seed=seed, vram_gb=vram_gb, think_time=think_time,
            reload_latency_s=reload_s,
        )
        row = {"reload_latency_s": reload_s}
        for b in BASELINES:
            imp = relative_improvement(summaries[b], summaries["graph_aware"])
            row[f"latency_reduction_vs_{b}_pct"] = imp["mean_latency_reduction_pct"]
            row[f"stall_reduction_vs_{b}_pct"] = imp["total_stall_reduction_pct"]
        row["graph_aware_mean_latency_s"] = summaries["graph_aware"].mean_latency_s
        row["reactive_mean_latency_s"] = summaries["reactive"].mean_latency_s
        rows.append(row)
        print(f"reload_latency_s={reload_s:5.1f}  "
              f"graph_aware={summaries['graph_aware'].mean_latency_s:7.2f}s  "
              f"reactive={summaries['reactive'].mean_latency_s:7.2f}s  "
              f"lru={summaries['lru'].mean_latency_s:7.2f}s   "
              f"(graph-aware total-stall reduction vs reactive: "
              f"{row['stall_reduction_vs_reactive_pct']:5.1f}%)")
    return rows


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def make_chart(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [r["reload_latency_s"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    for b, color in zip(BASELINES, ["#9CA3AF", "#F59E0B", "#10B981"]):
        ys = [r[f"stall_reduction_vs_{b}_pct"] for r in rows]
        ax1.plot(xs, ys, marker="o", label=b, color=color)
    ax1.set_xlabel("Swap-mechanism reload latency (s)")
    ax1.set_ylabel("Graph-aware total cold-swap-stall reduction (%)")
    ax1.set_title("Policy advantage vs. swap-mechanism speed")
    ax1.axhline(0, color="black", linewidth=0.6)
    ax1.legend(fontsize=8)
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.plot(xs, [r["graph_aware_mean_latency_s"] for r in rows], marker="o",
              label="graph_aware (proposed)", color="#2563EB")
    ax2.plot(xs, [r["reactive_mean_latency_s"] for r in rows], marker="o",
              label="reactive (Aegaeon-style)", color="#10B981")
    ax2.set_xlabel("Swap-mechanism reload latency (s)")
    ax2.set_ylabel("Mean workflow latency (s)")
    ax2.set_title("Absolute latency vs. swap-mechanism speed")
    ax2.legend(fontsize=8)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Objective 2 x Objective 3: graph-aware scheduling pays off "
                  "more as the swap mechanism gets faster", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"\nSaved chart -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--vram-gb", type=float, default=6.0)
    ap.add_argument("--think-min", type=float, default=25.0)
    ap.add_argument("--think-max", type=float, default=70.0)
    ap.add_argument("--outdir", type=str,
                     default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = ap.parse_args()

    print(f"Sweeping reload_latency_s over {RELOAD_GRID_S} "
          f"({args.n} workflows/point, seed={args.seed})\n")
    rows = sweep(args.n, args.seed, args.vram_gb, (args.think_min, args.think_max))

    csv_path = os.path.join(args.outdir, "sensitivity.csv")
    write_csv(rows, csv_path)
    print(f"\nSaved table -> {csv_path}")

    chart_path = os.path.join(args.outdir, "sensitivity.png")
    make_chart(rows, chart_path)


if __name__ == "__main__":
    main()
