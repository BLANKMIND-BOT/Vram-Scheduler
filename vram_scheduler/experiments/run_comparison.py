#!/usr/bin/env python3
"""
Run all four schedulers (graph_aware / reactive / lru / static_partition)
against identical, seeded workflow streams and report:

  - a console comparison table (also written to results/comparison.csv)
  - a bar chart of mean/P95 latency and total stall time
    (results/latency_comparison.png)
  - the headline % improvement numbers for the proposed policy vs. each
    baseline, matching the project's "Evaluate Against Baselines" objective

Usage:
    python experiments/run_comparison.py [--n 300] [--seed 7] [--vram-gb 6.0]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vram_scheduler.models import GPU, ModelRole, ModelSpec
from vram_scheduler.workflow import WorkflowFactory
from vram_scheduler.simulator import Simulator
from vram_scheduler.metrics import summarize, print_comparison_table, relative_improvement
from vram_scheduler.schedulers import REGISTRY


def build_model_specs(reload_latency_s: float = 3.6) -> dict:
    """Illustrative defaults sized for the project's stated target rig
    (RTX 4050, 6 GB VRAM, PCIe Gen4; router + 7B AWQ/GPTQ 4-bit
    specialists). See models.py and backends.py docstrings: replace these
    with numbers profiled on real hardware before treating results as
    anything more than a policy-validation simulation.

    `reload_latency_s` is exposed as a parameter (rather than hardcoded)
    because it is the single most decision-relevant number in the whole
    framework: Objective 3 on the project's own slide deck ("Implement
    Fast Swap Mechanism... to make prefetching worthwhile") is explicitly
    about driving this number down. See experiments/run_sensitivity.py for
    why that objective and the graph-aware policy compound each other.
    """
    return {
        "router": ModelSpec(
            model_id="router",
            role=ModelRole.ROUTER,
            vram_gb=1.2,
            reload_latency_s=0.0,   # pinned: never reloads after warm-up
            tokens_per_s=70.0,
            prefill_s_per_1k_tokens=0.05,
            pinned=True,
        ),
        "coder": ModelSpec(
            model_id="coder",
            role=ModelRole.CODER,
            vram_gb=4.4,
            reload_latency_s=reload_latency_s,
            tokens_per_s=32.0,
            prefill_s_per_1k_tokens=0.18,
        ),
        "reasoner": ModelSpec(
            model_id="reasoner",
            role=ModelRole.REASONER,
            vram_gb=4.4,
            reload_latency_s=reload_latency_s,
            tokens_per_s=30.0,
            prefill_s_per_1k_tokens=0.18,
        ),
    }


def run(n: int, seed: int, vram_gb: float, think_time, reload_latency_s: float = 3.6):
    specs = build_model_specs(reload_latency_s=reload_latency_s)
    factory = WorkflowFactory(specs, seed=seed)
    # Same stream replayed identically for every scheduler -> a fair, apples
    # to apples comparison (only the policy differs).
    workflow_stream = factory.stream(n, think_time_s=think_time)

    summaries = {}
    per_scheduler_results = {}
    for name, cls in REGISTRY.items():
        gpu = GPU(capacity_gb=vram_gb, specs=specs)
        sim = Simulator(gpu, specs, cls)
        results = sim.run(workflow_stream)
        per_scheduler_results[name] = results
        summaries[name] = summarize(name, results)

    return summaries, per_scheduler_results, workflow_stream


def write_csv(summaries: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ["scheduler", "mean_latency_s", "p50_latency_s", "p95_latency_s",
            "mean_stall_s", "total_stall_s", "swap_events", "hit_rate",
            "fully_hidden_rate", "fully_cold_rate"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in summaries.values():
            w.writerow(s.as_row())


def make_chart(summaries: dict, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["lru", "static_partition", "reactive", "graph_aware"]
    labels = {"lru": "LRU", "static_partition": "Static\nPartition",
              "reactive": "Reactive\nPrefetch", "graph_aware": "Graph-Aware\n(proposed)"}
    colors = {"lru": "#9CA3AF", "static_partition": "#9CA3AF",
              "reactive": "#9CA3AF", "graph_aware": "#2563EB"}

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

    metrics = [
        ("mean_latency_s", "Mean workflow latency (s)"),
        ("p95_latency_s", "P95 workflow latency (s)"),
        ("total_stall_s", "Total cold-swap stall (s)"),
    ]
    for ax, (attr, title) in zip(axes, metrics):
        vals = [getattr(summaries[k], attr) for k in order]
        bars = ax.bar([labels[k] for k in order], vals,
                      color=[colors[k] for k in order])
        ax.set_title(title, fontsize=11)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 1)

    fig.suptitle("Workflow-Graph-Aware VRAM Scheduling vs. Baselines "
                  "(simulated, RTX-4050-scale VRAM budget)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"Saved chart -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="number of workflow instances")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--vram-gb", type=float, default=6.0)
    # Chosen so mean think-time (~48s) comfortably exceeds mean per-workflow
    # service time (~26s at these token/throughput defaults) -> a stable,
    # single-tenant "occasional agent invocation" regime rather than a
    # perpetually-overloaded queue, which would swamp the scheduling-policy
    # effect with pure queueing delay. See tests/test_workload_stability.py.
    ap.add_argument("--think-min", type=float, default=25.0)
    ap.add_argument("--think-max", type=float, default=70.0)
    ap.add_argument("--reload-s", type=float, default=3.6,
                     help="swap-in latency per specialist model (seconds)")
    ap.add_argument("--outdir", type=str, default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = ap.parse_args()

    summaries, per_scheduler_results, workflow_stream = run(
        n=args.n, seed=args.seed, vram_gb=args.vram_gb,
        think_time=(args.think_min, args.think_max),
        reload_latency_s=args.reload_s,
    )

    print(f"\nSimulated {args.n} workflow instances (seed={args.seed}) on a "
          f"{args.vram_gb:.1f} GB GPU\n")
    print_comparison_table(list(summaries.values()))

    print("\nGraph-aware vs. each baseline:")
    for baseline_name in ("lru", "static_partition", "reactive"):
        imp = relative_improvement(summaries[baseline_name], summaries["graph_aware"])
        print(f"  vs. {baseline_name:17s} "
              f"mean latency -{imp['mean_latency_reduction_pct']:5.1f}%   "
              f"P95 latency -{imp['p95_latency_reduction_pct']:5.1f}%   "
              f"total stall -{imp['total_stall_reduction_pct']:5.1f}%")

    csv_path = os.path.join(args.outdir, "comparison.csv")
    write_csv(summaries, csv_path)
    print(f"\nSaved table -> {csv_path}")

    chart_path = os.path.join(args.outdir, "latency_comparison.png")
    make_chart(summaries, chart_path)


if __name__ == "__main__":
    main()
