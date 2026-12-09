#!/usr/bin/env python3
"""
Closes the open item flagged in Mastery_Guide.md Part 13: Part 8's proof
that `graph_aware` == `oracle` is regime-specific — it holds *exactly
because* capacity forces a cache of size 1 (router + one specialist),
which leaves no genuine eviction *choice* for anything to get wrong.

This script builds a deliberately different regime: three specialist
types (`spec_a`, `spec_b`, `spec_c`), each sized so that exactly two can
be resident alongside the pinned router at once. Whenever a workflow
needs the third type, the scheduler has an actual choice: evict A or
evict B? That choice is where a myopic (current-workflow-only) policy
could plausibly do worse than one with cross-workflow foresight.

This is NOT the general 2-specialist project scenario — it's a narrow,
purpose-built probe of a single question: does real eviction choice
reopen the oracle gap? Model specs, token ranges and templates below are
deliberately minimal and separate from `run_comparison.py`'s workload,
not a replacement for it.

Usage:
    python experiments/run_three_specialist_probe.py [--n 300] [--seed 7]
"""

from __future__ import annotations

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vram_scheduler.models import GPU, ModelRole, ModelSpec
from vram_scheduler.workflow import WorkflowGraph, WorkflowInstance, WorkflowNode
from vram_scheduler.simulator import Simulator
from vram_scheduler.metrics import summarize, relative_improvement
from vram_scheduler.schedulers import REGISTRY, OracleScheduler


def build_three_specialist_specs():
    router = ModelSpec("router", ModelRole.ROUTER, vram_gb=1.0,
                        reload_latency_s=0.0, tokens_per_s=70.0,
                        prefill_s_per_1k_tokens=0.05, pinned=True)
    specs = {"router": router}
    for name in ("spec_a", "spec_b", "spec_c"):
        specs[name] = ModelSpec(name, ModelRole.TOOL, vram_gb=3.0,
                                 reload_latency_s=3.6, tokens_per_s=30.0,
                                 prefill_s_per_1k_tokens=0.18)
    return specs  # router(1.0) + 2*specialist(3.0) = 7.0 GB fits; +3rd = 10.0 doesn't


TEMPLATES = [
    ["router", "spec_a", "spec_b", "spec_c"],
    ["router", "spec_a", "spec_c"],
    ["router", "spec_b", "spec_a"],
    ["router", "spec_c", "spec_b", "spec_a"],
    ["router", "spec_b", "spec_c", "spec_a", "spec_b"],
]


def make_stream(specs, n, seed, think_time_s=(25.0, 70.0)):
    rng = random.Random(seed)
    t = 0.0
    stream = []
    for i in range(n):
        t += rng.uniform(*think_time_s)
        role_seq = rng.choice(TEMPLATES)
        nodes = []
        prev_id = None
        for j, model_id in enumerate(role_seq):
            in_tok = rng.randint(50, 200) if model_id == "router" else rng.randint(150, 700)
            out_tok = rng.randint(15, 40) if model_id == "router" else rng.randint(150, 700)
            node_id = f"n{j}"
            deps = [prev_id] if prev_id else []
            nodes.append(WorkflowNode(node_id, model_id, in_tok, out_tok, deps=deps))
            prev_id = node_id
        stream.append(WorkflowInstance(
            workflow_id=f"wf-{i:04d}", template_name="x".join(role_seq),
            arrival_time=t, graph=WorkflowGraph(nodes),
        ))
    return stream


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    specs = build_three_specialist_specs()
    stream = make_stream(specs, args.n, args.seed)
    vram_gb = 7.0  # router + exactly 2 of the 3 specialist types

    gpu_ga = GPU(vram_gb, specs)
    ga_results = Simulator(gpu_ga, specs, REGISTRY["graph_aware"]).run(stream)

    gpu_orc = GPU(vram_gb, specs)
    oracle = OracleScheduler(gpu_orc, specs, stream)
    orc_results = Simulator(gpu_orc, specs, oracle).run(stream)

    ga = summarize("graph_aware", ga_results)
    orc = summarize("oracle", orc_results)
    gap = relative_improvement(ga, orc)

    print(f"Regime: router (1.0GB, pinned) + 3 specialist types (3.0GB each), "
          f"{vram_gb}GB total -> exactly 2 of 3 fit at once (real eviction choice)\n")
    print(f"{'':20s} {'mean_latency_s':>15s} {'total_stall_s':>15s} {'swap_events':>12s}")
    print(f"{'graph_aware':20s} {ga.mean_latency_s:15.3f} {ga.total_stall_s:15.2f} {ga.total_swap_events:12d}")
    print(f"{'oracle (ceiling)':20s} {orc.mean_latency_s:15.3f} {orc.total_stall_s:15.2f} {orc.total_swap_events:12d}")

    if abs(ga.total_stall_s - orc.total_stall_s) < 1e-6:
        print("\nResult: STILL IDENTICAL. Part 8's equality did not break in this regime either.")
    else:
        print(f"\nResult: GAP REOPENED. graph_aware pays {gap['total_stall_reduction_pct']:.1f}% more "
              f"total stall than the cross-workflow oracle -- myopic, current-workflow-only "
              f"eviction choice is measurably worse than foresight here.")

        # Diagnostic: find the first workflow where they diverge, and show exactly why.
        cum_ga, cum_orc = 0.0, 0.0
        for i, (g, o) in enumerate(zip(ga_results, orc_results)):
            cum_ga += g.total_stall_s
            cum_orc += o.total_stall_s
            if abs(cum_ga - cum_orc) > 1e-6:
                print(f"\nFirst divergence at workflow #{i} ({g.workflow_id}, template={g.template_name}):")
                print(f"  cumulative stall so far -- graph_aware: {cum_ga:.2f}s, oracle: {cum_orc:.2f}s")
                break


if __name__ == "__main__":
    main()
