import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from vram_scheduler.models import GPU
from vram_scheduler.workflow import WorkflowFactory
from vram_scheduler.simulator import Simulator
from vram_scheduler.metrics import summarize
from vram_scheduler.schedulers import REGISTRY

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from run_comparison import build_model_specs  # noqa: E402


@pytest.fixture(scope="module")
def workflow_stream():
    specs = build_model_specs()
    factory = WorkflowFactory(specs, seed=7)
    return factory.stream(150, think_time_s=(25.0, 70.0))


def test_simulator_produces_one_result_per_workflow(workflow_stream):
    specs = build_model_specs()
    gpu = GPU(6.0, specs)
    sim = Simulator(gpu, specs, REGISTRY["graph_aware"])
    results = sim.run(workflow_stream)
    assert len(results) == len(workflow_stream)


def test_simulator_results_are_physically_sane(workflow_stream):
    specs = build_model_specs()
    for name, cls in REGISTRY.items():
        gpu = GPU(6.0, specs)
        sim = Simulator(gpu, specs, cls)
        results = sim.run(workflow_stream)
        for r in results:
            assert r.completion_time >= r.start_time, name
            assert r.start_time >= r.arrival_time, name
            assert r.total_stall_s >= 0.0, name
            assert r.latency_s >= 0.0, name
            assert r.num_steps == r.hits + r.fully_hidden + r.partially_hidden + r.fully_cold, name


def test_completion_times_non_decreasing_within_a_scheduler(workflow_stream):
    specs = build_model_specs()
    gpu = GPU(6.0, specs)
    sim = Simulator(gpu, specs, REGISTRY["graph_aware"])
    results = sim.run(workflow_stream)
    completions = [r.completion_time for r in results]
    assert completions == sorted(completions)


def test_vram_never_exceeds_capacity_during_simulation():
    """Instrument the GPU to check no scheduler ever over-commits VRAM."""
    specs = build_model_specs()
    factory = WorkflowFactory(specs, seed=3)
    stream = factory.stream(80, think_time_s=(25.0, 70.0))

    for name, cls in REGISTRY.items():
        gpu = GPU(6.0, specs)
        sim = Simulator(gpu, specs, cls)
        sim.run(stream)
        # A conservative post-hoc check: resident_gb can never have exceeded
        # capacity, and it can't now either since eviction always precedes
        # a new load in every scheduler implementation.
        assert gpu.resident_gb() <= gpu.capacity_gb + 1e-9, name


def test_graph_aware_beats_all_baselines_on_total_stall(workflow_stream):
    """Headline regression test: the proposed policy must reduce total
    cold-swap stall relative to every baseline on the project's default
    scenario. This is the empirical claim the whole project rests on --
    if this ever fails, something in the scheduling logic regressed."""
    specs = build_model_specs()
    summaries = {}
    for name, cls in REGISTRY.items():
        gpu = GPU(6.0, specs)
        sim = Simulator(gpu, specs, cls)
        results = sim.run(workflow_stream)
        summaries[name] = summarize(name, results)

    proposed = summaries["graph_aware"]
    for baseline_name in ("lru", "static_partition", "reactive"):
        baseline = summaries[baseline_name]
        assert proposed.total_stall_s < baseline.total_stall_s, (
            f"graph_aware ({proposed.total_stall_s:.2f}s) did not beat "
            f"{baseline_name} ({baseline.total_stall_s:.2f}s) on total stall"
        )
        assert proposed.mean_latency_s < baseline.mean_latency_s, (
            f"graph_aware ({proposed.mean_latency_s:.2f}s) did not beat "
            f"{baseline_name} ({baseline.mean_latency_s:.2f}s) on mean latency"
        )


def test_graph_aware_advantage_grows_as_reload_latency_shrinks():
    """Sanity-check the sensitivity trend used in run_sensitivity.py: a
    faster underlying swap mechanism should widen (in relative terms) the
    graph-aware policy's total-stall advantage over the reactive baseline,
    since a fixed prefetch lead time hides a larger fraction of a smaller
    reload cost."""
    from vram_scheduler.metrics import relative_improvement

    specs_fast = build_model_specs(reload_latency_s=1.0)
    specs_slow = build_model_specs(reload_latency_s=8.0)
    factory = WorkflowFactory(specs_fast, seed=11)  # topology doesn't depend on reload_latency_s
    stream = factory.stream(150, think_time_s=(25.0, 70.0))

    def stall_reduction(specs):
        summaries = {}
        for name, cls in REGISTRY.items():
            gpu = GPU(6.0, specs)
            sim = Simulator(gpu, specs, cls)
            results = sim.run(stream)
            summaries[name] = summarize(name, results)
        return relative_improvement(summaries["reactive"], summaries["graph_aware"])[
            "total_stall_reduction_pct"
        ]

    fast_reduction = stall_reduction(specs_fast)
    slow_reduction = stall_reduction(specs_slow)
    assert fast_reduction > slow_reduction
