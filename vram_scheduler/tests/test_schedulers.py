import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from vram_scheduler.models import GPU, ModelRole, ModelSpec
from vram_scheduler.workflow import WorkflowGraph, WorkflowNode
from vram_scheduler.schedulers import (
    GraphAwareScheduler, LRUScheduler, StaticPartitionScheduler, ReactiveScheduler,
)


def specs():
    return {
        "router": ModelSpec("router", ModelRole.ROUTER, vram_gb=1.0,
                             reload_latency_s=0.0, tokens_per_s=50.0, pinned=True),
        "coder": ModelSpec("coder", ModelRole.CODER, vram_gb=4.0,
                            reload_latency_s=2.0, tokens_per_s=30.0),
        "reasoner": ModelSpec("reasoner", ModelRole.REASONER, vram_gb=4.0,
                               reload_latency_s=2.0, tokens_per_s=25.0),
    }


@pytest.mark.parametrize("cls", [GraphAwareScheduler, LRUScheduler, ReactiveScheduler, StaticPartitionScheduler])
def test_first_call_to_pinned_model_is_free(cls):
    s = specs()
    gpu = GPU(6.0, s)
    sched = cls(gpu, s)
    outcome = sched.ensure_ready("router", sim_time=0.0)
    assert outcome.stall_s == 0.0


@pytest.mark.parametrize("cls", [GraphAwareScheduler, LRUScheduler, ReactiveScheduler])
def test_cold_miss_pays_full_reload_latency(cls):
    s = specs()
    gpu = GPU(6.0, s)
    sched = cls(gpu, s)
    outcome = sched.ensure_ready("coder", sim_time=0.0)
    assert outcome.stall_s == pytest.approx(2.0)
    assert gpu.state["coder"].resident is True


def test_lru_never_evicts_a_model_it_just_loaded_into():
    s = specs()
    gpu = GPU(6.0, s)  # only room for router + one 4GB specialist
    sched = LRUScheduler(gpu, s)
    sched.ensure_ready("coder", sim_time=0.0)
    assert gpu.state["coder"].resident
    sched.ensure_ready("reasoner", sim_time=10.0)  # forces eviction of coder
    assert gpu.state["reasoner"].resident
    assert not gpu.state["coder"].resident
    assert gpu.state["router"].resident  # pinned survives


def test_static_partition_membership_fits_capacity():
    s = specs()
    gpu = GPU(6.0, s)
    sched = StaticPartitionScheduler(gpu, s)
    used = sum(s[m].vram_gb for m in sched.partition)
    assert used <= 6.0
    assert "router" in sched.partition  # pinned always included


def test_static_partition_never_evicts_router():
    s = specs()
    gpu = GPU(6.0, s)
    sched = StaticPartitionScheduler(gpu, s)
    # whichever specialist is outside the partition should always cold-load
    outside = (set(s) - sched.partition)
    assert outside, "expected exactly one specialist to not fit in the partition"
    for mid in outside:
        outcome = sched.ensure_ready(mid, sim_time=0.0)
        assert outcome.stall_s == pytest.approx(2.0)
    assert gpu.state["router"].resident


def test_make_room_handles_exact_capacity_boundary_without_float_error():
    """Regression test: capacity sized to fit pinned+specialist with ZERO
    slack (1.0 + 4.0 == 5.0 exactly) must not crash due to float
    subtraction landing a few ULPs below the true free_gb value."""
    s = specs()
    gpu = GPU(5.0, s)  # router(1.0) + one 4.0GB specialist, exact fit
    sched = LRUScheduler(gpu, s)
    out1 = sched.ensure_ready("coder", sim_time=0.0)
    assert out1.stall_s == pytest.approx(2.0)
    out2 = sched.ensure_ready("reasoner", sim_time=10.0)  # forces eviction at the exact boundary
    assert out2.stall_s == pytest.approx(2.0)
    assert gpu.state["reasoner"].resident
    assert not gpu.state["coder"].resident


def test_graph_aware_prefetch_reduces_stall_when_lead_time_available():
    s = specs()
    gpu = GPU(6.0, s)
    sched = GraphAwareScheduler(gpu, s)
    nodes = [
        WorkflowNode("route", "router", 100, 100),   # router: 100/50=2s decode -> lead time
        WorkflowNode("code", "coder", 100, 100, deps=["route"]),
    ]
    wf = type("WF", (), {"graph": WorkflowGraph(nodes), "workflow_id": "wf-1"})()
    order = wf.graph.topo_order()

    sched.on_workflow_arrival(wf, 0.0)
    out0 = sched.ensure_ready("router", 0.0)
    assert out0.stall_s == 0.0
    exec0 = 100 / 50.0  # router decode time = 2s, equal to coder's reload_latency_s
    sched.on_step_start(wf, order, 0, 0.0, exec0)

    out1 = sched.ensure_ready("coder", exec0)
    # 2s of lead time exactly covers a 2s reload -> fully hidden
    assert out1.stall_s == pytest.approx(0.0, abs=1e-6)


def test_graph_aware_never_evicts_a_model_needed_before_its_prefetch_target():
    """Regression test for the eviction-safety bug: prefetching a model
    several steps ahead must never evict something needed sooner."""
    s = specs()
    gpu = GPU(6.0, s)  # router + exactly one specialist fits
    sched = GraphAwareScheduler(gpu, s)
    nodes = [
        WorkflowNode("route", "router", 50, 20),
        WorkflowNode("reason", "reasoner", 50, 500, deps=["route"]),  # long decode
        WorkflowNode("code", "coder", 50, 500, deps=["reason"]),
    ]
    wf = type("WF", (), {"graph": WorkflowGraph(nodes), "workflow_id": "wf-1"})()
    order = wf.graph.topo_order()
    sched.on_workflow_arrival(wf, 0.0)

    # Manually place reasoner as already resident (simulating "just loaded").
    gpu.state["reasoner"].resident = True

    # At idx=0 (router), the scheduler must NOT evict reasoner to prefetch
    # coder, because reasoner is needed at idx=1 (before coder at idx=2).
    sched.on_step_start(wf, order, 0, 0.0, exec_time_s=1.0)
    assert gpu.state["reasoner"].resident, (
        "graph-aware scheduler evicted a model needed sooner than its "
        "prefetch target -- this is exactly the bug the safety guard in "
        "GraphAwareScheduler.on_step_start prevents"
    )


def test_graph_aware_prefetch_check_handles_exact_capacity_boundary():
    """Regression test for the second float-epsilon bug: on_step_start's
    own free-VRAM check (now routed through GPU.has_room_for) must not
    treat an exact-fit capacity as 'not quite enough room' due to float
    subtraction, which would otherwise trigger a wasted, unnecessary
    evict+reload cycle right at capacity boundaries."""
    s = specs()
    # router(1.0) + coder(4.0) + reasoner(4.0) == 9.0 exactly: zero slack
    # once all three are resident together.
    gpu = GPU(9.0, s)
    sched = GraphAwareScheduler(gpu, s)
    nodes = [
        WorkflowNode("route", "router", 10, 10),
        WorkflowNode("a", "coder", 10, 400),      # long decode -> plenty of lead time
        WorkflowNode("b", "reasoner", 10, 10),    # needs the exact remaining slack
    ]
    wf = type("WF", (), {"graph": WorkflowGraph(nodes), "workflow_id": "wf-2"})()
    order = wf.graph.topo_order()
    sched.on_workflow_arrival(wf, 0.0)

    sched.ensure_ready("router", 0.0)
    sched.ensure_ready("coder", 0.0)  # cold load; router+coder now resident, 0 free at exact fit
    # This must NOT evict coder just to "make room" for reasoner -- there
    # is exactly enough room already (9.0 - 1.0 - 4.0 == 4.0).
    sched.on_step_start(wf, order, 1, 1.0, exec_time_s=400 / 30.0)
    assert gpu.state["coder"].resident, (
        "an exact-fit capacity boundary caused an unnecessary eviction -- "
        "the float-epsilon bug this test guards against"
    )
