import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from vram_scheduler.workflow import WorkflowGraph, WorkflowNode, WorkflowFactory
from vram_scheduler.models import ModelSpec, ModelRole


def specs():
    return {
        "router": ModelSpec("router", ModelRole.ROUTER, vram_gb=1.0,
                             reload_latency_s=0.0, tokens_per_s=50.0, pinned=True),
        "coder": ModelSpec("coder", ModelRole.CODER, vram_gb=4.0,
                            reload_latency_s=2.0, tokens_per_s=30.0),
        "reasoner": ModelSpec("reasoner", ModelRole.REASONER, vram_gb=4.0,
                               reload_latency_s=2.0, tokens_per_s=25.0),
    }


def test_topo_order_respects_dependencies():
    nodes = [
        WorkflowNode("a", "router", 10, 10),
        WorkflowNode("b", "coder", 10, 10, deps=["a"]),
        WorkflowNode("c", "reasoner", 10, 10, deps=["b"]),
    ]
    g = WorkflowGraph(nodes)
    order = [n.node_id for n in g.topo_order()]
    assert order == ["a", "b", "c"]


def test_topo_order_is_deterministic_for_branches():
    nodes = [
        WorkflowNode("route", "router", 10, 10),
        WorkflowNode("reason_branch", "reasoner", 10, 10, deps=["route"]),
        WorkflowNode("tool_branch", "router", 10, 10, deps=["route"]),
        WorkflowNode("aggregate", "coder", 10, 10, deps=["reason_branch", "tool_branch"]),
    ]
    g = WorkflowGraph(nodes)
    order1 = [n.node_id for n in g.topo_order()]
    order2 = [n.node_id for n in g.topo_order()]
    assert order1 == order2
    assert order1[0] == "route"
    assert order1[-1] == "aggregate"
    assert order1.index("reason_branch") < order1.index("aggregate")
    assert order1.index("tool_branch") < order1.index("aggregate")


def test_unknown_dependency_raises():
    with pytest.raises(ValueError):
        WorkflowGraph([WorkflowNode("a", "router", 1, 1, deps=["missing"])])


def test_cycle_detected():
    nodes = [
        WorkflowNode("a", "router", 1, 1, deps=["b"]),
        WorkflowNode("b", "coder", 1, 1, deps=["a"]),
    ]
    g = WorkflowGraph.__new__(WorkflowGraph)  # bypass constructor's dep check ordering issues
    g.nodes = {n.node_id: n for n in nodes}
    with pytest.raises(ValueError):
        g.topo_order()


def test_factory_all_templates_produce_valid_dags():
    factory = WorkflowFactory(specs(), seed=1)
    seen_templates = set()
    for _ in range(200):
        wf = factory.sample(arrival_time=0.0)
        order = wf.graph.topo_order()
        assert len(order) == len(wf.graph.nodes)
        assert order[0].model_id == "router"  # every template starts by routing
        seen_templates.add(wf.template_name)
    # with 200 draws across 5 templates we should see all of them
    assert len(seen_templates) == 5


def test_factory_stream_arrival_times_increasing():
    factory = WorkflowFactory(specs(), seed=2)
    stream = factory.stream(50, think_time_s=(1.0, 5.0))
    arrivals = [wf.arrival_time for wf in stream]
    assert arrivals == sorted(arrivals)
    assert len(set(wf.workflow_id for wf in stream)) == 50  # unique ids


def test_factory_is_reproducible_with_same_seed():
    f1 = WorkflowFactory(specs(), seed=99)
    f2 = WorkflowFactory(specs(), seed=99)
    s1 = f1.stream(30)
    s2 = f2.stream(30)
    assert [wf.template_name for wf in s1] == [wf.template_name for wf in s2]
    assert [wf.arrival_time for wf in s1] == [wf.arrival_time for wf in s2]
