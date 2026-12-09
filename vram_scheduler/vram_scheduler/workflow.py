"""
Workflow (agent execution) DAG.

A workflow is a small dependency graph over model calls — e.g.
router -> reasoner -> coder, or a branch/join pattern where a router
fans out to a reasoner and a tool call whose outputs both feed a
final coder/aggregator step. On a single GPU these calls still execute
one at a time (there is only one accelerator), so the simulator runs a
topological order of the graph — but the *scheduler* gets to see the
whole graph up front, which is exactly the "core signal" claimed in the
project's Abstract slide: "The agent's execution DAG predicts the next
model call before it arrives." A scheduler restricted to only the
current node (LRU, static-partition) or only a reactive one-step signal
(the Reactive baseline) does not get this.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .models import ModelSpec


@dataclass
class WorkflowNode:
    node_id: str
    model_id: str
    input_tokens: int
    output_tokens: int
    deps: List[str] = field(default_factory=list)


class WorkflowGraph:
    def __init__(self, nodes: List[WorkflowNode]):
        self.nodes: Dict[str, WorkflowNode] = {n.node_id: n for n in nodes}
        for n in nodes:
            for d in n.deps:
                if d not in self.nodes:
                    raise ValueError(f"Node '{n.node_id}' depends on unknown node '{d}'")

    def topo_order(self) -> List[WorkflowNode]:
        """Deterministic topological order (Kahn's algorithm, ties broken by node_id).

        This is the order the simulator actually executes on the single GPU.
        """
        indeg = {nid: 0 for nid in self.nodes}
        for n in self.nodes.values():
            for _ in n.deps:
                indeg[n.node_id] += 1

        ready = sorted([nid for nid, d in indeg.items() if d == 0])
        order: List[WorkflowNode] = []
        # dependents map
        dependents: Dict[str, List[str]] = {nid: [] for nid in self.nodes}
        for n in self.nodes.values():
            for d in n.deps:
                dependents[d].append(n.node_id)

        while ready:
            ready.sort()
            nid = ready.pop(0)
            order.append(self.nodes[nid])
            for dep_nid in dependents[nid]:
                indeg[dep_nid] -= 1
                if indeg[dep_nid] == 0:
                    ready.append(dep_nid)

        if len(order) != len(self.nodes):
            raise ValueError("WorkflowGraph has a cycle")
        return order


@dataclass
class WorkflowInstance:
    workflow_id: str
    template_name: str
    arrival_time: float
    graph: WorkflowGraph


class WorkflowFactory:
    """Generates synthetic agent-workflow instances mirroring the router /
    coder / reasoner pattern described in the project Abstract, including a
    genuine branch+join template so the "graph-aware" claim isn't secretly
    just a linear pipeline.
    """

    def __init__(self, specs: Dict[str, ModelSpec], seed: int = 0):
        self.specs = specs
        self.rng = random.Random(seed)
        self._counter = itertools.count(1)
        self.templates = [
            self._simple_code,
            self._simple_reason,
            self._reason_then_code,
            self._iterative_refine,
            self._branch_join,
        ]
        self.weights = [0.30, 0.15, 0.25, 0.15, 0.15]

    # --- token-count helpers -------------------------------------------------
    def _router_tokens(self):
        return self.rng.randint(80, 220), self.rng.randint(15, 40)

    def _coder_tokens(self):
        return self.rng.randint(200, 900), self.rng.randint(150, 700)

    def _reasoner_tokens(self):
        return self.rng.randint(150, 700), self.rng.randint(200, 900)

    def _tool_tokens(self):
        return self.rng.randint(50, 150), self.rng.randint(10, 60)

    # --- templates -------------------------------------------------------------
    def _simple_code(self) -> WorkflowGraph:
        ri, ro = self._router_tokens()
        ci, co = self._coder_tokens()
        n1 = WorkflowNode("route", "router", ri, ro)
        n2 = WorkflowNode("code", "coder", ci, co, deps=["route"])
        return WorkflowGraph([n1, n2])

    def _simple_reason(self) -> WorkflowGraph:
        ri, ro = self._router_tokens()
        qi, qo = self._reasoner_tokens()
        n1 = WorkflowNode("route", "router", ri, ro)
        n2 = WorkflowNode("reason", "reasoner", qi, qo, deps=["route"])
        return WorkflowGraph([n1, n2])

    def _reason_then_code(self) -> WorkflowGraph:
        ri, ro = self._router_tokens()
        qi, qo = self._reasoner_tokens()
        ci, co = self._coder_tokens()
        n1 = WorkflowNode("route", "router", ri, ro)
        n2 = WorkflowNode("reason", "reasoner", qi, qo, deps=["route"])
        n3 = WorkflowNode("code", "coder", ci, co, deps=["reason"])
        return WorkflowGraph([n1, n2, n3])

    def _iterative_refine(self) -> WorkflowGraph:
        """router -> coder -> reasoner (critique) -> coder (revision)."""
        ri, ro = self._router_tokens()
        c1i, c1o = self._coder_tokens()
        qi, qo = self._reasoner_tokens()
        c2i, c2o = self._coder_tokens()
        n1 = WorkflowNode("route", "router", ri, ro)
        n2 = WorkflowNode("draft", "coder", c1i, c1o, deps=["route"])
        n3 = WorkflowNode("critique", "reasoner", qi, qo, deps=["draft"])
        n4 = WorkflowNode("revise", "coder", c2i, c2o, deps=["critique"])
        return WorkflowGraph([n1, n2, n3, n4])

    def _branch_join(self) -> WorkflowGraph:
        """router fans out to a reasoner branch and a tool-call branch; a
        final coder step joins on both. A genuine (non-linear) DAG."""
        ri, ro = self._router_tokens()
        qi, qo = self._reasoner_tokens()
        ti, to = self._tool_tokens()
        ci, co = self._coder_tokens()
        n1 = WorkflowNode("route", "router", ri, ro)
        n2 = WorkflowNode("reason_branch", "reasoner", qi, qo, deps=["route"])
        n3 = WorkflowNode("tool_branch", "router", ti, to, deps=["route"])
        n4 = WorkflowNode("aggregate", "coder", ci, co, deps=["reason_branch", "tool_branch"])
        return WorkflowGraph([n1, n2, n3, n4])

    def sample(self, arrival_time: float) -> WorkflowInstance:
        template = self.rng.choices(self.templates, weights=self.weights, k=1)[0]
        graph = template()
        wid = f"wf-{next(self._counter):05d}"
        return WorkflowInstance(
            workflow_id=wid,
            template_name=template.__name__.lstrip("_"),
            arrival_time=arrival_time,
            graph=graph,
        )

    def stream(self, n: int, think_time_s=(2.0, 12.0)) -> List[WorkflowInstance]:
        """Generate `n` workflow instances with independent user think-time
        gaps between them (single-tenant: one workflow completes before the
        next is dispatched, exactly the deployment scope this project
        targets — see Problem Statement slide)."""
        instances = []
        t = 0.0
        for _ in range(n):
            t += self.rng.uniform(*think_time_s)
            instances.append(self.sample(t))
        return instances
