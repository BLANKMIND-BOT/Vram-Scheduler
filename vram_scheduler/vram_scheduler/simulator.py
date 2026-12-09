"""
Discrete-event simulator.

Runs a stream of `WorkflowInstance`s through one scheduler against one
simulated GPU, single-tenant / single-workflow-at-a-time (the project's
stated deployment scope: one local agent on one consumer GPU). VRAM
residency persists across workflow instances, since a real local agent
process keeps running between user requests — this is what makes the
choice of eviction policy actually matter across a session, not just
within one workflow.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Type

from .cost_model import exec_time_s
from .models import GPU, ModelSpec
from .schedulers.base import Scheduler
from .workflow import WorkflowInstance


@dataclass
class WorkflowResult:
    workflow_id: str
    template_name: str
    arrival_time: float
    start_time: float
    completion_time: float
    num_steps: int
    total_stall_s: float
    hits: int = 0
    fully_hidden: int = 0
    partially_hidden: int = 0
    fully_cold: int = 0

    @property
    def latency_s(self) -> float:
        return self.completion_time - self.arrival_time

    @property
    def queue_wait_s(self) -> float:
        return self.start_time - self.arrival_time

    @property
    def swap_events(self) -> int:
        return self.fully_hidden + self.partially_hidden + self.fully_cold


class Simulator:
    def __init__(self, gpu: GPU, specs: Dict[str, ModelSpec], scheduler_cls):
        """`scheduler_cls` is normally a `Scheduler` subclass, instantiated
        here as `scheduler_cls(gpu, specs)`. Pass an already-constructed
        `Scheduler` *instance* instead (e.g. `OracleScheduler`, which needs
        the full workflow stream at construction time and so doesn't fit
        the uniform 2-arg pattern) and it's used as-is."""
        self.gpu = gpu
        self.specs = specs
        self.scheduler = scheduler_cls(gpu, specs) if isinstance(scheduler_cls, type) else scheduler_cls

    def run(self, workflow_stream: List[WorkflowInstance]) -> List[WorkflowResult]:
        results: List[WorkflowResult] = []
        sim_time = 0.0

        for wf in workflow_stream:
            # Single-tenant, one workflow at a time: the GPU is free as soon
            # as the previous workflow finishes, so the next one starts at
            # max(its own arrival time, GPU-free time).
            sim_time = max(sim_time, wf.arrival_time)
            start_time = sim_time

            self.scheduler.on_workflow_arrival(wf, sim_time)
            order = wf.graph.topo_order()

            total_stall = 0.0
            counts = {"hit": 0, "fully_hidden": 0, "partially_hidden": 0, "fully_cold": 0}

            for idx, node in enumerate(order):
                outcome = self.scheduler.ensure_ready(node.model_id, sim_time)
                sim_time += outcome.stall_s
                total_stall += outcome.stall_s
                counts[outcome.category] += 1

                exec_t = exec_time_s(self.specs[node.model_id], node.input_tokens, node.output_tokens)
                self.scheduler.on_step_start(wf, order, idx, sim_time, exec_t)
                sim_time += exec_t

            results.append(
                WorkflowResult(
                    workflow_id=wf.workflow_id,
                    template_name=wf.template_name,
                    arrival_time=wf.arrival_time,
                    start_time=start_time,
                    completion_time=sim_time,
                    num_steps=len(order),
                    total_stall_s=total_stall,
                    hits=counts["hit"],
                    fully_hidden=counts["fully_hidden"],
                    partially_hidden=counts["partially_hidden"],
                    fully_cold=counts["fully_cold"],
                )
            )

        return results
