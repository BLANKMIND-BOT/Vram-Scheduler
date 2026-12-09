from .base import Scheduler, StepOutcome
from .graph_aware import GraphAwareScheduler
from .lru import LRUScheduler
from .static_partition import StaticPartitionScheduler
from .reactive import ReactiveScheduler
from .oracle import OracleScheduler

__all__ = [
    "Scheduler",
    "StepOutcome",
    "GraphAwareScheduler",
    "LRUScheduler",
    "StaticPartitionScheduler",
    "ReactiveScheduler",
    "OracleScheduler",
]

# OracleScheduler is deliberately excluded: it needs the full workflow
# stream at construction time (see oracle.py), so it doesn't fit this
# registry's uniform Scheduler(gpu, specs) construction contract.
REGISTRY = {
    "graph_aware": GraphAwareScheduler,
    "lru": LRUScheduler,
    "static_partition": StaticPartitionScheduler,
    "reactive": ReactiveScheduler,
}
