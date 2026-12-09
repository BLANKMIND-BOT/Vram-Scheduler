"""
vram_scheduler — Workflow-Graph-Aware VRAM Scheduling for Multi-Model LLM
Agent Serving on Single-GPU Systems.

BCS 554 Mini Project — Group 57 (Himanshu Kapoor, Pranav Sharma)
Dept. of CSE-AIML, ABES Engineering College

This package is a discrete-event simulation framework used to evaluate the
proposed graph-aware scheduling policy against three baselines (LRU, static
partitioning, reactive prefetch) before committing to full hardware
integration on the RTX 4050 target platform. See README.md for how each
design choice maps back to a specific paper in the literature review.
"""

from .models import ModelSpec, ModelRole, GPU
from .workflow import WorkflowNode, WorkflowGraph, WorkflowInstance, WorkflowFactory
from .simulator import Simulator, WorkflowResult

__all__ = [
    "ModelSpec",
    "ModelRole",
    "GPU",
    "WorkflowNode",
    "WorkflowGraph",
    "WorkflowInstance",
    "WorkflowFactory",
    "Simulator",
    "WorkflowResult",
]

__version__ = "0.1.0"
