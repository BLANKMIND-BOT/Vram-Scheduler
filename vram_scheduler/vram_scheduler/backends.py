"""
Real-hardware backend interface.

Everything above this module is a simulation used to validate the *policy*
before committing engineering time to hardware integration. This module is
the seam where the same `GraphAwareScheduler` (and the baselines, for an
apples-to-apples comparison) can eventually drive real model loads on the
RTX 4050 target, per the project's "Build Instrumented Prototype" and
"Technology Stack" slides (Ollama / vLLM / HuggingFace Transformers).

`ModelBackend` is intentionally the *only* thing that needs a real
implementation — `Scheduler` subclasses never talk to Ollama/vLLM/PyTorch
directly, they only call `ensure_ready`/`on_step_start`, which in a live
deployment would be backed by this interface instead of the simulated
`GPU` class. That keeps the scheduling logic testable in simulation and
swappable onto real hardware without modification.

Wiring notes for your actual RTX 4050 prototype:

- Ollama exposes `POST /api/generate` (inference; Ollama loads the model
  into VRAM on first use and keeps it resident per its own `keep_alive`
  policy) and `POST /api/pull` (fetch a model). Ollama does not currently
  expose an explicit "prefetch weights into VRAM without generating"
  primitive, so `OllamaBackend.prefetch()` below has to fake it with a
  minimal warm-up generate call — measure whether that actually achieves
  useful overlap on your hardware before trusting the simulator's
  `reload_latency_s` numbers; if it doesn't, vLLM (below) or `llama.cpp`
  server's `/completion` with a tiny `n_predict` are the more controllable
  alternatives, since vLLM's engine can be driven directly from Python.
- vLLM: instantiate one `LLM(...)` engine per model process (vLLM binds one
  model per engine instance — see the literature review's vLLM entry) and
  treat "start the process" as the load. This maps closely to PipeSwitch's
  active-standby worker pattern: keep a specialist's process pre-forked and
  only stream weights in when prefetching, rather than paying full Python
  + CUDA-context startup cost on every swap.
- However you wire it, profile `reload_latency_s` per model on your actual
  RTX 4050 (cold load, warm load, and — if you implement PipeSwitch-style
  pipelining — the *overlapped* load time) and feed those numbers into
  `ModelSpec` instead of the illustrative defaults in
  `experiments/run_comparison.py`. That turns this framework's output from
  a simulation into a hardware-grounded evaluation, which is what your
  "Expected Outcomes" slide is asking for.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Optional


class ModelBackend(ABC):
    """One implementation per inference engine (Ollama, vLLM, raw HF
    Transformers, ...). A scheduler in a live deployment calls these
    instead of the simulated `GPU` methods."""

    @abstractmethod
    def is_resident(self, model_id: str) -> bool:
        ...

    @abstractmethod
    def load(self, model_id: str) -> None:
        """Blocking load. Used for a cold miss with no prior prefetch."""

    @abstractmethod
    def prefetch(self, model_id: str) -> None:
        """Non-blocking: start bringing `model_id` into VRAM in the
        background (ideally pipelined with ongoing compute, per PipeSwitch)."""

    @abstractmethod
    def wait_until_ready(self, model_id: str, timeout_s: Optional[float] = None) -> float:
        """Block until a prefetch started by `prefetch()` completes (or the
        model is already resident). Returns the seconds actually waited —
        this is your real-hardware equivalent of `StepOutcome.stall_s`."""

    @abstractmethod
    def evict(self, model_id: str) -> None:
        ...

    @abstractmethod
    def generate(self, model_id: str, prompt: str, max_tokens: int) -> str:
        ...


class MockBackend(ModelBackend):
    """In-process stand-in with no GPU/network dependency — useful for
    integration-testing the scheduler's *call sequence* against a backend
    interface before real hardware is available. Sleeps to emulate latency;
    swap in `OllamaBackend`/`VLLMBackend` (implement below) for real runs."""

    def __init__(self, reload_latency_s: dict, decode_tokens_per_s: dict):
        self.reload_latency_s = reload_latency_s
        self.decode_tokens_per_s = decode_tokens_per_s
        self._resident: set[str] = set()
        self._prefetch_started_at: dict[str, float] = {}

    def is_resident(self, model_id: str) -> bool:
        return model_id in self._resident

    def load(self, model_id: str) -> None:
        time.sleep(self.reload_latency_s.get(model_id, 0.0))
        self._resident.add(model_id)

    def prefetch(self, model_id: str) -> None:
        self._prefetch_started_at[model_id] = time.monotonic()

    def wait_until_ready(self, model_id: str, timeout_s: Optional[float] = None) -> float:
        if model_id in self._resident:
            return 0.0
        started = self._prefetch_started_at.get(model_id, time.monotonic())
        target = started + self.reload_latency_s.get(model_id, 0.0)
        remaining = max(0.0, target - time.monotonic())
        if timeout_s is not None:
            remaining = min(remaining, timeout_s)
        time.sleep(remaining)
        self._resident.add(model_id)
        return remaining

    def evict(self, model_id: str) -> None:
        self._resident.discard(model_id)
        self._prefetch_started_at.pop(model_id, None)

    def generate(self, model_id: str, prompt: str, max_tokens: int) -> str:
        if model_id not in self._resident:
            raise RuntimeError(f"generate() called on non-resident model '{model_id}'")
        time.sleep(max_tokens / self.decode_tokens_per_s.get(model_id, 30.0))
        return f"[mock output from {model_id}, {max_tokens} tokens]"


class OllamaBackend(ModelBackend):
    """Skeleton only — fill in once you have the RTX 4050 rig running
    `ollama serve`. Each method raises `NotImplementedError` individually
    (rather than blocking at construction) so you can implement and test
    them one at a time — start with `load`/`generate`, since `prefetch`
    needs the most care (see module docstring: Ollama has no native
    "load without generating" primitive).

    Left unimplemented deliberately rather than guessed, since Ollama's
    HTTP surface and `keep_alive` eviction semantics can change between
    versions; check `ollama --version` and the local `/api/tags` response
    shape before wiring this up.
    """

    def __init__(self, host: str = "http://localhost:11434"):
        self.host = host

    def _todo(self, method: str):
        raise NotImplementedError(
            f"OllamaBackend.{method}: wire this up against your installed "
            f"Ollama version's HTTP API (POST /api/generate, POST "
            f"/api/pull, GET /api/ps for residency) once hardware is "
            f"available."
        )

    def is_resident(self, model_id: str) -> bool:
        self._todo("is_resident")

    def load(self, model_id: str) -> None:
        self._todo("load")

    def prefetch(self, model_id: str) -> None:
        self._todo("prefetch")

    def wait_until_ready(self, model_id: str, timeout_s: Optional[float] = None) -> float:
        self._todo("wait_until_ready")

    def evict(self, model_id: str) -> None:
        self._todo("evict")

    def generate(self, model_id: str, prompt: str, max_tokens: int) -> str:
        self._todo("generate")


class VLLMBackend(ModelBackend):
    """Skeleton only — one vLLM `LLM(...)` engine process per model,
    following the active-standby worker pattern PipeSwitch uses (OSDI '20)
    so process startup cost isn't paid on every swap. Each method raises
    `NotImplementedError` individually; see module docstring for the
    design rationale.
    """

    def __init__(self, model_paths: dict):
        self.model_paths = model_paths

    def _todo(self, method: str):
        raise NotImplementedError(
            f"VLLMBackend.{method}: instantiate/manage per-model vLLM "
            f"engine processes here; see module docstring for the design "
            f"rationale."
        )

    def is_resident(self, model_id: str) -> bool:
        self._todo("is_resident")

    def load(self, model_id: str) -> None:
        self._todo("load")

    def prefetch(self, model_id: str) -> None:
        self._todo("prefetch")

    def wait_until_ready(self, model_id: str, timeout_s: Optional[float] = None) -> float:
        self._todo("wait_until_ready")

    def evict(self, model_id: str) -> None:
        self._todo("evict")

    def generate(self, model_id: str, prompt: str, max_tokens: int) -> str:
        self._todo("generate")
