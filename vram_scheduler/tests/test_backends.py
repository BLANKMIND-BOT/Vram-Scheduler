import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from vram_scheduler.backends import MockBackend, OllamaBackend, VLLMBackend


@pytest.fixture
def backend():
    return MockBackend(
        reload_latency_s={"coder": 0.05, "reasoner": 0.05},
        decode_tokens_per_s={"coder": 500.0, "reasoner": 500.0},
    )


def test_mock_backend_starts_with_nothing_resident(backend):
    assert backend.is_resident("coder") is False


def test_mock_backend_blocking_load(backend):
    backend.load("coder")
    assert backend.is_resident("coder") is True


def test_mock_backend_prefetch_then_wait(backend):
    backend.prefetch("coder")
    waited = backend.wait_until_ready("coder")
    assert waited >= 0.0
    assert backend.is_resident("coder") is True


def test_mock_backend_wait_on_already_resident_is_free(backend):
    backend.load("coder")
    t0 = time.monotonic()
    waited = backend.wait_until_ready("coder")
    assert waited == 0.0
    assert time.monotonic() - t0 < 0.05


def test_mock_backend_evict(backend):
    backend.load("coder")
    backend.evict("coder")
    assert backend.is_resident("coder") is False


def test_mock_backend_generate_requires_residency(backend):
    with pytest.raises(RuntimeError):
        backend.generate("coder", "hello", max_tokens=10)
    backend.load("coder")
    out = backend.generate("coder", "hello", max_tokens=10)
    assert "coder" in out


def test_unimplemented_backends_fail_loudly_not_silently():
    """These are deliberate skeletons -- they must raise, not silently
    pretend to work, until wired up against real hardware."""
    ollama = OllamaBackend()
    with pytest.raises(NotImplementedError):
        ollama.load("coder")

    vllm = VLLMBackend(model_paths={})
    with pytest.raises(NotImplementedError):
        vllm.load("coder")
