import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from vram_scheduler.models import GPU, ModelRole, ModelSpec


def make_specs():
    return {
        "router": ModelSpec("router", ModelRole.ROUTER, vram_gb=1.0,
                             reload_latency_s=0.0, tokens_per_s=50.0, pinned=True),
        "coder": ModelSpec("coder", ModelRole.CODER, vram_gb=4.0,
                            reload_latency_s=2.0, tokens_per_s=30.0),
        "reasoner": ModelSpec("reasoner", ModelRole.REASONER, vram_gb=4.0,
                               reload_latency_s=2.0, tokens_per_s=25.0),
    }


def test_pinned_model_resident_from_t0():
    gpu = GPU(6.0, make_specs())
    assert gpu.state["router"].resident is True
    assert gpu.resident_gb() == pytest.approx(1.0)


def test_cannot_evict_pinned_model():
    gpu = GPU(6.0, make_specs())
    with pytest.raises(ValueError):
        gpu.evict("router")


def test_capacity_check_rejects_oversized_pinned_set():
    specs = make_specs()
    specs["router"] = ModelSpec("router", ModelRole.ROUTER, vram_gb=10.0,
                                 reload_latency_s=0.0, tokens_per_s=50.0, pinned=True)
    with pytest.raises(ValueError):
        GPU(6.0, specs)


def test_load_and_settle_cycle():
    gpu = GPU(6.0, make_specs())
    gpu.start_load("coder", sim_time=0.0)
    assert gpu.state["coder"].loading is True
    assert gpu.state["coder"].resident is False

    gpu.settle("coder", sim_time=1.0)  # reload_latency_s=2.0, not done yet
    assert gpu.state["coder"].loading is True

    gpu.settle("coder", sim_time=2.0)  # exactly at deadline
    assert gpu.state["coder"].loading is False
    assert gpu.state["coder"].resident is True


def test_free_and_resident_gb_consistent():
    gpu = GPU(6.0, make_specs())
    gpu.state["coder"].resident = True
    assert gpu.resident_gb() == pytest.approx(1.0 + 4.0)
    assert gpu.free_gb() == pytest.approx(6.0 - 5.0)


def test_evict_frees_space():
    gpu = GPU(6.0, make_specs())
    gpu.state["coder"].resident = True
    gpu.evict("coder")
    assert gpu.state["coder"].resident is False
    assert gpu.free_gb() == pytest.approx(5.0)


def test_reset_returns_to_t0_state():
    gpu = GPU(6.0, make_specs())
    gpu.state["coder"].resident = True
    gpu.state["coder"].last_used_at = 42.0
    gpu.reset()
    assert gpu.state["coder"].resident is False
    assert gpu.state["coder"].last_used_at == 0.0
    assert gpu.state["router"].resident is True  # pinned stays resident
