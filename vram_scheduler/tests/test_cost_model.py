import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from vram_scheduler.cost_model import exec_time_s, hidden_reload_remainder
from vram_scheduler.models import ModelSpec, ModelRole


def make_spec(**overrides):
    defaults = dict(
        model_id="m",
        role=ModelRole.CODER,
        vram_gb=4.0,
        reload_latency_s=3.0,
        tokens_per_s=25.0,
        prefill_s_per_1k_tokens=0.2,
    )
    defaults.update(overrides)
    return ModelSpec(**defaults)


def test_exec_time_is_prefill_plus_decode():
    spec = make_spec(tokens_per_s=20.0, prefill_s_per_1k_tokens=0.5)
    t = exec_time_s(spec, input_tokens=2000, output_tokens=100)
    assert t == pytest.approx(0.5 * 2 + 100 / 20.0)


def test_exec_time_zero_tokens():
    spec = make_spec()
    assert exec_time_s(spec, 0, 0) == 0.0


def test_exec_time_rejects_negative_tokens():
    spec = make_spec()
    with pytest.raises(ValueError):
        exec_time_s(spec, -1, 10)
    with pytest.raises(ValueError):
        exec_time_s(spec, 10, -1)


@pytest.mark.parametrize(
    "reload,lead,expected",
    [
        (3.6, 0.0, 3.6),     # no prefetch -> fully exposed
        (3.6, 3.6, 0.0),     # lead exactly covers reload -> fully hidden
        (3.6, 5.0, 0.0),     # lead exceeds reload -> still fully hidden, never negative
        (3.6, 1.0, 2.6),     # partial hide
    ],
)
def test_hidden_reload_remainder(reload, lead, expected):
    assert hidden_reload_remainder(reload, lead) == pytest.approx(expected)


def test_hidden_reload_remainder_rejects_negative_inputs():
    with pytest.raises(ValueError):
        hidden_reload_remainder(-1.0, 0.0)
    with pytest.raises(ValueError):
        hidden_reload_remainder(1.0, -1.0)


def test_pinned_model_forces_zero_reload_latency():
    spec = make_spec(pinned=True, reload_latency_s=5.0)
    assert spec.reload_latency_s == 0.0


def test_modelspec_rejects_invalid_values():
    with pytest.raises(ValueError):
        make_spec(vram_gb=0)
    with pytest.raises(ValueError):
        make_spec(reload_latency_s=-1)
    with pytest.raises(ValueError):
        make_spec(tokens_per_s=0)
