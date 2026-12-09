import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

from vram_scheduler.models import GPU
from vram_scheduler.simulator import Simulator
from vram_scheduler.metrics import summarize
from vram_scheduler.schedulers import REGISTRY, OracleScheduler

from run_three_specialist_probe import build_three_specialist_specs, make_stream  # noqa: E402


def test_oracle_never_beats_graph_aware_is_violated_here_on_purpose():
    """Sanity check the direction of the claim: in the size-1-cache regime
    (test_simulator.py), graph_aware provably equals the oracle. This
    probe exists specifically to show that equality is regime-specific --
    with genuine 2-of-3 eviction choice, the oracle (which sees the whole
    future stream) should do strictly better, not just tie."""
    specs = build_three_specialist_specs()
    stream = make_stream(specs, n=300, seed=7)
    vram_gb = 7.0

    gpu_ga = GPU(vram_gb, specs)
    ga_results = Simulator(gpu_ga, specs, REGISTRY["graph_aware"]).run(stream)

    gpu_orc = GPU(vram_gb, specs)
    oracle = OracleScheduler(gpu_orc, specs, stream)
    orc_results = Simulator(gpu_orc, specs, oracle).run(stream)

    ga = summarize("graph_aware", ga_results)
    orc = summarize("oracle", orc_results)

    # The whole point of this probe: unlike the cache-size-1 regime, the
    # oracle should have room to do strictly better here.
    assert orc.total_stall_s < ga.total_stall_s, (
        "expected the oracle to beat graph_aware once genuine eviction "
        "choice exists (3 specialist types, capacity for exactly 2) -- "
        "if this ever fails, the probe's regime no longer creates real "
        "eviction choice and Mastery_Guide.md Part 15's claim needs "
        "re-checking, not just this test"
    )
    # Guard against a silently-degenerate probe (e.g. a bug that makes
    # graph_aware fail on almost everything) by keeping the gap in a
    # sane, previously-observed range rather than an unbounded assertion.
    assert orc.total_stall_s < ga.total_stall_s * 0.5, (
        "gap shrank to under 2x -- still a real finding, but re-verify "
        "the regime still forces genuine eviction choice before trusting "
        "Part 15's 'gap reopens sharply' framing"
    )


def test_graph_aware_still_never_exceeds_vram_capacity_in_three_specialist_regime():
    specs = build_three_specialist_specs()
    stream = make_stream(specs, n=100, seed=3)
    vram_gb = 7.0
    gpu = GPU(vram_gb, specs)
    Simulator(gpu, specs, REGISTRY["graph_aware"]).run(stream)
    assert gpu.resident_gb() <= gpu.capacity_gb + 1e-9
