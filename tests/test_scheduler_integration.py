"""Integration tests for scheduler policies P0 through P5 on physical/calibrated hardware.

Marked with @pytest.mark.gpu.
"""

import sys
from pathlib import Path

# Ensure repository root is on sys.path for scripts import
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from scripts.s1_policy_benchmark import run_all_benchmarks  # noqa: E402


@pytest.mark.gpu
def test_all_policies_integration_benchmark(tmp_path: Path):
    """Validates P0-P5 integration on the toy corpus with zero OOM and <30% cost model error."""
    output_json = tmp_path / "policy_benchmark_test.json"
    corpus_dir = Path("data/s0_corpus")

    results = run_all_benchmarks(
        output_path=output_json,
        corpus_dir=corpus_dir,
        real_hardware=False,
    )

    assert output_json.exists()
    policies = results["policies"]
    assert set(policies.keys()) == {"P0", "P1", "P2", "P3", "P4", "P5"}

    for pol_name, pol_data in policies.items():
        # Invariant 1: Zero OOM across all policies
        assert not pol_data["oom_occurred"], f"OOM occurred under policy {pol_name}"
        assert (
            pol_data["peak_vram_mb"] <= 4096.0
        ), f"Peak VRAM {pol_data['peak_vram_mb']} MB exceeded 4096 MB under {pol_name}"

        # Invariant 2: Cost model error < 30% for any policy with swaps
        if pol_data["total_swaps"] > 0:
            assert (
                pol_data["cost_model_error_pct"] < 30.0
            ), f"Cost model error {pol_data['cost_model_error_pct']}% exceeded 30% under {pol_name}"

    # Invariant 3: P0 uses 0 VRAM above baseline and 0 swaps
    assert policies["P0"]["total_swaps"] == 0
    assert policies["P0"]["cpu_routing_fraction"] == 1.0

    # Invariant 4: P5 routes between 60% and 80% to CPU (75% on 12-page mixed corpus)
    p5_cpu_frac = policies["P5"]["cpu_routing_fraction"]
    assert (
        0.60 <= p5_cpu_frac <= 0.80
    ), f"P5 CPU routing fraction {p5_cpu_frac*100}% was not within [60%, 80%]"
    assert policies["P5"]["total_swaps"] == 2

    # Invariant 5: P4 correctly executed safe downgrade swap matching P2
    assert policies["P4"]["total_swaps"] == 14
    assert policies["P4"]["outcome"]["co_residency_admitted"] is False
    assert "downgrade_reason" in policies["P4"]["outcome"]

    # Invariant 6: P2 executed per-request swapping (12 pages + 2 queries = 14 swaps)
    assert policies["P2"]["total_swaps"] == 14

    # Invariant 7: P3 executed batched phase-amortized swapping (2 swaps)
    assert policies["P3"]["total_swaps"] == 2

    # Invariant 8: Meaningful differentiation (>= 2x swap time between P2 and P3/P5)
    swap_ratio_p2_p3 = policies["P2"]["total_swap_time_s"] / policies["P3"]["total_swap_time_s"]
    assert (
        swap_ratio_p2_p3 >= 2.0
    ), f"P2 vs P3 swap time ratio {swap_ratio_p2_p3:.2f}x is less than 2.0x"

    # Invariant 9: Structured outcome field present in all policies
    for pol_name, pol_data in policies.items():
        assert "outcome" in pol_data, f"Policy {pol_name} missing 'outcome' field"
        assert pol_data["total_pages"] == 12
