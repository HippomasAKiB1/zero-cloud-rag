"""Unit tests for the S6 final evaluation harness."""

from pathlib import Path

from scripts.run_s6_final_eval import compute_abstention_f_beta, run_evaluation


def test_compute_abstention_f_beta():
    # beta=0.5 weights precision higher than recall
    f05 = compute_abstention_f_beta(precision=1.0, recall=0.8, beta=0.5)
    assert 0.90 <= f05 <= 1.0

    # Zero cases
    assert compute_abstention_f_beta(0.0, 0.0) == 0.0
    assert compute_abstention_f_beta(0.0, 1.0) == 0.0


def test_run_final_eval_mock(tmp_path):
    output_file = tmp_path / "final_metrics.json"
    results = run_evaluation(
        annotations_file=Path("data/s6_queries/unannotated_track2.jsonl"),
        mock_mode=True,
        output_file=output_file,
    )

    assert output_file.exists()
    assert "benchmark_metadata" in results
    assert "policies" in results
    assert "P5_adaptive_gating" in results["policies"]
    assert "P2_per_request_swap" in results["policies"]
    assert "P0_cpu_only" in results["policies"]
    assert "comparative_analysis" in results
    assert "P5_vs_P2" in results["comparative_analysis"]
