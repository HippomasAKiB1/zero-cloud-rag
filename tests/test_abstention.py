"""Unit tests for Abstention Metrics and Calibration."""

from zerocloud.eval.abstention import (
    calibrate_threshold,
    compute_abstention_f_score,
    compute_abstention_metrics,
)


def test_compute_abstention_f_score_values():
    # When precision=1.0 and recall=1.0 -> 1.0
    f05 = compute_abstention_f_score(1.0, 1.0, beta=0.5)
    assert abs(f05 - 1.0) < 1e-4

    # When precision=0.0 or recall=0.0 -> 0.0
    assert compute_abstention_f_score(0.0, 0.5) == 0.0
    assert compute_abstention_f_score(0.5, 0.0) == 0.0

    # Test formula: (1.25 * P * R) / (0.25 * P + R)
    # P=0.8, R=0.4:
    # Num = 1.25 * 0.8 * 0.4 = 0.4
    # Denom = 0.25 * 0.8 + 0.4 = 0.2 + 0.4 = 0.6
    # F0.5 = 0.4 / 0.6 = 0.6667
    f05_calc = compute_abstention_f_score(0.8, 0.4, beta=0.5)
    assert abs(f05_calc - 0.6667) < 1e-3


def test_compute_abstention_metrics_confusion_matrix():
    # 2 TP, 1 FP, 3 TN, 1 FN
    predictions = [True, True, True, False, False, False, False]
    targets = [True, True, False, False, False, False, True]

    metrics = compute_abstention_metrics(predictions, targets)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 1
    assert metrics["tn"] == 3
    assert metrics["fn"] == 1
    assert abs(metrics["precision"] - (2 / 3)) < 1e-3
    assert abs(metrics["recall"] - (2 / 3)) < 1e-3
    assert metrics["total"] == 7


def test_calibrate_threshold_optimization():
    records = [
        # True unanswerables (expect abstention)
        {"target_abstain": True, "min_entailment_prob": 0.02, "is_raw_refusal": False, "has_supported_claim": False},
        {"target_abstain": True, "min_entailment_prob": 0.05, "is_raw_refusal": False, "has_supported_claim": False},
        {"target_abstain": True, "min_entailment_prob": 0.15, "is_raw_refusal": False, "has_supported_claim": False},
        {"target_abstain": True, "min_entailment_prob": 0.0, "is_raw_refusal": True, "has_supported_claim": False},
        # True answerables (expect answer, high entailment)
        {"target_abstain": False, "min_entailment_prob": 0.85, "is_raw_refusal": False, "has_supported_claim": True},
        {"target_abstain": False, "min_entailment_prob": 0.92, "is_raw_refusal": False, "has_supported_claim": True},
        {"target_abstain": False, "min_entailment_prob": 0.78, "is_raw_refusal": False, "has_supported_claim": True},
        {"target_abstain": False, "min_entailment_prob": 0.65, "is_raw_refusal": False, "has_supported_claim": True},
    ]

    res = calibrate_threshold(records, tau_min=0.1, tau_max=0.9, tau_step=0.1, min_precision=0.85)
    assert res["optimal_tau"] is not None
    # Tau between 0.1 and 0.6 should separate the classes with 100% precision and recall
    assert 0.1 <= res["optimal_tau"] <= 0.6
    assert res["optimal_metrics"]["precision"] >= 0.85
    assert res["optimal_metrics"]["recall"] == 1.0
