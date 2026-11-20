"""Abstention Calibration and Evaluation Layer.

Implements PRD §4.5.2, §4.5.3 & §6.4:
- Pre-registered F_0.5 score computation (beta=0.5 prioritizing precision over recall)
- Threshold sweep over tau_refuse in [0.0, 1.0] with delta=0.02
- Constraint enforcement: Abstention Precision >= 85.0%
- Optimal tau_refuse freezing for edge deployment
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def compute_abstention_f_score(precision: float, recall: float, beta: float = 0.5) -> float:
    """Computes F_beta score for abstention decisions (frozen formula).

    Formula (PRD §4.5.2 & METRICS_FREEZE.md):
        F_0.5 = (1 + 0.5^2) * P * R / (0.5^2 * P + R)
              = 1.25 * P * R / (0.25 * P + R)
    """
    if precision <= 0.0 or recall <= 0.0:
        return 0.0
    beta_sq = beta * beta
    denom = (beta_sq * precision) + recall
    if denom <= 0.0:
        return 0.0
    return ((1.0 + beta_sq) * precision * recall) / denom


def compute_abstention_metrics(
    predictions: List[bool],
    targets: List[bool],
) -> Dict[str, float]:
    """Computes confusion matrix and abstention metrics.

    Args:
        predictions: Boolean list where True indicates the system ABSTAINED (refused).
        targets: Boolean list where True indicates the query REQUIRED abstention (unanswerable/ungrounded).

    Returns:
        Dict with tp, fp, tn, fn, precision, recall, f05, accuracy.
    """
    if len(predictions) != len(targets):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(targets)} targets"
        )

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    for pred, tgt in zip(predictions, targets):
        if pred and tgt:
            tp += 1
        elif pred and not tgt:
            fp += 1
        elif not pred and not tgt:
            tn += 1
        else:
            fn += 1

    total = len(targets)
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if tp == 0 and fp == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f05 = compute_abstention_f_score(precision, recall, beta=0.5)
    accuracy = (tp + tn) / total if total > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f05": round(f05, 4),
        "accuracy": round(accuracy, 4),
        "total": total,
    }


def calibrate_threshold(
    records: List[Dict[str, Any]],
    tau_min: float = 0.0,
    tau_max: float = 1.0,
    tau_step: float = 0.02,
    min_precision: float = 0.85,
) -> Dict[str, Any]:
    """Sweeps tau_refuse in [tau_min, tau_max] in tau_step increments to maximize F_0.5.

    Subject to Abstention Precision >= min_precision.

    Each record must contain:
        - "target_abstain": bool (True if ground truth expects refusal)
        - "min_entailment_prob": float (minimum entailment prob across verified claims)
        - "is_raw_refusal": bool (True if generator directly produced "তথ্য অপর্যাপ্ত")
        - "has_supported_claim": bool (True if at least one claim had entailment >= threshold)
    """
    import numpy as np

    taus = [round(float(t), 4) for t in np.arange(tau_min, tau_max + (tau_step / 2.0), tau_step)]
    sweep_results: List[Dict[str, Any]] = []

    best_tau: Optional[float] = None
    best_f05: float = -1.0
    best_metrics: Optional[Dict[str, Any]] = None

    for tau in taus:
        preds: List[bool] = []
        targets: List[bool] = []

        for rec in records:
            targets.append(bool(rec["target_abstain"]))

            # Abstains if generator refused, or no claims, or min entailment < tau
            if rec.get("is_raw_refusal", False):
                preds.append(True)
            elif rec.get("min_entailment_prob", 0.0) < tau:
                preds.append(True)
            elif not rec.get("has_supported_claim", True):
                preds.append(True)
            else:
                preds.append(False)

        metrics = compute_abstention_metrics(preds, targets)
        entry = {
            "tau": tau,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f05": metrics["f05"],
            "accuracy": metrics["accuracy"],
            "tp": metrics["tp"],
            "fp": metrics["fp"],
            "tn": metrics["tn"],
            "fn": metrics["fn"],
            "meets_constraint": metrics["precision"] >= min_precision,
        }
        sweep_results.append(entry)

        if metrics["precision"] >= min_precision:
            if metrics["f05"] > best_f05:
                best_f05 = metrics["f05"]
                best_tau = tau
                best_metrics = entry
            elif abs(metrics["f05"] - best_f05) < 1e-6 and best_metrics is not None:
                # Tiebreak: prefer higher precision, then lower tau
                if metrics["precision"] > best_metrics["precision"]:
                    best_f05 = metrics["f05"]
                    best_tau = tau
                    best_metrics = entry

    # If no tau met constraint, fallback to highest precision
    if best_tau is None:
        sweep_results_sorted = sorted(
            sweep_results, key=lambda x: (x["precision"], x["f05"]), reverse=True
        )
        best_metrics = sweep_results_sorted[0]
        best_tau = best_metrics["tau"]

    return {
        "optimal_tau": best_tau,
        "optimal_metrics": best_metrics,
        "min_precision_constraint": min_precision,
        "sweep_curve": sweep_results,
    }
