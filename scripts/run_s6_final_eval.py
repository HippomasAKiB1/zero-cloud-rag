"""Sprint 6 Deliverable C: Final Evaluation Harness (Contribution C4 & C1).

Runs the frozen Zero-Cloud RAG pipeline over human-annotated Track-2 test queries.
Calculates all pre-registered metrics per prereg_v3.1.md §5.4:
  - Retrieval: nDCG@10, Recall@5, Recall@10, MRR
  - Generation: Exact Match (EM %), Semantic F1 (%)
  - Factuality & Citations: Citation Precision, Citation Recall, Unsupported Claim Rate
  - Safety & Abstention: Abstention Precision, Abstention Recall, Abstention F0.5
  - Multi-Policy Comparison: P5 vs P2, P2 vs P0

Outputs:
  - results/s6/final_metrics.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from zerocloud.eval.qa_harness import compute_exact_match, compute_semantic_f1
from zerocloud.eval.retrieval import (
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
)
from zerocloud.pipeline import ZeroCloudPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("s6_final_eval")

DEFAULT_ANNOTATIONS = Path("data/s6_queries/annotated_track2.jsonl")
FALLBACK_UNANNOTATED = Path("data/s6_queries/unannotated_track2.jsonl")
RESULTS_DIR = Path("results/s6")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = RESULTS_DIR / "final_metrics.json"


def compute_abstention_f_beta(precision: float, recall: float, beta: float = 0.5) -> float:
    """Calculates F-beta score (default beta=0.5 prioritizing precision)."""
    if precision + recall == 0.0:
        return 0.0
    beta_sq = beta**2
    return round((1 + beta_sq) * (precision * recall) / (beta_sq * precision + recall), 4)


def evaluate_policy_on_queries(
    pipeline: ZeroCloudPipeline,
    queries: List[Dict[str, Any]],
    policy: str,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Runs end-to-end evaluation for a single policy over target queries."""
    t0 = time.perf_counter()
    ndcg_scores = []
    rec5_scores = []
    rec10_scores = []
    mrr_scores = []

    em_scores = []
    f1_scores = []

    cit_prec_scores = []
    cit_rec_scores = []
    unsupported_claim_rates = []

    true_unanswerable_count = 0
    abstained_count = 0
    true_positive_abstentions = 0

    pipeline.active_policy = policy

    for q in queries:
        q.get("query_id")
        qtext = q.get("query_bn") or q.get("query", "")
        doc_id = str(q.get("doc_id", ""))
        ref_ans = q.get("reference_answer_bn") or q.get("reference_answer", "")
        alt_answers = q.get("alternative_answers_bn", [])
        qtype = q.get("question_type", "factoid")
        is_unanswerable = (qtype == "unanswerable")

        if is_unanswerable:
            true_unanswerable_count += 1

        # Execute query via pipeline
        res = pipeline.query(query_text=qtext, policy=policy, top_k=top_k)

        # 1. Retrieval Metrics
        retrieved_ids = [item["doc_id"] for item in res.get("retrieved_docs", [])]
        relevant_set = {doc_id}

        ndcg = compute_ndcg_at_k(retrieved_ids, relevant_set, k=10)
        rec5 = compute_recall_at_k(retrieved_ids, relevant_set, k=5)
        rec10 = compute_recall_at_k(retrieved_ids, relevant_set, k=10)
        mrr = compute_mrr(retrieved_ids, relevant_set)

        ndcg_scores.append(ndcg)
        rec5_scores.append(rec5)
        rec10_scores.append(rec10)
        mrr_scores.append(mrr)

        # 2. Generation & Safety Metrics
        ans_text = res.get("answer_text", "")
        is_abstained = res.get("is_abstained", False)

        if is_abstained:
            abstained_count += 1
            if is_unanswerable:
                true_positive_abstentions += 1

        # Exact Match and F1
        if is_unanswerable:
            # If query is unanswerable, abstaining correctly counts as EM = 1.0
            em = 1.0 if is_abstained else 0.0
            f1 = 1.0 if is_abstained else 0.0
        elif ref_ans:
            clean_ans = re.sub(r"\[\s*[A-Za-z0-9_]+\s*\]", "", ans_text).strip()
            all_refs = [ref_ans] + alt_answers
            em = max(compute_exact_match(clean_ans, r) for r in all_refs) / 100.0
            f1 = max(compute_semantic_f1(clean_ans, r) for r in all_refs) / 100.0
        else:
            # If unannotated, calculate placeholder
            em = 0.0
            f1 = 0.0

        em_scores.append(em)
        f1_scores.append(f1)

        metrics = res.get("metrics", {})
        cit_prec_scores.append(metrics.get("citation_precision", 1.0))
        cit_rec_scores.append(metrics.get("citation_recall", 1.0))
        unsupported_claim_rates.append(metrics.get("unsupported_claim_rate", 0.0))

    elapsed_s = time.perf_counter() - t0

    # Calculate Abstention metrics
    abs_precision = (
        (true_positive_abstentions / abstained_count) if abstained_count > 0 else 1.0
    )
    abs_recall = (
        (true_positive_abstentions / true_unanswerable_count)
        if true_unanswerable_count > 0
        else 1.0
    )
    abs_f05 = compute_abstention_f_beta(abs_precision, abs_recall, beta=0.5)

    return {
        "policy": policy,
        "total_queries": len(queries),
        "mean_latency_ms": round((elapsed_s / len(queries)) * 1000.0, 2) if queries else 0.0,
        "retrieval": {
            "ndcg_at_10": round(float(np.mean(ndcg_scores)), 4),
            "recall_at_5": round(float(np.mean(rec5_scores)), 4),
            "recall_at_10": round(float(np.mean(rec10_scores)), 4),
            "mrr": round(float(np.mean(mrr_scores)), 4),
        },
        "generation": {
            "exact_match_pct": round(float(np.mean(em_scores)) * 100.0, 2),
            "semantic_f1_pct": round(float(np.mean(f1_scores)) * 100.0, 2),
            "citation_precision": round(float(np.mean(cit_prec_scores)), 4),
            "citation_recall": round(float(np.mean(cit_rec_scores)), 4),
            "unsupported_claim_rate": round(float(np.mean(unsupported_claim_rates)), 4),
        },
        "safety_and_abstention": {
            "true_unanswerable_queries": true_unanswerable_count,
            "total_abstentions": abstained_count,
            "abstention_precision": round(abs_precision, 4),
            "abstention_recall": round(abs_recall, 4),
            "abstention_f0_5": round(abs_f05, 4),
        },
    }


def run_evaluation(
    annotations_file: Path = DEFAULT_ANNOTATIONS,
    mock_mode: bool = False,
    output_file: Path = OUT_FILE,
) -> Dict[str, Any]:
    """Runs complete comparative evaluation across P5, P2, and P0."""
    logger.info("=== Starting S6 Final Evaluation ===")

    # Select queries file
    target_path = annotations_file
    if not target_path.exists():
        logger.warning(
            "Annotated file %s not found. Falling back to %s for preflight harness verification.",
            annotations_file,
            FALLBACK_UNANNOTATED,
        )
        target_path = FALLBACK_UNANNOTATED

    queries = []
    with open(target_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))

    logger.info("Loaded %d queries from %s", len(queries), target_path)

    # Initialize Pipeline
    pipeline = ZeroCloudPipeline(mock_mode=mock_mode)
    pipeline.load_canonical_corpus_if_empty()

    # Evaluate Policies P5, P2, P0
    eval_p5 = evaluate_policy_on_queries(pipeline, queries, policy="P5")
    eval_p2 = evaluate_policy_on_queries(pipeline, queries, policy="P2")
    eval_p0 = evaluate_policy_on_queries(pipeline, queries, policy="P0")

    # Comparisons
    p5_vs_p2 = {
        "delta_ndcg_at_10": round(
            eval_p5["retrieval"]["ndcg_at_10"] - eval_p2["retrieval"]["ndcg_at_10"], 4
        ),
        "delta_exact_match_pct": round(
            eval_p5["generation"]["exact_match_pct"]
            - eval_p2["generation"]["exact_match_pct"],
            2,
        ),
        "delta_latency_ms": round(
            eval_p5["mean_latency_ms"] - eval_p2["mean_latency_ms"], 2
        ),
        "speedup_pct": round(
            (
                (eval_p2["mean_latency_ms"] - eval_p5["mean_latency_ms"])
                / eval_p2["mean_latency_ms"]
            )
            * 100.0,
            2,
        )
        if eval_p2["mean_latency_ms"] > 0
        else 0.0,
    }

    p2_vs_p0 = {
        "delta_ndcg_at_10": round(
            eval_p2["retrieval"]["ndcg_at_10"] - eval_p0["retrieval"]["ndcg_at_10"], 4
        ),
        "delta_exact_match_pct": round(
            eval_p2["generation"]["exact_match_pct"]
            - eval_p0["generation"]["exact_match_pct"],
            2,
        ),
    }

    final_results = {
        "benchmark_metadata": {
            "version": "v6.0-final-eval",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "evaluation_queries_file": str(target_path),
            "total_queries_evaluated": len(queries),
            "mock_mode": mock_mode,
        },
        "policies": {
            "P5_adaptive_gating": eval_p5,
            "P2_per_request_swap": eval_p2,
            "P0_cpu_only": eval_p0,
        },
        "comparative_analysis": {
            "P5_vs_P2": p5_vs_p2,
            "P2_vs_P0": p2_vs_p0,
        },
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2, ensure_ascii=False)

    logger.info("Evaluation complete! Results saved to %s", output_file)
    return final_results


def main():
    parser = argparse.ArgumentParser(description="Zero-Cloud RAG S6 Final Evaluation Harness")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATIONS,
        help="Path to human-annotated Track-2 JSONL",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT_FILE,
        help="Path to output final_metrics.json",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in mock mode for fast harness verification without heavy VRAM weights",
    )

    args = parser.parse_args()
    run_evaluation(annotations_file=args.annotations, mock_mode=args.mock, output_file=args.output)


if __name__ == "__main__":
    main()
