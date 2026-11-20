"""Information Retrieval Evaluation Metrics.

Implements frozen benchmark metrics per METRICS_FREEZE.md:
  - nDCG@K (Normalized Discounted Cumulative Gain at rank K)
  - Recall@K (Recall at rank K)
  - MRR (Mean Reciprocal Rank)
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Set


def compute_dcg_at_k(relevance: Sequence[float], k: int = 10) -> float:
    """Computes Discounted Cumulative Gain at rank k."""
    dcg = 0.0
    for i, rel in enumerate(relevance[:k], start=1):
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(i + 1.0)
    return dcg


def compute_ndcg_at_k(
    ranked_doc_ids: Sequence[str],
    relevant_doc_ids: Set[str] | Sequence[str],
    k: int = 10,
) -> float:
    """Computes nDCG@K per METRICS_FREEZE.md.

    For binary relevance, relevant docs have rel=1.0, non-relevant rel=0.0.
    Returns float score in [0.0, 1.0].
    """
    rel_set = set(relevant_doc_ids)
    if not rel_set:
        return 0.0

    # Binary relevance array for retrieved documents
    relevance = [1.0 if doc_id in rel_set else 0.0 for doc_id in ranked_doc_ids[:k]]
    actual_dcg = compute_dcg_at_k(relevance, k=k)

    # Ideal ranking places all relevant docs at the top
    ideal_relevance = [1.0] * min(len(rel_set), k)
    ideal_dcg = compute_dcg_at_k(ideal_relevance, k=k)

    if ideal_dcg == 0.0:
        return 0.0
    return actual_dcg / ideal_dcg


def compute_recall_at_k(
    ranked_doc_ids: Sequence[str],
    relevant_doc_ids: Set[str] | Sequence[str],
    k: int = 10,
) -> float:
    """Computes Recall@K: proportion of relevant documents retrieved in top K."""
    rel_set = set(relevant_doc_ids)
    if not rel_set:
        return 0.0
    retrieved_top_k = set(ranked_doc_ids[:k])
    hits = len(retrieved_top_k.intersection(rel_set))
    return hits / len(rel_set)


def compute_mrr(
    ranked_doc_ids: Sequence[str],
    relevant_doc_ids: Set[str] | Sequence[str],
) -> float:
    """Computes Reciprocal Rank (RR): 1 / rank of first relevant document."""
    rel_set = set(relevant_doc_ids)
    if not rel_set:
        return 0.0
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in rel_set:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval_ranking(
    ranked_doc_ids: Sequence[str],
    relevant_doc_ids: Set[str] | Sequence[str],
) -> Dict[str, float]:
    """Computes all frozen retrieval metrics for a single query."""
    return {
        "ndcg_at_10": round(compute_ndcg_at_k(ranked_doc_ids, relevant_doc_ids, k=10), 4),
        "recall_at_5": round(compute_recall_at_k(ranked_doc_ids, relevant_doc_ids, k=5), 4),
        "recall_at_10": round(compute_recall_at_k(ranked_doc_ids, relevant_doc_ids, k=10), 4),
        "mrr": round(compute_mrr(ranked_doc_ids, relevant_doc_ids), 4),
    }
