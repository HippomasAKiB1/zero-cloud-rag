"""Hybrid Retrieval Rank Fusion Algorithms: Reciprocal Rank Fusion (RRF) & Weighted Linear Fusion."""

from typing import Dict, List, Optional, Tuple


def reciprocal_rank_fusion(
    rankings_list: List[List[Tuple[str, float]]],
    k: int = 60,
    top_n: Optional[int] = None,
) -> List[Tuple[str, float]]:
    """Compute Reciprocal Rank Fusion (RRF) across multiple ranked lists.

    Args:
        rankings_list: List of ranked result lists, where each list contains (doc_id, score)
                       ordered by descending score.
        k: Smoothing constant (standard k=60, aggressive k=20).
        top_n: Optional truncation limit for output list.

    Returns:
        List of (doc_id, rrf_score) ordered by descending RRF score.
    """
    scores: Dict[str, float] = {}

    for ranking in rankings_list:
        for rank_idx, (doc_id, _) in enumerate(ranking):
            # 1-based rank
            rank = rank_idx + 1
            rrf_val = 1.0 / (k + rank)
            scores[doc_id] = scores.get(doc_id, 0.0) + rrf_val

    sorted_docs = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if top_n is not None:
        return sorted_docs[:top_n]
    return sorted_docs


def weighted_linear_fusion(
    dense_ranking: List[Tuple[str, float]],
    bm25_ranking: List[Tuple[str, float]],
    alpha: float = 0.5,
    top_n: Optional[int] = None,
) -> List[Tuple[str, float]]:
    """Compute Weighted Linear Fusion of Dense and BM25 scores.

    Normalizes each system's scores via min-max scaling to [0, 1] before computing:
        Score = alpha * Dense_norm + (1 - alpha) * BM25_norm

    Args:
        dense_ranking: List of (doc_id, dense_score)
        bm25_ranking: List of (doc_id, bm25_score)
        alpha: Weight for dense retriever in [0, 1] (1 - alpha for BM25)
        top_n: Optional truncation limit for output list.

    Returns:
        List of (doc_id, fused_score) ordered by descending fused score.
    """
    if not dense_ranking and not bm25_ranking:
        return []

    # Extract all doc_ids
    all_doc_ids = set([d for d, _ in dense_ranking] + [d for d, _ in bm25_ranking])

    # Build score dicts
    dense_dict = dict(dense_ranking)
    bm25_dict = dict(bm25_ranking)

    # Min-max normalize dense scores
    dense_vals = list(dense_dict.values())
    min_d, max_d = min(dense_vals) if dense_vals else 0.0, max(dense_vals) if dense_vals else 1.0
    range_d = max_d - min_d
    if range_d < 1e-9:
        range_d = 1.0

    # Min-max normalize BM25 scores
    bm25_vals = list(bm25_dict.values())
    min_b, max_b = min(bm25_vals) if bm25_vals else 0.0, max(bm25_vals) if bm25_vals else 1.0
    range_b = max_b - min_b
    if range_b < 1e-9:
        range_b = 1.0

    fused_scores: Dict[str, float] = {}
    for doc_id in all_doc_ids:
        raw_d = dense_dict.get(doc_id, min_d)
        norm_d = (raw_d - min_d) / range_d

        raw_b = bm25_dict.get(doc_id, min_b)
        norm_b = (raw_b - min_b) / range_b

        fused_scores[doc_id] = alpha * norm_d + (1.0 - alpha) * norm_b

    sorted_docs = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    if top_n is not None:
        return sorted_docs[:top_n]
    return sorted_docs
