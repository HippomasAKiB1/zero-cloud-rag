"""Unit tests for RRF and Weighted Fusion."""

import pytest

from zerocloud.retrieval.fusion import reciprocal_rank_fusion, weighted_linear_fusion


def test_rrf_scoring_order():
    rank1 = [("docA", 1.0), ("docB", 0.8), ("docC", 0.5)]
    rank2 = [("docB", 0.9), ("docA", 0.7), ("docD", 0.4)]

    # docA has ranks 1 and 2: 1/(60+1) + 1/(60+2) = 1/61 + 1/62 = 0.016393 + 0.016129 = 0.03252
    # docB has ranks 2 and 1: 1/(60+2) + 1/(60+1) = 0.03252
    # docC has rank 3: 1/63 = 0.01587
    # docD has rank 3: 1/63 = 0.01587

    fused = reciprocal_rank_fusion([rank1, rank2], k=60)
    doc_ids = [d for d, _ in fused]
    assert doc_ids[:2] == ["docA", "docB"] or doc_ids[:2] == ["docB", "docA"]
    assert set(doc_ids[2:]) == {"docC", "docD"}


def test_rrf_k_parameter_sensitivity():
    rank1 = [("docA", 1.0), ("docB", 0.5)]
    rank2 = [("docB", 1.0), ("docA", 0.5)]

    fused_k20 = reciprocal_rank_fusion([rank1, rank2], k=20)
    fused_k60 = reciprocal_rank_fusion([rank1, rank2], k=60)

    # For k=20: 1/21 + 1/22 = 0.0476 + 0.0454 = 0.093
    # For k=60: 1/61 + 1/62 = 0.01639 + 0.01612 = 0.0325
    assert fused_k20[0][1] > fused_k60[0][1]


def test_weighted_linear_fusion_alpha():
    dense = [("docA", 10.0), ("docB", 0.0)]
    bm25 = [("docA", 0.0), ("docB", 20.0)]

    # When alpha = 1.0 (pure dense), docA should win
    fused_dense = weighted_linear_fusion(dense, bm25, alpha=1.0)
    assert fused_dense[0][0] == "docA"

    # When alpha = 0.0 (pure bm25), docB should win
    fused_bm25 = weighted_linear_fusion(dense, bm25, alpha=0.0)
    assert fused_bm25[0][0] == "docB"

    # When alpha = 0.5, both normalize to 1.0 and 0.0, so:
    # docA: 0.5*1.0 + 0.5*0.0 = 0.5
    # docB: 0.5*0.0 + 0.5*1.0 = 0.5
    fused_half = weighted_linear_fusion(dense, bm25, alpha=0.5)
    assert pytest.approx(fused_half[0][1], rel=1e-4) == 0.5
    assert pytest.approx(fused_half[1][1], rel=1e-4) == 0.5
