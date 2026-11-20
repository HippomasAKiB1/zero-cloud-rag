"""Unit tests for Dense Embedder interface and DenseRetrievalIndex."""

import numpy as np
import pytest

from zerocloud.retrieval.embedder import DenseRetrievalIndex


def test_dense_retrieval_index_exact_match():
    # 3 documents, 4-dimensional normalized embeddings
    doc_ids = ["doc1", "doc2", "doc3"]
    # doc1 points along axis 0, doc2 along axis 1, doc3 along axis 2
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    index = DenseRetrievalIndex(doc_ids, embeddings)

    # Query matching doc2
    q = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    results = index.query(q, top_k=2)

    assert len(results) == 2
    assert results[0][0] == "doc2"
    assert pytest.approx(results[0][1], rel=1e-4) == 1.0


def test_dense_retrieval_index_ranking_order():
    doc_ids = ["low", "mid", "high"]
    embeddings = np.array(
        [
            [0.1, 0.9],
            [0.5, 0.5],
            [0.9, 0.1],
        ],
        dtype=np.float32,
    )
    # L2 normalize rows
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    index = DenseRetrievalIndex(doc_ids, embeddings)

    # Query pointing towards "high"
    q = np.array([1.0, 0.0], dtype=np.float32)
    ranked = index.query_all_ranked(q)

    assert [doc_id for doc_id, _ in ranked] == ["high", "mid", "low"]
