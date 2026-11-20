"""Unit tests for BM25 retrieval and Bangla-aware tokenization."""

from __future__ import annotations

import pytest

from zerocloud.eval.retrieval import (
    compute_mrr,
    compute_ndcg_at_k,
    compute_recall_at_k,
    evaluate_retrieval_ranking,
)
from zerocloud.retrieval.bm25 import (
    BM25Index,
    bangla_aware_tokenize,
    naive_tokenize,
)


def test_naive_tokenize():
    text = "ফরম নং ১২৩৪, সারণী ১।"
    tokens = naive_tokenize(text)
    assert "ফরম" in tokens
    assert "নং" in tokens
    assert "১২৩৪" in tokens
    # Naive leaves Bengali punctuation attached or unhandled
    assert "১।" in tokens or "১" in tokens


def test_bangla_aware_tokenize_zwnj():
    # Test stripping ZWNJ (\u200C) and ZWJ (\u200D)
    text_with_zwnj = "বাংলাদেশ\u200cের সারণী\u200dতে"
    text_clean = "বাংলাদেশের সারণীতে"

    tokens_zwnj = bangla_aware_tokenize(text_with_zwnj)
    tokens_clean = bangla_aware_tokenize(text_clean)
    assert tokens_zwnj == tokens_clean
    assert "বাংলাদেশের" in tokens_zwnj
    assert "সারণীতে" in tokens_zwnj


def test_bangla_aware_tokenize_punctuation():
    import unicodedata

    text = "প্রথম বাক্য। দ্বিতীয় বাক্য—তৃতীয় বাক্য..."
    tokens = bangla_aware_tokenize(text)
    assert "প্রথম" in tokens
    assert "বাক্য" in tokens
    assert unicodedata.normalize("NFC", "দ্বিতীয়") in tokens
    assert unicodedata.normalize("NFC", "তৃতীয়") in tokens
    assert "।" not in tokens
    assert "—" not in tokens


def test_bm25_index_basic_retrieval():
    corpus = {
        "doc_01": "গণপ্রজাতন্ত্রী বাংলাদেশ সরকার ভূমি মন্ত্রণালয় খতিয়ান স্বত্বলিপি",
        "doc_02": "সিভিল অ্যাভিয়েশন অথরিটি নিয়োগ বিজ্ঞপ্তি পদের নাম বেতন স্কেল",
        "doc_03": "বাংলাদেশ ফরম নং ৫৪৬৩ আর এস খতিয়ান দাগ নং জমির হিস্যা",
    }
    index = BM25Index(corpus, tokenizer_mode="bangla_aware")
    results = index.query("খতিয়ানের জমির হিস্যা কত", top_k=3)
    assert len(results) == 3
    # doc_03 has both খতিয়ান, জমির, হিস্যা
    top_doc_id, top_score = results[0]
    assert top_doc_id == "doc_03"
    assert top_score > 0.0


def test_retrieval_metrics():
    ranked = ["doc_01", "doc_02", "doc_03", "doc_04", "doc_05"]
    relevant = {"doc_02"}

    # doc_02 is at rank 2: nDCG = (1/log2(3)) / (1/log2(2)) = 1/1.585 = 0.6309
    ndcg = compute_ndcg_at_k(ranked, relevant, k=10)
    assert 0.60 <= ndcg <= 0.65

    # Recall@5: doc_02 is in top 5 -> 1.0
    rec5 = compute_recall_at_k(ranked, relevant, k=5)
    assert rec5 == 1.0

    # Recall@1: doc_02 not in top 1 -> 0.0
    rec1 = compute_recall_at_k(ranked, relevant, k=1)
    assert rec1 == 0.0

    # MRR: rank 2 -> 0.5
    mrr = compute_mrr(ranked, relevant)
    assert mrr == 0.5

    eval_dict = evaluate_retrieval_ranking(ranked, relevant)
    assert eval_dict["ndcg_at_10"] == pytest.approx(ndcg, 0.001)
    assert eval_dict["recall_at_5"] == 1.0
    assert eval_dict["mrr"] == 0.5
