"""Unit tests for fixed QA pipeline and evaluation metrics (EM, Semantic F1, BM25)."""

from __future__ import annotations

from zerocloud.eval.qa_harness import (
    BM25Retriever,
    FixedQAPipeline,
    compute_exact_match,
    compute_semantic_f1,
    header_aware_chunk_markdown,
    naive_chunk_text,
    normalize_answer,
)


def test_normalize_answer():
    assert normalize_answer("বাংলাদেশ, ঢাকা।") == "বাংলাদেশ ঢাকা"
    assert normalize_answer(" OWNER_042 ! ") == "owner042"
    assert normalize_answer("৩ আনা ২ গণ্ডা।") == "৩ আনা ২ গণ্ডা"


def test_exact_match_metric():
    assert compute_exact_match("ঢাকা", "ঢাকা") == 100.0
    assert compute_exact_match("ঢাকা।", "ঢাকা") == 100.0
    assert compute_exact_match("চট্টগ্রাম", "ঢাকা") == 0.0
    assert compute_exact_match("", "") == 0.0


def test_semantic_f1_metric():
    # Exact match -> 100.0
    assert compute_semantic_f1("৩ আনা ২ গণ্ডা", "৩ আনা ২ গণ্ডা") == 100.0
    # Partial match
    f1 = compute_semantic_f1("৩ আনা ২ গণ্ডা", "৩ আনা")
    assert 60.0 <= f1 <= 75.0
    # Disjoint
    assert compute_semantic_f1("ধানী জমি", "পুকুর") == 0.0


def test_naive_chunking():
    text = "word " * 500
    chunks = naive_chunk_text(text, chunk_size=300)
    assert len(chunks) == 2
    assert len(chunks[0].split()) == 300
    assert len(chunks[1].split()) == 200


def test_header_aware_chunking():
    md_text = (
        "# শিরোনাম ১\n"
        "এটি প্রথম পরিচ্ছেদ যেখানে সাধারণ বিবরণ রয়েছে।\n\n"
        "# শিরোনাম ২\n"
        "এটি দ্বিতীয় পরিচ্ছেদ যেখানে বিশেষ তথ্য সন্নিবেশিত হয়েছে।\n"
    )
    chunks = header_aware_chunk_markdown(md_text, chunk_size=50)
    assert len(chunks) >= 2
    assert any("শিরোনাম ১" in c for c in chunks)
    assert any("শিরোনাম ২" in c for c in chunks)


def test_bm25_retriever():
    docs = [
        "খতিয়ান নং ১০১ মালিক মো: রহিম জমির শ্রেণী ধানী জমি",
        "খতিয়ান নং ১০২ মালিক মো: করিম জমির শ্রেণী বাগান",
        "বাংলাদেশ ফরম নং ৫৪৬৩ সরকারি আদেশ ও গেজেট",
    ]
    retriever = BM25Retriever(docs)
    results = retriever.retrieve("করিম এর বাগান", top_k=1)
    assert len(results) == 1
    assert "করিম" in results[0][2]
    assert results[0][1] > 0.0


def test_fixed_qa_pipeline():
    def custom_generator(query: str, context: str) -> str:
        if "মালিক" in query:
            return "মো: করিম"
        return "অজ্ঞাত"

    pipeline = FixedQAPipeline(generator_fn=custom_generator)
    docs = ["খতিয়ান নং ১০২ মালিক মো: করিম জমির শ্রেণী বাগান"]
    retriever = BM25Retriever(docs)

    eval_res = pipeline.evaluate_query(
        query="১০২ নং খতিয়ানের মালিক কে?",
        reference_answer="মো: করিম",
        retriever=retriever,
    )
    assert eval_res["em"] == 100.0
    assert eval_res["f1"] == 100.0
