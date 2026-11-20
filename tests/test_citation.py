"""Unit tests for citation-forcing extraction and verification enforcement."""

from zerocloud.eval.citation import (
    extract_sentences_with_citations,
    filter_uncited_claims,
    process_citation_forced_answer,
)
from zerocloud.eval.verifier import BaseVerifier, VerificationSentenceResult


class MockTestVerifier(BaseVerifier):
    def __init__(self, supported: bool = True):
        self.supported = supported

    def verify_sentence(self, sentence: str, context: str, cited_chunk_ids=None):
        return VerificationSentenceResult(
            sentence=sentence,
            cited_chunk_ids=cited_chunk_ids or [],
            label="Supported" if self.supported else "Unsupported",
            entailment_prob=0.95 if self.supported else 0.10,
            latency_ms=1.0,
            raw_response="Mock",
        )

    def get_vram_cost_mb(self):
        return 0.0


def test_extract_sentences_with_citations():
    text = "ফরমের প্রথম কলামের নাম পদের নাম [1918]। দ্বিতীয় কলামে বেতন স্কেল উল্লেখ আছে [1918]। এটি অতিরিক্ত তথ্য।"
    res = extract_sentences_with_citations(text)
    assert len(res) == 3
    assert res[0][1] == ["1918"]
    assert res[1][1] == ["1918"]
    assert res[2][1] == []  # Uncited


def test_filter_uncited_claims():
    sentences = [
        ("দাবি এক", ["1424"]),
        ("দাবি দুই بغیر citation", []),
        ("দাবি তিন", ["1511"]),
    ]
    kept, dropped = filter_uncited_claims(sentences)
    assert len(kept) == 2
    assert dropped == 1
    assert [c[0] for c in kept] == ["দাবি এক", "দাবি তিন"]


def test_process_citation_forced_answer_supported():
    verifier = MockTestVerifier(supported=True)
    context_dict = {"1918": "ফরম 1918 পদের নাম বেতন স্কেল"}
    raw_response = "পদের নাম উল্লেখ আছে [1918]।"

    res = process_citation_forced_answer(
        raw_response, verifier, context_dict, target_doc_id="1918", tau_refuse=0.5
    )
    assert res["is_abstained"] is False
    assert res["citation_precision"] == 1.0
    assert res["citation_recall"] == 1.0
    assert res["unsupported_claim_rate"] == 0.0
    assert "পদের নাম" in res["final_answer"]


def test_process_citation_forced_answer_unsupported_abstained():
    verifier = MockTestVerifier(supported=False)
    context_dict = {"1918": "কোনো মিল নেই"}
    raw_response = "ভুল তথ্য দাবি [1918]।"

    res = process_citation_forced_answer(
        raw_response, verifier, context_dict, target_doc_id="1918", tau_refuse=0.5
    )
    assert res["is_abstained"] is True
    assert res["final_answer"] == "তথ্য অপর্যাপ্ত"
    assert res["unsupported_claim_rate"] == 1.0
