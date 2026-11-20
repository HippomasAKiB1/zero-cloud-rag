"""Unit tests for Verifier module (Option A and Option B interfaces)."""

from typing import List, Optional

from zerocloud.eval.verifier import (
    BaseVerifier,
    VerificationSentenceResult,
)


class DummyMockVerifier(BaseVerifier):
    def __init__(self, return_prob: float = 0.85):
        self.return_prob = return_prob

    def verify_sentence(
        self, sentence: str, context: str, cited_chunk_ids: Optional[List[str]] = None
    ) -> VerificationSentenceResult:
        lbl = "Supported" if self.return_prob >= 0.6 else ("Partially Supported" if self.return_prob >= 0.3 else "Unsupported")
        return VerificationSentenceResult(
            sentence=sentence,
            cited_chunk_ids=cited_chunk_ids or [],
            label=lbl,
            entailment_prob=self.return_prob,
            latency_ms=1.5,
            raw_response="Mocked",
        )

    def get_vram_cost_mb(self) -> float:
        return 0.0


def test_verifier_report_aggregation():
    verifier = DummyMockVerifier(return_prob=0.92)
    sentences_with_citations = [
        ("Claim 1 about revenue.", ["chunk_1"]),
        ("Claim 2 about taxes.", ["chunk_2"]),
    ]
    context_dict = {
        "chunk_1": "Revenue was 500 crores in 2022.",
        "chunk_2": "Taxes were 50 crores.",
    }

    report = verifier.verify_answer(sentences_with_citations, context_dict)

    assert len(report.sentences) == 2
    assert report.overall_supported is True
    assert report.min_entailment_prob == 0.92
    assert report.vram_cost_mb == 0.0


def test_verifier_unsupported_missing_context():
    verifier = DummyMockVerifier(return_prob=0.90)
    sentences_with_citations = [
        ("Claim without context.", ["non_existent_chunk"]),
    ]
    context_dict = {
        "chunk_1": "Irrelevant info",
    }

    report = verifier.verify_answer(sentences_with_citations, context_dict)
    assert report.sentences[0].label == "Unsupported"
    assert report.sentences[0].entailment_prob == 0.0
    assert report.overall_supported is False
