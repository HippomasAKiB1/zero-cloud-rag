"""
Tests for Evidence Anchoring and Verbatim Span Verification.

Verbatim test from Zero-Cloud RAG PRD v3.1 §7.3.3.
"""

from zerocloud.eval.schema import ValidatedQueryResponse


def test_unanchored_citation_triggers_forced_abstention():
    """Verbatim test from PRD v3.1 §7.3.3: assert that missing bbox coordinates

    force refusal.
    """
    mock_payload = {
        "answer": "দুর্নীতি দমন কমিশন বাজেট বরাদ্দ ৫ কোটি টাকা",
        "is_abstained": False,
        "citations": [
            {
                "doc_id": "doc_01",
                "page_number": 1,
                "span_text": "বাজেট",
                "bbox": None,
            }
        ],
    }
    validated = ValidatedQueryResponse(**mock_payload)
    assert validated.is_abstained is True
    assert validated.answer == "তথ্য নথিতে পাওয়া যায়নি (উত্তর প্রদানে বিরত থাকা হলো)"


def test_empty_citations_triggers_forced_abstention():
    """Assert that an ungrounded answer with an empty citation list triggers forced refusal."""
    mock_payload = {
        "answer": "প্রকল্পের মেয়াদ ২০২৬ সাল পর্যন্ত বৃদ্ধি করা হয়েছে।",
        "is_abstained": False,
        "citations": [],
    }
    validated = ValidatedQueryResponse(**mock_payload)
    assert validated.is_abstained is True
    assert validated.answer == "তথ্য নথিতে পাওয়া যায়নি (উত্তর প্রদানে বিরত থাকা হলো)"


def test_valid_anchored_citation_passes():
    """Assert that properly grounded answers with normalized bounding box coordinates pass intact."""
    mock_payload = {
        "answer": "খতিয়ান নং ৪২ এ মোট জমির পরিমাণ ০.২৫ একর।",
        "is_abstained": False,
        "citations": [
            {
                "doc_id": "khatian_42.pdf",
                "page_number": 1,
                "span_text": "মোট জমি ০.২৫ একর",
                "bbox": [0.12, 0.45, 0.88, 0.52],
            }
        ],
    }
    validated = ValidatedQueryResponse(**mock_payload)
    assert validated.is_abstained is False
    assert validated.answer == "খতিয়ান নং ৪২ এ মোট জমির পরিমাণ ০.২৫ একর।"
    assert len(validated.citations) == 1
