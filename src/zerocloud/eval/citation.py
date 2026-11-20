"""Citation-Forcing Pipeline and Verification Enforcement.

Implements PRD §4.5.2 & §7.3.3:
- Sentence-level citation extraction and validation
- Suppression of uncited claims (unanchored statements)
- Verifier-guided claim filtering (suppression of Unsupported claims)
- Citation precision, recall, and unsupported claim rate evaluation
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from zerocloud.eval.verifier import BaseVerifier


def extract_sentences_with_citations(text: str) -> List[Tuple[str, List[str]]]:
    """Splits text into sentences and extracts bracketed citation IDs."""
    if not text or not text.strip():
        return []

    raw_sentences = [s.strip() for s in re.split(r"[।\.\n]+", text) if s.strip()]
    results: List[Tuple[str, List[str]]] = []

    for s in raw_sentences:
        matches = re.findall(r"\[(?:ফরম\s*)?([A-Za-z0-9_\-]+)\]", s)
        clean_text = re.sub(r"\[.*?\]", "", s).strip()
        if clean_text:
            results.append((clean_text, matches))

    return results


def filter_uncited_claims(
    sentences: List[Tuple[str, List[str]]]
) -> Tuple[List[Tuple[str, List[str]]], int]:
    """Suppresses any sentence that does not contain an explicit citation."""
    kept = []
    dropped_count = 0
    for s, citations in sentences:
        if citations:
            kept.append((s, citations))
        else:
            dropped_count += 1
    return kept, dropped_count


def process_citation_forced_answer(
    raw_response: str,
    verifier: BaseVerifier,
    context_dict: Dict[str, str],
    target_doc_id: Optional[str] = None,
    tau_refuse: float = 0.50,
    strict_abstention: bool = True,
) -> Dict[str, Any]:
    """Executes full citation-forcing, verification filtering, and abstention check.

    Returns:
        Dict containing:
            - final_answer: Filtered Bengali answer string
            - is_abstained: Boolean flag indicating abstention
            - citation_precision: Fraction of cited IDs that match relevant chunks
            - citation_recall: Fraction of original sentences that were cited
            - unsupported_claim_rate: Fraction of claims flagged Unsupported
            - verified_sentences_count: Total sentences verified
    """
    if "তথ্য অপর্যাপ্ত" in raw_response:
        return {
            "final_answer": "তথ্য অপর্যাপ্ত",
            "is_abstained": True,
            "citation_precision": 1.0,
            "citation_recall": 1.0,
            "unsupported_claim_rate": 0.0,
            "verified_sentences_count": 0,
            "dropped_uncited_count": 0,
            "dropped_unsupported_count": 0,
            "min_entailment_prob": 0.0,
        }

    raw_sentences = extract_sentences_with_citations(raw_response)
    total_raw_sentences = len(raw_sentences)

    if total_raw_sentences == 0:
        return {
            "final_answer": "তথ্য অপর্যাপ্ত",
            "is_abstained": True,
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "unsupported_claim_rate": 1.0,
            "verified_sentences_count": 0,
            "dropped_uncited_count": 0,
            "dropped_unsupported_count": 0,
            "min_entailment_prob": 0.0,
        }

    # Step 1: Strip uncited claims
    cited_sentences, dropped_uncited = filter_uncited_claims(raw_sentences)

    # Step 2: Run verification on cited claims
    verification_report = verifier.verify_answer(cited_sentences, context_dict)

    # Step 3: Suppress Unsupported claims (entailment_prob < tau_refuse or label == "Unsupported")
    kept_sentences: List[str] = []
    dropped_unsupported = 0
    all_cited_ids: List[str] = []

    for item in verification_report.sentences:
        all_cited_ids.extend(item.cited_chunk_ids)
        if item.entailment_prob >= tau_refuse and item.label != "Unsupported":
            # Re-attach citation
            cits = "".join([f"[{cid}]" for cid in item.cited_chunk_ids])
            kept_sentences.append(f"{item.sentence} {cits}".strip())
        else:
            dropped_unsupported += 1

    # Citation metrics
    citation_recall = len(cited_sentences) / max(1, total_raw_sentences)

    # Valid citations: cited ID exists in context_dict and (if target_doc_id provided) matches target
    valid_citations = 0
    for cid in all_cited_ids:
        if cid in context_dict:
            if target_doc_id is None or str(target_doc_id) in cid or cid == str(target_doc_id):
                valid_citations += 1

    citation_precision = valid_citations / max(1, len(all_cited_ids)) if all_cited_ids else 0.0
    unsupported_rate = dropped_unsupported / max(1, len(cited_sentences)) if cited_sentences else 0.0

    # Decision on final answer
    if strict_abstention:
        should_refuse = not kept_sentences or verification_report.min_entailment_prob < tau_refuse
    else:
        should_refuse = not kept_sentences

    if should_refuse:
        final_answer = "তথ্য অপর্যাপ্ত"
        is_abstained = True
    else:
        final_answer = "। ".join(kept_sentences) + "।"
        is_abstained = False

    return {
        "final_answer": final_answer,
        "is_abstained": is_abstained,
        "citation_precision": round(citation_precision, 4),
        "citation_recall": round(citation_recall, 4),
        "unsupported_claim_rate": round(unsupported_rate, 4),
        "verified_sentences_count": len(verification_report.sentences),
        "dropped_uncited_count": dropped_uncited,
        "dropped_unsupported_count": dropped_unsupported,
        "min_entailment_prob": verification_report.min_entailment_prob,
    }
