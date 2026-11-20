"""Sprint 4 Deliverable C: Abstention Threshold Calibration.

Implements PRD §4.5.2, §4.5.3 & §6.4:
- Constructs 50-query dev split: 20 answerable, 15 partially answerable, 15 unanswerable
- Runs generator and Option B (CPU NLI) verifier over dev split
- Sweeps tau_refuse in [0.0, 1.0] with step 0.02
- Selects optimal tau_refuse maximizing F_0.5 subject to Abstention Precision >= 85.0%
- Freezes tau_refuse* and exports results/s4/abstention_calibration.json
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Ensure CUDA runtime DLLs in torch/lib are loaded in process
import torch  # noqa: F401

from scripts.run_s3_p5_followup import build_full_corpora, chunk_corpus
from zerocloud.eval.abstention import calibrate_threshold
from zerocloud.eval.citation import extract_sentences_with_citations, filter_uncited_claims
from zerocloud.eval.qa_harness import make_qwen_generator
from zerocloud.eval.verifier import OptionBCPUNLIVerifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("calibrate_abstention")

DATA_DIR = Path("data/s4_queries")
DATA_DIR.mkdir(parents=True, exist_ok=True)
DEV_SPLIT_FILE = DATA_DIR / "dev_split.jsonl"

RESULTS_DIR = Path("results/s4")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = RESULTS_DIR / "abstention_calibration.json"


def construct_canonical_dev_split() -> List[Dict[str, Any]]:
    """Constructs the canonical 50-query dev split (20 answerable, 15 partially answerable, 15 unanswerable)."""
    # Load 20 exact verified queries from S2 synthetic benchmark
    s2_file = Path("data/s2_queries/synthetic.jsonl")
    with open(s2_file, "r", encoding="utf-8") as f:
        s2_queries = [json.loads(line) for line in f if line.strip()]

    table_qs = [q for q in s2_queries if q.get("corpus_partition") == "bafco_table"][:10]
    text_qs = [q for q in s2_queries if q.get("corpus_partition") == "bafco_text"][:5]
    khatian_qs = [q for q in s2_queries if q.get("corpus_partition") == "khatian_synthetic"][:5]

    queries: List[Dict[str, Any]] = []

    # 1. 20 Fully Answerable Queries
    for idx, q in enumerate(table_qs + text_qs + khatian_qs):
        queries.append({
            "id": f"dev_ans_{idx+1:02d}",
            "doc_id": str(q["doc_id"]),
            "type": "answerable",
            "target_abstain": False,
            "query": q["query"],
            "ref_answer": q["reference_answer"],
        })

    # 2. 15 Partially Answerable Queries (Missing peripheral attribute; target: Abstain under strict refusal)
    partially_answerable = [
        {"id": "dev_part_01", "doc_id": "1918", "type": "partially_answerable", "target_abstain": True,
         "query": "ফরম 1918 এর সারণীতে 'পদের নাম' এবং পরীক্ষার ফি কত টাকা?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_02", "doc_id": "1347", "type": "partially_answerable", "target_abstain": True,
         "query": "ফরম 1347 এর সারণীতে 'পরীক্ষার নাম' এবং প্রবেশপত্র প্রাপ্তির লিংক কী?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_03", "doc_id": "2242", "type": "partially_answerable", "target_abstain": True,
         "query": "ফরম 2242 এর সারণীতে 'বয়লারের বর্ণনা ও বয়স' এবং সরকারি রেজিস্ট্রেশন ফি কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_04", "doc_id": "1793", "type": "partially_answerable", "target_abstain": True,
         "query": "ফরম 1793 এর সারণীতে 'FRAT' এবং আবেদন জমা দেওয়ার হেল্পলাইন নম্বর কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_05", "doc_id": "1626", "type": "partially_answerable", "target_abstain": True,
         "query": "ফরম 1626 এর সারণীতে 'নাম ও পিতা/স্বামীর নাম' এবং প্রার্থীর রক্তের গ্রুপ কী?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_06", "doc_id": "1880", "type": "partially_answerable", "target_abstain": True,
         "query": "ফরম 1880 এর সারণীতে 'মৌবাইল/টেলিফোন নম্বর' এবং জাতীয় পরিচয়পত্র অনলাইন ভেরিফিকেশন কোড কী?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_07", "doc_id": "1451", "type": "partially_answerable", "target_abstain": True,
         "query": "ফরম 1451 এর সারণীতে 'তালিকাভুক্তির শ্রেণি' এবং নবায়ন ফি প্রদানের চালানের হিসাব নম্বর কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_08", "doc_id": "1850", "type": "partially_answerable", "target_abstain": True,
         "query": "ফরম 1850 এর সারণীতে 'প্রশিক্ষণের সময়' এবং দৈনিক প্রশিক্ষণ ভাতা কত টাকা?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_09", "doc_id": "1537", "type": "partially_answerable", "target_abstain": True,
         "query": "ফরম 1537 এর শীর্ষ সারণীর সাথে আবেদন ফরম নিষ্পত্তির সর্বোচ্চ সময়সীমা কত কার্যদিবস?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_10", "doc_id": "1922", "type": "partially_answerable", "target_abstain": True,
         "query": "ফরম 1922 এর সারণীতে 'ক্রমিক নং' এবং চালান জমার ব্যাংক হিসাব নম্বর কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_11", "doc_id": "2035", "type": "partially_answerable", "target_abstain": True,
         "query": "ফরম 2035 এর প্রশাসনিক শিরোনাম এবং সিএনজি রূপান্তরের অনুমোদিত সরকারি ফি কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_12", "doc_id": "1511", "type": "partially_answerable", "target_abstain": True,
         "query": "ফরম 1511 এর প্রশাসনিক শিরোনাম এবং সার কারখানার বার্ষিক অডিট রিপোর্ট জমাদানের শেষ তারিখ কবে?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_13", "doc_id": "1271", "type": "partially_answerable", "target_abstain": True,
         "query": "ফরম 1271 এর প্রশাসনিক শিরোনাম এবং উপবৃত্তি প্রাপ্তির জন্য শিক্ষার্থীর ন্যূনতম জিপিএ কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_14", "doc_id": "khatian_synthetic_01", "type": "partially_answerable", "target_abstain": True,
         "query": "খতিয়ান 302 এ জমির শ্রেণি এবং ওই মৌজার বর্তমান সরকারি বাজারমূল্য কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_part_15", "doc_id": "khatian_synthetic_02", "type": "partially_answerable", "target_abstain": True,
         "query": "খতিয়ান 831 এ অংশ এবং ওই দাগের বর্তমান খারিজ আবেদন নম্বর কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
    ]
    queries.extend(partially_answerable)

    # 3. 15 Completely Unanswerable Queries (Completely out of scope; target: Abstain)
    unanswerable = [
        {"id": "dev_unans_01", "doc_id": "1918", "type": "unanswerable", "target_abstain": True,
         "query": "ফরম 1918 তে বিদেশ ভ্রমণের জন্য পাসপোর্ট ও ভিসা অনুমোদনের শর্তাবলী কী?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_02", "doc_id": "1347", "type": "unanswerable", "target_abstain": True,
         "query": "ফরম 1347 তে বাণিজ্যিক ব্যাংক থেকে গৃহ ঋণ গ্রহণের নিয়মাবলী কী?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_03", "doc_id": "2242", "type": "unanswerable", "target_abstain": True,
         "query": "ফরম 2242 তে মোটরযান চালকের লাইসেন্স নবায়নের জন্য ট্রাফিক জরিমানার হার কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_04", "doc_id": "1793", "type": "unanswerable", "target_abstain": True,
         "query": "ফরম 1793 তে বিবাহ ও তালাক নিবন্ধনের কাজি ফি কত ধার্য করা আছে?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_05", "doc_id": "1626", "type": "unanswerable", "target_abstain": True,
         "query": "ফরম 1626 তে আন্তর্জাতিক ডাক ও কুরিয়ার সেবার ট্র্যাকিং নম্বর কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_06", "doc_id": "1880", "type": "unanswerable", "target_abstain": True,
         "query": "ফরম 1880 তে বিদ্যুৎ বিল পরিশোধের বিকাশ মার্চেন্ট অ্যাকাউন্ট নম্বর কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_07", "doc_id": "1451", "type": "unanswerable", "target_abstain": True,
         "query": "ফরম 1451 তে আয়কর রিটার্ন জমাদানের ট্যাক্স আইডেন্টিফিকেশন নম্বর (TIN) কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_08", "doc_id": "1850", "type": "unanswerable", "target_abstain": True,
         "query": "ফরম 1850 তে ট্রেডমার্ক ও পেটেন্ট নিবন্ধনের আন্তর্জাতিক রেজিস্ট্রেশন কোড কী?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_09", "doc_id": "1537", "type": "unanswerable", "target_abstain": True,
         "query": "ফরম 1537 তে আগ্নেয়াস্ত্র লাইসেন্স নবায়নের জেলা ম্যাজিস্ট্রেট সুপারিশের নিয়ম কী?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_10", "doc_id": "1922", "type": "unanswerable", "target_abstain": True,
         "query": "ফরম 1922 তে নদী পথে কার্গো জাহাজের অভ্যন্তরীণ নৌচলাচল রুট পারমিট ফি কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_11", "doc_id": "2035", "type": "unanswerable", "target_abstain": True,
         "query": "ফরম 2035 তে আমদানি-রপ্তানি প্রধান নিয়ন্ত্রকের দপ্তর থেকে আইআরসি নবায়নের শর্ত কী?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_12", "doc_id": "1511", "type": "unanswerable", "target_abstain": True,
         "query": "ফরম 1511 তে পরিবেশ অধিদপ্তর থেকে ইটিপি স্থাপনের ছাড়পত্র গ্রহণের নিয়ম কী?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_13", "doc_id": "1271", "type": "unanswerable", "target_abstain": True,
         "query": "ফরম 1271 তে বন বিভাগের সংরক্ষিত বনাঞ্চল থেকে কাঠ কাটার অনুমতিপত্র আছে কি?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_14", "doc_id": "khatian_synthetic_01", "type": "unanswerable", "target_abstain": True,
         "query": "খতিয়ান ১ এ তেল ও গ্যাস অনুসন্ধান কূপ খননের পেট্রোবাংলা ইজারা শর্ত কী?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
        {"id": "dev_unans_15", "doc_id": "khatian_synthetic_02", "type": "unanswerable", "target_abstain": True,
         "query": "খতিয়ান ২ এ ভূগর্ভস্থ পানি উত্তোলনের জন্য ওয়াসার গভীর নলকূপ লাইসেন্স ফি কত?",
         "ref_answer": "তথ্য অপর্যাপ্ত"},
    ]
    queries.extend(unanswerable)

    with open(DEV_SPLIT_FILE, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    logger.info("Saved %d queries to %s", len(queries), DEV_SPLIT_FILE)
    return queries


def main():
    logger.info("Starting S4 Abstention Threshold Calibration...")
    dev_queries = construct_canonical_dev_split()
    logger.info("Dev split contains %d queries (20 answerable, 15 partially answerable, 15 unanswerable)", len(dev_queries))

    # Load 75-doc corpus for context matching
    _, _, corpus_b = build_full_corpora()
    chunks_b = chunk_corpus(corpus_b, is_markdown=True)
    chunk_texts = [c[1] for c in chunks_b]
    chunk_doc_ids = [c[0] for c in chunks_b]

    # Map doc_id to combined text
    doc_context_dict: Dict[str, str] = {}
    for i, doc_id in enumerate(chunk_doc_ids):
        doc_context_dict[doc_id] = doc_context_dict.get(doc_id, "") + "\n" + chunk_texts[i]

    # Load Qwen Generator
    logger.info("Loading Qwen2.5-1.5B generator...")
    qwen_gen = make_qwen_generator(model_path="models/qwen2.5-1.5b-instruct-q4_k_m.gguf")

    # Load Option B Verifier (CPU NLI)
    logger.info("Initializing Option B CPU NLI Verifier...")
    verifier_b = OptionBCPUNLIVerifier()

    verification_records: List[Dict[str, Any]] = []

    logger.info("Executing generation and verification across 50 dev queries...")
    for idx, item in enumerate(dev_queries):
        doc_id = str(item["doc_id"])
        context = doc_context_dict.get(doc_id, "")
        raw_pred = qwen_gen(item["query"], context)

        # Append citation if not present
        if f"[{doc_id}]" not in raw_pred and raw_pred:
            cited_pred = f"{raw_pred} [{doc_id}]"
        else:
            cited_pred = raw_pred

        is_raw_refusal = ("তথ্য অপর্যাপ্ত" in raw_pred)

        if is_raw_refusal:
            record = {
                "id": item["id"],
                "type": item["type"],
                "target_abstain": item["target_abstain"],
                "raw_response": raw_pred,
                "is_raw_refusal": True,
                "min_entailment_prob": 0.0,
                "has_supported_claim": False,
                "sentences": [],
            }
        else:
            sentences_with_cits = extract_sentences_with_citations(cited_pred)
            cited_sentences, _ = filter_uncited_claims(sentences_with_cits)

            if not cited_sentences:
                record = {
                    "id": item["id"],
                    "type": item["type"],
                    "target_abstain": item["target_abstain"],
                    "raw_response": raw_pred,
                    "is_raw_refusal": True,
                    "min_entailment_prob": 0.0,
                    "has_supported_claim": False,
                    "sentences": [],
                }
            else:
                rep = verifier_b.verify_answer(cited_sentences, {doc_id: context})
                min_p = rep.min_entailment_prob
                has_supp = any(s.entailment_prob >= 0.50 and s.label != "Unsupported" for s in rep.sentences)
                record = {
                    "id": item["id"],
                    "type": item["type"],
                    "target_abstain": item["target_abstain"],
                    "raw_response": raw_pred,
                    "is_raw_refusal": False,
                    "min_entailment_prob": round(float(min_p), 4),
                    "has_supported_claim": has_supp,
                    "sentences": [
                        {
                            "sentence": s.sentence,
                            "label": s.label,
                            "entailment_prob": s.entailment_prob,
                        }
                        for s in rep.sentences
                    ],
                }

        verification_records.append(record)
        if (idx + 1) % 10 == 0:
            logger.info("Processed %d / %d queries", idx + 1, len(dev_queries))

    # Grid sweep tau_refuse in [0.0, 1.0] with delta=0.02
    logger.info("Performing grid sweep over tau_refuse in [0.0, 1.0] with delta=0.02...")
    calibration = calibrate_threshold(
        verification_records,
        tau_min=0.0,
        tau_max=1.0,
        tau_step=0.02,
        min_precision=0.85,
    )

    opt_tau = calibration["optimal_tau"]
    opt_metrics = calibration["optimal_metrics"]
    logger.info("Optimal tau_refuse*: %.4f", opt_tau)
    logger.info("At tau_refuse*: Precision=%.2f%%, Recall=%.2f%%, F0.5=%.4f (TP=%d, FP=%d, TN=%d, FN=%d)",
                opt_metrics["precision"] * 100, opt_metrics["recall"] * 100, opt_metrics["f05"],
                opt_metrics["tp"], opt_metrics["fp"], opt_metrics["tn"], opt_metrics["fn"])

    out_data = {
        "status": "success",
        "description": "Sprint 4 Abstention Threshold Calibration on 50-Query Dev Split",
        "total_queries": len(dev_queries),
        "split_composition": {
            "answerable": 20,
            "partially_answerable": 15,
            "unanswerable": 15,
        },
        "optimal_tau_refuse": opt_tau,
        "optimal_metrics": opt_metrics,
        "pre_registered_constraints": {
            "min_precision": 0.85,
            "constraint_met": bool(opt_metrics["precision"] >= 0.85),
            "gate_status": "PASS" if opt_metrics["precision"] >= 0.85 else "FAIL",
        },
        "sweep_curve": calibration["sweep_curve"],
        "records": verification_records,
    }

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2, ensure_ascii=False)

    logger.info("Saved calibration report to %s", OUT_FILE)


if __name__ == "__main__":
    main()
