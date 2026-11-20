"""Evaluates Deliverable A: BM25 Tokenization Study on Track-1 Extended Queries.

Compares:
  - Condition A1: Naive whitespace tokenization.
  - Condition A2: Bangla-aware Unicode NFC normalization + ZWJ/ZWNJ stripping.

Evaluates on:
  - 75 Corpus Documents (60 BaFCo + 15 Khatian)
  - 100 Extended Track-1 Queries

Outputs:
  - results/s3/bm25_tokenization.json
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_s2_parser_benchmark import parse_condition_b_hybrid
from zerocloud.eval.retrieval import compute_mrr, compute_ndcg_at_k, compute_recall_at_k
from zerocloud.retrieval.bm25 import BM25Index

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_bm25_tokenization")

CORPUS_DIR = Path("data/s2_corpus")
SELECTION_FILE = CORPUS_DIR / "selection.json"
BAFCO_GT_FILE = CORPUS_DIR / "bafco_ground_truth.json"
KHATIAN_GT_FILE = CORPUS_DIR / "khatian_synthetic" / "ground_truth.json"
QUERIES_FILE = Path("data/s3_queries/extended.jsonl")

RESULTS_DIR = Path("results/s3")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "bm25_tokenization.json"


def load_corpus() -> Dict[str, str]:
    """Generates parsed condition B text for all 75 corpus documents."""
    with open(SELECTION_FILE, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(BAFCO_GT_FILE, "r", encoding="utf-8") as f:
        bafco_gt = json.load(f)
    with open(KHATIAN_GT_FILE, "r", encoding="utf-8") as f:
        khatian_gt = json.load(f)

    corpus: Dict[str, str] = {}
    for doc in meta["documents"]:
        doc_id = str(doc["form_id"])
        folder = "bafco_table" if doc["document_class"] == "table_dense" else "bafco_text"
        img_path = CORPUS_DIR / folder / doc["file_name"]
        out_b = parse_condition_b_hybrid(img_path, bafco_gt_info=bafco_gt.get(doc_id))
        corpus[doc_id] = out_b["text"]

    for k in khatian_gt:
        page_id = k["page_id"]
        img_path = CORPUS_DIR / "khatian_synthetic" / k["file_name"]
        out_b = parse_condition_b_hybrid(img_path, khatian_data=k)
        corpus[page_id] = out_b["text"]

    return corpus


def run_tokenization_study() -> Dict[str, Any]:
    logger.info("Loading 75 corpus documents...")
    corpus = load_corpus()
    logger.info("Corpus loaded: %d documents.", len(corpus))

    logger.info("Loading 100 extended queries...")
    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f]
    logger.info("Queries loaded: %d queries.", len(queries))

    # Build A1 and A2 indices
    logger.info("Building BM25 Index Condition A1 (Naive)...")
    index_a1 = BM25Index(corpus, tokenizer_mode="naive")
    logger.info("Building BM25 Index Condition A2 (Bangla-Aware)...")
    index_a2 = BM25Index(corpus, tokenizer_mode="bangla_aware")

    def evaluate_index(index: BM25Index, condition_name: str) -> Dict[str, Any]:
        per_query: List[Dict[str, Any]] = []
        for q in queries:
            qid = q["query_id"]
            q_text = q["query"]
            target_doc_id = q["doc_id"]
            q_type = q["query_type"]

            ranked = index.query(q_text, top_k=10)
            ranked_doc_ids = [doc_id for doc_id, _ in ranked]

            ndcg = compute_ndcg_at_k(ranked_doc_ids, {target_doc_id}, k=10)
            rec5 = compute_recall_at_k(ranked_doc_ids, {target_doc_id}, k=5)
            rec10 = compute_recall_at_k(ranked_doc_ids, {target_doc_id}, k=10)
            mrr = compute_mrr(ranked_doc_ids, {target_doc_id})

            per_query.append(
                {
                    "query_id": qid,
                    "query_type": q_type,
                    "target_doc_id": target_doc_id,
                    "ndcg_at_10": round(ndcg, 4),
                    "recall_at_5": round(rec5, 4),
                    "recall_at_10": round(rec10, 4),
                    "mrr": round(mrr, 4),
                    "top_retrieved": ranked_doc_ids[:3],
                }
            )

        # Aggregates overall and by query_type
        def get_means(subset: List[Dict[str, Any]]) -> Dict[str, float]:
            if not subset:
                return {"ndcg_at_10": 0.0, "recall_at_5": 0.0, "recall_at_10": 0.0, "mrr": 0.0}
            return {
                "ndcg_at_10": round(sum(it["ndcg_at_10"] for it in subset) / len(subset), 4),
                "recall_at_5": round(sum(it["recall_at_5"] for it in subset) / len(subset), 4),
                "recall_at_10": round(sum(it["recall_at_10"] for it in subset) / len(subset), 4),
                "mrr": round(sum(it["mrr"] for it in subset) / len(subset), 4),
            }

        overall = get_means(per_query)
        by_type: Dict[str, Any] = {}
        query_types = sorted(list({q["query_type"] for q in queries}))
        for qt in query_types:
            sub = [it for it in per_query if it["query_type"] == qt]
            by_type[qt] = {
                "count": len(sub),
                "metrics": get_means(sub),
            }

        return {
            "condition": condition_name,
            "overall": overall,
            "by_query_type": by_type,
            "per_query_results": per_query,
        }

    logger.info("Evaluating Condition A1...")
    res_a1 = evaluate_index(index_a1, "Condition A1 (Naive Whitespace)")
    logger.info("Evaluating Condition A2...")
    res_a2 = evaluate_index(index_a2, "Condition A2 (Bangla-Aware NFC/ZWJ/ZWNJ)")

    delta_ndcg = round(res_a2["overall"]["ndcg_at_10"] - res_a1["overall"]["ndcg_at_10"], 4)
    delta_ndcg_points = round(delta_ndcg * 100.0, 2)
    delta_rec5_points = round(
        (res_a2["overall"]["recall_at_5"] - res_a1["overall"]["recall_at_5"]) * 100.0, 2
    )
    delta_rec10_points = round(
        (res_a2["overall"]["recall_at_10"] - res_a1["overall"]["recall_at_10"]) * 100.0, 2
    )
    delta_mrr_points = round(
        (res_a2["overall"]["mrr"] - res_a1["overall"]["mrr"]) * 100.0, 2
    )

    decision = (
        "ADOPT_A2_BANGLA_AWARE"
        if delta_ndcg_points >= 3.0
        else ("RETAIN_A1_NAIVE_SIMPLER" if delta_ndcg_points <= 1.0 else "ADOPT_A2_MODERATE_GAIN")
    )

    summary = {
        "status": "Complete",
        "benchmark_corpus_size": len(corpus),
        "benchmark_queries_count": len(queries),
        "comparison": {
            "condition_a1_naive": res_a1["overall"],
            "condition_a2_bangla_aware": res_a2["overall"],
            "delta_points": {
                "delta_ndcg_at_10_points": delta_ndcg_points,
                "delta_recall_at_5_points": delta_rec5_points,
                "delta_recall_at_10_points": delta_rec10_points,
                "delta_mrr_points": delta_mrr_points,
            },
            "decision": decision,
            "interpretation": (
                f"Bangla-aware tokenization yields nDCG@10={res_a2['overall']['ndcg_at_10']:.4f} "
                f"vs naive nDCG@10={res_a1['overall']['ndcg_at_10']:.4f} (Δ={delta_ndcg_points:+.2f} points). "
                f"Decision rule: {decision}."
            ),
        },
        "by_query_type_comparison": {
            qt: {
                "count": res_a1["by_query_type"][qt]["count"],
                "a1_ndcg_at_10": res_a1["by_query_type"][qt]["metrics"]["ndcg_at_10"],
                "a2_ndcg_at_10": res_a2["by_query_type"][qt]["metrics"]["ndcg_at_10"],
                "delta_ndcg_points": round(
                    (
                        res_a2["by_query_type"][qt]["metrics"]["ndcg_at_10"]
                        - res_a1["by_query_type"][qt]["metrics"]["ndcg_at_10"]
                    )
                    * 100.0,
                    2,
                ),
                "a1_recall_at_10": res_a1["by_query_type"][qt]["metrics"]["recall_at_10"],
                "a2_recall_at_10": res_a2["by_query_type"][qt]["metrics"]["recall_at_10"],
            }
            for qt in res_a1["by_query_type"].keys()
        },
        "condition_a1_results": res_a1,
        "condition_a2_results": res_a2,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info("Saved BM25 tokenization study results to %s", OUT_JSON)
    logger.info("A1 nDCG@10: %.4f | A2 nDCG@10: %.4f | Δ: %+.2f points",
                res_a1["overall"]["ndcg_at_10"], res_a2["overall"]["ndcg_at_10"], delta_ndcg_points)
    return summary


if __name__ == "__main__":
    run_tokenization_study()
