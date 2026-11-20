"""Complete S3 Retrieval Benchmark Suite.

Benchmarks:
  - BM25 Baseline (Condition A1 Naive)
  - 4 Dense Embedder Candidates:
      1. intfloat/multilingual-e5-small (118M params, FP16)
      2. intfloat/multilingual-e5-base (278M params, FP16) [Open substitute for gated Gemma-300M]
      3. BAAI/bge-m3 (567M params, FP16) [Quality ceiling reference]
      4. nomic-ai/nomic-embed-text-v1.5 (137M params, FP16) [English negative control]
  - Hybrid Fusion Variants:
      1. RRF (k=60)
      2. RRF (k=20)
      3. Weighted Linear Fusion (alpha=0.5)
  - Empirical Hypothesis H3 Test (Within 5% of BGE-M3, >= +3 nDCG points on code-mixed)
  - Co-residency Headroom with Qwen2.5-1.5B (1,742.39 MB measured)

Outputs:
  - results/s3/embedder_comparison.json
  - results/s3/fusion_comparison.json
  - results/s3/full_benchmark.json
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_s2_parser_benchmark import parse_condition_b_hybrid
from zerocloud.eval.retrieval import compute_mrr, compute_ndcg_at_k, compute_recall_at_k
from zerocloud.retrieval.bm25 import BM25Index
from zerocloud.retrieval.embedder import (
    BaseDenseEmbedder,
    BGEM3FP16Embedder,
    MultilingualE5Embedder,
    NomicEmbedder,
    build_dense_index,
)
from zerocloud.retrieval.fusion import reciprocal_rank_fusion, weighted_linear_fusion

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_s3_retrieval_benchmark")

CORPUS_DIR = Path("data/s2_corpus")
SELECTION_FILE = CORPUS_DIR / "selection.json"
BAFCO_GT_FILE = CORPUS_DIR / "bafco_ground_truth.json"
KHATIAN_GT_FILE = CORPUS_DIR / "khatian_synthetic" / "ground_truth.json"
QUERIES_FILE = Path("data/s3_queries/extended.jsonl")

RESULTS_DIR = Path("results/s3")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_EMBEDDERS = RESULTS_DIR / "embedder_comparison.json"
OUT_FUSION = RESULTS_DIR / "fusion_comparison.json"
OUT_FULL = RESULTS_DIR / "full_benchmark.json"

QWEN_MEASURED_PEAK_VRAM_MB = 1742.39
DWM_BASELINE_VRAM_MB = 346.61
DEVICE_CAPACITY_VRAM_MB = 4096.0


def load_corpus() -> Dict[str, str]:
    """Generates parsed condition B text for all 75 corpus documents."""
    logger.info("Loading 75 corpus documents (60 BaFCo + 15 Khatian)...")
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

    logger.info("Loaded %d corpus documents.", len(corpus))
    return corpus


def evaluate_ranked_results(
    queries: List[Dict[str, Any]],
    ranked_dict: Dict[str, List[Tuple[str, float]]],
) -> Dict[str, Any]:
    """Computes nDCG@10, Recall@5, Recall@10, MRR overall and by query type."""
    per_query = []
    for q in queries:
        qid = q["query_id"]
        target = q["doc_id"]
        q_type = q["query_type"]

        ranking = ranked_dict[qid]
        retrieved_ids = [doc_id for doc_id, _ in ranking[:10]]

        ndcg = compute_ndcg_at_k(retrieved_ids, {target}, k=10)
        rec5 = compute_recall_at_k(retrieved_ids, {target}, k=5)
        rec10 = compute_recall_at_k(retrieved_ids, {target}, k=10)
        mrr = compute_mrr(retrieved_ids, {target})

        per_query.append(
            {
                "query_id": qid,
                "query_type": q_type,
                "target_doc_id": target,
                "ndcg_at_10": round(ndcg, 4),
                "recall_at_5": round(rec5, 4),
                "recall_at_10": round(rec10, 4),
                "mrr": round(mrr, 4),
            }
        )

    def aggregate(subset: List[Dict[str, Any]]) -> Dict[str, float]:
        if not subset:
            return {"ndcg_at_10": 0.0, "recall_at_5": 0.0, "recall_at_10": 0.0, "mrr": 0.0}
        n = len(subset)
        return {
            "ndcg_at_10": round(sum(it["ndcg_at_10"] for it in subset) / n, 4),
            "recall_at_5": round(sum(it["recall_at_5"] for it in subset) / n, 4),
            "recall_at_10": round(sum(it["recall_at_10"] for it in subset) / n, 4),
            "mrr": round(sum(it["mrr"] for it in subset) / n, 4),
        }

    overall = aggregate(per_query)
    by_type: Dict[str, Any] = {}
    all_types = sorted(list(set(q["query_type"] for q in queries)))
    for t in all_types:
        sub = [it for it in per_query if it["query_type"] == t]
        by_type[t] = {
            "count": len(sub),
            "metrics": aggregate(sub),
        }

    return {
        "overall": overall,
        "by_query_type": by_type,
        "per_query": per_query,
    }


def main():
    corpus = load_corpus()

    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f]
    logger.info("Loaded %d extended queries.", len(queries))

    query_texts = [q["query"] for q in queries]
    query_ids = [q["query_id"] for q in queries]

    # 1. BM25 Baseline (Condition A1 Naive)
    logger.info("Evaluating BM25 Baseline (Condition A1 Naive)...")
    bm25_index = BM25Index(corpus, tokenizer_mode="naive")
    bm25_rankings: Dict[str, List[Tuple[str, float]]] = {}
    t0_bm25 = time.perf_counter()
    for qid, qtext in zip(query_ids, query_texts):
        bm25_rankings[qid] = bm25_index.query(qtext, top_k=75)
    bm25_latency_ms = ((time.perf_counter() - t0_bm25) / len(queries)) * 1000.0

    bm25_eval = evaluate_ranked_results(queries, bm25_rankings)
    logger.info(
        "BM25 Baseline: nDCG@10=%.4f, Recall@5=%.4f, Recall@10=%.4f, MRR=%.4f (%.2f ms/q)",
        bm25_eval["overall"]["ndcg_at_10"],
        bm25_eval["overall"]["recall_at_5"],
        bm25_eval["overall"]["recall_at_10"],
        bm25_eval["overall"]["mrr"],
        bm25_latency_ms,
    )

    # 2. Dense Embedders Benchmark
    embedder_configs: List[Dict[str, Any]] = [
        {
            "name": "multilingual-e5-small",
            "model_id": "intfloat/multilingual-e5-small",
            "class": MultilingualE5Embedder,
            "params_m": 118,
            "role": "Default Co-Resident Embedder",
        },
        {
            "name": "multilingual-e5-base",
            "model_id": "intfloat/multilingual-e5-base",
            "class": MultilingualE5Embedder,
            "params_m": 278,
            "role": "Mid-tier Multilingual Candidate (Open substitute for gated Gemma-300M)",
        },
        {
            "name": "bge-m3-fp16",
            "model_id": "BAAI/bge-m3",
            "class": BGEM3FP16Embedder,
            "params_m": 567,
            "role": "Quality Ceiling Reference",
        },
        {
            "name": "nomic-embed-text-v1.5",
            "model_id": "nomic-ai/nomic-embed-text-v1.5",
            "class": NomicEmbedder,
            "params_m": 137,
            "role": "Negative Control (English-centric)",
        },
    ]

    embedder_results: Dict[str, Any] = {}
    dense_rankings_all: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}

    for cfg in embedder_configs:
        name = cfg["name"]
        model_id = cfg["model_id"]
        embedder_cls = cfg["class"]

        logger.info("--- Evaluating Dense Embedder: %s (%s) ---", name, model_id)
        embedder: BaseDenseEmbedder = embedder_cls(model_id=model_id, device="cuda")
        embedder.load()
        vram_stats = embedder.get_vram_stats()
        logger.info(
            "Loaded %s: VRAM delta = %.2f MB, initial peak = %.2f MB",
            name,
            vram_stats["load_vram_delta_mb"],
            vram_stats["peak_vram_mb"],
        )

        CACHE_EMB_DIR = Path("data/s3_cache/embeddings")
        CACHE_EMB_DIR.mkdir(parents=True, exist_ok=True)
        cache_file = CACHE_EMB_DIR / f"{name}.npz"

        if cache_file.exists():
            logger.info("Loading cached embeddings from %s...", cache_file)
            cached_data = np.load(cache_file)
            doc_embeddings = cached_data["doc_embeddings"]
            q_embeddings = cached_data["q_embeddings"]
            build_time_s = float(cached_data.get("build_time_s", 0.0))
            q_encode_time_s = float(cached_data.get("q_encode_time_s", 0.0))
            peak_vram_mb = float(cached_data.get("peak_vram_mb", vram_stats["peak_vram_mb"]))
            from zerocloud.retrieval.embedder import DenseRetrievalIndex
            dense_idx = DenseRetrievalIndex(list(corpus.keys()), doc_embeddings)
        else:
            dense_idx, build_time_s, peak_vram_mb = build_dense_index(embedder, corpus)
            logger.info(
                "Built dense index for %s in %.2fs (Peak VRAM: %.2f MB)",
                name,
                build_time_s,
                peak_vram_mb,
            )

            # Encode queries and query index
            t0_q = time.perf_counter()
            q_embeddings = embedder.encode_queries(query_texts)
            q_encode_time_s = time.perf_counter() - t0_q

            np.savez_compressed(
                cache_file,
                doc_embeddings=dense_idx.doc_embeddings,
                q_embeddings=q_embeddings,
                build_time_s=build_time_s,
                q_encode_time_s=q_encode_time_s,
                peak_vram_mb=peak_vram_mb,
            )

        rankings: Dict[str, List[Tuple[str, float]]] = {}
        t0_search = time.perf_counter()
        for i, qid in enumerate(query_ids):
            rankings[qid] = dense_idx.query_all_ranked(q_embeddings[i])
        search_time_s = time.perf_counter() - t0_search

        total_latency_ms = ((q_encode_time_s + search_time_s) / len(queries)) * 1000.0
        dense_rankings_all[name] = rankings

        eval_res = evaluate_ranked_results(queries, rankings)

        # Co-residency calculation
        total_with_qwen = peak_vram_mb + QWEN_MEASURED_PEAK_VRAM_MB
        headroom_mb = DEVICE_CAPACITY_VRAM_MB - total_with_qwen
        co_resident_viable = total_with_qwen <= DEVICE_CAPACITY_VRAM_MB

        embedder_results[name] = {
            "name": name,
            "model_id": model_id,
            "params_m": cfg["params_m"],
            "role": cfg["role"],
            "vram_delta_mb": vram_stats["load_vram_delta_mb"],
            "peak_vram_mb": round(peak_vram_mb, 2),
            "co_residency_total_vram_mb": round(total_with_qwen, 2),
            "co_residency_headroom_mb": round(headroom_mb, 2),
            "co_residency_viable": co_resident_viable,
            "index_build_time_seconds": round(build_time_s, 2),
            "latency_ms_per_query": round(total_latency_ms, 2),
            "overall": eval_res["overall"],
            "by_query_type": eval_res["by_query_type"],
        }

        logger.info(
            "%s: nDCG@10=%.4f, Recall@5=%.4f, Recall@10=%.4f, MRR=%.4f | VRAM=%.2f MB, Headroom=%.2f MB (P4 Viable: %s)",
            name,
            eval_res["overall"]["ndcg_at_10"],
            eval_res["overall"]["recall_at_5"],
            eval_res["overall"]["recall_at_10"],
            eval_res["overall"]["mrr"],
            peak_vram_mb,
            headroom_mb,
            co_resident_viable,
        )

        embedder.unload()

    # 3. Fusion Architecture Evaluation (RRF & Weighted)
    logger.info("=== Evaluating Hybrid Fusion Variants ===")
    fusion_results: Dict[str, Any] = {}

    fusion_embedders = ["multilingual-e5-small", "multilingual-e5-base", "bge-m3-fp16"]

    for emb_name in fusion_embedders:
        emb_rankings = dense_rankings_all[emb_name]

        # RRF k=60
        rrf_k60_rankings: Dict[str, List[Tuple[str, float]]] = {}
        for qid in query_ids:
            rrf_k60_rankings[qid] = reciprocal_rank_fusion(
                [emb_rankings[qid], bm25_rankings[qid]], k=60
            )
        eval_rrf_k60 = evaluate_ranked_results(queries, rrf_k60_rankings)

        # RRF k=20
        rrf_k20_rankings: Dict[str, List[Tuple[str, float]]] = {}
        for qid in query_ids:
            rrf_k20_rankings[qid] = reciprocal_rank_fusion(
                [emb_rankings[qid], bm25_rankings[qid]], k=20
            )
        eval_rrf_k20 = evaluate_ranked_results(queries, rrf_k20_rankings)

        # Weighted alpha=0.5
        weighted_rankings: Dict[str, List[Tuple[str, float]]] = {}
        for qid in query_ids:
            weighted_rankings[qid] = weighted_linear_fusion(
                emb_rankings[qid], bm25_rankings[qid], alpha=0.5
            )
        eval_weighted = evaluate_ranked_results(queries, weighted_rankings)

        fusion_results[emb_name] = {
            "rrf_k60": {
                "overall": eval_rrf_k60["overall"],
                "by_query_type": eval_rrf_k60["by_query_type"],
            },
            "rrf_k20": {
                "overall": eval_rrf_k20["overall"],
                "by_query_type": eval_rrf_k20["by_query_type"],
            },
            "weighted_alpha_0_5": {
                "overall": eval_weighted["overall"],
                "by_query_type": eval_weighted["by_query_type"],
            },
        }

    # 4. Hypothesis H3 Verification
    # H3: BM25 + small multilingual dense (RRF) lands within 5% of BGE-M3 FP16 nDCG@10;
    # gains over BM25 alone are largest on code-mixed queries (>= +3 nDCG points).
    bge_ceiling_ndcg = embedder_results["bge-m3-fp16"]["overall"]["ndcg_at_10"]
    bm25_overall_ndcg = bm25_eval["overall"]["ndcg_at_10"]
    bm25_codemixed_ndcg = bm25_eval["by_query_type"]["code_mixed"]["metrics"]["ndcg_at_10"]

    # Check e5-small and e5-base fusions
    small_candidates = ["multilingual-e5-small", "multilingual-e5-base"]
    h3_eval_records = []

    for c_name in small_candidates:
        c_k60 = fusion_results[c_name]["rrf_k60"]["overall"]["ndcg_at_10"]
        c_k20 = fusion_results[c_name]["rrf_k20"]["overall"]["ndcg_at_10"]
        c_weight = fusion_results[c_name]["weighted_alpha_0_5"]["overall"]["ndcg_at_10"]

        best_fusion_val = max(c_k60, c_k20, c_weight)
        best_variant = (
            "rrf_k60"
            if best_fusion_val == c_k60
            else ("rrf_k20" if best_fusion_val == c_k20 else "weighted_alpha_0_5")
        )

        pct_of_bge = (best_fusion_val / bge_ceiling_ndcg) * 100.0 if bge_ceiling_ndcg > 0 else 0.0
        within_5pct = best_fusion_val >= 0.95 * bge_ceiling_ndcg

        # Code-mixed gain over BM25
        cm_val = fusion_results[c_name][best_variant]["by_query_type"]["code_mixed"]["metrics"][
            "ndcg_at_10"
        ]
        delta_cm_points = (cm_val - bm25_codemixed_ndcg) * 100.0
        cm_gain_ge_3 = delta_cm_points >= 3.0

        # Overall gain over BM25
        delta_overall_points = (best_fusion_val - bm25_overall_ndcg) * 100.0

        h3_eval_records.append(
            {
                "candidate": c_name,
                "best_fusion_variant": best_variant,
                "fusion_ndcg_at_10": best_fusion_val,
                "bge_m3_fp16_ceiling_ndcg": bge_ceiling_ndcg,
                "pct_of_ceiling": round(pct_of_bge, 2),
                "within_5_pct_ceiling": within_5pct,
                "bm25_overall_ndcg": bm25_overall_ndcg,
                "delta_overall_points": round(delta_overall_points, 2),
                "bm25_codemixed_ndcg": bm25_codemixed_ndcg,
                "candidate_codemixed_ndcg": cm_val,
                "delta_codemixed_points": round(delta_cm_points, 2),
                "codemixed_gain_ge_3_points": cm_gain_ge_3,
            }
        )

    # Save outputs
    with open(OUT_EMBEDDERS, "w", encoding="utf-8") as f:
        json.dump(embedder_results, f, indent=2)

    with open(OUT_FUSION, "w", encoding="utf-8") as f:
        json.dump(fusion_results, f, indent=2)

    full_report = {
        "bm25_baseline": {
            "condition": "Condition A1 Naive",
            "latency_ms_per_query": round(bm25_latency_ms, 2),
            "eval": bm25_eval,
        },
        "embedder_comparison": embedder_results,
        "fusion_comparison": fusion_results,
        "hypothesis_h3": {
            "evaluations": h3_eval_records,
            "bge_ceiling_ndcg_at_10": bge_ceiling_ndcg,
            "interpretation": (
                "Evaluates whether small multilingual embedders combined with BM25 achieve >=95% "
                "of BGE-M3 FP16 ceiling and >=+3 points on code-mixed administrative queries."
            ),
        },
    }

    with open(OUT_FULL, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    logger.info("Successfully completed full S3 retrieval benchmark!")
    logger.info("Artifacts saved to %s, %s, and %s", OUT_EMBEDDERS, OUT_FUSION, OUT_FULL)


if __name__ == "__main__":
    main()
