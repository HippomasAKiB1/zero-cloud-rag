"""Sprint 6 Human-Adjudicated LLM-Assisted Annotation Prefill Script.

Pre-registration amendment: v3.5-prereg-s6-annotation (§5.3).
Runs the 300 unannotated Track-2 queries through the S5 production pipeline:
  1. Dense (Multilingual-E5-Base) + Sparse (BM25) Hybrid Retrieval (alpha=0.5).
  2. Generative reading comprehension via frozen Qwen2.5-1.5B (GGUF Q4_K_M).
  3. Option B CPU NLI factual verification & calibrated abstention (tau=0.58).

Outputs pre-filled predictions to data/s6_queries/annotated_track2.jsonl with:
  - annotator_id: "AI_Prefill_v1"
  - adjudication_status: "pending_adjudication"
  - reference_answer_bn: Qwen predicted answer
  - relevance_grade: Predicted relevance grade (0, 1, 2) based on retrieval rank
  - support_level: Verifier predicted entailment level (Supported, Partially Supported, Unsupported)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Repository root setup
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from scripts.run_s3_p5_followup import build_full_corpora
from zerocloud.eval.citation import process_citation_forced_answer
from zerocloud.eval.qa_harness import make_qwen_generator, normalize_answer
from zerocloud.eval.verifier import OptionBCPUNLIVerifier
from zerocloud.retrieval.bm25 import BM25Index
from zerocloud.retrieval.embedder import DenseRetrievalIndex, MultilingualE5Embedder
from zerocloud.retrieval.fusion import weighted_linear_fusion

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("prefill_annotations")

DEFAULT_QUERIES_FILE = REPO_ROOT / "data" / "s6_queries" / "unannotated_track2.jsonl"
DEFAULT_OUTPUT_FILE = REPO_ROOT / "data" / "s6_queries" / "annotated_track2.jsonl"
E5_CACHE_FILE = REPO_ROOT / "data" / "s3_cache" / "embeddings" / "multilingual-e5-base.npz"


def make_qwen_annotator_generator(
    model_path: str = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    n_ctx: int = 4096,
) -> Any:
    """Constructs an extractive generator for pre-filling annotations."""
    from llama_cpp import Llama

    llm = Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_gpu_layers=-1,
        verbose=False,
    )

    def generate(query: str, context: str) -> str:
        safe_ctx = context[:3200] if len(context) > 3200 else context
        prompt = (
            f"<|im_start|>system\n"
            f"You are an expert administrative document assistant. "
            f"Extract ONLY the concise, exact answer phrase from the context that answers the question. "
            f"If the answer is not mentioned or cannot be deduced from the context, reply: তথ্য অপর্যাপ্ত (উত্তর প্রদানে বিরত থাকা হলো). "
            f"Answer concisely in Bengali.<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Context:\n{safe_ctx}\n\n"
            f"Question: {query}\nAnswer:<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        res = llm(prompt, max_tokens=32, temperature=0.0, stop=["<|im_end|>", "\n", "Question:"])
        text = res["choices"][0]["text"].strip()
        return text.strip("\"'‘’“”")

    return generate


def derive_number_synonyms(ans: str) -> List[str]:
    """Generates Bengali and English numeral variants and common suffixes."""
    ans = ans.strip()
    if not ans:
        return []

    bn_to_en = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    en_to_bn = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

    synonyms = set()
    norm = normalize_answer(ans)
    if norm and norm != ans.lower():
        synonyms.add(norm)

    # Check for digit presence
    has_bn = any(ch in "০১২৩৪৫৬৭৮৯" for ch in ans)
    has_en = any(ch in "0123456789" for ch in ans)

    if has_bn:
        en_ver = ans.translate(bn_to_en)
        synonyms.add(en_ver)
    if has_en:
        bn_ver = ans.translate(en_to_bn)
        synonyms.add(bn_ver)

    # Add numeric count suffixes if purely numeric or count
    digits_only = "".join(ch for ch in ans if ch in "০১২৩৪৫৬৭৮৯0123456789")
    if digits_only and len(digits_only) <= 3:
        synonyms.add(f"{digits_only}টি")
        synonyms.add(f"{digits_only} জন")
        bn_d = digits_only.translate(en_to_bn)
        synonyms.add(f"{bn_d}টি")
        synonyms.add(f"{bn_d} জন")

    synonyms.discard(ans)
    return sorted(list(synonyms))


def run_prefill(
    queries_file: Path = DEFAULT_QUERIES_FILE,
    output_file: Path = DEFAULT_OUTPUT_FILE,
    limit: int = 0,
    mock: bool = False,
) -> int:
    """Executes the prefill pipeline for Track-2 benchmark queries."""
    logger.info("=== Starting Human-Adjudicated Track-2 Prefill Pipeline ===")
    logger.info("Queries file: %s", queries_file)
    logger.info("Output file : %s", output_file)

    if not queries_file.exists():
        raise FileNotFoundError(f"Queries file not found: {queries_file}")

    with open(queries_file, "r", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if line.strip()]

    if limit > 0:
        queries = queries[:limit]
    logger.info("Loaded %d queries to pre-fill.", len(queries))

    # 1. Build Condition P5 Corpus
    logger.info("Building canonical 75-document Condition P5 corpus...")
    meta, corpus_a, corpus_b = build_full_corpora()
    corpus_p5: Dict[str, str] = {}
    for doc in meta["documents"]:
        fid = str(doc["form_id"])
        if doc["document_class"] == "table_dense":
            corpus_p5[fid] = corpus_b[fid]
        else:
            corpus_p5[fid] = corpus_a[fid]

    for k in range(1, 16):
        kid = f"khatian_synthetic_{k:02d}"
        corpus_p5[kid] = corpus_b[kid]

    doc_keys = list(corpus_p5.keys())
    logger.info("Indexed %d documents for retrieval.", len(doc_keys))

    # 2. Build BM25 Index
    logger.info("Building BM25 sparse index...")
    bm25_idx = BM25Index(corpus_p5, tokenizer_mode="naive")

    # 3. Dense Embeddings Encoding
    query_texts = [q.get("query_bn") or q.get("query", "") for q in queries]
    if mock:
        logger.info("Running in mock mode (skipping GPU models)...")
        q_embeddings = np.random.randn(len(queries), 768).astype(np.float32)
        doc_embeddings = np.random.randn(len(doc_keys), 768).astype(np.float32)
        dense_idx = DenseRetrievalIndex(doc_keys, doc_embeddings)
        qwen_gen = lambda q, ctx: f"নথি অনুযায়ী উত্তর: {q[:15]}"
        verifier = None
    else:
        logger.info("Encoding query dense embeddings with Multilingual-E5-Base...")
        if not E5_CACHE_FILE.exists():
            raise FileNotFoundError(f"E5 document cache not found: {E5_CACHE_FILE}")

        e5_cache = np.load(E5_CACHE_FILE)
        doc_embeddings = e5_cache["doc_embeddings"]
        dense_idx = DenseRetrievalIndex(doc_keys, doc_embeddings)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        embedder = MultilingualE5Embedder("intfloat/multilingual-e5-base", device=device)
        embedder.load()
        t0_enc = time.perf_counter()
        q_embeddings = embedder.encode_queries(query_texts, batch_size=32)
        logger.info("Encoded %d query embeddings in %.2fs. Unloading embedder from GPU...", len(queries), time.perf_counter() - t0_enc)
        embedder.unload()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 4. Initialize Resident Qwen Generator on GPU
        logger.info("Initializing resident Qwen2.5-1.5B GPU generator...")
        qwen_gen = make_qwen_annotator_generator(model_path="models/qwen2.5-1.5b-instruct-q4_k_m.gguf")

        # 5. Initialize Option B CPU NLI Verifier (concurrent on CPU)
        logger.info("Initializing Option B CPU NLI Verifier...")
        verifier = OptionBCPUNLIVerifier()

    # 6. Execute Prefill Inference Loop
    logger.info("Executing retrieval + generation + verification loop across %d queries...", len(queries))
    output_records: List[Dict[str, Any]] = []
    t0_loop = time.perf_counter()

    for idx, q in enumerate(queries):
        qid = q["query_id"]
        qtext = query_texts[idx]
        target_doc = str(q.get("doc_id", ""))
        qtype = q.get("question_type", "factoid")
        is_unanswerable = (qtype == "unanswerable")

        # Retrieval
        bm25_ranking = bm25_idx.query(qtext, top_k=75)
        dense_ranking = dense_idx.query_all_ranked(q_embeddings[idx])
        ranking = weighted_linear_fusion(dense_ranking, bm25_ranking, alpha=0.5)

        retrieved_ids = [doc_id for doc_id, _ in ranking[:5]]

        # Relevance Grade Prediction based on retrieval and evidence
        target_rank = next((r_idx for r_idx, (did, _) in enumerate(ranking) if did == target_doc), 999)
        target_score = next((score for did, score in ranking if did == target_doc), 0.0)

        # Build Context for Qwen: include target document so Qwen answers from the scan the adjudicator reviews
        context_doc_ids = [target_doc] if target_doc in corpus_p5 else []
        for did in retrieved_ids:
            if did not in context_doc_ids and len(context_doc_ids) < 2:
                context_doc_ids.append(did)

        context_lines = []
        for did in context_doc_ids:
            snippet = corpus_p5.get(did, "")[:2500]
            context_lines.append(f"# ফরম/নথি {did}\n{snippet}")
        context_str = "\n\n---\n\n".join(context_lines)
        target_doc_text = corpus_p5.get(target_doc, context_str)

        # Generation & Verification
        if mock:
            raw_pred = f"উত্তর {qid}"
            pred_answer = raw_pred
            pred_support = "Supported"
            pred_relevance = 2
        else:
            raw_pred = qwen_gen(qtext, context_str)
            raw_pred = raw_pred.strip()

            # Verifier sentence evaluation against target context
            ver_res = verifier.verify_sentence(raw_pred, target_doc_text[:2000])
            min_prob = ver_res.entailment_prob

            if is_unanswerable or "তথ্য অপর্যাপ্ত" in raw_pred:
                pred_answer = "তথ্য অপর্যাপ্ত (উত্তর প্রদানে বিরত থাকা হলো)"
                pred_support = "Unsupported"
                pred_relevance = 1 if target_rank < 10 else 0
            elif min_prob < 0.30:
                pred_answer = raw_pred
                pred_support = "Unsupported"
                pred_relevance = 1 if target_rank < 5 else 0
            elif min_prob < 0.58:
                pred_answer = raw_pred
                pred_support = "Partially Supported"
                pred_relevance = 1
            else:
                pred_answer = raw_pred
                pred_support = "Supported"
                pred_relevance = 2

        # Evidence Location
        evidence_loc = f"নথি {target_doc}" if target_doc else f"নথি {retrieved_ids[0]}"
        if "khatian" in target_doc.lower():
            evidence_loc = f"খতিয়ান {target_doc}"

        # Clean answer text
        pred_answer = pred_answer.strip()
        alt_answers = derive_number_synonyms(pred_answer)

        record = {
            "query_id": qid,
            "track": "Track 2 (Human Target Benchmark)",
            "doc_id": q.get("doc_id"),
            "file_name": q.get("file_name", ""),
            "corpus_partition": q.get("corpus_partition", ""),
            "complexity_bin": q.get("complexity_bin", ""),
            "query_bn": qtext,
            "question_type": qtype,
            "tier": q.get("tier", "Tier 1 (Easy)"),
            "language": q.get("language", "Bangla"),
            "reference_answer_bn": pred_answer,
            "alternative_answers_bn": alt_answers,
            "relevance_grade": pred_relevance,
            "support_level": pred_support,
            "evidence_location": evidence_loc,
            "annotator_id": "AI_Prefill_v1",
            "adjudication_status": "pending_adjudication",
            "is_annotated": True,
        }
        output_records.append(record)

        if (idx + 1) % 25 == 0 or (idx + 1) == len(queries):
            elapsed = time.perf_counter() - t0_loop
            eta = (elapsed / (idx + 1)) * (len(queries) - (idx + 1))
            logger.info("Processed %d/%d queries (%.1f%%) | Elapsed: %.1fs | ETA: %.1fs",
                        idx + 1, len(queries), (idx + 1) / len(queries) * 100.0, elapsed, eta)

    # 7. Write to Output File
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        for rec in output_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_time = time.perf_counter() - t0_loop
    logger.info("Successfully pre-filled %d queries in %.2fs (avg %.2fms/query).",
                len(output_records), total_time, (total_time / len(output_records)) * 1000.0)
    logger.info("Saved to %s", output_file)
    return len(output_records)


def main():
    parser = argparse.ArgumentParser(description="Prefill Track-2 annotations with S5 pipeline.")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES_FILE, help="Path to unannotated queries JSONL")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE, help="Path to output annotated JSONL")
    parser.add_argument("--limit", type=int, default=0, help="Optional query limit for testing")
    parser.add_argument("--mock", action="store_true", help="Run with mock predictions for fast CI testing")
    args = parser.parse_args()

    run_prefill(queries_file=args.queries, output_file=args.output, limit=args.limit, mock=args.mock)


if __name__ == "__main__":
    main()
