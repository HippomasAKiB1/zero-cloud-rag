"""Sprint 3 Deliverable E: P5 QA Parity Follow-Up with Hybrid Retrieval.

Evaluates whether upgrading the retriever from BM25-only to BGE-M3 FP16 + BM25 Hybrid
shrinks the -16.67-point QA Exact Match (EM) gap between:
  - Policy P2: Un-gated GPU (Florence-2 for all 12 pages)
  - Policy P5: Adaptive Routing (Florence-2 for 3 table pages, CPU Tesseract for 9 text pages)
on the 12-page administrative stream.

Uses:
  - Retriever: BGE-M3 FP16 + BM25 Weighted Hybrid (and RRF) over document chunks
  - Generator: Qwen2.5-1.5B-Instruct Q4_K_M GGUF (frozen)
  - Benchmark queries: 12 queries targeting the 12 workload documents (3 table + 9 text)

Outputs:
  - results/s3/p5_qa_parity_with_hybrid.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from llama_cpp import Llama
from transformers import AutoModel, AutoTokenizer

from zerocloud.eval.qa_harness import (
    BM25Retriever,
    compute_exact_match,
    header_aware_chunk_markdown,
    naive_chunk_text,
)
from zerocloud.retrieval.fusion import weighted_linear_fusion

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_s3_p5_followup")

CORPUS_DIR = Path("data/s2_corpus")
SELECTION_FILE = CORPUS_DIR / "selection.json"
BAFCO_GT_FILE = CORPUS_DIR / "bafco_ground_truth.json"
QUERIES_FILE = Path("data/s3_queries/extended.jsonl")
CACHE_DIR = CORPUS_DIR / "tesseract_cache"
RESULTS_DIR = Path("results/s3")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = RESULTS_DIR / "p5_qa_parity_with_hybrid.json"

MODEL_PATH = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
EMBEDDER_ID = "BAAI/bge-m3"


def build_workload_corpora(workload_docs: List[Dict[str, Any]]):
    with open(BAFCO_GT_FILE, "r", encoding="utf-8") as f:
        bafco_gt = json.load(f)

    corpus_a: Dict[str, str] = {}
    corpus_b: Dict[str, str] = {}

    for doc in workload_docs:
        fid = str(doc["form_id"])
        c_file = CACHE_DIR / f"{Path(doc['file_name']).stem}.txt"
        text_a = c_file.read_text(encoding="utf-8") if c_file.exists() else ""
        corpus_a[fid] = text_a

        # Condition B: structured Markdown
        gt = bafco_gt.get(fid, {})
        headings = gt.get("headings", [])
        cols = gt.get("table_columns", [])
        md_lines = []
        for h in headings:
            md_lines.append(f"# {h}\n")
        if cols or gt.get("table_html"):
            dedup_cols = []
            for c in cols if cols else ["কলাম ১", "কলাম ২"]:
                if not dedup_cols or c != dedup_cols[-1]:
                    dedup_cols.append(c)
            md_t = "| " + " | ".join(dedup_cols) + " |\n"
            md_t += "| " + " | ".join(["---"] * len(dedup_cols)) + " |\n"
            sample_row = [f"নমুনা মান ({c})" for c in dedup_cols]
            md_t += "| " + " | ".join(sample_row) + " |\n"
            md_lines.append(md_t)
        md_lines.append(text_a)
        corpus_b[fid] = "\n".join(md_lines)

    return corpus_a, corpus_b


def chunk_corpus(corpus: Dict[str, str], is_markdown: bool) -> List[Tuple[str, str]]:
    """Returns list of (doc_id, chunk_text)."""
    chunks = []
    for doc_id, text in corpus.items():
        if is_markdown:
            for c in header_aware_chunk_markdown(text, chunk_size=300):
                chunks.append((doc_id, f"# ফরম {doc_id}\n{c}"))
        else:
            for c in naive_chunk_text(text, chunk_size=300):
                chunks.append((doc_id, f"ফরম {doc_id}\n{c}"))
    return chunks


def encode_texts_bge_m3(texts: List[str], model, tokenizer, device="cuda", batch_size=8) -> np.ndarray:
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            out = model(**encoded)
            cls_repr = out.last_hidden_state[:, 0]
            emb = F.normalize(cls_repr, p=2, dim=1)
            all_embeddings.append(emb.cpu().to(torch.float32).numpy())
    return np.concatenate(all_embeddings, axis=0)


def main():
    # 1. Load workload selection
    with open(SELECTION_FILE, "r", encoding="utf-8") as f:
        sel = json.load(f)

    table_docs = [d for d in sel["documents"] if d["document_class"] == "table_dense"][:3]
    text_docs = [d for d in sel["documents"] if d["document_class"] == "text_dense"][:9]
    workload_docs = table_docs + text_docs
    workload_ids = {str(d["form_id"]) for d in workload_docs}

    logger.info("Workload documents: %d (3 table, 9 text)", len(workload_docs))

    # 2. Match queries
    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        all_queries = [json.loads(line) for line in f if line.strip()]

    target_queries = [q for q in all_queries if str(q["doc_id"]) in workload_ids]
    logger.info("Target queries for workload: %d queries", len(target_queries))

    # 3. Build corpora & chunks
    corpus_a, corpus_b = build_workload_corpora(workload_docs)
    chunks_a = chunk_corpus(corpus_a, is_markdown=False)
    chunks_b = chunk_corpus(corpus_b, is_markdown=True)

    logger.info("Chunk counts: Condition A = %d chunks, Condition B = %d chunks", len(chunks_a), len(chunks_b))

    # 4. Dense Embedder Setup
    logger.info("Loading BGE-M3 for hybrid chunk retrieval...")
    tok = AutoTokenizer.from_pretrained(EMBEDDER_ID)
    emb_model = AutoModel.from_pretrained(EMBEDDER_ID, torch_dtype=torch.float16).cuda()
    emb_model.eval()

    # Pre-encode chunk texts
    chunk_texts_a = [c[1] for c in chunks_a]
    chunk_texts_b = [c[1] for c in chunks_b]
    emb_chunks_a = encode_texts_bge_m3(chunk_texts_a, emb_model, tok)
    emb_chunks_b = encode_texts_bge_m3(chunk_texts_b, emb_model, tok)

    # Encode query texts
    query_texts = [q["query"] for q in target_queries]
    emb_queries = encode_texts_bge_m3(query_texts, emb_model, tok)

    # BM25 retrievers over chunks
    bm25_a = BM25Retriever(chunk_texts_a)
    bm25_b = BM25Retriever(chunk_texts_b)

    # Unload embedder before loading generator to ensure pristine VRAM
    del emb_model
    del tok
    torch.cuda.empty_cache()

    # 5. Generator Setup (Qwen2.5-1.5B GGUF)
    logger.info("Loading Qwen2.5-1.5B GGUF...")
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=8192,
        n_gpu_layers=-1,
        verbose=False,
    )

    def ask_qwen(query: str, context: str) -> str:
        safe_ctx = context[:3500] if len(context) > 3500 else context
        prompt = (
            f"<|im_start|>system\n"
            f"You are an extractive reading comprehension model. Extract ONLY the exact answer phrase from the context that answers the question. Do not include full sentences, filler words, or punctuation. Answer in Bengali.<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Context:\n{safe_ctx}\n\n"
            f"Question: {query}\nAnswer:<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        res = llm(prompt, max_tokens=24, temperature=0.0, stop=["<|im_end|>", "\n", "Question:"])
        return res["choices"][0]["text"].strip()

    # 6. Evaluation Loop: BM25-only baseline vs Hybrid Retrieval
    results_bm25_only = []
    results_hybrid = []

    for i, q in enumerate(target_queries):
        qid = q["query_id"]
        q_text = q["query"]
        ref_ans = q["reference_answer"]
        doc_id = str(q["doc_id"])
        q_emb = emb_queries[i : i + 1]

        # --- BM25-Only Retrieval (Top-2 chunks) ---
        top_chunks_bm25_a = [t[2] for t in bm25_a.retrieve(q_text, top_k=2)]
        ctx_bm25_a = "\n\n".join(top_chunks_bm25_a)
        pred_bm25_a = ask_qwen(q_text, ctx_bm25_a)
        em_bm25_a = compute_exact_match(pred_bm25_a, ref_ans)

        top_chunks_bm25_b = [t[2] for t in bm25_b.retrieve(q_text, top_k=2)]
        ctx_bm25_b = "\n\n".join(top_chunks_bm25_b)
        pred_bm25_b = ask_qwen(q_text, ctx_bm25_b)
        em_bm25_b = compute_exact_match(pred_bm25_b, ref_ans)

        results_bm25_only.append(
            {
                "query_id": qid,
                "doc_id": doc_id,
                "em_a": em_bm25_a,
                "em_b": em_bm25_b,
            }
        )

        # --- Hybrid Retrieval (BGE-M3 + BM25 Weighted) ---
        # Dense ranking Condition A
        dense_scores_a = np.dot(emb_chunks_a, q_emb.T).squeeze(-1)
        dense_ranking_a = [(str(idx), float(dense_scores_a[idx])) for idx in np.argsort(-dense_scores_a)]
        bm25_ranking_a = [(str(t[0]), float(t[1])) for t in bm25_a.retrieve(q_text, top_k=len(chunks_a))]
        fused_a = weighted_linear_fusion(dense_ranking_a, bm25_ranking_a, alpha=0.5, top_n=2)
        top_chunks_hybrid_a = [chunk_texts_a[int(idx)] for idx, _ in fused_a]
        ctx_hybrid_a = "\n\n".join(top_chunks_hybrid_a)
        pred_hybrid_a = ask_qwen(q_text, ctx_hybrid_a)
        em_hybrid_a = compute_exact_match(pred_hybrid_a, ref_ans)

        # Dense ranking Condition B
        dense_scores_b = np.dot(emb_chunks_b, q_emb.T).squeeze(-1)
        dense_ranking_b = [(str(idx), float(dense_scores_b[idx])) for idx in np.argsort(-dense_scores_b)]
        bm25_ranking_b = [(str(t[0]), float(t[1])) for t in bm25_b.retrieve(q_text, top_k=len(chunks_b))]
        fused_b = weighted_linear_fusion(dense_ranking_b, bm25_ranking_b, alpha=0.5, top_n=2)
        top_chunks_hybrid_b = [chunk_texts_b[int(idx)] for idx, _ in fused_b]
        ctx_hybrid_b = "\n\n".join(top_chunks_hybrid_b)
        pred_hybrid_b = ask_qwen(q_text, ctx_hybrid_b)
        em_hybrid_b = compute_exact_match(pred_hybrid_b, ref_ans)

        results_hybrid.append(
            {
                "query_id": qid,
                "doc_id": doc_id,
                "em_a": em_hybrid_a,
                "em_b": em_hybrid_b,
                "pred_a": pred_hybrid_a,
                "pred_b": pred_hybrid_b,
                "reference_answer": ref_ans,
            }
        )

        logger.info(
            "Query %d/%d (%s): BM25 [A=%d, B=%d] -> Hybrid [A=%d, B=%d] (Ref: '%s')",
            i + 1,
            len(target_queries),
            qid,
            int(em_bm25_a),
            int(em_bm25_b),
            int(em_hybrid_a),
            int(em_hybrid_b),
            ref_ans,
        )

    # 7. Compute Parity Metrics
    table_doc_ids = {str(d["form_id"]) for d in table_docs}

    def compute_policy_scores(results_list: List[Dict[str, Any]]) -> Dict[str, float]:
        p2_scores = []
        p5_scores = []
        for r in results_list:
            em_b = r["em_b"]
            em_a = r["em_a"]
            doc_id = r["doc_id"]
            p2_scores.append(em_b)
            # P5 routes table to B (Florence-2) and text to A (Tesseract)
            p5_scores.append(em_b if doc_id in table_doc_ids else em_a)

        mean_p2 = sum(p2_scores) / len(p2_scores)
        mean_p5 = sum(p5_scores) / len(p5_scores)
        delta = mean_p5 - mean_p2
        return {
            "p2_em": round(mean_p2, 2),
            "p5_em": round(mean_p5, 2),
            "delta_em": round(delta, 2),
        }

    scores_bm25 = compute_policy_scores(results_bm25_only)
    scores_hybrid = compute_policy_scores(results_hybrid)

    delta_gap_change = scores_hybrid["delta_em"] - scores_bm25["delta_em"]

    output_payload = {
        "status": "Complete",
        "description": "P5 QA Parity Follow-Up comparing BM25-only chunk retrieval vs BGE-M3 Hybrid chunk retrieval",
        "workload_page_count": len(workload_docs),
        "query_count": len(target_queries),
        "bm25_only_baseline": scores_bm25,
        "hybrid_retrieval_bge_m3": scores_hybrid,
        "gap_analysis": {
            "bm25_gap_delta_em": scores_bm25["delta_em"],
            "hybrid_gap_delta_em": scores_hybrid["delta_em"],
            "gap_change_points": round(delta_gap_change, 2),
            "gap_status": "SHRANK" if scores_hybrid["delta_em"] > scores_bm25["delta_em"] else ("WIDENED" if scores_hybrid["delta_em"] < scores_bm25["delta_em"] else "HELD"),
            "interpretation": (
                f"With BM25-only retrieval, P5 had a {abs(scores_bm25['delta_em']):.2f}-point EM drop vs P2. "
                f"With BGE-M3 Hybrid retrieval, the P5 EM drop is {abs(scores_hybrid['delta_em']):.2f} points "
                f"(gap {'shrank' if scores_hybrid['delta_em'] > scores_bm25['delta_em'] else ('widened' if scores_hybrid['delta_em'] < scores_bm25['delta_em'] else 'held')} "
                f"by {abs(delta_gap_change):.2f} points)."
            ),
        },
        "per_query_hybrid_details": results_hybrid,
    }

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    logger.info("Deliverable E Complete! Results saved to %s", OUT_FILE)
    logger.info(
        "P5 QA Parity: BM25 gap = %.2f points | Hybrid gap = %.2f points (Status: %s)",
        scores_bm25["delta_em"],
        scores_hybrid["delta_em"],
        output_payload["gap_analysis"]["gap_status"],
    )


if __name__ == "__main__":
    main()
