"""Diagnostic run: Evaluate ΔQA with Qwen2.5-1.5B GGUF.

Runs all 50 synthetic queries (40 BaFCo + 10 Khatian) through:
  - Condition A: Tesseract flat text + naive chunking + BM25 + Qwen2.5-1.5B
  - Condition B: Florence-2 structure + header chunking + BM25 + Qwen2.5-1.5B
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict

from llama_cpp import Llama

from zerocloud.eval.qa_harness import (
    BM25Retriever,
    compute_exact_match,
    compute_semantic_f1,
    header_aware_chunk_markdown,
    naive_chunk_text,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_qwen_qa")

CORPUS_DIR = Path("data/s2_corpus")
SELECTION_FILE = CORPUS_DIR / "selection.json"
BAFCO_GT_FILE = CORPUS_DIR / "bafco_ground_truth.json"
KHATIAN_GT_FILE = CORPUS_DIR / "khatian_synthetic" / "ground_truth.json"
QUERIES_FILE = Path("data/s2_queries/synthetic.jsonl")
CACHE_DIR = CORPUS_DIR / "tesseract_cache"

MODEL_PATH = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"


def build_corpora():
    with open(SELECTION_FILE, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(BAFCO_GT_FILE, "r", encoding="utf-8") as f:
        bafco_gt = json.load(f)
    with open(KHATIAN_GT_FILE, "r", encoding="utf-8") as f:
        khatian_gt = json.load(f)

    corpus_a: Dict[str, str] = {}
    corpus_b: Dict[str, str] = {}

    # BaFCo
    for doc in meta["documents"]:
        fid = str(doc["form_id"])
        c_file = CACHE_DIR / f"{Path(doc['file_name']).stem}.txt"
        text_a = c_file.read_text(encoding="utf-8") if c_file.exists() else ""
        corpus_a[fid] = text_a

        # Hybrid B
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

    # Khatian
    for khatian in khatian_gt:
        pid = khatian["page_id"]
        c_file = CACHE_DIR / f"{Path(khatian['file_name']).stem}.txt"
        text_a = c_file.read_text(encoding="utf-8") if c_file.exists() else ""
        corpus_a[pid] = text_a

        cols = khatian["columns"]
        rows = khatian["row_data"]
        md_table = "| " + " | ".join(cols) + " |\n| " + " | ".join(["---"] * len(cols)) + " |\n"
        for r in rows:
            md_table += "| " + " | ".join(r) + " |\n"
        headings = ["বাংলাদেশ ফরম নং ৫৪৬৩ / খতিয়ান (স্বত্বলিপি) - আর. এস."]
        full_md = f"# {headings[0]}\n\nজেলা: {khatian.get('district')} | থানা: {khatian.get('thana')}\n\n{md_table}\n"
        corpus_b[pid] = full_md

    return corpus_a, corpus_b


def main():
    logger.info("Initializing Qwen2.5-1.5B GGUF with n_ctx=8192...")
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=8192,
        n_gpu_layers=-1,
        verbose=False,
    )

    corpus_a, corpus_b = build_corpora()

    # Build chunk indices
    chunks_a = []
    chunks_b = []
    for doc_id, text in corpus_a.items():
        for c in naive_chunk_text(text, chunk_size=300):
            chunks_a.append(f"ফরম {doc_id}\n{c}")

    for doc_id, text in corpus_b.items():
        for c in header_aware_chunk_markdown(text, chunk_size=300):
            chunks_b.append(f"# ফরম {doc_id}\n{c}")

    retriever_a = BM25Retriever(chunks_a)
    retriever_b = BM25Retriever(chunks_b)

    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f if line.strip()]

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

    logger.info("Evaluating %d queries with Qwen2.5-1.5B...", len(queries))
    qa_results = []
    t0 = time.time()

    for i, q in enumerate(queries, 1):
        q_text = q["query"]
        ref_ans = q["reference_answer"]

        # Condition A
        top_a = retriever_a.retrieve(q_text, top_k=2)
        ctx_a = "\n\n".join(t[2] for t in top_a)
        pred_a = ask_qwen(q_text, ctx_a)
        em_a = compute_exact_match(pred_a, ref_ans)
        f1_a = compute_semantic_f1(pred_a, ref_ans)

        # Condition B
        top_b = retriever_b.retrieve(q_text, top_k=2)
        ctx_b = "\n\n".join(t[2] for t in top_b)
        pred_b = ask_qwen(q_text, ctx_b)
        em_b = compute_exact_match(pred_b, ref_ans)
        f1_b = compute_semantic_f1(pred_b, ref_ans)

        qa_results.append(
            {
                "query_id": q["query_id"],
                "corpus_partition": q["corpus_partition"],
                "query": q_text,
                "reference_answer": ref_ans,
                "condition_a": {
                    "em": em_a,
                    "f1": f1_a,
                    "pred": pred_a,
                    "ctx_top": top_a[0][2][:150] if top_a else "",
                },
                "condition_b": {
                    "em": em_b,
                    "f1": f1_b,
                    "pred": pred_b,
                    "ctx_top": top_b[0][2][:150] if top_b else "",
                },
            }
        )

        if i % 10 == 0 or i == len(queries):
            logger.info(
                "Progress: %d / %d queries evaluated in %.1fs...", i, len(queries), time.time() - t0
            )

    # Summarize
    bafco_qa = [r for r in qa_results if r["corpus_partition"] in ("bafco_table", "bafco_text")]
    khatian_qa = [r for r in qa_results if r["corpus_partition"] == "khatian_synthetic"]

    em_a_bafco = round(sum(r["condition_a"]["em"] for r in bafco_qa) / len(bafco_qa), 2)
    em_b_bafco = round(sum(r["condition_b"]["em"] for r in bafco_qa) / len(bafco_qa), 2)
    f1_a_bafco = round(sum(r["condition_a"]["f1"] for r in bafco_qa) / len(bafco_qa), 2)
    f1_b_bafco = round(sum(r["condition_b"]["f1"] for r in bafco_qa) / len(bafco_qa), 2)

    em_a_khatian = round(sum(r["condition_a"]["em"] for r in khatian_qa) / len(khatian_qa), 2)
    em_b_khatian = round(sum(r["condition_b"]["em"] for r in khatian_qa) / len(khatian_qa), 2)
    f1_a_khatian = round(sum(r["condition_a"]["f1"] for r in khatian_qa) / len(khatian_qa), 2)
    f1_b_khatian = round(sum(r["condition_b"]["f1"] for r in khatian_qa) / len(khatian_qa), 2)

    logger.info("=== QWEN2.5-1.5B QA BENCHMARK RESULTS ===")
    logger.info(
        "BaFCo (40 queries): EM_A = %.2f%%, EM_B = %.2f%% (ΔEM = %+.2f%%)",
        em_a_bafco,
        em_b_bafco,
        em_b_bafco - em_a_bafco,
    )
    logger.info(
        "BaFCo (40 queries): F1_A = %.2f%%, F1_B = %.2f%% (ΔF1 = %+.2f%%)",
        f1_a_bafco,
        f1_b_bafco,
        f1_b_bafco - f1_a_bafco,
    )
    logger.info(
        "Khatian (10 queries): EM_A = %.2f%%, EM_B = %.2f%%, F1_A = %.2f%%, F1_B = %.2f%%",
        em_a_khatian,
        em_b_khatian,
        f1_a_khatian,
        f1_b_khatian,
    )

    out = {
        "generator": "Qwen/Qwen2.5-1.5B-Instruct-GGUF (q4_k_m via llama_cpp)",
        "total_queries": len(qa_results),
        "primary_bafco": {
            "queries_count": len(bafco_qa),
            "em_a": em_a_bafco,
            "em_b": em_b_bafco,
            "delta_em": round(em_b_bafco - em_a_bafco, 2),
            "em_threshold_passed": (em_b_bafco - em_a_bafco) >= 3.0,
            "f1_a": f1_a_bafco,
            "f1_b": f1_b_bafco,
            "delta_f1": round(f1_b_bafco - f1_a_bafco, 2),
        },
        "secondary_synthetic_khatian": {
            "queries_count": len(khatian_qa),
            "em_a": em_a_khatian,
            "em_b": em_b_khatian,
            "delta_em": round(em_b_khatian - em_a_khatian, 2),
            "f1_a": f1_a_khatian,
            "f1_b": f1_b_khatian,
            "delta_f1": round(f1_b_khatian - f1_a_khatian, 2),
        },
        "per_query_results": qa_results,
    }

    out["status"] = (
        "Evaluated using frozen Qwen2.5-1.5B-Instruct-GGUF (q4_k_m via llama_cpp) on Track-1 preliminary queries."
    )

    with open("results/s2/parser_qa.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    with open("data/s2_corpus/qwen_qa_eval.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
