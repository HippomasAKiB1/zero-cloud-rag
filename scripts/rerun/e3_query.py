"""E3-E5: measured query serving with per-query records (amendment A-2026-12-13).

  python scripts/rerun/e3_query.py --track t2 --corpus P5 --retriever e5h --placement RES --gen 1.5b
  python scripts/rerun/e3_query.py --track t1 --corpus P5 --retriever e5h --placement P0 --subset lat20 --repeat 3

corpus: A (flat OCR) | L (Tesseract layout) | B (Florence-2 regions + Tesseract) | P5 (classifier-routed A/B) | O (oracle GT-injected)
retriever: e5h (E5-base on CPU + BM25, min-max linear fusion a=0.5) | bm25 | gold (context = gold document; no retrieval)
placement: RES (generator resident on GPU) | P0 (CPU, n_gpu_layers=0) | P1 (n_gpu_layers=14) | P2 (load+free per query)
Output: results/rerun/qa/<track>_<corpus>_<retriever>_<placement>_<gen>[_<subset>_r<k>].jsonl  (one record per query)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch  # noqa: F401  (CUDA DLLs before llama_cpp)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from common import E5, NLI, OUT, PARSE_DIR, REP, REP_DATA, NvmlPeak, append_jsonl, done_keys, is_oom, pages, read_jsonl, thermal_guard, write_json  # noqa: E402
from zerocloud.eval.citation import process_citation_forced_answer  # noqa: E402
from zerocloud.eval.qa_harness import compute_exact_match, compute_semantic_f1  # noqa: E402
from zerocloud.eval.retrieval import compute_mrr, compute_ndcg_at_k, compute_recall_at_k  # noqa: E402
from zerocloud.eval.verifier import OptionBCPUNLIVerifier  # noqa: E402
from zerocloud.retrieval.bm25 import BM25Index  # noqa: E402
from zerocloud.retrieval.embedder import DenseRetrievalIndex, MultilingualE5Embedder  # noqa: E402
from zerocloud.retrieval.fusion import weighted_linear_fusion  # noqa: E402

TAU = 0.58
GGUF = {"1.5b": "models/qwen2.5-1.5b-instruct-q4_k_m.gguf", "3b": "models/qwen2.5-3b-instruct-q4_k_m.gguf",
        "gemma2b": os.environ.get("GEMMA_GGUF", "models/gemma-2-2b-it-Q4_K_M.gguf")}  # R.6: second model family
LAYERS = {"RES": -1, "P0": 0, "P1": 14, "P2": -1}
REFUSAL_MARKERS = ("তথ্য নেই", "তথ্য অপর্যাপ্ত")
SYSTEM = ("You are an extractive reading comprehension model. Extract ONLY the exact answer phrase from the context that "
          "answers the question. Do not include full sentences, filler words, or punctuation. Answer in Bengali.")


SYSTEM_W2 = ("Answer the question from the table in the context. Reply with the value of one cell only, in Bengali, exactly as it is written. "
             "If the context has no such row, reply: তথ্য নেই")  # R.6: second wording, with a way to decline


def prompt(query: str, context: str, gen: str = "1.5b", system: str = SYSTEM) -> str:
    """Verbatim copy of zerocloud.eval.qa_harness.make_qwen_generator's prompt and 3,500-char context cut. Gemma has no system role."""
    ctx = context[:3500]
    if gen == "gemma2b":
        return (f"<start_of_turn>user\n{system}\n\nContext:\n{ctx}\n\nQuestion: {query}\nAnswer:<end_of_turn>\n<start_of_turn>model\n")
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nContext:\n{ctx}\n\n"
            f"Question: {query}\nAnswer:<|im_end|>\n<|im_start|>assistant\n")


def load_corpus(cond: str) -> dict:
    if cond in ("A", "L", "B", "O", "B4k", "S", "SF", "SR", "SL", "SLd", "SLFd", "A11", "L11", "L11x2", "Ld", "Bd", "A11d", "L11d", "BX", "BXd", "C", "Cd", "SK", "CK", "ST"):
        c = {p["page_id"]: (PARSE_DIR / cond / f"{p['page_id']}.md").read_text(encoding="utf-8") for p in pages()}
    elif cond == "G":  # exploratory X1: grid-rule pages -> B, others -> A (routes from x1_grid_routes.py)
        route = json.loads((OUT / "routes_grid.json").read_text(encoding="utf-8"))["route"]
        assert len(route) == 75, "run scripts/rerun/x1_grid_routes.py first"
        c = {p["page_id"]: (PARSE_DIR / ("B" if route[p["page_id"]] == "gpu" else "A") / f"{p['page_id']}.md").read_text(encoding="utf-8")
             for p in pages()}
    elif cond == "P5":
        route = {r["page_id"]: r["route"] for r in read_jsonl(OUT / "ingest_P5.jsonl")}
        assert len(route) == 75, "run e1_parse.py --policy P5 first"
        c = {p["page_id"]: (PARSE_DIR / ("B" if route[p["page_id"]] == "gpu" else "A") / f"{p['page_id']}.md").read_text(encoding="utf-8")
             for p in pages()}
    else:
        raise ValueError(cond)
    assert len(c) == len(pages())
    return c


def load_queries(track: str):
    if track == "t1":
        qs = [json.loads(l) for l in open("data/s3_queries/extended.jsonl", encoding="utf-8")]
        return [{"query_id": q["query_id"], "query": q["query"], "doc_id": str(q["doc_id"]), "refs": [q["reference_answer"]],
                 "answerable": True, "qtype": q["query_type"], "answer_in_query": q["reference_answer"].strip() in q["query"]} for q in qs]
    if track == "t3":
        qs = [json.loads(l) for l in open("data/s7_track3/track3.jsonl", encoding="utf-8")]
        return [{"query_id": q["query_id"], "query": q["query"], "doc_id": q["doc_id"], "refs": [q["reference"]],
                 "answerable": True, "qtype": q["column"]} for q in qs]
    if track in ("t4", "t4x"):  # replication: main questions | paraphrased and absent-key questions
        qs = [json.loads(l) for l in open(REP_DATA / "questions.jsonl", encoding="utf-8")]
        return [{"query_id": q["query_id"], "query": q["query"], "doc_id": q["doc_id"], "refs": [q["reference"]],
                 "answerable": q["kind"] != "absent", "qtype": q["column"] if track == "t4" else q["kind"]} for q in qs if (q["kind"] == "main") == (track == "t4")]
    if track == "t5":  # real-form questions (amendment R.7)
        qs = [json.loads(l) for l in open("data/s9_realforms/track5.jsonl", encoding="utf-8")]
        return [{"query_id": q["query_id"], "query": q["query"], "doc_id": q["doc_id"], "refs": q["refs"], "answerable": True, "qtype": "real_form"} for q in qs]
    qs = [json.loads(l) for l in open("data/s6_queries/annotated_track2.jsonl", encoding="utf-8")]
    return [{"query_id": q["query_id"], "query": q["query_bn"], "doc_id": str(q["doc_id"]),
             "refs": [q["reference_answer_bn"]] + list(q.get("alternative_answers_bn") or []),
             "answerable": q["question_type"] != "unanswerable", "qtype": q["question_type"], "language": q["language"],
             "partition": q["corpus_partition"], "tier": q["tier"]} for q in qs]


def e5_index(cond: str, corpus: dict, emb: MultilingualE5Embedder) -> DenseRetrievalIndex:
    ids = list(corpus)
    h = hashlib.sha256("".join(corpus[i] for i in ids).encode("utf-8")).hexdigest()[:12]
    f = OUT / "index" / f"e5_{cond}_{h}.npz"
    if f.exists():
        e = np.load(f)["emb"]
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        e = emb.encode_documents([corpus[i] for i in ids], batch_size=8)
        np.savez(f, emb=e)
    return DenseRetrievalIndex(ids, e)


def clean(ans: str) -> str:
    return re.sub(r"\[.*?\]", "", ans).strip().rstrip("।").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["t1", "t2", "t3", "t4", "t4x", "t5"], required=True)
    ap.add_argument("--corpus", choices=["A", "L", "B", "P5", "O", "G", "B4k", "S", "SF", "SR", "SL", "SLd", "SLFd", "A11", "L11", "L11x2", "Ld", "Bd", "A11d", "L11d", "BX", "BXd", "C", "Cd", "SK", "CK", "ST"], required=True)
    ap.add_argument("--retriever", choices=["e5h", "bm25", "gold"], required=True)
    ap.add_argument("--placement", choices=list(LAYERS), default="RES")
    ap.add_argument("--gen", choices=list(GGUF), default="1.5b")
    ap.add_argument("--subset", choices=["all", "lat20"], default="all")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=24)  # 96 = post-hoc arm M96
    ap.add_argument("--w2", action="store_true")  # second prompt wording (R.6)
    ap.add_argument("--nfc", action="store_true")  # post-hoc arm NFC: normalise page texts and queries
    a = ap.parse_args()

    from llama_cpp import Llama
    name = f"{a.track}_{a.corpus}_{a.retriever}_{a.placement}_{a.gen}" + (f"_{a.subset}_r{a.repeat}" if a.subset != "all" else "")
    name += f"_m{a.max_tokens}" if a.max_tokens != 24 else ""
    name += "_nfc" if a.nfc else ""
    name += "_w2" if a.w2 else ""
    log = OUT / "qa" / f"{name}.jsonl"
    assert (a.track in ("t4", "t4x")) == bool(REP), "t4 needs REP=dev|test, the other tracks need it unset"
    queries = load_queries(a.track)
    if a.subset == "lat20":
        queries = random.Random(13).sample(queries, 20)
    done = done_keys(log, "query_id")
    queries = [q for q in queries if q["query_id"] not in done]
    corpus = load_corpus(a.corpus)
    if a.nfc:
        corpus = {k: unicodedata.normalize("NFC", v) for k, v in corpus.items()}
        queries = [{**q, "query": unicodedata.normalize("NFC", q["query"])} for q in queries]
    bm25 = BM25Index(corpus, tokenizer_mode="naive")
    emb = dense = None
    if a.retriever == "e5h":
        emb = MultilingualE5Embedder(model_id=E5, device="cpu")
        emb.load()
        dense = e5_index(a.corpus, corpus, emb)
    verifier = OptionBCPUNLIVerifier(model_id=NLI)
    nv = NvmlPeak().__enter__()
    llm = None
    t_load0 = time.perf_counter()
    if a.placement != "P2":
        llm = Llama(model_path=GGUF[a.gen], n_ctx=8192, n_gpu_layers=LAYERS[a.placement], verbose=False)
    initial_load_s = time.perf_counter() - t_load0
    for q in queries:
        paused = thermal_guard(nv, name)
        rec = {"query_id": q["query_id"], "doc_id": q["doc_id"], "answerable": q["answerable"], "qtype": q["qtype"],
               "thermal_pause_s": paused, **{k: q[k] for k in ("language", "partition", "tier", "answer_in_query") if k in q}}
        t0 = time.perf_counter()
        # retrieval
        if a.retriever == "gold":
            top = [q["doc_id"]]
            rec["retrieval"] = None
        else:
            ranking = bm25.rank_all(q["query"])
            if a.retriever == "e5h":
                qe = emb.encode_queries([q["query"]])[0]
                ranking = weighted_linear_fusion(dense.query_all_ranked(qe), ranking, alpha=0.5)
            top10 = [d for d, _ in ranking[:10]]
            rel = {q["doc_id"]}
            rec["retrieval"] = {"top10": top10, "ndcg10": compute_ndcg_at_k(top10, rel, k=10),
                                "r1": float(top10[:1] == [q["doc_id"]]), "r5": compute_recall_at_k(top10, rel, k=5),
                                "r10": compute_recall_at_k(top10, rel, k=10), "mrr": compute_mrr(top10, rel)}
            top = top10[:2]
        t_ret = time.perf_counter() - t0
        context = "\n\n---\n\n".join(f"[{d}]\n{corpus[d]}" for d in top)
        ctx_dict = {d: corpus[d] for d in top}
        # generation
        try:
            tl = time.perf_counter()
            if a.placement == "P2":
                llm = Llama(model_path=GGUF[a.gen], n_ctx=8192, n_gpu_layers=-1, verbose=False)
            t_load = time.perf_counter() - tl
            tg = time.perf_counter()
            out = llm(prompt(q["query"], context, a.gen, SYSTEM_W2 if a.w2 else SYSTEM), max_tokens=a.max_tokens, temperature=0.0, stop=["<|im_end|>", "<end_of_turn>", "\n", "Question:"])
            raw = out["choices"][0]["text"].strip()
            t_gen = time.perf_counter() - tg
            te = time.perf_counter()
            if a.placement == "P2":
                del llm
                llm = None
                gc.collect()
            t_evict = time.perf_counter() - te
            rec["oom"] = False
        except Exception as e:
            rec.update({"oom": is_oom(e), "error": f"{type(e).__name__}: {str(e)[:300]}"})
            append_jsonl(log, rec)
            llm = None if a.placement == "P2" else llm
            continue
        raw_refusal = (not raw) or any(m in raw for m in REFUSAL_MARKERS)
        cited = "তথ্য অপর্যাপ্ত" if raw_refusal else (raw if "[" in raw else f"{raw} [{top[0]}]")
        tv = time.perf_counter()
        proc = process_citation_forced_answer(cited, verifier, ctx_dict, target_doc_id=q["doc_id"], tau_refuse=TAU, strict_abstention=True)
        t_ver = time.perf_counter() - tv
        # abstain(tau) = raw_refusal or min_entail < tau for tau >= 0.30 (verifier labels Unsupported iff p < 0.30)
        ans = clean(proc["final_answer"])
        rec.update({
            "raw": raw, "raw_refusal": raw_refusal, "final": proc["final_answer"], "abstained": proc["is_abstained"],
            "min_entail": proc["min_entailment_prob"], "cited_top1": top[0],
            "citation_correct": (not raw_refusal) and top[0] == q["doc_id"],
            "em": None if not q["answerable"] else 0.0 if proc["is_abstained"] else max(compute_exact_match(ans, r) for r in q["refs"]) / 100,
            "f1": None if not q["answerable"] else 0.0 if proc["is_abstained"] else max(compute_semantic_f1(ans, r) for r in q["refs"]) / 100,
            "em_raw": None if not q["answerable"] else max(compute_exact_match(clean(raw), r) for r in q["refs"]) / 100,
            "f1_raw": None if not q["answerable"] else max(compute_semantic_f1(clean(raw), r) for r in q["refs"]) / 100,
            "has_placeholder": "নমুনা মান" in raw,
            "lat_ms": {"retrieval": round(1000 * t_ret, 1), "load": round(1000 * t_load, 1), "gen": round(1000 * t_gen, 1),
                       "evict": round(1000 * t_evict, 1), "verify": round(1000 * t_ver, 1),
                       "e2e": round(1000 * (t_ret + t_load + t_gen + t_evict + t_ver), 1)},
            "nvml_peak_mb_so_far": round(nv.peak_mb, 1), "temp_c": nv.temp(),
        })
        append_jsonl(log, rec)
        print(name, q["query_id"], rec["lat_ms"]["e2e"], repr(raw[:40]), flush=True)
    nv.__exit__(None, None, None)
    recs = read_jsonl(log)
    write_json(log.with_suffix(".summary.json"), {
        "run": name, "n": len(recs), "baseline_mb_at_start": round(nv.base_mb, 1),
        "nvml_peak_mb": round(max([r.get("nvml_peak_mb_so_far", 0) for r in recs] + [nv.peak_mb]), 1),
        "initial_load_s": round(initial_load_s, 2), "oom": sum(r.get("oom", False) for r in recs),
        "errors": sum("error" in r for r in recs), "note": "em/f1 None = unanswerable; abstained answerable scored 0",
    })


if __name__ == "__main__":
    main()
