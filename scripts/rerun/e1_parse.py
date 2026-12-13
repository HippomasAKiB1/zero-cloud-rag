"""E1/E2: real parsing + measured ingestion policies (amendment A-2026-12-13).

  python scripts/rerun/e1_parse.py --policy P0      # Tesseract flat (A) + Tesseract-layout (L), CPU only
  python scripts/rerun/e1_parse.py --policy P3      # Florence-2 loaded once, all 75 pages -> condition B text
  python scripts/rerun/e1_parse.py --policy P2      # Florence-2 loaded/freed per page, all 75 pages
  python scripts/rerun/e1_parse.py --policy P5      # classifier; Florence-2 once for GPU-routed pages, Tesseract for the rest
  python scripts/rerun/e1_parse.py --probe          # co-residency probe: Florence-2 + Qwen2.5-1.5B on GPU together

Outputs: results/rerun/parse/{A,L,B}/<page_id>.md, results/rerun/ingest_<policy>.jsonl (+ _summary.json).
The parser never opens a ground-truth file.
"""
from __future__ import annotations

import argparse
import gc
import os
import hashlib
import sys
import time
from pathlib import Path

import torch  # noqa: F401  (load CUDA DLLs before llama_cpp on Windows)
import pytesseract
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FLORENCE, OUT, PARSE_DIR, NvmlPeak, append_jsonl, done_keys, is_oom, pages, read_jsonl, thermal_guard, write_json  # noqa: E402
from zerocloud.parsing.layout_md import Box, boxes_to_markdown  # noqa: E402
from zerocloud.scheduler.gating import AdaptiveGatingClassifier, RouteTarget  # noqa: E402

TASK = "<OCR_WITH_REGION>"
MAX_NEW_TOKENS = int(os.environ.get("FLORENCE_MAX_NEW_TOKENS", "1024"))  # 4096 only for the post-hoc B4k arm
B_COND = "B" if MAX_NEW_TOKENS == 1024 else f"B{MAX_NEW_TOKENS // 1024}k"
TAG = "" if MAX_NEW_TOKENS == 1024 else f"_{MAX_NEW_TOKENS // 1024}k"


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def parse_a(img: Image.Image) -> str:
    return pytesseract.image_to_string(img, lang="ben+eng")


def parse_l(img: Image.Image) -> str:
    d = pytesseract.image_to_data(img, lang="ben+eng", output_type=pytesseract.Output.DICT)
    boxes = [Box(d["left"][i], d["top"][i], d["left"][i] + d["width"][i], d["top"][i] + d["height"][i], d["text"][i])
             for i in range(len(d["text"])) if str(d["text"][i]).strip() and float(d["conf"][i]) >= 0]
    return boxes_to_markdown(boxes)


def load_florence():
    from transformers import AutoModelForCausalLM, AutoProcessor
    proc = AutoProcessor.from_pretrained(FLORENCE, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(FLORENCE, torch_dtype=torch.float16, trust_remote_code=True).eval()
    try:
        model.to("cuda")
    except torch.OutOfMemoryError:
        # bulk .to() sporadically OOMs under WDDM with GBs free (pilot 2026-12-13); per-tensor moves succeed
        gc.collect(); torch.cuda.empty_cache()
        for t in list(model.parameters()) + list(model.buffers()):
            t.data = t.data.to("cuda")
    torch.cuda.synchronize()
    return model, proc


def free_florence(model, proc):
    del model, proc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def parse_b(model, proc, img: Image.Image):
    """Florence-2 regions -> Tesseract reads each crop (Florence-2 has no Bengali vocabulary) -> Markdown."""
    img = img.convert("RGB")
    inputs = proc(text=TASK, images=img, return_tensors="pt").to("cuda", torch.float16)
    t0 = time.perf_counter()
    with torch.no_grad():
        ids = model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                             max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1)
    torch.cuda.synchronize()
    t_vlm = time.perf_counter() - t0
    raw = proc.batch_decode(ids, skip_special_tokens=False)[0]
    parsed = proc.post_process_generation(raw, task=TASK, image_size=(img.width, img.height))[TASK]
    t1 = time.perf_counter()
    boxes = []
    for q in parsed.get("quad_boxes", []):
        xs, ys = q[0::2], q[1::2]
        x0, y0, x1, y1 = max(0, min(xs) - 2), max(0, min(ys) - 2), min(img.width, max(xs) + 2), min(img.height, max(ys) + 2)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        txt = pytesseract.image_to_string(img.crop((x0, y0, x1, y1)), lang="ben+eng", config="--psm 7").strip()
        boxes.append(Box(x0, y0, x1, y1, txt))
    t_ocr = time.perf_counter() - t1
    return boxes_to_markdown(boxes), {"vlm_s": round(t_vlm, 3), "crop_ocr_s": round(t_ocr, 3),
                                      "n_regions": len(parsed.get("quad_boxes", [])), "n_tokens": int(ids.shape[1]),
                                      "ended_eos": int(ids[0, -1]) == int(model.generation_config.eos_token_id or proc.tokenizer.eos_token_id),
                                      "dup_quads": len(parsed.get("quad_boxes", [])) - len({tuple(round(v) for v in q) for q in parsed.get("quad_boxes", [])})}


def save(cond: str, pid: str, text: str):
    p = PARSE_DIR / cond / f"{pid}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def run(policy: str):
    log = OUT / f"ingest_{policy}{TAG}.jsonl"
    done = done_keys(log, "page_id")
    todo = [p for p in pages() if p["page_id"] not in done]
    clf = AdaptiveGatingClassifier()
    model = proc = None
    nv = NvmlPeak().__enter__()
    try:
        if policy == "P5":
            decisions = {}
            for p in todo:
                d = clf.classify(Path(p["path"]))
                decisions[p["page_id"]] = d
            gpu_ids = {k for k, d in decisions.items() if d.target == RouteTarget.GPU_VLM}
            todo = sorted(todo, key=lambda p: p["page_id"] in gpu_ids)  # CPU pages first, then one GPU phase
        for p in todo:
            img = Image.open(p["path"])
            paused = 0.0 if policy == "P0" else thermal_guard(nv, f"ingest_{policy}_{p['page_id']}")  # P0 is CPU-only
            rec = {"page_id": p["page_id"], "label": p["label"], "policy": policy, "thermal_pause_s": paused}
            t0 = time.perf_counter()
            route = "cpu"
            try:
                if policy == "P5":
                    d = decisions[p["page_id"]]
                    rec["classifier_ms"] = round(d.classifier_latency_ms, 2)
                    rec["classifier_features"] = d.features.to_dict()
                    route = "gpu" if p["page_id"] in gpu_ids else "cpu"
                elif policy in ("P2", "P3"):
                    route = "gpu"
                rec["route"] = route
                if route == "cpu":
                    ta = time.perf_counter()
                    text = parse_a(img)
                    rec["parse_s"] = round(time.perf_counter() - ta, 3)
                    if policy == "P0":
                        save("A", p["page_id"], text)
                        tl = time.perf_counter()
                        save("L", p["page_id"], parse_l(img))
                        rec["parse_L_s"] = round(time.perf_counter() - tl, 3)  # reported separately, not in P0 wall
                    rec["text_sha"] = sha(text)
                else:
                    swap = 0.0
                    if model is None:
                        ts = time.perf_counter()
                        model, proc = load_florence()
                        swap = time.perf_counter() - ts
                    rec["swap_load_s"] = round(swap, 3)
                    text, info = parse_b(model, proc, img)
                    rec.update(info)
                    rec["text_sha"] = sha(text)
                    if policy == "P3":
                        save(B_COND, p["page_id"], text)
                    if policy == "P2":
                        te = time.perf_counter()
                        free_florence(model, proc)
                        model = proc = None
                        rec["swap_evict_s"] = round(time.perf_counter() - te, 3)
                rec["oom"] = False
            except Exception as e:  # count OOMs, keep going
                rec["oom"] = is_oom(e)
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                if model is not None and policy == "P2":
                    free_florence(model, proc)
                    model = proc = None
            if policy == "P0" and "parse_L_s" in rec:
                rec["wall_s"] = round(time.perf_counter() - t0 - rec["parse_L_s"], 3)
            else:
                rec["wall_s"] = round(time.perf_counter() - t0, 3)
            if policy == "P5":  # classification ran before the loop; charge it to its page
                rec["wall_s"] = round(rec["wall_s"] + rec.get("classifier_ms", 0) / 1000, 3)
            rec["nvml_peak_mb_so_far"] = round(nv.peak_mb, 1)
            rec["temp_c"] = nv.temp()
            append_jsonl(log, rec)
            print(policy, p["page_id"], route, rec["wall_s"], flush=True)
    finally:
        if model is not None:
            free_florence(model, proc)
        nv.__exit__(None, None, None)
    recs = read_jsonl(log)
    write_json(OUT / f"ingest_{policy}{TAG}_summary.json", {
        "policy": policy, "pages": len(recs), "baseline_mb_at_start": round(nv.base_mb, 1),
        "nvml_peak_mb": round(max(r["nvml_peak_mb_so_far"] for r in recs), 1),
        "total_wall_s": round(sum(r["wall_s"] for r in recs), 2),
        "throughput_ppm": round(60 * len(recs) / sum(r["wall_s"] for r in recs), 3),
        "gpu_pages": sum(r.get("route") == "gpu" for r in recs),
        "loads": sum(1 for r in recs if r.get("swap_load_s", 0) > 0),
        "oom": sum(r.get("oom", False) for r in recs), "errors": sum("error" in r for r in recs),
        "thermal_pause_s": round(sum(r.get("thermal_pause_s", 0) for r in recs), 1),
    })


def probe():
    """Florence-2 + Qwen2.5-1.5B both resident on the GPU: one page then one query."""
    from llama_cpp import Llama
    rec = {"probe": "co_residency"}
    nv = NvmlPeak().__enter__()
    try:
        model, proc = load_florence()
        rec["after_florence_mb"] = round(nv.used_mb(), 1)
        llm = Llama(model_path="models/qwen2.5-1.5b-instruct-q4_k_m.gguf", n_ctx=8192, n_gpu_layers=-1, verbose=False)
        rec["after_both_loaded_mb"] = round(nv.used_mb(), 1)
        img = Image.open(pages()[0]["path"])
        t0 = time.perf_counter()
        parse_b(model, proc, img)
        rec["page_s"] = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()
        llm("<|im_start|>user\n" + "ক " * 1500 + "<|im_end|>\n<|im_start|>assistant\n", max_tokens=24, temperature=0.0)
        rec["query_s"] = round(time.perf_counter() - t0, 2)
        rec["oom"] = False
    except Exception as e:
        rec["oom"] = is_oom(e)
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    nv.__exit__(None, None, None)
    rec["baseline_mb"] = round(nv.base_mb, 1)
    rec["nvml_peak_mb"] = round(nv.peak_mb, 1)
    rec["total_mb"] = round(pynvml_total(), 1)
    write_json(OUT / "coresidency_probe.json", rec)
    print(rec)


def pynvml_total():
    import pynvml
    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).total / 2**20


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["P0", "P2", "P3", "P5"])
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    probe() if a.probe else run(a.policy)
