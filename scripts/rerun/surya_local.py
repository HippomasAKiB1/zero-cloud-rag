"""Feasibility probe of Surya OCR 0.17.1 on the target laptop (amendment row 2026-12-15, arm SL). Resumes by page.
Run with the separate Surya environment:  python scripts/rerun/surya_local.py --stage 1|2 [--device cuda|cpu] [--fp32]"""
import argparse, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--fp32", action="store_true")
ap.add_argument("--det-fp32", action="store_true", help="FP32 text detector, recogniser in the library default precision")
ap.add_argument("--degraded", action="store_true", help="the 15 damaged Khatian pages written by parse_degraded.py (amendment row 2026-12-16, SLd)")
a = ap.parse_args()
os.environ.update(TORCH_DEVICE=a.device, DETECTOR_BATCH_SIZE="1", RECOGNITION_BATCH_SIZE="8", MODEL_CACHE_DIR=os.environ.get("MODEL_CACHE_DIR", "E:/hf_models/surya"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
import transformers  # noqa: E402
from PIL import Image  # noqa: E402
from common import OUT, NvmlPeak, append_jsonl, is_oom, pages, read_jsonl, thermal_guard  # noqa: E402
from surya.detection import DetectionPredictor  # noqa: E402
from surya.foundation import FoundationPredictor  # noqa: E402
from surya.recognition import RecognitionPredictor  # noqa: E402

tag = f"surya_local_{a.device}" + ("_fp32" if a.fp32 else "_detfp32" if a.det_fp32 else "") + ("_probe" if a.stage == 1 else "") + ("_degraded" if a.degraded else "")
log = OUT / f"{tag}.jsonl"
done = {r["page_id"] for r in read_jsonl(log)} if log.exists() else set()
todo = [p for p in pages() if p["page_id"] not in done and (a.stage == 2 or p["page_id"] in ("1254", "1918", "khatian_synthetic_01"))]
if a.degraded:
    todo = [{**p, "path": OUT / "degraded_pages" / f"{p['page_id']}.png"} for p in todo if p["label"] == "khatian_synthetic"]
with NvmlPeak() as nv:
    base = nv.base_mb
    t = time.perf_counter()
    kw = {"dtype": torch.float32} if a.fp32 else {}
    found, det = FoundationPredictor(**kw), DetectionPredictor(**({"dtype": torch.float32} if a.fp32 or a.det_fp32 else {}))
    rec = RecognitionPredictor(found)
    env = {"load_s": round(time.perf_counter() - t, 1), "torch": torch.__version__, "transformers": transformers.__version__,
           "dtype": str(found.model.dtype), "det_dtype": str(det.model.dtype), "base_mb": round(base, 1), "after_load_mb": round(nv.used_mb(), 1)}
    print(env, flush=True)
    for p in todo:
        paused = thermal_guard(nv, tag)
        img = Image.open(p["path"]).convert("RGB")
        t = time.perf_counter()
        r = {"page_id": p["page_id"], "label": p["label"], "thermal_pause_s": paused, "oom": False, "env": env}
        try:
            pred = rec([img], det_predictor=det)[0]
            r["lines"] = [{"text": l.text, "bbox": [float(v) for v in l.bbox], "confidence": float(l.confidence)} for l in pred.text_lines]
        except Exception as e:
            r.update(oom=is_oom(e), error=f"{type(e).__name__}: {str(e)[:300]}")
        r.update(s=round(time.perf_counter() - t, 2), nvml_peak_mb_so_far=round(nv.peak_mb, 1), temp_c=nv.temp())
        append_jsonl(log, r)
        print(p["page_id"], len(r.get("lines", [])), r["s"], r["nvml_peak_mb_so_far"], r.get("error", ""), flush=True)
