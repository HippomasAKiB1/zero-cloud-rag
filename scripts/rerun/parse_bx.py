"""Condition BX (and BXd on the scan-like copies): B with a 4,096-token cap on the 15 Khatian pages (amendment row 2026-12-16, BX).
The 60 BaFCo pages are copied from B, so retrieval still runs over 75 pages. Resumes per page."""
import os, shutil, sys, time
from pathlib import Path
os.environ["FLORENCE_MAX_NEW_TOKENS"] = "4096"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from e1_parse import MAX_NEW_TOKENS, load_florence, parse_b  # noqa: E402  (imports torch first)
from PIL import Image  # noqa: E402
from common import OUT, PARSE_DIR, REP, NvmlPeak, append_jsonl, done_keys, pages, read_jsonl, thermal_guard  # noqa: E402

assert MAX_NEW_TOKENS == 4096
log = OUT / "ingest_BX.jsonl"
todo = []
for cond in ("BX",) if REP else ("BX", "BXd"):
    (PARSE_DIR / cond).mkdir(parents=True, exist_ok=True)
    for p in pages():
        if p["label"] != "khatian_synthetic":
            shutil.copyfile(PARSE_DIR / "B" / f"{p['page_id']}.md", PARSE_DIR / cond / f"{p['page_id']}.md")
        else:
            todo.append((cond, p["page_id"], p["path"] if cond == "BX" else OUT / "degraded_pages" / f"{p['page_id']}.png"))
done = done_keys(log, "key")
with NvmlPeak() as nv:
    model, proc = load_florence()
    for cond, pid, path in todo:
        if f"{cond}/{pid}" in done:
            continue
        thermal_guard(nv, f"{cond}_{pid}")
        t = time.perf_counter()
        md, info = parse_b(model, proc, Image.open(path))
        (PARSE_DIR / cond / f"{pid}.md").write_text(md, encoding="utf-8")
        append_jsonl(log, {"key": f"{cond}/{pid}", "cond": cond, "page_id": pid, **info, "wall_s": round(time.perf_counter() - t, 2), "nvml_peak_mb_so_far": round(nv.peak_mb, 1)})
        print(cond, pid, info["n_tokens"], info["n_regions"], flush=True)
assert len(read_jsonl(log)) == len(todo)
