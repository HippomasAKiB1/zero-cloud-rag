"""Replication (Track-4), CPU steps before the other parsers. Needs REP=dev|test.
  seed   the 60 BaFCo pages keep the text they already have: copies it, and the log rows, from results/rerun (S: the laptop run with the FP32 detector)
  L      Tesseract layout text of the new pages"""
import shutil, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from common import OUT, PARSE_DIR, REP, ROOT, append_jsonl, pages, read_jsonl  # noqa: E402

assert REP
OLD = ROOT / "results" / "rerun"
real = [p["page_id"] for p in pages() if p["label"] != "khatian_synthetic"]
if sys.argv[1] == "seed":
    for cond in ("L", "A11", "L11", "B", "C"):
        (PARSE_DIR / cond).mkdir(parents=True, exist_ok=True)
        for p in real:
            shutil.copyfile(OLD / "parse" / cond / f"{p}.md", PARSE_DIR / cond / f"{p}.md")
    for name in ("ingest_psm11", "ingest_C", "surya_local_cuda_detfp32"):
        if not (OUT / f"{name}.jsonl").exists():
            rows = [r for r in read_jsonl(OLD / f"{name}.jsonl") if r["page_id"] in real and r.get("cond", "C") == "C"]
            assert len(rows) == 60, (name, len(rows))
            for r in rows:
                append_jsonl(OUT / f"{name}.jsonl", r)
else:
    assert sys.argv[1] == "L"
    from e1_parse import parse_l
    from PIL import Image
    for p in pages():
        f = PARSE_DIR / "L" / f"{p['page_id']}.md"
        if not f.exists():
            f.write_text(parse_l(Image.open(p["path"])), encoding="utf-8")
print("ok", sys.argv[1])
