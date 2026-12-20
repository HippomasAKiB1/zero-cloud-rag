"""Condition ST (amendment R.4, exploratory): the words of S placed in the cells that Surya's own table recogniser finds.
The layout model crops the tables, the table model returns rows and columns, every stored Surya text line inside a table goes
into the cell it overlaps most, and the table is written as Markdown. Words are exactly those of S; a page where no table is
found keeps the text of S. Writes surya_table.jsonl (resumes by page) and parse/ST/<page>.md.
Run with the Surya environment and REP set:  REP=dev|test python scripts/rerun/surya_table.py [--fp32]"""
import argparse, os, sys, time
from pathlib import Path

os.environ.update(TORCH_DEVICE="cuda", LAYOUT_BATCH_SIZE="1", TABLE_REC_BATCH_SIZE="4", MODEL_CACHE_DIR=os.environ.get("MODEL_CACHE_DIR", "E:/hf_models/surya"))
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from zerocloud.parsing.layout_md import Box, boxes_to_markdown  # noqa: E402


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def table_md(cells, lines):
    """cells: {row, col, bbox}; lines: {bbox, text}. Every line goes to the cell it overlaps most, else to the nearest cell centre."""
    n, w = max(c["row"] for c in cells) + 1, max(c["col"] for c in cells) + 1
    grid = [[[] for _ in range(w)] for _ in range(n)]
    for ln in lines:
        b = ln["bbox"]
        best = max(cells, key=lambda c: (overlap(b, c["bbox"]), -sum((p - q) ** 2 for p, q in zip(centre(b), centre(c["bbox"])))))
        grid[best["row"]][best["col"]].append(ln)
    rows = [[" ".join(x["text"].strip() for x in sorted(c, key=lambda x: (x["bbox"][1], x["bbox"][0]))).replace("|", "/") for c in r] for r in grid]
    out = ["| " + " | ".join(r) + " |" for r in rows if any(r)]
    return "\n".join(out[:1] + ["| " + " | ".join(["---"] * w) + " |"] + out[1:])


def to_text(lines):
    return boxes_to_markdown([Box(*x["bbox"], x["text"]) for x in lines]).strip()


def page_md(lines, tables):
    """tables: {bbox, cells}, boxes in page pixels. Text outside the tables goes through the frozen layout routine, above or below them."""
    parts, rest = [], [x for x in lines if x["text"].strip()]
    for t in sorted((t for t in tables if t["cells"]), key=lambda t: t["bbox"][1]):
        b, above, inside, left = t["bbox"], [], [], []
        for x in rest:
            cx, cy = centre(x["bbox"])
            (inside if b[0] <= cx <= b[2] and b[1] <= cy <= b[3] else above if cy < b[1] else left).append(x)
        if inside:
            parts += [to_text(above), table_md(t["cells"], inside)]
            rest = left
    return "\n\n".join(p for p in [*parts, to_text(rest)] if p) + "\n"


_c = [{"row": r, "col": c, "bbox": [c * 10, r * 10, c * 10 + 10, r * 10 + 10]} for r in range(2) for c in range(2)]
_l = [{"bbox": [x, y, x + 5, y + 5], "text": t} for x, y, t in ((1, 1, "h1"), (12, 1, "h2"), (1, 12, "a"), (13, 12, "b"), (1, -20, "top"))]
assert page_md(_l, [{"bbox": [0, 0, 20, 20], "cells": _c}]) == "top\n\n| h1 | h2 |\n| --- | --- |\n| a | b |\n"


def words_of(md):
    return sorted(w for w in md.replace("|", " ").split() if set(w) != {"-"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", action="store_true", help="table model in full precision")
    a = ap.parse_args()
    import torch
    from PIL import Image
    from common import OUT, PARSE_DIR, REP, NvmlPeak, append_jsonl, pages, read_jsonl, thermal_guard
    from surya.common.util import expand_bbox
    from surya.foundation import FoundationPredictor
    from surya.layout import LayoutPredictor
    from surya.settings import settings
    from surya.table_rec import TableRecPredictor
    assert REP, "set REP=dev or REP=test"
    log = OUT / "surya_table.jsonl"
    done = {r["page_id"] for r in read_jsonl(log)} if log.exists() else set()
    new = [p for p in pages() if p["label"] == "khatian_synthetic"]
    with NvmlPeak() as nv:
        layout = LayoutPredictor(FoundationPredictor(checkpoint=settings.LAYOUT_MODEL_CHECKPOINT))
        rec = TableRecPredictor(**({"dtype": torch.float32} if a.fp32 else {}))
        for p in new:
            if p["page_id"] in done:
                continue
            thermal_guard(nv, "surya_table")
            img, t = Image.open(p["path"]).convert("RGB"), time.perf_counter()
            tabs = []
            for b in [expand_bbox(x.bbox) for x in layout([img])[0].bboxes if x.label in ("Table", "TableOfContents")]:
                crop = [int(v) for v in b]
                cells = [{"row": c.row_id, "col": c.col_id, "bbox": [float(v) + crop[i % 2] for i, v in enumerate(c.bbox)]}
                         for c in rec([img.crop(crop)])[0].unmerged_cells]
                tabs.append({"bbox": [float(v) for v in b], "cells": cells})
            append_jsonl(log, {"page_id": p["page_id"], "tables": tabs, "s": round(time.perf_counter() - t, 2),
                               "dtype": str(rec.model.dtype), "nvml_peak_mb_so_far": round(nv.peak_mb, 1)})
    tables = {r["page_id"]: r["tables"] for r in read_jsonl(log)}
    lines = {r["page_id"]: r["lines"] for r in read_jsonl(OUT / "surya_local_cuda_detfp32.jsonl")}
    (PARSE_DIR / "ST").mkdir(exist_ok=True)
    for p in pages():
        n = p["page_id"]
        s = (PARSE_DIR / "S" / f"{n}.md").read_text(encoding="utf-8")
        md = page_md(lines[n], tables[n]) if any(t["cells"] for t in tables.get(n, [])) else s
        assert words_of(md) == words_of(s), n
        (PARSE_DIR / "ST" / f"{n}.md").write_text(md, encoding="utf-8")
        if n in tables:
            print(n, [(max((c["row"] for c in t["cells"]), default=-1) + 1, max((c["col"] for c in t["cells"]), default=-1) + 1) for t in tables[n]])


if __name__ == "__main__":
    main()
