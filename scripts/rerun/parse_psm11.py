"""Conditions A11, L11 and L11x2 (amendment row 2026-12-15): Tesseract in sparse-text mode (--psm 11), CPU only.
A11 = flat text, L11 = word boxes -> frozen layout_md, L11x2 = L11 on the image enlarged twice. Otherwise as parse_a / parse_l."""
import sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import pytesseract  # noqa: E402
from PIL import Image  # noqa: E402
from common import OUT, PARSE_DIR, append_jsonl, done_keys, pages, read_jsonl, write_json  # noqa: E402
from zerocloud.parsing.layout_md import Box, boxes_to_markdown  # noqa: E402

KW = dict(lang="ben+eng", config="--psm 11")


def layout(img, scale=1):
    d = pytesseract.image_to_data(img if scale == 1 else img.convert("RGB").resize((img.width * scale, img.height * scale)), output_type=pytesseract.Output.DICT, **KW)
    return boxes_to_markdown([Box(d["left"][i] / scale, d["top"][i] / scale, (d["left"][i] + d["width"][i]) / scale,
                                  (d["top"][i] + d["height"][i]) / scale, d["text"][i])
                              for i in range(len(d["text"])) if str(d["text"][i]).strip() and float(d["conf"][i]) >= 0])


log = OUT / "ingest_psm11.jsonl"
done = done_keys(log, "page_id")
for p in pages():
    if p["page_id"] in done:
        continue
    img = Image.open(p["path"])
    rec = {"page_id": p["page_id"], "label": p["label"]}
    for c, fn in (("A11", lambda: pytesseract.image_to_string(img, **KW)), ("L11", lambda: layout(img)), ("L11x2", lambda: layout(img, 2))):
        t = time.perf_counter()
        txt = fn()
        rec[f"{c}_s"] = round(time.perf_counter() - t, 3)
        (PARSE_DIR / c).mkdir(parents=True, exist_ok=True)
        (PARSE_DIR / c / f"{p['page_id']}.md").write_text(txt, encoding="utf-8")
    append_jsonl(log, rec)
    print(rec, flush=True)
recs = read_jsonl(log)
assert len(recs) == len(pages())
write_json(OUT / "ingest_psm11_summary.json", {c: {"total_s": round(sum(r[f"{c}_s"] for r in recs), 1), "pages_per_min": round(60 * len(recs) / sum(r[f"{c}_s"] for r in recs), 2)}
                                               for c in ("A11", "L11", "L11x2")})
