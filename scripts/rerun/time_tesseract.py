"""CPU time per page for A, L, A11 and L11, taken in one session with the order rotated per page (amendment row 2026-12-16 16:19)."""
import statistics as st, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import pytesseract  # noqa: E402
from PIL import Image  # noqa: E402
from common import OUT, append_jsonl, done_keys, pages, read_jsonl, write_json  # noqa: E402
from zerocloud.parsing.layout_md import Box, boxes_to_markdown  # noqa: E402


def layout(img, cfg):
    d = pytesseract.image_to_data(img, lang="ben+eng", config=cfg, output_type=pytesseract.Output.DICT)
    return boxes_to_markdown([Box(d["left"][i], d["top"][i], d["left"][i] + d["width"][i], d["top"][i] + d["height"][i], d["text"][i])
                              for i in range(len(d["text"])) if str(d["text"][i]).strip() and float(d["conf"][i]) >= 0])


FN = {"A": lambda im: pytesseract.image_to_string(im, lang="ben+eng"), "L": lambda im: layout(im, ""),
      "A11": lambda im: pytesseract.image_to_string(im, lang="ben+eng", config="--psm 11"), "L11": lambda im: layout(im, "--psm 11")}
log = OUT / "time_tesseract.jsonl"
done = done_keys(log, "page_id")
for n, p in enumerate(pages()):
    if p["page_id"] in done:
        continue
    img = Image.open(p["path"])
    img.load()
    rec, names = {"page_id": p["page_id"], "label": p["label"]}, list(FN)
    for c in names[n % 4:] + names[:n % 4]:
        t = time.perf_counter()
        text = FN[c](img)
        rec[f"{c}_s"], rec[f"{c}_chars"] = round(time.perf_counter() - t, 3), len(text)
    append_jsonl(log, rec)
rows = read_jsonl(log)
assert len(rows) == 75
write_json(OUT / "time_tesseract_summary.json", {c: {"total_s": round(sum(r[f"{c}_s"] for r in rows), 1), "median_s": round(st.median(r[f"{c}_s"] for r in rows), 3)} for c in FN})
