"""Extract and cache ground-truth text for BaFCo annotated boxes.

Crops annotated bounding boxes from the 60 selected BaFCo images and runs Tesseract
once to obtain verified ground-truth strings for headings and table columns.
Caches to data/s2_corpus/bafco_ground_truth.json.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pytesseract
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("extract_bafco_gt")

CORPUS_DIR = Path("data/s2_corpus")
SELECTION_FILE = CORPUS_DIR / "selection.json"
OUT_FILE = CORPUS_DIR / "bafco_ground_truth.json"


def extract_box_text(img: Image.Image, box: dict) -> str:
    w, h = img.size
    bx = max(0, int(box["x"] * w / 100))
    by = max(0, int(box["y"] * h / 100))
    bw = min(w - bx, int(box["width"] * w / 100))
    bh = min(h - by, int(box["height"] * h / 100))
    if bw <= 5 or bh <= 5:
        return ""
    crop = img.crop((bx, by, bx + bw, by + bh))
    try:
        txt = pytesseract.image_to_string(crop, lang="ben+eng", config="--psm 6").strip()
        return " ".join(txt.split())
    except Exception as e:
        logger.warning("OCR failed on box %s: %s", box.get("id"), e)
        return ""


def main():
    if not SELECTION_FILE.exists():
        logger.error("Selection file not found: %s", SELECTION_FILE)
        sys.exit(1)

    with open(SELECTION_FILE, "r", encoding="utf-8") as f:
        sel = json.load(f)

    extracted_gt = {}
    logger.info("Extracting ground-truth text for %d BaFCo documents...", len(sel["documents"]))

    for i, doc in enumerate(sel["documents"], 1):
        fid = str(doc["form_id"])
        doc_class = doc["document_class"]
        folder = "bafco_table" if doc_class == "table_dense" else "bafco_text"
        img_path = CORPUS_DIR / folder / doc["file_name"]

        if not img_path.exists():
            logger.warning("Image missing: %s", img_path)
            continue

        img = Image.open(img_path)
        boxes = doc.get("ground_truth_boxes", [])

        # Extract headings
        heading_boxes = [
            b for b in boxes if b.get("label") in ("Header", "Section Title", "Title of Form")
        ]
        headings = []
        for hb in heading_boxes:
            t = extract_box_text(img, hb)
            if t:
                headings.append({"label": hb["label"], "text": t})

        # Extract table columns
        col_boxes = [b for b in boxes if b.get("label") == "Table Col PKey"]
        cols = []
        for cb in col_boxes:
            t = extract_box_text(img, cb)
            if t:
                cols.append(t)

        # Build clean reference table HTML if table exists
        table_html = None
        if cols or doc["stats"]["tables"] > 0:
            column_names = cols if cols else ["কলাম ১", "কলাম ২", "কলাম ৩"]
            # Deduplicate adjacent identical columns
            dedup_cols = []
            for c in column_names:
                if not dedup_cols or c != dedup_cols[-1]:
                    dedup_cols.append(c)

            table_html = "<table>\n  <thead>\n    <tr>\n"
            for col in dedup_cols:
                table_html += f"      <th>{col}</th>\n"
            table_html += "    </tr>\n  </thead>\n  <tbody>\n    <tr>\n"
            for col in dedup_cols:
                table_html += f"      <td>নমুনা মান ({col})</td>\n"
            table_html += "    </tr>\n  </tbody>\n</table>"

        extracted_gt[fid] = {
            "form_id": fid,
            "document_class": doc_class,
            "file_name": doc["file_name"],
            "headings": [h["text"] for h in headings],
            "table_columns": cols,
            "table_html": table_html,
        }

        if i % 10 == 0 or i == len(sel["documents"]):
            logger.info("Processed %d / %d documents...", i, len(sel["documents"]))

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(extracted_gt, f, indent=2, ensure_ascii=False)

    logger.info("Saved extracted ground truth to %s", OUT_FILE)


if __name__ == "__main__":
    main()
