"""Hydrates and partitions 60 real documents from Mausul/bafco for S2 benchmark.

Deterministic selection:
  - 30 Table-dense forms: >=1 Table element with Table Col PKey and Table Row Value children.
  - 30 Text-dense forms: 0 Table elements with Header/Section Title/Text Block elements.
  - Fixed seed: 42.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

from huggingface_hub import hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("hydrate_s2_corpus")

SEED = 42
REPO_ID = "Mausul/bafco"
REPO_TYPE = "dataset"
ANNOTATIONS_FILE = "bafco_dla/all_annotations.json"

CORPUS_ROOT = Path("data/s2_corpus")
TABLE_DIR = CORPUS_ROOT / "bafco_table"
TEXT_DIR = CORPUS_ROOT / "bafco_text"
SELECTION_FILE = CORPUS_ROOT / "selection.json"
README_FILE = CORPUS_ROOT / "README.md"


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def extract_form_stats(form: Dict[str, Any]) -> Tuple[int, int, int, int, int]:
    boxes = [b for pg in form.get("pages", []) for b in pg.get("boxes", [])]
    tables = [b for b in boxes if b.get("label") == "Table"]
    col_pkeys = [b for b in boxes if b.get("label") == "Table Col PKey"]
    row_vals = [b for b in boxes if b.get("label") == "Table Row Value"]
    headers = [b for b in boxes if b.get("label") in ("Header", "Section Title", "Title of Form")]
    return len(tables), len(col_pkeys), len(row_vals), len(headers), len(boxes)


def select_and_hydrate_corpus() -> Dict[str, Any]:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading annotations from %s...", REPO_ID)
    ann_path = hf_hub_download(repo_id=REPO_ID, filename=ANNOTATIONS_FILE, repo_type=REPO_TYPE)
    with open(ann_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    forms: List[Dict[str, Any]] = data if isinstance(data, list) else list(data.values())
    logger.info("Loaded %d forms from BaFCo annotation index.", len(forms))

    table_candidates: List[Tuple[Dict[str, Any], int, int, int, int, int]] = []
    text_candidates: List[Tuple[Dict[str, Any], int, int, int, int, int]] = []

    for f in forms:
        n_t, n_c, n_r, n_h, n_all = extract_form_stats(f)
        if not f.get("local_images"):
            continue
        # Table-dense: Table element + Col PKey + Row Value
        if n_t >= 1 and n_c >= 1 and n_r >= 2:
            table_candidates.append((f, n_t, n_c, n_r, n_h, n_all))
        # Text-dense: No tables, but headers and text fields
        elif n_t == 0 and n_h >= 1 and n_all >= 6:
            text_candidates.append((f, n_t, n_c, n_r, n_h, n_all))

    logger.info(
        "Candidate pool: %d table-dense forms, %d text-dense forms.",
        len(table_candidates),
        len(text_candidates),
    )

    # Sort deterministically by id before sampling
    table_candidates.sort(key=lambda x: str(x[0]["id"]))
    text_candidates.sort(key=lambda x: str(x[0]["id"]))

    rng = random.Random(SEED)
    # Prefer table candidates with higher table and cell counts
    table_candidates.sort(key=lambda x: (x[1], x[2] + x[3]), reverse=True)
    # Take top candidates shuffled with seed
    top_table = table_candidates[:45]
    rng.shuffle(top_table)
    selected_table = top_table[:30]

    # Sample text candidates deterministically
    rng.shuffle(text_candidates)
    selected_text = text_candidates[:30]

    manifest_docs: List[Dict[str, Any]] = []

    # Hydrate table-dense documents
    logger.info("Hydrating 30 table-dense BaFCo documents...")
    for idx, (f, n_t, n_c, n_r, n_h, n_all) in enumerate(selected_table, start=1):
        doc_id = str(f["id"])
        img_rel = f["local_images"][0]
        hf_img_path = f"bafco_dla/{img_rel}"
        downloaded_img = hf_hub_download(repo_id=REPO_ID, filename=hf_img_path, repo_type=REPO_TYPE)

        dest_name = f"bafco_table_{idx:02d}_id{doc_id}.jpg"
        dest_path = TABLE_DIR / dest_name
        shutil.copy2(downloaded_img, dest_path)
        sha = compute_sha256(dest_path)

        justification = (
            f"Form {doc_id}: {n_t} table(s), {n_c} column header(s), {n_r} row value(s), "
            f"{n_all} total annotated elements; high tabular complexity."
        )

        manifest_docs.append(
            {
                "index": idx,
                "document_class": "table_dense",
                "form_id": doc_id,
                "domain": f.get("domain", "general"),
                "file_name": dest_name,
                "relative_path": f"bafco_table/{dest_name}",
                "sha256": sha,
                "justification": justification,
                "stats": {
                    "tables": n_t,
                    "col_pkeys": n_c,
                    "row_values": n_r,
                    "headers": n_h,
                    "total_boxes": n_all,
                },
                "ground_truth_boxes": f.get("pages", [{}])[0].get("boxes", []),
            }
        )

    # Hydrate text-dense documents
    logger.info("Hydrating 30 text-dense BaFCo documents...")
    for idx, (f, n_t, n_c, n_r, n_h, n_all) in enumerate(selected_text, start=1):
        doc_id = str(f["id"])
        img_rel = f["local_images"][0]
        hf_img_path = f"bafco_dla/{img_rel}"
        downloaded_img = hf_hub_download(repo_id=REPO_ID, filename=hf_img_path, repo_type=REPO_TYPE)

        dest_name = f"bafco_text_{idx:02d}_id{doc_id}.jpg"
        dest_path = TEXT_DIR / dest_name
        shutil.copy2(downloaded_img, dest_path)
        sha = compute_sha256(dest_path)

        justification = (
            f"Form {doc_id}: 0 tables, {n_h} header/title element(s), {n_all} narrative/form elements; "
            f"dense textual administrative layout."
        )

        manifest_docs.append(
            {
                "index": idx + 30,
                "document_class": "text_dense",
                "form_id": doc_id,
                "domain": f.get("domain", "general"),
                "file_name": dest_name,
                "relative_path": f"bafco_text/{dest_name}",
                "sha256": sha,
                "justification": justification,
                "stats": {
                    "tables": n_t,
                    "col_pkeys": n_c,
                    "row_values": n_r,
                    "headers": n_h,
                    "total_boxes": n_all,
                },
                "ground_truth_boxes": f.get("pages", [{}])[0].get("boxes", []),
            }
        )

    selection_metadata = {
        "dataset_name": "BaFCo S2 Benchmark Subset",
        "source_repo": REPO_ID,
        "selection_seed": SEED,
        "total_documents": len(manifest_docs),
        "classes": {
            "table_dense": 30,
            "text_dense": 30,
        },
        "documents": manifest_docs,
    }

    with open(SELECTION_FILE, "w", encoding="utf-8") as f:
        json.dump(selection_metadata, f, indent=2, ensure_ascii=False)
    logger.info("Saved selection metadata to %s", SELECTION_FILE)

    # Write README.md
    readme_content = f"""# S2 Benchmark Evaluation Corpus (BaFCo 60-Document Subset)

- **Dataset Provenance:** Bangladeshi Government Forms & Gazettes (`{REPO_ID}`)
- **License:** CC BY-NC-SA 4.0
- **Selection Seed:** {SEED} (Deterministic Python `random.Random`)
- **Total Primary Documents:** 60 real documents (30 table-dense, 30 text-dense)
- **Secondary Land Record Corpus:** 15 synthetic RS Khatian pages (`khatian_synthetic/`)

---

## 1. Class Composition

1. **`bafco_table/` (30 Documents):**
   - High tabular complexity forms spanning finance, agriculture, procurement, and administrative registers.
   - Ground truth includes annotated `Table`, `Table Col PKey`, `Table Row Value`, and `Table Caption` elements from `bafco_dla/all_annotations.json`.
   - Used for primary evaluation of TEDS, Heading F1, and NED under Deliverable A.

2. **`bafco_text/` (30 Documents):**
   - Narrative circulars, gazette notifications, and structured application forms with zero tabular structures.
   - Rich hierarchical headings (`Header`, `Section Title`, `Title of Form`) and dense textual fields.
   - Used for evaluating heading recovery, reading order, and OCR transcription.

3. **`khatian_synthetic/` (15 Documents - Secondary Land Record Evaluation):**
   - Synthetic 8-column RS Khatian certified land records with Bengali Ana-Ganda-Kora-Kranti fraction glyphs.
   - Generated by `scripts/generate_synthetic_khatian.py` with known ground truth cell trees (`ground_truth.json`).

---

## 2. File Verification Manifest (SHA-256)

| Index | Class | File Name | Form ID | SHA-256 Checksum |
| :--- | :--- | :--- | :--- | :--- |
"""
    for doc in manifest_docs:
        readme_content += (
            f"| {doc['index']:02d} | `{doc['document_class']}` | `{doc['file_name']}` | "
            f"{doc['form_id']} | `{doc['sha256']}` |\n"
        )

    with open(README_FILE, "w", encoding="utf-8") as f:
        f.write(readme_content)
    logger.info("Saved corpus README to %s", README_FILE)

    return selection_metadata


if __name__ == "__main__":
    select_and_hydrate_corpus()
