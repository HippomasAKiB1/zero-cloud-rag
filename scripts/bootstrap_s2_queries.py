"""Bootstraps Track-1 synthetic query-answer pairs from BaFCo annotations and Khatian ground truth.

Generates 50 preliminary evaluation queries programmatically:
  - 30 queries from BaFCo table-dense forms (column header and table structure retrieval)
  - 10 queries from BaFCo text-dense forms (header and administrative title extraction)
  - 10 queries from synthetic Khatian land records (Dag no, land class, and Ana-Ganda fractions)

Outputs:
  - data/s2_queries/synthetic.jsonl
  - data/s2_queries/README.md
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bootstrap_s2_queries")

SEED = 42
CORPUS_DIR = Path("data/s2_corpus")
SELECTION_FILE = CORPUS_DIR / "selection.json"
BAFCO_GT_FILE = CORPUS_DIR / "bafco_ground_truth.json"
KHATIAN_GT_FILE = CORPUS_DIR / "khatian_synthetic" / "ground_truth.json"

OUTPUT_DIR = Path("data/s2_queries")
OUTPUT_JSONL = OUTPUT_DIR / "synthetic.jsonl"
README_FILE = OUTPUT_DIR / "README.md"


def bootstrap_queries() -> List[Dict[str, Any]]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    with open(SELECTION_FILE, "r", encoding="utf-8") as f:
        meta = json.load(f)

    with open(BAFCO_GT_FILE, "r", encoding="utf-8") as f:
        bafco_gt = json.load(f)

    with open(KHATIAN_GT_FILE, "r", encoding="utf-8") as f:
        khatian_gt = json.load(f)

    queries: List[Dict[str, Any]] = []
    q_counter = 1

    # 1. BaFCo Table-dense queries (30 queries)
    table_docs = [d for d in meta["documents"] if d["document_class"] == "table_dense"]
    for doc in table_docs[:30]:
        doc_id = str(doc["form_id"])
        gt_info = bafco_gt.get(doc_id, {})
        cols = gt_info.get("table_columns", [])
        headings = gt_info.get("headings", [])

        if cols:
            chosen_col = rng.choice(cols)
            q_text = f"ফরম {doc_id} এর সারণীতে '{chosen_col}' কলাম বা ক্ষেত্রটি কী অন্তর্ভুক্ত আছে?"
            ref_ans = chosen_col
        elif headings:
            h_text = headings[0]
            q_text = f"ফরম {doc_id} এর শীর্ষ সারণী বা ফর্মের শিরোনাম কী?"
            ref_ans = h_text
        else:
            q_text = f"ফরম {doc_id} এর মূল সারণীর উদ্দেশ্য কী?"
            ref_ans = doc.get("justification", f"ফরম {doc_id} এর প্রশাসনিক ছক")

        queries.append(
            {
                "query_id": f"q_track1_{q_counter:03d}",
                "track": "Track 1 (Synthetic Preliminary - No Human Annotation)",
                "corpus_partition": "bafco_table",
                "doc_id": doc_id,
                "file_name": doc["file_name"],
                "query": q_text,
                "reference_answer": ref_ans,
                "question_type": "table_cell_extraction",
                "is_human_annotated": False,
            }
        )
        q_counter += 1

    # 2. BaFCo Text-dense queries (10 queries)
    text_docs = [d for d in meta["documents"] if d["document_class"] == "text_dense"]
    for doc in text_docs[:10]:
        doc_id = str(doc["form_id"])
        gt_info = bafco_gt.get(doc_id, {})
        headings = gt_info.get("headings", [])

        if headings:
            h_text = headings[0]
            q_text = f"ফরম {doc_id} এর প্রশাসনিক শিরোনাম বা মূল বিষয়বস্তু কী?"
            ref_ans = h_text
        else:
            q_text = f"ফরম {doc_id} এর প্রশাসনিক উদ্দেশ্য কী?"
            ref_ans = doc.get("justification", f"ফরম {doc_id} এর বিবরণী")

        queries.append(
            {
                "query_id": f"q_track1_{q_counter:03d}",
                "track": "Track 1 (Synthetic Preliminary - No Human Annotation)",
                "corpus_partition": "bafco_text",
                "doc_id": doc_id,
                "file_name": doc["file_name"],
                "query": q_text,
                "reference_answer": ref_ans,
                "question_type": "heading_field_extraction",
                "is_human_annotated": False,
            }
        )
        q_counter += 1

    # 3. Synthetic Khatian queries (10 queries)
    for khatian in khatian_gt[:10]:
        page_id = khatian["page_id"]
        rows = khatian["row_data"]
        cols = khatian["columns"]
        # pick a random row
        row = rng.choice(rows)
        khatian_no = row[0]
        dag_no = row[1]
        owner = row[2]
        hissya = row[3]
        land_class = row[4]
        rent = row[5]

        # alternate query type
        if q_counter % 2 == 0:
            q_text = f"খতিয়ান {khatian_no} (দাগ {dag_no}) এ {owner} এর জমির হিস্যা বা অংশ কত?"
            ref_ans = hissya
            q_type = "khatian_fraction_extraction"
        else:
            q_text = f"খতিয়ান {khatian_no} (দাগ {dag_no}) এ {owner} এর জমির শ্রেণী ও বার্ষিক খাজনা কত?"
            ref_ans = f"{land_class}, {rent}"
            q_type = "khatian_attribute_extraction"

        queries.append(
            {
                "query_id": f"q_track1_{q_counter:03d}",
                "track": "Track 1 (Synthetic Preliminary - No Human Annotation)",
                "corpus_partition": "khatian_synthetic",
                "doc_id": page_id,
                "file_name": khatian["file_name"],
                "query": q_text,
                "reference_answer": ref_ans,
                "question_type": q_type,
                "is_human_annotated": False,
            }
        )
        q_counter += 1

    # Write synthetic.jsonl
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    logger.info("Generated %d Track-1 queries in %s", len(queries), OUTPUT_JSONL)
    return queries


def write_readme(queries: List[Dict[str, Any]]):
    counts = {
        "bafco_table": sum(1 for q in queries if q["corpus_partition"] == "bafco_table"),
        "bafco_text": sum(1 for q in queries if q["corpus_partition"] == "bafco_text"),
        "khatian_synthetic": sum(
            1 for q in queries if q["corpus_partition"] == "khatian_synthetic"
        ),
    }

    content = f"""# S2 Track-1 Synthetic Evaluation Queries

> [!WARNING]
> **Track 1 Queries are Synthetic Preliminary Ground Truth Only.**
> These queries were programmatically bootstrapped from BaFCo layout annotations and synthetic Khatian land records (seed 42). They contain zero human annotations and serve exclusively as an automated preflight instrument for parser comparison prior to C4 / Track 2 human annotation.

## Query Set Distribution
- **Total Queries:** {len(queries)}
- **BaFCo Table-Dense ({counts['bafco_table']} queries):** Specific column header and tabular cell verification across complex administrative forms.
- **BaFCo Text-Dense ({counts['bafco_text']} queries):** Administrative document headings and form header extraction.
- **Synthetic Khatian ({counts['khatian_synthetic']} queries):** Ana-Ganda base-16 fractions (আনা, গণ্ডা, কড়া, ক্রান্তি), Dag numbers, and land classifications.

## Track Separation
- **Track 1 (Synthetic):** Stored in `synthetic.jsonl`. Used for automated A/B parser delta evaluation in Sprint 2.
- **Track 2 (Human Annotated):** Deferred to Sprint 6 / Contribution C4 annotators per `docs/S2_ANNOTATION_HANDOFF.md`.
"""
    with open(README_FILE, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info("Saved README to %s", README_FILE)


def main():
    qs = bootstrap_queries()
    write_readme(qs)


if __name__ == "__main__":
    main()
