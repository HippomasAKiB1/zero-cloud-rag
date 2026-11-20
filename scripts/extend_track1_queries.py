"""Bootstraps Extended Track-1 query set (100 queries) for S3 retrieval evaluation.

Includes:
  - 50 original Track-1 queries (40 table, 10 narrative)
  - 20 new fully Bangla queries (control)
  - 20 new code-mixed queries (Bangla content + English structural terms:
    table, header, column, deadline, certificate, signature, date, amount)
  - 10 new English-structured queries (English query, Bangla administrative answer)

Outputs:
  - data/s3_queries/extended.jsonl
  - data/s3_queries/README.md
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("extend_track1_queries")

CORPUS_DIR = Path("data/s2_corpus")
SELECTION_FILE = CORPUS_DIR / "selection.json"
BAFCO_GT_FILE = CORPUS_DIR / "bafco_ground_truth.json"
KHATIAN_GT_FILE = CORPUS_DIR / "khatian_synthetic" / "ground_truth.json"
ORIGINAL_QUERIES_FILE = Path("data/s2_queries/synthetic.jsonl")

OUTPUT_DIR = Path("data/s3_queries")
OUTPUT_JSONL = OUTPUT_DIR / "extended.jsonl"
README_FILE = OUTPUT_DIR / "README.md"


def build_extended_queries() -> List[Dict[str, Any]]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(SELECTION_FILE, "r", encoding="utf-8") as f:
        meta = json.load(f)

    with open(BAFCO_GT_FILE, "r", encoding="utf-8") as f:
        bafco_gt = json.load(f)

    with open(KHATIAN_GT_FILE, "r", encoding="utf-8") as f:
        khatian_gt = json.load(f)

    with open(ORIGINAL_QUERIES_FILE, "r", encoding="utf-8") as f:
        original_queries = [json.loads(line) for line in f]

    extended_queries: List[Dict[str, Any]] = []

    # 1. Process 50 original queries with explicit query_type labels
    for q in original_queries:
        qid_num = int(q["query_id"].split("_")[-1])
        if 1 <= qid_num <= 30:
            q_type = "table"
        elif 31 <= qid_num <= 40:
            q_type = "narrative"
        else:
            q_type = "table"

        q_copy = dict(q)
        q_copy["query_type"] = q_type
        q_copy["track"] = "Track-1 extended, synthetic bootstrap, not human-annotated"
        extended_queries.append(q_copy)

    table_docs = [d for d in meta["documents"] if d["document_class"] == "table_dense"]
    text_docs = [d for d in meta["documents"] if d["document_class"] == "text_dense"]

    q_counter = 51

    # 2. Add 20 Pure Bangla Control Queries (q_track1_051 .. q_track1_070)
    # 10 from text docs, 6 from table docs, 4 from Khatian docs
    for doc in text_docs[10:20]:
        doc_id = str(doc["form_id"])
        gt_info = bafco_gt.get(doc_id, {})
        headings = gt_info.get("headings", [])
        ref_ans = headings[0] if headings else f"ফরম {doc_id} এর প্রশাসনিক বিবরণী"
        q_text = f"ফরম {doc_id} এর অফিসিয়াল শিরোনাম বা আদেশ সংক্রান্ত বিবরণটি কী?"
        extended_queries.append(
            {
                "query_id": f"q_track1_{q_counter:03d}",
                "track": "Track-1 extended, synthetic bootstrap, not human-annotated",
                "corpus_partition": "bafco_text",
                "doc_id": doc_id,
                "file_name": doc["file_name"],
                "query": q_text,
                "reference_answer": ref_ans,
                "query_type": "bangla",
                "is_human_annotated": False,
            }
        )
        q_counter += 1

    for doc in table_docs[10:16]:
        doc_id = str(doc["form_id"])
        gt_info = bafco_gt.get(doc_id, {})
        cols = gt_info.get("table_columns", [])
        chosen_col = cols[1] if len(cols) > 1 else (cols[0] if cols else "বিবরণ")
        q_text = f"ফরম {doc_id} এর সারণীর দ্বিতীয় বা পরবর্তী গুরুত্বপূর্ণ কলামের নাম কী?"
        extended_queries.append(
            {
                "query_id": f"q_track1_{q_counter:03d}",
                "track": "Track-1 extended, synthetic bootstrap, not human-annotated",
                "corpus_partition": "bafco_table",
                "doc_id": doc_id,
                "file_name": doc["file_name"],
                "query": q_text,
                "reference_answer": chosen_col,
                "query_type": "bangla",
                "is_human_annotated": False,
            }
        )
        q_counter += 1

    for khatian in khatian_gt[10:14]:
        page_id = khatian["page_id"]
        rows = khatian["row_data"]
        row = rows[0] if rows else ["১", "১০১", "রফিকুল ইসলাম", "০.৫০০", "নাল", "৫০"]
        khatian_no = row[0]
        dag_no = row[1]
        owner = row[2]
        hissya = row[3]
        q_text = f"খতিয়ান {khatian_no} (দাগ {dag_no}) এ ভূমির মালিক {owner} এর চূড়ান্ত হিস্যা কত?"
        extended_queries.append(
            {
                "query_id": f"q_track1_{q_counter:03d}",
                "track": "Track-1 extended, synthetic bootstrap, not human-annotated",
                "corpus_partition": "khatian_synthetic",
                "doc_id": page_id,
                "file_name": khatian["file_name"],
                "query": q_text,
                "reference_answer": hissya,
                "query_type": "bangla",
                "is_human_annotated": False,
            }
        )
        q_counter += 1

    # 3. Add 20 Code-Mixed Queries (q_track1_071 .. q_track1_090)
    # Bangla content + English terms: table, header, column, deadline, certificate, signature, date, amount
    code_mixed_templates = [
        ("table", "Form {doc_id} এর table এ '{col}' column এর নাম বা বিবরণ কী?"),
        ("header", "Form {doc_id} এর main header এ উল্লিখিত certificate বা অফিসের নাম কী?"),
        ("column", "Form {doc_id} এর সারণীর '{col}' column এ কী তথ্য দিতে হবে?"),
        ("deadline", "Form {doc_id} এ আবেদনের শেষ date বা deadline সংক্রান্ত শিরোনাম কী?"),
        ("amount", "Form {doc_id} এর table এ মোট ফি বা amount সংক্রান্ত column কোনটি?"),
        ("signature", "Form {doc_id} এর শেষাংশে applicant এর signature বা স্বাক্ষরের স্থান কী?"),
    ]

    for i, doc in enumerate(table_docs[16:26]):
        doc_id = str(doc["form_id"])
        gt_info = bafco_gt.get(doc_id, {})
        cols = gt_info.get("table_columns") or []
        col_name = cols[0] if cols else "ক্রমিক নং"
        term, tmpl = code_mixed_templates[i % len(code_mixed_templates)]
        q_text = tmpl.format(doc_id=doc_id, col=col_name)
        headings = gt_info.get("headings") or []
        ref_ans = col_name if "{col}" in tmpl else (headings[0] if headings else "আবেদনপত্র")
        extended_queries.append(
            {
                "query_id": f"q_track1_{q_counter:03d}",
                "track": "Track-1 extended, synthetic bootstrap, not human-annotated",
                "corpus_partition": "bafco_table",
                "doc_id": doc_id,
                "file_name": doc["file_name"],
                "query": q_text,
                "reference_answer": ref_ans,
                "query_type": "code_mixed",
                "is_human_annotated": False,
            }
        )
        q_counter += 1

    for i, doc in enumerate(text_docs[20:26]):
        doc_id = str(doc["form_id"])
        gt_info = bafco_gt.get(doc_id, {})
        headings = gt_info.get("headings", [])
        ref_h = headings[0] if headings else f"ফরম {doc_id}"
        q_text = f"Form {doc_id} এর administrative header এ উল্লিখিত official subject বা বিষয়বস্তু কী?"
        extended_queries.append(
            {
                "query_id": f"q_track1_{q_counter:03d}",
                "track": "Track-1 extended, synthetic bootstrap, not human-annotated",
                "corpus_partition": "bafco_text",
                "doc_id": doc_id,
                "file_name": doc["file_name"],
                "query": q_text,
                "reference_answer": ref_h,
                "query_type": "code_mixed",
                "is_human_annotated": False,
            }
        )
        q_counter += 1

    for khatian in khatian_gt[0:4]:
        page_id = khatian["page_id"]
        rows = khatian["row_data"]
        row = rows[1] if len(rows) > 1 else rows[0]
        khatian_no = row[0]
        dag_no = row[1]
        owner = row[2]
        rent = row[5]
        q_text = f"Khatian {khatian_no} (dag {dag_no}) এর record এ owner {owner} এর মোট rent বা খাজনার amount কত?"
        extended_queries.append(
            {
                "query_id": f"q_track1_{q_counter:03d}",
                "track": "Track-1 extended, synthetic bootstrap, not human-annotated",
                "corpus_partition": "khatian_synthetic",
                "doc_id": page_id,
                "file_name": khatian["file_name"],
                "query": q_text,
                "reference_answer": rent,
                "query_type": "code_mixed",
                "is_human_annotated": False,
            }
        )
        q_counter += 1

    # 4. Add 10 English-Structured Queries (q_track1_091 .. q_track1_100)
    # English queries targeting specific Bangla fields from the administrative documents
    for doc in table_docs[25:30]:
        doc_id = str(doc["form_id"])
        gt_info = bafco_gt.get(doc_id, {})
        cols = gt_info.get("table_columns", [])
        chosen_col = cols[-1] if cols else "স্বাক্ষর"
        q_text = f"In administrative Form {doc_id}, what is the title of the last column in the main table?"
        extended_queries.append(
            {
                "query_id": f"q_track1_{q_counter:03d}",
                "track": "Track-1 extended, synthetic bootstrap, not human-annotated",
                "corpus_partition": "bafco_table",
                "doc_id": doc_id,
                "file_name": doc["file_name"],
                "query": q_text,
                "reference_answer": chosen_col,
                "query_type": "english_structured",
                "is_human_annotated": False,
            }
        )
        q_counter += 1

    for doc in text_docs[26:29]:
        doc_id = str(doc["form_id"])
        gt_info = bafco_gt.get(doc_id, {})
        headings = gt_info.get("headings", [])
        ref_h = headings[0] if headings else f"ফরম {doc_id}"
        q_text = f"What is the official title or subject heading of government Form {doc_id}?"
        extended_queries.append(
            {
                "query_id": f"q_track1_{q_counter:03d}",
                "track": "Track-1 extended, synthetic bootstrap, not human-annotated",
                "corpus_partition": "bafco_text",
                "doc_id": doc_id,
                "file_name": doc["file_name"],
                "query": q_text,
                "reference_answer": ref_h,
                "query_type": "english_structured",
                "is_human_annotated": False,
            }
        )
        q_counter += 1

    for khatian in khatian_gt[4:6]:
        page_id = khatian["page_id"]
        rows = khatian["row_data"]
        row = rows[0]
        khatian_no = row[0]
        dag_no = row[1]
        owner = row[2]
        land_class = row[4]
        q_text = f"In Khatian record {khatian_no} (Plot {dag_no}), what is the classified land type for owner {owner}?"
        extended_queries.append(
            {
                "query_id": f"q_track1_{q_counter:03d}",
                "track": "Track-1 extended, synthetic bootstrap, not human-annotated",
                "corpus_partition": "khatian_synthetic",
                "doc_id": page_id,
                "file_name": khatian["file_name"],
                "query": q_text,
                "reference_answer": land_class,
                "query_type": "english_structured",
                "is_human_annotated": False,
            }
        )
        q_counter += 1

    assert len(extended_queries) == 100, f"Expected 100 queries, got {len(extended_queries)}"

    # Save to JSONL
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for q in extended_queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    # Generate README documentation
    counts_by_type: Dict[str, int] = {}
    for q in extended_queries:
        t = q["query_type"]
        counts_by_type[t] = counts_by_type.get(t, 0) + 1

    readme_content = f"""# Track-1 Extended Synthetic Query Set

**Total Queries:** {len(extended_queries)}
**Provenance:** Programmatically bootstrapped from BaFCo civic form annotations and synthetic RS Khatian ground truth.
**Annotation Status:** Synthetic bootstrap (Track 1); not human-annotated. Human evaluation (Track 2, 300 queries) is deferred to Sprint 6.

## Distribution by Query Type

| Query Type | Count | Description |
|---|:---:|---|
| `table` | {counts_by_type.get("table", 0)} | Original Track-1 tabular field extraction queries (BaFCo & Khatian) |
| `narrative` | {counts_by_type.get("narrative", 0)} | Original Track-1 narrative/title queries from text-dense civic forms |
| `bangla` | {counts_by_type.get("bangla", 0)} | New pure-Bangla administrative control queries |
| `code_mixed` | {counts_by_type.get("code_mixed", 0)} | Bangla administrative queries with English structural terms (table, header, column, deadline, certificate, signature, date, amount) |
| `english_structured` | {counts_by_type.get("english_structured", 0)} | English queries targeting specific Bengali administrative fields |
| **Total** | **{len(extended_queries)}** | |

## Schema
Each query in `extended.jsonl` contains:
- `query_id`: Unique identifier (`q_track1_001` through `q_track1_100`)
- `track`: `"Track-1 extended, synthetic bootstrap, not human-annotated"`
- `corpus_partition`: `bafco_table`, `bafco_text`, or `khatian_synthetic`
- `doc_id`: Target form ID or Khatian page ID
- `file_name`: Name of document image file in corpus
- `query`: Text of evaluation query
- `reference_answer`: Ground truth answer string
- `query_type`: One of `table`, `narrative`, `bangla`, `code_mixed`, `english_structured`
- `is_human_annotated`: `false`
"""
    with open(README_FILE, "w", encoding="utf-8") as f:
        f.write(readme_content)

    logger.info("Generated %d extended queries at %s", len(extended_queries), OUTPUT_JSONL)
    logger.info("Counts by query_type: %s", counts_by_type)
    return extended_queries


if __name__ == "__main__":
    build_extended_queries()
