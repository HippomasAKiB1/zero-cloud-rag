# Sprint 2 Annotation Handoff Specification (Track 2)

> [!IMPORTANT]
> **Track Separation Notice:**
> Track 1 queries (`data/s2_queries/synthetic.jsonl`) are automated synthetic queries used strictly for preliminary preflight and parser A/B testing in Sprint 2.
> **Track 2 represents the official gold-standard human evaluation dataset**, authored and verified by human annotators per this specification during Sprint 6 (Contribution C4).

---

## 1. Objective and Scope

This document specifies the guidelines, schema, and quality control procedures for human annotators creating the gold-standard question-answering evaluation benchmark for Bengali civic documents and land records.

The evaluation set targets two primary document categories:
1. **BaFCo Administrative Forms (60 documents):** 30 table-dense forms exhibiting complex, multi-tiered tabular structures (1 to 16 tables per page) and 30 text-dense circulars/gazettes.
2. **Civic Land Records (Khatian / Porcha):** 8-column Record of Rights documents containing base-16 Ana-Ganda fractional land share notations.

---

## 2. Query Taxonomy & Distribution Target

Human annotators must produce a balanced set of **150 gold queries** distributed as follows:

| Query Category | Description | Target Count | Target Document Types |
|---|---|:---:|---|
| **Tabular Cell Extraction** | Direct retrieval of specific attributes or entries located within multi-column tables. | 50 | BaFCo Table-Dense (Bins A, B, C) |
| **Multi-Column Cross-Referencing** | Relational reasoning across multiple columns (e.g., matching a post title with pay scale and qualification). | 30 | BaFCo Table-Dense (Bins B, C) |
| **Administrative Heading & Field** | Extraction of document titles, issuing authorities, reference numbers, and dates. | 35 | BaFCo Text-Dense & Table-Dense |
| **Fractional Share Extraction** | Reading and interpreting base-16 Ana-Ganda fractional notation (আনা, গণ্ডা, কড়া, ক্রান্তি, তিল). | 25 | Khatian / Porcha Records |
| **Unanswerable / Out-of-Scope** | Queries asking for information absent from the document (to benchmark refusal/abstention calibration in S4). | 10 | Mixed Corpus |

---

## 3. Annotation Schema

Every annotated instance must follow this JSON Lines schema:

```json
{
  "query_id": "q_gold_001",
  "track": "Track 2 (Human Annotated)",
  "doc_id": "1918",
  "file_name": "bafco_table_01_id1918.jpg",
  "corpus_partition": "bafco_table",
  "complexity_bin": "Bin B (2-5 tables)",
  "query_bn": "বাংলাদেশ স্ট্যান্ডার্ডস এন্ড টেস্টিং ইনস্টিটিউশনের নিয়োগ বিজ্ঞপ্তিতে পদের সংখ্যা কত?",
  "reference_answer_bn": "৩টি",
  "alternative_answers_bn": ["৩", "তিনটি"],
  "question_type": "tabular_cell_extraction",
  "evidence_location": {
    "page": 0,
    "element_type": "table_cell",
    "table_index": 0,
    "row_index": 1,
    "col_header": "পদের সংখ্যা"
  },
  "annotator_id": "annotator_01",
  "verification_status": "verified"
}
```

### Field Definitions:
- `query_bn`: Natural Bangla question phrased as a citizen or civil servant would ask.
- `reference_answer_bn`: Exact canonical text extracted from the document.
- `alternative_answers_bn`: Acceptable synonyms, numeral variations (Bengali vs English digits), or abbreviated strings.
- `evidence_location`: Provenance coordinates indicating the exact table and cell from which the answer is derived.

---

## 4. Special Handling for Bengali Land Records (Ana-Ganda Fractions)

For Khatian records, annotators must adhere to the traditional base-16 fractional share conventions:
- $16 \text{ Ana (আনা)} = 1 \text{ Whole Unit (১৬ আনা)}$
- $1 \text{ Ana} = 20 \text{ Ganda (২০ গণ্ডা)}$
- $1 \text{ Ganda} = 4 \text{ Kara (৪ কড়া)}$
- $1 \text{ Kara} = 3 \text{ Kranti (৩ ক্রান্তি)}$
- $1 \text{ Kranti} = 20 \text{ Til (২০ তিল)}$

Annotators must record:
1. The exact fractional string in conventional glyphs (e.g., `২ আনা ৫ গণ্ডা ০ কড়া ১ ক্রান্তি`).
2. The decimal floating-point equivalent in `alternative_answers_bn` (e.g., `0.1411`).

---

## 5. Quality Control and Verification Protocol

1. **Dual Annotation:** 20% of the corpus must be independently annotated by two annotators.
2. **Inter-Annotator Agreement (IAA):** Inter-annotator agreement on Exact Match must exceed Cohen's $\kappa \ge 0.85$. Any disagreement is resolved by a lead annotator.
3. **Artifact Integrity:** All gold queries are frozen in Git with a designated release tag (`v6.0-gold-qa`) prior to running final evaluations.
