# Track-1 Extended Synthetic Query Set

**Total Queries:** 100
**Provenance:** Programmatically bootstrapped from BaFCo civic form annotations and synthetic RS Khatian ground truth.
**Annotation Status:** Synthetic bootstrap (Track 1); not human-annotated. Human evaluation (Track 2, 300 queries) is deferred to Sprint 6.

## Distribution by Query Type

| Query Type | Count | Description |
|---|:---:|---|
| `table` | 40 | Original Track-1 tabular field extraction queries (BaFCo & Khatian) |
| `narrative` | 10 | Original Track-1 narrative/title queries from text-dense civic forms |
| `bangla` | 20 | New pure-Bangla administrative control queries |
| `code_mixed` | 20 | Bangla administrative queries with English structural terms (table, header, column, deadline, certificate, signature, date, amount) |
| `english_structured` | 10 | English queries targeting specific Bengali administrative fields |
| **Total** | **100** | |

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
