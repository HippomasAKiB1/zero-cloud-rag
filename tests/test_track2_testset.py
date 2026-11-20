"""Unit tests for the 300-query Track-2 unannotated benchmark test set."""

import json
from pathlib import Path


def test_track2_testset_properties():
    testset_file = Path("data/s6_queries/unannotated_track2.jsonl")
    assert testset_file.exists(), "Track-2 test set file data/s6_queries/unannotated_track2.jsonl must exist"

    queries = []
    with open(testset_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))

    assert len(queries) == 300, f"Track-2 test set must contain exactly 300 queries, found {len(queries)}"

    type_counts = {"factoid": 0, "tabular": 0, "multi_hop": 0, "unanswerable": 0}
    tier_counts = {"Tier 1 (Easy)": 0, "Tier 2 (Medium)": 0, "Tier 3 (Hard)": 0}
    lang_counts = {"Bangla": 0, "Code-Mixed": 0, "English": 0}

    query_ids = set()
    for q in queries:
        qid = q["query_id"]
        assert qid not in query_ids, f"Duplicate query_id detected: {qid}"
        query_ids.add(qid)

        assert q["track"] == "Track 2 (Human Target Benchmark)"
        assert q["doc_id"] is not None and len(str(q["doc_id"])) > 0
        assert q["query_bn"] and len(q["query_bn"]) > 5
        assert q["is_annotated"] is False
        assert q["reference_answer_bn"] == ""
        assert q["relevance_grade"] is None
        assert q["support_level"] is None

        type_counts[q["question_type"]] += 1
        tier_counts[q["tier"]] += 1
        lang_counts[q["language"]] += 1

    # Invariants per prereg v3.1 §5.2
    assert type_counts["factoid"] == 90
    assert type_counts["tabular"] == 90
    assert type_counts["multi_hop"] == 60
    assert type_counts["unanswerable"] == 60

    assert tier_counts["Tier 1 (Easy)"] == 100
    assert tier_counts["Tier 2 (Medium)"] == 100
    assert tier_counts["Tier 3 (Hard)"] == 100

    assert lang_counts["Bangla"] >= 90
    assert lang_counts["Code-Mixed"] >= 90
    assert lang_counts["English"] >= 90
