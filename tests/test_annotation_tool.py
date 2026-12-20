"""Unit tests for the Track-2 Human Annotation Workbench."""

import json

import pytest

gr = pytest.importorskip("gradio")  # optional extra "ui"

from zerocloud.annotation_tool import AnnotationManager, build_annotation_app


def test_annotation_manager_initialization(tmp_path):
    queries_file = tmp_path / "queries.jsonl"
    output_file = tmp_path / "annotated.jsonl"

    # Write 3 mock queries
    mock_queries = [
        {"query_id": "q_001", "query_bn": "ফরম ১৯১৮ এর পদের সংখ্যা কত?", "doc_id": "1918"},
        {"query_id": "q_002", "query_bn": "খতিয়ান নং ৪২ এর হিস্যা কত?", "doc_id": "khatian_01"},
        {"query_id": "q_003", "query_bn": "নথির বিজ্ঞপ্তি তারিখ কবে?", "doc_id": "1347"},
    ]
    with open(queries_file, "w", encoding="utf-8") as f:
        for q in mock_queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    manager = AnnotationManager(queries_file=queries_file, output_file=output_file)
    assert manager.load_queries() == 3
    assert manager.get_query(0)["query_id"] == "q_001"
    assert manager.get_query(1)["query_id"] == "q_002"
    assert manager.get_query(5) is None


def test_annotation_manager_save_and_resume(tmp_path):
    queries_file = tmp_path / "queries.jsonl"
    output_file = tmp_path / "annotated.jsonl"

    mock_queries = [
        {"query_id": "q_001", "query_bn": "প্রশ্ন ১", "doc_id": "doc1"},
        {"query_id": "q_002", "query_bn": "প্রশ্ন ২", "doc_id": "doc2"},
    ]
    with open(queries_file, "w", encoding="utf-8") as f:
        for q in mock_queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    manager = AnnotationManager(queries_file=queries_file, output_file=output_file)
    assert manager.get_progress()["completed"] == 0

    # Save annotation for q_001
    record = {
        "query_id": "q_001",
        "track": "Track 2 (Human Annotated)",
        "doc_id": "doc1",
        "reference_answer_bn": "৩টি",
        "alternative_answers_bn": ["৩", "তিনটি"],
        "relevance_grade": 2,
        "support_level": "Supported",
        "annotator_id": "test_annotator",
    }
    assert manager.save_annotation(record) is True
    assert manager.get_progress()["completed"] == 1
    assert manager.get_progress()["remaining"] == 1

    # Re-instantiate manager to verify persistence and resume capability
    manager2 = AnnotationManager(queries_file=queries_file, output_file=output_file)
    assert len(manager2.annotations) == 1
    assert manager2.annotations["q_001"]["reference_answer_bn"] == "৩টি"
    assert manager2.get_progress()["completed"] == 1


def test_build_annotation_app_headless(tmp_path):
    queries_file = tmp_path / "queries.jsonl"
    output_file = tmp_path / "annotated.jsonl"
    with open(queries_file, "w", encoding="utf-8") as f:
        f.write(json.dumps({"query_id": "q_01", "query_bn": "টেস্ট প্রশ্ন"}, ensure_ascii=False) + "\n")

    app = build_annotation_app(queries_file=queries_file, output_file=output_file)
    assert isinstance(app, gr.Blocks)
    assert app.title == "Zero-Cloud Track-2 Annotation Workbench"


def test_human_adjudicated_prefill_workflow(tmp_path):
    queries_file = tmp_path / "queries.jsonl"
    output_file = tmp_path / "annotated.jsonl"

    mock_queries = [
        {"query_id": "q_001", "query_bn": "প্রশ্ন ১", "doc_id": "doc1"},
        {"query_id": "q_002", "query_bn": "প্রশ্ন ২", "doc_id": "doc2"},
    ]
    with open(queries_file, "w", encoding="utf-8") as f:
        for q in mock_queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    # Simulate AI Prefill
    prefill_record = {
        "query_id": "q_001",
        "track": "Track 2 (Human Target Benchmark)",
        "doc_id": "doc1",
        "reference_answer_bn": "সহকারী প্রকৌশলী",
        "alternative_answers_bn": ["সহকারী প্রকৌশলী (সিভিল)"],
        "relevance_grade": 2,
        "support_level": "Supported",
        "annotator_id": "AI_Prefill_v1",
        "is_annotated": True,
    }
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(json.dumps(prefill_record, ensure_ascii=False) + "\n")

    manager = AnnotationManager(queries_file=queries_file, output_file=output_file)
    prog = manager.get_progress()
    assert prog["total"] == 2
    assert prog["prefilled"] == 1
    assert prog["completed"] == 0
    assert prog["remaining"] == 2

    # Human adjudicates q_001
    adjudicated_record = dict(prefill_record)
    adjudicated_record["annotator_id"] = "Human_Adjudicator"
    adjudicated_record["adjudication_status"] = "human_adjudicated"
    manager.save_annotation(adjudicated_record)

    prog_after = manager.get_progress()
    assert prog_after["completed"] == 1
    assert prog_after["prefilled"] == 0
    assert prog_after["remaining"] == 1
