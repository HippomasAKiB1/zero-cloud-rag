"""Unit tests for the Zero-Cloud CLI and unified pipeline."""

import json

import pytest

from zerocloud.cli import build_parser, main
from zerocloud.pipeline import ZeroCloudPipeline


def test_cli_parser_help(capsys):
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "Zero-Cloud RAG" in captured.out


def test_cli_status(capsys):
    ret = main(["--mock", "status"])
    assert ret == 0
    captured = capsys.readouterr()
    assert "Zero-Cloud Edge Hardware & Runtime Status" in captured.out
    assert "Active Policy" in captured.out


def test_cli_status_json(capsys):
    ret = main(["--mock", "--json", "status"])
    assert ret == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["status"] == "healthy"
    assert "gpu" in data
    assert "models" in data


def test_cli_ingest_text_file(tmp_path, capsys):
    doc_file = tmp_path / "test_doc.txt"
    doc_file.write_text("বাংলাদেশ সরকারের ফরম নম্বর ১৯১৮ এর বিবরণ।", encoding="utf-8")

    ret = main(["--mock", "ingest", str(doc_file), "--doc-id", "test_1918", "--policy", "P5"])
    assert ret == 0
    captured = capsys.readouterr()
    assert "Document Ingestion Successful" in captured.out
    assert "test_1918" in captured.out


def test_cli_ingest_json(tmp_path, capsys):
    doc_file = tmp_path / "sample.txt"
    doc_file.write_text("নথি সংক্রান্ত নিয়মাবলী।", encoding="utf-8")

    ret = main(["--mock", "--json", "ingest", str(doc_file)])
    assert ret == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["status"] == "success"
    assert data["doc_id"] == "sample"
    assert data["char_count"] > 0


def test_pipeline_query_mock():
    pipeline = ZeroCloudPipeline(mock_mode=True)
    pipeline.documents["doc_101"] = "ফরম ১০১ এর অধীনে কর্মচারীদের পদোন্নতি নীতিমালা।"

    res = pipeline.query("পদোন্নতি নীতিমালা কী?", doc_ids=["doc_101"], policy="P5")
    assert res["status"] == "success"
    assert res["verification_state"] in ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]
    assert "badge" in res
    assert "metrics" in res
    assert res["metrics"]["tau_refuse"] == 0.58


def test_pipeline_abstention_on_empty():
    pipeline = ZeroCloudPipeline(mock_mode=True, auto_load_canonical=False)
    pipeline.documents.clear()

    # Query with empty document store
    res = pipeline.query("অজানা প্রশ্ন?")
    assert res["verification_state"] == "UNSUPPORTED"
    assert res["is_abstained"] is True
    assert "তথ্য অপর্যাপ্ত" in res["answer_text"]
