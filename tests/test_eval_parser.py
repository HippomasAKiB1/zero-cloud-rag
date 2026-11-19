"""Unit tests for document parser evaluation metrics (TEDS, Heading F1, NED)."""

from __future__ import annotations

import pytest

from zerocloud.eval.parser import (
    categorize_table_complexity_bin,
    compute_heading_f1,
    compute_ned,
    compute_teds,
    evaluate_document_structure,
    normalize_text,
    parse_markdown_table_to_tree,
)


def test_compute_ned():
    # Identical strings
    assert compute_ned("গণপ্রজাতন্ত্রী বাংলাদেশ", "গণপ্রজাতন্ত্রী বাংলাদেশ") == 1.0
    assert compute_ned("", "") == 1.0

    # Slight variation
    score = compute_ned("বাংলাদেশ ফরম নং ৫৪৬৩", "বাংলাদেশ ফরম নং ৫৪৬২")
    assert 0.85 <= score < 1.0

    # Completely different strings
    assert compute_ned("ঢাকা", "চট্টগ্রাম বন্দর") < 0.30


def test_teds_identical_html_tables():
    html_tab = (
        "<table>"
        "  <tr><th>খতিয়ান নং</th><th>মালিক</th></tr>"
        "  <tr><td>১০১</td><td>রহিম</td></tr>"
        "</table>"
    )
    teds = compute_teds(html_tab, html_tab)
    assert teds == 1.0


def test_teds_minor_cell_edit():
    ref_tab = (
        "<table>"
        "  <tr><th>খতিয়ান নং</th><th>দাগ নং</th></tr>"
        "  <tr><td>১০১</td><td>২০১</td></tr>"
        "</table>"
    )
    hyp_tab = (
        "<table>"
        "  <tr><th>খতিয়ান নং</th><th>দাগ নং</th></tr>"
        "  <tr><td>১০১</td><td>২০২</td></tr>"
        "</table>"
    )
    teds = compute_teds(ref_tab, hyp_tab)
    # 1 cell slightly modified should result in very high similarity
    assert 0.80 <= teds < 1.0


def test_teds_markdown_parsing():
    md_tab = "| খতিয়ান নং | মালিক |\n" "|---|---|\n" "| ১০১ | রহিম |\n"
    tree = parse_markdown_table_to_tree(md_tab)
    assert tree is not None
    assert tree.tag == "table"
    assert len(tree.children) == 2  # header tr + data tr
    assert tree.children[0].children[0].text == normalize_text("খতিয়ান নং")


def test_heading_f1():
    ref_headings = ["উপজেলা ভূমি অফিস", "খতিয়ানের বিবরণ", "আবেদনকারীর স্বাক্ষর"]
    pred_headings = ["উপজেলা ভূমি অফিস", "খতিয়ানের বিবরণ"]

    metrics = compute_heading_f1(ref_headings, pred_headings)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == pytest.approx(2 / 3, 0.01)
    assert metrics["f1"] == pytest.approx(0.80, 0.01)

    # Disjoint headings
    empty_metrics = compute_heading_f1(ref_headings, ["সম্পূর্ণ ভিন্ন শিরোনাম"])
    assert empty_metrics["f1"] == 0.0


def test_complexity_bins():
    assert categorize_table_complexity_bin(0) == "Bin A (1 table)"
    assert categorize_table_complexity_bin(1) == "Bin A (1 table)"
    assert categorize_table_complexity_bin(2) == "Bin B (2-5 tables)"
    assert categorize_table_complexity_bin(5) == "Bin B (2-5 tables)"
    assert categorize_table_complexity_bin(6) == "Bin C (>5 tables)"
    assert categorize_table_complexity_bin(16) == "Bin C (>5 tables)"


def test_evaluate_document_structure():
    result = evaluate_document_structure(
        doc_id="test_01",
        table_count=3,
        reference_text="সার্কুলার বিবরণী",
        predicted_text="সার্কুলার বিবরণী",
        reference_table_html="<table><tr><th>A</th></tr><tr><td>1</td></tr></table>",
        predicted_table_md="<table><tr><th>A</th></tr><tr><td>1</td></tr></table>",
        reference_headings=["শিরোনাম"],
        predicted_headings=["শিরোনাম"],
    )
    assert result["doc_id"] == "test_01"
    assert result["complexity_bin"] == "Bin B (2-5 tables)"
    assert result["ned"] == 1.0
    assert result["teds"] == 1.0
    assert result["heading_f1"] == 1.0
