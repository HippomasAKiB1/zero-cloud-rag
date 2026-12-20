"""Unit tests for the Gradio UI interface and tri-state rendering."""

import pytest

gr = pytest.importorskip("gradio")  # optional extra "ui"

from zerocloud.pipeline import ZeroCloudPipeline
from zerocloud.ui import (
    create_ui,
    format_citations_markdown,
    format_hardware_markdown,
    format_tri_state_banner,
)


def test_format_tri_state_banner():
    # Supported
    sup = format_tri_state_banner("SUPPORTED", "নথির তথ্যের সাথে সম্পূর্ণ সামঞ্জস্যপূর্ণ")
    assert "#10B981" in sup
    assert "[✓ সমর্থিত / Grounded]" in sup
    assert "নথির তথ্যের সাথে সম্পূর্ণ সামঞ্জস্যপূর্ণ" in sup

    # Partially Supported
    part = format_tri_state_banner(
        "PARTIALLY_SUPPORTED",
        "সতর্কতা: উত্তরটি আংশিক সমর্থিত। কিছু তথ্য নথির বাইরে থেকে নেওয়া হতে পারে।",
    )
    assert "#F59E0B" in part
    assert "[⚠ আংশিক সমর্থিত / Partially Supported]" in part

    # Unsupported / Abstained
    unsub = format_tri_state_banner(
        "UNSUPPORTED", "তথ্য অপর্যাপ্ত (উত্তর প্রদানে বিরত থাকা হলো)"
    )
    assert "#EF4444" in unsub
    assert "[✕ তথ্য অপর্যাপ্ত / Abstained]" in unsub
    assert "তথ্য অপর্যাপ্ত (উত্তর প্রদানে বিরত থাকা হলো)" in unsub


def test_format_citations_markdown():
    empty_md = format_citations_markdown([])
    assert "কোনো প্রাসঙ্গিক উদ্ধৃতি পাওয়া যায়নি" in empty_md

    citations = [
        {"doc_id": "1918", "entailment_prob": 0.945, "span_preview": "পদের নাম ও বেতন স্কেল"},
    ]
    md = format_citations_markdown(citations)
    assert "`[1918]`" in md
    assert "94.50%" in md
    assert "পদের নাম ও বেতন স্কেল" in md


def test_format_hardware_markdown():
    mock_status = {
        "active_policy": "P5",
        "indexed_documents_count": 75,
        "gpu": {
            "device_name": "NVIDIA GeForce GTX 1650",
            "used_vram_mb": 312.5,
            "total_vram_mb": 4096.0,
            "utilization_pct": 7.6,
        },
    }
    hw_md = format_hardware_markdown(mock_status)
    assert "NVIDIA GeForce GTX 1650" in hw_md
    assert "4096.0 MB" in hw_md
    assert "0.00 MB GPU VRAM" in hw_md


def test_create_ui_headless_components():
    pipeline = ZeroCloudPipeline(mock_mode=True)
    demo = create_ui(pipeline)
    assert isinstance(demo, gr.Blocks)
    assert demo.title == "Zero-Cloud RAG (GTX 1650 4 GB)"
