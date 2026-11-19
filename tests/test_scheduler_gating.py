"""Unit tests for CPU-only adaptive gating pre-classifier (P5)."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from zerocloud.scheduler.gating import (
    AdaptiveGatingClassifier,
    RouteTarget,
)
from zerocloud.scheduler.policies import PolicyType, ResidencyScheduler
from zerocloud.scheduler.state import ManagedModel, ModelState


@pytest.fixture
def classifier() -> AdaptiveGatingClassifier:
    return AdaptiveGatingClassifier()


@pytest.fixture
def synthetic_text_page() -> Image.Image:
    """Creates a synthetic text-dense document page without grid lines."""
    img = Image.new("L", (400, 600), color=255)
    draw = ImageDraw.Draw(img)
    for y in range(40, 520, 20):
        draw.text(
            (30, y),
            "This is a line of standard administrative prose for testing.",
            fill=0,
        )
    return img


@pytest.fixture
def synthetic_table_page() -> Image.Image:
    """Creates a synthetic table document page with grid borders."""
    img = Image.new("L", (400, 600), color=255)
    draw = ImageDraw.Draw(img)
    # Horizontal lines
    for y in range(60, 480, 40):
        draw.line([(30, y), (370, y)], fill=0, width=2)
    # Vertical lines
    for x in (30, 120, 220, 310, 370):
        draw.line([(x, 60), (x, 460)], fill=0, width=2)
    # Cell text
    draw.text((40, 70), "Header 1", fill=0)
    draw.text((130, 70), "Header 2", fill=0)
    return img


def test_gating_text_page_routes_to_cpu(
    classifier: AdaptiveGatingClassifier, synthetic_text_page: Image.Image
):
    # Include simulated text payload
    payload = {
        "char_count": 600,
        "text": "Simulated extracted body text " * 20,
        "image": synthetic_text_page,
    }
    decision = classifier.classify(payload)

    assert decision.target == RouteTarget.CPU_OCR
    assert decision.confidence >= 0.85
    assert decision.classifier_latency_ms < 50.0  # CPU speed guarantee
    assert decision.features.table_score < 0.08
    assert "routed to CPU OCR" in decision.reason


def test_gating_table_page_routes_to_gpu_vlm(
    classifier: AdaptiveGatingClassifier, synthetic_table_page: Image.Image
):
    payload = {
        "char_count": 80,
        "text": "Table header",
        "image": synthetic_table_page,
    }
    decision = classifier.classify(payload)

    assert decision.target == RouteTarget.GPU_VLM
    assert decision.confidence >= 0.75
    assert decision.classifier_latency_ms < 50.0
    assert decision.features.table_score >= 0.08
    assert "routed to GPU VLM" in decision.reason


def test_gating_graphical_diagram_routes_to_gpu(
    classifier: AdaptiveGatingClassifier,
):
    # Synthetic noisy / high-variance image with low text
    noise = np.random.RandomState(42).randint(0, 255, (300, 300), dtype=np.uint8)
    img = Image.fromarray(noise)
    payload = {"char_count": 10, "text": "Fig 1", "image": img}

    decision = classifier.classify(payload)
    assert decision.target == RouteTarget.GPU_VLM
    assert decision.features.pixel_variance > 0.05


def test_p5_scheduler_integration_saves_vram_and_swaps():
    parser = ManagedModel("florence-2-large", "parser", 1540.0, 2355.71)
    generator = ManagedModel("qwen2.5-1.5b", "generator", 1065.56, 1742.39)

    sched = ResidencyScheduler(
        parser_model=parser,
        generator_model=generator,
        initial_policy=PolicyType.P5_ADAPTIVE_GATING,
    )

    # Text-only page -> routed to CPU, 0 swaps, parser stays COLD!
    text_payload = {"char_count": 800, "text": "Prose " * 100}
    res1 = sched.ingest_page(text_payload)
    assert res1["routed_device"] == "CPU"
    assert res1["swap_time_s"] == 0.0
    assert sched.parser.state == ModelState.COLD
    assert sched.total_swaps == 0

    # Query follows text page -> generator loaded to GPU, but parser eviction was NOT needed!
    res_q = sched.generate_response("Question 1")
    assert res_q["routed_device"] == "GPU"
    assert sched.generator.state == ModelState.HOT_VRAM
    assert sched.total_swaps == 1  # Exactly 1 swap (generator load only)

    # Table page arrives -> generator evicted to WARM_RAM, parser loaded to HOT_VRAM
    table_img = Image.new("L", (300, 300), color=255)
    draw = ImageDraw.Draw(table_img)
    for y in range(20, 280, 30):
        draw.line([(10, y), (290, y)], fill=0, width=2)
    for x in (10, 100, 200, 290):
        draw.line([(x, 20), (x, 260)], fill=0, width=2)

    table_payload = {"char_count": 50, "image": table_img}
    res2 = sched.ingest_page(table_payload)
    assert res2["routed_device"] == "GPU"
    assert sched.parser.state == ModelState.HOT_VRAM
    assert sched.generator.state == ModelState.WARM_RAM
    assert sched.total_swaps == 3  # +1 generator evict, +1 parser load
