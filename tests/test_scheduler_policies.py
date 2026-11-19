"""Unit tests for residency scheduling policies P0 through P4."""

import pytest

from zerocloud.scheduler.policies import PolicyType, ResidencyScheduler
from zerocloud.scheduler.state import ManagedModel, ModelState


@pytest.fixture
def test_scheduler():
    parser = ManagedModel(
        model_id="florence-2-large",
        model_kind="parser",
        weight_size_mb=1540.0,
        vram_footprint_mb=2355.71,
    )
    generator = ManagedModel(
        model_id="qwen2.5-1.5b",
        model_kind="generator",
        weight_size_mb=1065.56,
        vram_footprint_mb=1742.39,
    )
    return ResidencyScheduler(
        parser_model=parser,
        generator_model=generator,
        total_vram_mb=4096.0,
        dwm_baseline_mb=346.61,
    )


def test_p0_cpu_only_avoids_gpu(test_scheduler: ResidencyScheduler):
    sched = test_scheduler
    sched.set_policy(PolicyType.P0_CPU_ONLY)

    ingest_res = sched.ingest_page("sample_page_text")
    assert ingest_res["policy"] == "P0"
    assert ingest_res["routed_device"] == "CPU"
    assert ingest_res["swap_time_s"] == 0.0
    assert sched.parser.state == ModelState.COLD

    query_res = sched.generate_response("বাংলাদেশের ইতিহাস বলো")
    assert query_res["policy"] == "P0"
    assert query_res["routed_device"] == "CPU"
    assert query_res["swap_time_s"] == 0.0
    assert sched.generator.state == ModelState.COLD
    assert sched.total_swaps == 0


def test_p1_partial_offload(test_scheduler: ResidencyScheduler):
    sched = test_scheduler
    sched.set_policy(PolicyType.P1_PARTIAL_OFFLOAD)

    # Ingest stays on CPU
    ingest_res = sched.ingest_page("page_1")
    assert ingest_res["routed_device"] == "CPU"
    assert sched.parser.state == ModelState.COLD

    # Query loads generator to GPU
    query_res = sched.generate_response("query_1")
    assert query_res["routed_device"] == "GPU"
    assert sched.generator.state == ModelState.HOT_VRAM


def test_p2_per_request_swapping(test_scheduler: ResidencyScheduler):
    sched = test_scheduler
    sched.set_policy(PolicyType.P2_PER_REQUEST_SWAP)

    # Step 1: Ingest page 1 -> parser loaded to GPU, processed, then evicted to WARM_RAM
    res1 = sched.ingest_page("page_1")
    assert res1["routed_device"] == "GPU"
    assert sched.parser.state == ModelState.WARM_RAM
    assert sched.generator.state == ModelState.COLD
    assert sched.total_swaps == 1

    # Step 2: Query 1 -> generator loaded to GPU, processed, then evicted to WARM_RAM
    res2 = sched.generate_response("query_1")
    assert res2["routed_device"] == "GPU"
    assert sched.parser.state == ModelState.WARM_RAM
    assert sched.generator.state == ModelState.WARM_RAM
    assert sched.total_swaps == 2

    # Step 3: Ingest page 2 -> parser loaded to GPU again, processed, then evicted to WARM_RAM
    res3 = sched.ingest_page("page_2")
    assert res3["routed_device"] == "GPU"
    assert sched.generator.state == ModelState.WARM_RAM
    assert sched.parser.state == ModelState.WARM_RAM
    assert sched.total_swaps == 3


def test_p3_batched_swap_amortization(test_scheduler: ResidencyScheduler):
    sched = test_scheduler
    sched.set_policy(PolicyType.P3_BATCHED_SWAP)

    # Ingest 5 pages in a batch
    for i in range(5):
        res = sched.ingest_page(f"page_{i}")
        assert res["routed_device"] == "GPU"
        assert sched.parser.state == ModelState.HOT_VRAM

    # Initial load was 1 swap; subsequent 4 pages incurred 0 swaps!
    assert sched.total_swaps == 1

    # Now switch batch to 3 queries
    for i in range(3):
        res = sched.generate_response(f"query_{i}")
        assert res["routed_device"] == "GPU"
        assert sched.generator.state == ModelState.HOT_VRAM

    # Generator loaded (swap +1); subsequent 2 queries incurred 0 swaps!
    assert sched.total_swaps == 2


def test_p4_coresidency_guard_downgrade(test_scheduler: ResidencyScheduler):
    sched = test_scheduler
    sched.set_policy(PolicyType.P4_CO_RESIDENT)

    # Ingest page 1 -> headroom check downgrades to P2 per-request swapping
    sched.ingest_page("page_1")
    assert sched.parser.state == ModelState.WARM_RAM

    # Query triggers headroom check -> rejects co-residency -> loads generator, answers, evicts to WARM_RAM
    query_res = sched.generate_response("query_1")
    assert query_res["status"] == "success"
    assert sched.parser.state == ModelState.WARM_RAM
    assert sched.generator.state == ModelState.WARM_RAM


def test_p4_coresidency_succeeds_when_headroom_fits():
    # Two small models that fit together on 4 GB GPU
    small_embedder = ManagedModel(
        "bge-micro", "embedder", weight_size_mb=100.0, vram_footprint_mb=500.0
    )
    small_gen = ManagedModel(
        "qwen-0.5b", "generator", weight_size_mb=350.0, vram_footprint_mb=800.0
    )

    sched = ResidencyScheduler(
        parser_model=small_embedder,
        generator_model=small_gen,
        total_vram_mb=4096.0,
        dwm_baseline_mb=346.61,
        initial_policy=PolicyType.P4_CO_RESIDENT,
    )

    # Ingest loads embedder
    sched.ingest_page("doc")
    assert sched.parser.state == ModelState.HOT_VRAM

    # Query: 500 MB (embedder) + 800 MB (gen) + 346 MB (DWM) = 1,646 MB << 4,096 MB
    sched.generate_response("q")
    # Both models co-reside in HOT_VRAM!
    assert sched.parser.state == ModelState.HOT_VRAM
    assert sched.generator.state == ModelState.HOT_VRAM

    status = sched.get_status()
    assert status["hardware"]["vram_used_mb"] == round(346.61 + 500.0 + 800.0, 2)
