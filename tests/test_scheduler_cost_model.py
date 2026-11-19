"""Unit tests for the calibrated swap cost model."""

from zerocloud.scheduler.cost_model import SwapCostModel
from zerocloud.scheduler.state import ModelState


def test_qwen_disk_swap_matches_s0_measured():
    """Verifies that predicted disk->VRAM swap matches S0 measured 1.24s within 30%."""
    model = SwapCostModel()
    qwen_size_mb = 1065.56
    measured_s0_swap = 1.24

    predicted = model.predict_swap_time(
        target_model_size_mb=qwen_size_mb,
        source_state=ModelState.COLD,
        has_resident_model=True,
        overlap_s=0.0,
    )

    # Expected: 0.10 (evict) + (1065.56 / 2164.24 = 0.492) + 0.40 (init) + 0.12 (warmup) = ~1.112s
    assert 1.05 <= predicted <= 1.20
    assert model.validate_prediction(predicted, measured_s0_swap, max_error_pct=30.0)

    # Check exact relative error is within ~15%
    error_pct = abs(predicted - measured_s0_swap) / measured_s0_swap * 100.0
    assert error_pct < 15.0


def test_florence_disk_swap_prediction():
    """Verifies Florence-2-large (1540 MB) predicted swap latency."""
    model = SwapCostModel()
    florence_size_mb = 1540.0

    predicted = model.predict_swap_time(
        target_model_size_mb=florence_size_mb,
        source_state=ModelState.COLD,
        has_resident_model=True,
    )

    # Expected: 0.10 + (1540 / 2164.24 = 0.712) + 0.40 + 0.12 = 1.332s
    assert 1.25 <= predicted <= 1.45


def test_ram_to_vram_swap_is_faster():
    """Verifies that PCIe pinned host RAM->VRAM transfer is faster than disk."""
    model = SwapCostModel()
    qwen_size_mb = 1065.56

    disk_swap = model.predict_swap_time(
        target_model_size_mb=qwen_size_mb,
        source_state=ModelState.COLD,
        has_resident_model=True,
    )
    ram_swap = model.predict_swap_time(
        target_model_size_mb=qwen_size_mb,
        source_state=ModelState.WARM_RAM,
        has_resident_model=True,
    )

    assert ram_swap < disk_swap
    # RAM transfer: 0.10 + (1065.56 / 6500 = 0.164) + 0.40 + 0.12 = ~0.784s
    assert 0.70 <= ram_swap <= 0.85


def test_eviction_exclusion_when_no_resident_model():
    """Verifies eviction latency is 0 when no model currently occupies GPU."""
    model = SwapCostModel()
    qwen_size_mb = 1065.56

    swap_with_evict = model.predict_swap_time(
        qwen_size_mb, source_state=ModelState.COLD, has_resident_model=True
    )
    swap_without_evict = model.predict_swap_time(
        qwen_size_mb, source_state=ModelState.COLD, has_resident_model=False
    )

    assert round(swap_with_evict - swap_without_evict, 2) == model.params.t_evict_s


def test_pipeline_overlap_reduces_transfer_time():
    """Verifies asynchronous overlap hides ingress transfer latency."""
    model = SwapCostModel()
    qwen_size_mb = 1065.56

    no_overlap = model.predict_swap_time(qwen_size_mb, source_state=ModelState.COLD, overlap_s=0.0)
    partial_overlap = model.predict_swap_time(
        qwen_size_mb, source_state=ModelState.COLD, overlap_s=0.30
    )
    full_overlap = model.predict_swap_time(
        qwen_size_mb, source_state=ModelState.COLD, overlap_s=2.0
    )

    assert partial_overlap < no_overlap
    assert full_overlap < partial_overlap
    # At full overlap, effective transfer is 0, leaving evict + init + warmup = 0.62s
    assert round(full_overlap, 2) == 0.62


def test_validate_prediction_bounds():
    """Verifies error boundary logic in validation."""
    model = SwapCostModel()
    assert model.validate_prediction(predicted_s=1.11, measured_s=1.24, max_error_pct=30.0)
    assert not model.validate_prediction(predicted_s=2.00, measured_s=1.24, max_error_pct=30.0)
    assert not model.validate_prediction(predicted_s=1.00, measured_s=0.0, max_error_pct=30.0)
