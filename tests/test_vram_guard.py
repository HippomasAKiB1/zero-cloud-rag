"""
Tests for GGUF-aware VRAM guard and dispatch degradation.
"""

import logging
from pathlib import Path

from zerocloud.guard.vram import (
    check_vram_and_dispatch,
    get_model_layer_count,
    measure_dwm_headroom,
)


def test_missing_gguf_layer_count_fallback(tmp_path: Path, caplog):
    """Asserts that non-existent or invalid GGUF returns 32 layers with a logged warning."""
    fake_path = tmp_path / "non_existent_model.gguf"
    with caplog.at_level(logging.WARNING):
        layers = get_model_layer_count(fake_path)
    assert layers == 32
    assert "Falling back to 32 layers" in caplog.text


def test_vram_guard_dispatch_hot_vram(tmp_path: Path):
    """Tests that ample free VRAM dispatches full GPU allocation (HOT_VRAM)."""
    fake_path = tmp_path / "model.gguf"
    # Mock 3500 MB free, 500 MB headroom+margin = 3000 MB usable. Required: 1500 MB.
    dispatch = check_vram_and_dispatch(
        model_path=fake_path,
        required_vram_mb=1500.0,
        dwm_headroom_mb=350.0,
        safety_margin_mb=150.0,
        mock_free_vram_mb=3500.0,
    )
    assert dispatch["status"] == "HOT_VRAM"
    assert dispatch["device"] == "cuda:0"
    assert dispatch["layers_to_offload"] == 999


def test_vram_guard_dispatch_partial_offload(tmp_path: Path):
    """Tests that medium free VRAM degrades gracefully to partial GPU offload."""
    fake_path = tmp_path / "model.gguf"
    # Mock 1600 MB free - 500 MB margin = 1100 MB usable. Required: 2200 MB for 32 layers.
    # 1100 / (2200 / 32 = 68.75) = 16 safe layers.
    dispatch = check_vram_and_dispatch(
        model_path=fake_path,
        required_vram_mb=2200.0,
        dwm_headroom_mb=350.0,
        safety_margin_mb=150.0,
        mock_free_vram_mb=1600.0,
    )
    assert dispatch["status"] == "PARTIAL_OFFLOAD"
    assert dispatch["device"] == "hybrid_cuda_cpu"
    assert 8 <= dispatch["layers_to_offload"] < 32


def test_vram_guard_dispatch_cpu_fallback(tmp_path: Path):
    """Tests that severely constrained free VRAM falls back completely to CPU."""
    fake_path = tmp_path / "model.gguf"
    # Mock 700 MB free - 500 MB margin = 200 MB usable. Required: 2200 MB.
    # 200 / 68.75 = 2 safe layers (< 8). Falls back to CPU.
    dispatch = check_vram_and_dispatch(
        model_path=fake_path,
        required_vram_mb=2200.0,
        dwm_headroom_mb=350.0,
        safety_margin_mb=150.0,
        mock_free_vram_mb=700.0,
    )
    assert dispatch["status"] == "CPU_FALLBACK"
    assert dispatch["device"] == "cpu"
    assert dispatch["layers_to_offload"] == 0


def test_measure_dwm_headroom():
    """Tests DWM headroom measurement helper."""
    headroom = measure_dwm_headroom(duration_s=0.5, sample_interval_s=0.1)
    assert headroom >= 0.0
