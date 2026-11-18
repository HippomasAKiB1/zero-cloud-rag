"""VRAM guard and allocation safety modules."""

from zerocloud.guard.vram import (
    check_vram_and_dispatch,
    get_model_layer_count,
    measure_dwm_headroom,
)

__all__ = [
    "check_vram_and_dispatch",
    "get_model_layer_count",
    "measure_dwm_headroom",
]
