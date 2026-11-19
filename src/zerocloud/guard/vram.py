"""
Parameterized VRAM Guard.

Prevents physical GPU out-of-memory errors by querying NVML free memory,
parameterizing layer offload counts via GGUF metadata lookup, and enforcing
dynamic DWM headroom guards.
"""

import logging
import time
from enum import Enum
from pathlib import Path
from typing import Any, Dict

from gguf import GGUFReader

try:
    import pynvml

    _PYNVML_AVAILABLE = True
except ImportError:
    _PYNVML_AVAILABLE = False

logger = logging.getLogger("zerocloud.guard")


class DispatchDecision(str, Enum):
    """VRAM allocation dispatch decision status."""

    HOT_VRAM = "HOT_VRAM"
    PARTIAL_OFFLOAD = "PARTIAL_OFFLOAD"
    CPU_FALLBACK = "CPU_FALLBACK"


def get_model_layer_count(model_path: Path | str) -> int:
    """Reads block_count from GGUF metadata or returns fallback divisor with a warning.

    Layer count is read from GGUF metadata field `block_count`. If metadata is
    unavailable, the scheduler falls back to `required_vram_mb / 32.0` and logs
    a warning.
    """
    path = Path(model_path)
    if not path.exists():
        logger.warning(f"GGUF model file not found at {path}. Falling back to 32 layers.")
        return 32

    try:
        reader = GGUFReader(str(path))
        for field in reader.fields.values():
            if field.name.endswith(".block_count"):
                block_count = int(field.parts[field.data[0]])
                return block_count
        logger.warning(
            f"GGUF field 'block_count' not found in {path}. Using fallback" " 32 layers."
        )
        return 32
    except Exception as e:
        logger.warning(
            f"Failed to read GGUF metadata from {path} ({e}). Falling back to 32" " layers."
        )
        return 32


def check_vram_and_dispatch(
    model_path: Path | str,
    required_vram_mb: float,
    target_policy: str = "P3",
    dwm_headroom_mb: float = 350.0,
    safety_margin_mb: float = 150.0,
    mock_free_vram_mb: float | None = None,
) -> Dict[str, Any]:
    """Deterministic VRAM Guard evaluating available memory against requirements.

    Parameters:
      model_path: Path to target GGUF model binary
      required_vram_mb: Total predicted VRAM footprint with activations
      target_policy: Requested residency policy (P0, P1, P2, P3, P4)
      dwm_headroom_mb: VRAM reserved for Windows Desktop Window Manager
      safety_margin_mb: Guard against CUDA runtime memory fragmentation
      mock_free_vram_mb: Optional hook for deterministic unit testing without GPU
    """
    if mock_free_vram_mb is not None:
        free_vram_mb = mock_free_vram_mb
    elif _PYNVML_AVAILABLE:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            free_vram_mb = mem_info.free / (1024 * 1024)
            pynvml.nvmlShutdown()
        except Exception as e:
            logger.warning(f"NVML memory check failed ({e}). Defaulting to 3500 MB free.")
            free_vram_mb = 3500.0
    else:
        logger.warning("NVML unavailable; defaulting to 3500 MB free.")
        free_vram_mb = 3500.0

    usable_free_vram_mb = free_vram_mb - (dwm_headroom_mb + safety_margin_mb)

    if usable_free_vram_mb >= required_vram_mb:
        return {
            "device": "cuda:0",
            "layers_to_offload": 999,
            "status": "HOT_VRAM",
            "usable_free_vram_mb": round(usable_free_vram_mb, 2),
            "total_required_mb": round(required_vram_mb, 2),
        }
    else:
        # Graceful degradation path: compute exact safe offload layers
        total_layers = get_model_layer_count(model_path)
        layer_size_mb = required_vram_mb / float(total_layers)
        safe_layers = max(0, int(usable_free_vram_mb / layer_size_mb))

        if safe_layers >= 8:
            return {
                "device": "hybrid_cuda_cpu",
                "layers_to_offload": safe_layers,
                "status": "PARTIAL_OFFLOAD",
                "usable_free_vram_mb": round(usable_free_vram_mb, 2),
                "total_required_mb": round(required_vram_mb, 2),
                "total_layers": total_layers,
            }
        else:
            return {
                "device": "cpu",
                "layers_to_offload": 0,
                "status": "CPU_FALLBACK",
                "usable_free_vram_mb": round(usable_free_vram_mb, 2),
                "total_required_mb": round(required_vram_mb, 2),
                "total_layers": total_layers,
            }


def measure_dwm_headroom(duration_s: float = 30.0, sample_interval_s: float = 0.5) -> float:
    """Samples free VRAM at system idle for duration_s and returns DWM overhead (total - min_free)."""
    if not _PYNVML_AVAILABLE:
        logger.warning("pynvml unavailable; returning default 350.0 MB DWM headroom.")
        return 350.0

    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        total_vram_mb = pynvml.nvmlDeviceGetMemoryInfo(handle).total / (1024 * 1024)

        min_free_mb = total_vram_mb
        t_start = time.perf_counter()

        while time.perf_counter() - t_start < duration_s:
            free_mb = pynvml.nvmlDeviceGetMemoryInfo(handle).free / (1024 * 1024)
            if free_mb < min_free_mb:
                min_free_mb = free_mb
            time.sleep(sample_interval_s)

        pynvml.nvmlShutdown()
        measured_headroom_mb = round(total_vram_mb - min_free_mb, 2)
        logger.info(f"Measured idle DWM headroom over {duration_s}s:" f" {measured_headroom_mb} MB")
        return measured_headroom_mb
    except Exception as e:
        logger.warning(f"Failed to measure DWM headroom ({e}); returning fallback 350.0 MB.")
        return 350.0
