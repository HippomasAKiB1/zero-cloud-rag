"""Model residency lifecycle state machine (PRD §4.4.2).

Tracks and enforces the four lifecycle residency states:
COLD <-> WARM_RAM <-> HOT_VRAM <-> SLEEPING
"""

import gc
import logging
import time
from enum import Enum
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("zerocloud.scheduler.state")


class ModelState(str, Enum):
    """Four lifecycle residency states for edge models (PRD §4.4.2)."""

    COLD = "COLD"  # Model weights reside on disk only; 0 MB RAM, 0 MB VRAM
    WARM_RAM = "WARM_RAM"  # Model weights cached in host RAM / pinned memory
    HOT_VRAM = "HOT_VRAM"  # Model weights & context resident in GPU GDDR6 VRAM
    SLEEPING = "SLEEPING"  # Model suspended; KV-cache in RAM, GPU VRAM freed


class InvalidStateTransitionError(ValueError):
    """Raised when an illegal residency state transition is requested."""

    pass


class ManagedModel:
    """Manages the residency lifecycle of an individual edge model."""

    def __init__(
        self,
        model_id: str,
        model_kind: str,
        weight_size_mb: float,
        vram_footprint_mb: float,
        loader_fn: Optional[Callable[[], Any]] = None,
        unloader_fn: Optional[Callable[[Any], None]] = None,
    ) -> None:
        self.model_id = model_id
        self.model_kind = model_kind  # e.g., 'parser', 'generator', 'embedder'
        self.weight_size_mb = weight_size_mb
        self.vram_footprint_mb = vram_footprint_mb
        self.loader_fn = loader_fn
        self.unloader_fn = unloader_fn

        self.state: ModelState = ModelState.COLD
        self.instance: Any = None
        self.last_transition_s: float = time.time()
        self.last_transition_duration_s: float = 0.0

    def transition_to(self, target_state: ModelState) -> float:
        """Executes a validated transition to the target residency state.

        Returns the transition duration in seconds.
        """
        if self.state == target_state:
            logger.debug("Model '%s' already in %s; no-op transition.", self.model_id, target_state)
            return 0.0

        t0 = time.perf_counter()
        current = self.state

        # Valid transitions:
        # COLD -> WARM_RAM (load to RAM)
        # COLD -> HOT_VRAM (direct disk->VRAM load)
        # WARM_RAM -> HOT_VRAM (PCIe upload)
        # WARM_RAM -> COLD (purge from RAM)
        # HOT_VRAM -> WARM_RAM (evict from GPU to host RAM)
        # HOT_VRAM -> SLEEPING (sleep / suspend context)
        # HOT_VRAM -> COLD (full unload)
        # SLEEPING -> HOT_VRAM (wake back to GPU)
        # SLEEPING -> COLD (purge suspended model)

        valid_transitions = {
            ModelState.COLD: {ModelState.WARM_RAM, ModelState.HOT_VRAM},
            ModelState.WARM_RAM: {ModelState.HOT_VRAM, ModelState.COLD},
            ModelState.HOT_VRAM: {ModelState.WARM_RAM, ModelState.SLEEPING, ModelState.COLD},
            ModelState.SLEEPING: {ModelState.HOT_VRAM, ModelState.COLD},
        }

        if target_state not in valid_transitions.get(current, set()):
            raise InvalidStateTransitionError(
                f"Illegal residency state transition for model '{self.model_id}': "
                f"cannot transition from {current.value} directly to {target_state.value}"
            )

        # Execute concrete transition mechanics
        if target_state == ModelState.HOT_VRAM:
            if self.loader_fn and self.instance is None:
                self.instance = self.loader_fn()
        elif target_state in (ModelState.WARM_RAM, ModelState.SLEEPING, ModelState.COLD):
            if current == ModelState.HOT_VRAM:
                if self.unloader_fn and self.instance is not None:
                    try:
                        self.unloader_fn(self.instance)
                    except Exception as e:
                        logger.warning("Unloader failed for '%s': %s", self.model_id, e)
                self.instance = None
                self._reclaim_gpu_vram()

            if target_state == ModelState.COLD:
                self.instance = None

        self.state = target_state
        t1 = time.perf_counter()
        self.last_transition_duration_s = max(t1 - t0, 1e-6)
        self.last_transition_s = time.time()
        logger.info(
            "Transitioned '%s': %s -> %s (took %.3fs)",
            self.model_id,
            current.value,
            target_state.value,
            self.last_transition_duration_s,
        )
        return self.last_transition_duration_s

    def _reclaim_gpu_vram(self) -> None:
        """Forces garbage collection and frees PyTorch CUDA caching allocator pools."""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def to_dict(self) -> Dict[str, Any]:
        """Serializes model residency metadata."""
        return {
            "model_id": self.model_id,
            "model_kind": self.model_kind,
            "state": self.state.value,
            "weight_size_mb": self.weight_size_mb,
            "vram_footprint_mb": self.vram_footprint_mb
            if self.state == ModelState.HOT_VRAM
            else 0.0,
            "is_active_on_gpu": self.state == ModelState.HOT_VRAM,
            "last_transition_duration_s": round(self.last_transition_duration_s, 4),
        }
