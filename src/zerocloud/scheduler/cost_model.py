"""Calibrated swap cost model for phase-aware model transitions (PRD §4.4.3).

Calibrated against S0 empirical physical hardware baselines:
- NVMe read bandwidth: 2,164.24 MB/s (buffered sequential)
- PCIe 3.0 x8 pinned RAM->VRAM bandwidth: ~6,500 MB/s
- Eviction latency: 0.10 s
- Runtime initialization latency: 0.40 s
- Warmup latency: 0.12 s
"""

import logging
from dataclasses import dataclass
from typing import Optional

from zerocloud.scheduler.state import ModelState

logger = logging.getLogger("zerocloud.scheduler.cost_model")


@dataclass
class SwapCostParameters:
    """Calibrated hardware latency and bandwidth coefficients."""

    bandwidth_disk_mbps: float = 2164.24  # S0-measured NVMe buffered read bandwidth
    bandwidth_ram_mbps: float = 6500.00  # PCIe 3.0 x8 pinned host RAM->VRAM transfer
    t_evict_s: float = 0.10  # Context eviction and CUDA cache deallocation
    t_init_s: float = 0.40  # Runtime context allocation and tensor descriptor setup
    t_warmup_s: float = 0.12  # Minimum forward pass warmup


class SwapCostModel:
    """Predicts and validates model swap latencies across residency states."""

    def __init__(self, params: Optional[SwapCostParameters] = None) -> None:
        self.params = params or SwapCostParameters()

    def predict_swap_time(
        self,
        target_model_size_mb: float,
        source_state: ModelState = ModelState.COLD,
        has_resident_model: bool = True,
        overlap_s: float = 0.0,
    ) -> float:
        """Predicts transition latency T_swap (PRD §4.4.3).

        Formula:
          T_swap = t_evict + max(0, S(M_j)/B_eff - T_overlap) + t_init + t_warmup
        """
        # 1. Eviction cost of the outgoing model
        t_evict = self.params.t_evict_s if has_resident_model else 0.0

        # 2. Ingress transfer bandwidth depending on residency location
        if source_state == ModelState.WARM_RAM:
            b_eff = self.params.bandwidth_ram_mbps
        else:  # COLD (from NVMe disk)
            b_eff = self.params.bandwidth_disk_mbps

        raw_transfer_s = target_model_size_mb / b_eff if b_eff > 0 else 0.0
        effective_transfer_s = max(0.0, raw_transfer_s - max(0.0, overlap_s))

        # 3. Sum total latency
        total_swap_s = (
            t_evict + effective_transfer_s + self.params.t_init_s + self.params.t_warmup_s
        )
        return round(total_swap_s, 4)

    def validate_prediction(
        self, predicted_s: float, measured_s: float, max_error_pct: float = 30.0
    ) -> bool:
        """Checks whether predicted swap latency matches measured within error bounds."""
        if measured_s <= 0.0:
            return False
        relative_error_pct = abs(predicted_s - measured_s) / measured_s * 100.0
        is_valid = relative_error_pct <= max_error_pct
        logger.debug(
            "Cost model validation: predicted=%.3fs, measured=%.3fs (error=%.1f%%, max=%.1f%%) -> %s",
            predicted_s,
            measured_s,
            relative_error_pct,
            max_error_pct,
            "PASS" if is_valid else "FAIL",
        )
        return is_valid
