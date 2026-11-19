"""Residency scheduling policies P0 through P4 (PRD §6.2).

Implements the phase-aware orchestration policies:
- P0: CPU-only baseline (0 MB VRAM)
- P1: Partial GPU offload (capped layers on GPU, parser on CPU)
- P2: Per-request swapping (exclusive GPU residency per task)
- P3: Batched swapping (amortized model transitions over batches)
- P4: Co-resident models (with strict VRAM headroom guard)
"""

import logging
import time
from enum import Enum
from typing import Any, Callable, Dict, Optional

from zerocloud.guard.vram import DispatchDecision, check_vram_and_dispatch
from zerocloud.scheduler.cost_model import SwapCostModel
from zerocloud.scheduler.gating import (
    AdaptiveGatingClassifier,
    RouteTarget,
)
from zerocloud.scheduler.state import ManagedModel, ModelState

logger = logging.getLogger("zerocloud.scheduler.policies")


class PolicyType(str, Enum):
    P0_CPU_ONLY = "P0"
    P1_PARTIAL_OFFLOAD = "P1"
    P2_PER_REQUEST_SWAP = "P2"
    P3_BATCHED_SWAP = "P3"
    P4_CO_RESIDENT = "P4"
    P5_ADAPTIVE_GATING = "P5"


class PolicyExecutionError(RuntimeError):
    """Raised when a policy execution violates memory constraints."""

    pass


class ResidencyScheduler:
    """Coordinates model residency states, transitions, and policy execution."""

    def __init__(
        self,
        parser_model: ManagedModel,
        generator_model: ManagedModel,
        cost_model: Optional[SwapCostModel] = None,
        gating_classifier: Optional[AdaptiveGatingClassifier] = None,
        initial_policy: PolicyType = PolicyType.P2_PER_REQUEST_SWAP,
        total_vram_mb: float = 4096.0,
        dwm_baseline_mb: float = 346.61,
    ) -> None:
        self.parser = parser_model
        self.generator = generator_model
        self.cost_model = cost_model or SwapCostModel()
        self.gating_classifier = gating_classifier or AdaptiveGatingClassifier()
        self.active_policy = initial_policy
        self.total_vram_mb = total_vram_mb
        self.dwm_baseline_mb = dwm_baseline_mb

        # Telemetry
        self.total_swaps: int = 0
        self.total_swap_time_s: float = 0.0
        self.pages_processed: int = 0
        self.queries_processed: int = 0

    def set_policy(self, policy: PolicyType | str) -> PolicyType:
        """Updates the active policy dynamically."""
        if isinstance(policy, str):
            policy = PolicyType(policy)
        logger.info(
            "Switching active residency policy: %s -> %s", self.active_policy.value, policy.value
        )
        self.active_policy = policy
        return self.active_policy

    def ingest_page(
        self,
        page_data: Any,
        policy: Optional[PolicyType] = None,
        gpu_parser_fn: Optional[Callable[[Any], Any]] = None,
        cpu_parser_fn: Optional[Callable[[Any], Any]] = None,
    ) -> Dict[str, Any]:
        """Ingests a single document page under the designated policy."""
        pol = policy or self.active_policy
        t0 = time.perf_counter()
        swap_time_s = 0.0
        routed_device = "GPU"

        if pol == PolicyType.P0_CPU_ONLY:
            # P0: Both models on CPU
            routed_device = "CPU"
            res = cpu_parser_fn(page_data) if cpu_parser_fn else {"status": "parsed_cpu"}

        elif pol == PolicyType.P1_PARTIAL_OFFLOAD:
            # P1: Parser runs on CPU; GPU reserved for generator
            routed_device = "CPU"
            res = cpu_parser_fn(page_data) if cpu_parser_fn else {"status": "parsed_cpu"}

        elif pol in (PolicyType.P2_PER_REQUEST_SWAP, PolicyType.P3_BATCHED_SWAP):
            # P2/P3: Parser requires exclusive GPU residency
            if self.generator.state == ModelState.HOT_VRAM:
                swap_time_s += self.generator.transition_to(ModelState.WARM_RAM)
                self.total_swaps += 1

            if self.parser.state != ModelState.HOT_VRAM:
                swap_time_s += self.parser.transition_to(ModelState.HOT_VRAM)
                self.total_swaps += 1

            res = gpu_parser_fn(page_data) if gpu_parser_fn else {"status": "parsed_gpu"}

        elif pol == PolicyType.P4_CO_RESIDENT:
            # P4: Attempts co-residency, checks headroom guard
            required_vram = self.parser.vram_footprint_mb
            currently_used = self.dwm_baseline_mb + (
                self.generator.vram_footprint_mb
                if self.generator.state == ModelState.HOT_VRAM
                else 0.0
            )

            dispatch = check_vram_and_dispatch(
                model_path=self.parser.model_id,
                required_vram_mb=required_vram,
                dwm_headroom_mb=0.0,
                safety_margin_mb=150.0,
                mock_free_vram_mb=max(0.0, self.total_vram_mb - currently_used),
            )

            if dispatch["status"] == DispatchDecision.HOT_VRAM.value:
                if self.parser.state != ModelState.HOT_VRAM:
                    swap_time_s += self.parser.transition_to(ModelState.HOT_VRAM)
                    self.total_swaps += 1
                res = gpu_parser_fn(page_data) if gpu_parser_fn else {"status": "parsed_gpu"}
            else:
                # Co-residency exceeds 4 GB ceiling -> downgrade to exclusive swap (or CPU)
                logger.warning(
                    "P4 co-residency headroom check failed (%s); swapping generator to RAM",
                    dispatch["status"],
                )
                if self.generator.state == ModelState.HOT_VRAM:
                    swap_time_s += self.generator.transition_to(ModelState.WARM_RAM)
                    self.total_swaps += 1
                if self.parser.state != ModelState.HOT_VRAM:
                    swap_time_s += self.parser.transition_to(ModelState.HOT_VRAM)
                    self.total_swaps += 1
                res = (
                    gpu_parser_fn(page_data)
                    if gpu_parser_fn
                    else {"status": "parsed_gpu_downgraded"}
                )

        elif pol == PolicyType.P5_ADAPTIVE_GATING:
            decision = self.gating_classifier.classify(page_data)
            gating_result = decision.to_dict()
            if decision.target == RouteTarget.CPU_OCR:
                routed_device = "CPU"
                res = cpu_parser_fn(page_data) if cpu_parser_fn else {"status": "parsed_cpu_gated"}
            else:
                routed_device = "GPU"
                if self.generator.state == ModelState.HOT_VRAM:
                    swap_time_s += self.generator.transition_to(ModelState.WARM_RAM)
                    self.total_swaps += 1
                if self.parser.state != ModelState.HOT_VRAM:
                    swap_time_s += self.parser.transition_to(ModelState.HOT_VRAM)
                    self.total_swaps += 1
                res = gpu_parser_fn(page_data) if gpu_parser_fn else {"status": "parsed_gpu_gated"}
        else:
            raise NotImplementedError(f"Policy {pol.value} handled by specialized module")

        wall_time_s = time.perf_counter() - t0
        self.total_swap_time_s += swap_time_s
        self.pages_processed += 1

        out: Dict[str, Any] = {
            "status": "success",
            "policy": pol.value,
            "routed_device": routed_device,
            "swap_time_s": round(swap_time_s, 4),
            "wall_time_s": round(wall_time_s, 4),
            "result": res,
        }
        if pol == PolicyType.P5_ADAPTIVE_GATING and gating_result is not None:
            out["gating_decision"] = gating_result
        return out

    def generate_response(
        self,
        query: str,
        policy: Optional[PolicyType] = None,
        gpu_gen_fn: Optional[Callable[[str], Any]] = None,
        cpu_gen_fn: Optional[Callable[[str], Any]] = None,
    ) -> Dict[str, Any]:
        """Executes generator QA query under the designated policy."""
        pol = policy or self.active_policy
        t0 = time.perf_counter()
        swap_time_s = 0.0
        routed_device = "GPU"

        if pol == PolicyType.P0_CPU_ONLY:
            routed_device = "CPU"
            res = cpu_gen_fn(query) if cpu_gen_fn else f"Answer to '{query}' (CPU)"

        elif pol == PolicyType.P1_PARTIAL_OFFLOAD:
            # P1: Partially offloaded generator permanently resident on GPU
            if self.parser.state == ModelState.HOT_VRAM:
                swap_time_s += self.parser.transition_to(ModelState.WARM_RAM)
                self.total_swaps += 1
            if self.generator.state != ModelState.HOT_VRAM:
                swap_time_s += self.generator.transition_to(ModelState.HOT_VRAM)
                self.total_swaps += 1
            res = gpu_gen_fn(query) if gpu_gen_fn else f"Answer to '{query}' (P1 Partial GPU)"

        elif pol in (
            PolicyType.P2_PER_REQUEST_SWAP,
            PolicyType.P3_BATCHED_SWAP,
            PolicyType.P5_ADAPTIVE_GATING,
        ):
            # Evict parser if resident, load generator to GPU
            if self.parser.state == ModelState.HOT_VRAM:
                swap_time_s += self.parser.transition_to(ModelState.WARM_RAM)
                self.total_swaps += 1

            if self.generator.state != ModelState.HOT_VRAM:
                swap_time_s += self.generator.transition_to(ModelState.HOT_VRAM)
                self.total_swaps += 1

            res = gpu_gen_fn(query) if gpu_gen_fn else f"Answer to '{query}' (GPU)"

        elif pol == PolicyType.P4_CO_RESIDENT:
            # If parser is resident, check if both fit
            if self.parser.state == ModelState.HOT_VRAM:
                currently_used = self.dwm_baseline_mb + self.parser.vram_footprint_mb
                dispatch = check_vram_and_dispatch(
                    model_path=self.generator.model_id,
                    required_vram_mb=self.generator.vram_footprint_mb,
                    dwm_headroom_mb=0.0,
                    safety_margin_mb=150.0,
                    mock_free_vram_mb=max(0.0, self.total_vram_mb - currently_used),
                )
                if dispatch["status"] != DispatchDecision.HOT_VRAM.value:
                    logger.warning(
                        "P4 co-residency failed for generator (%s); evicting parser to RAM",
                        dispatch["status"],
                    )
                    swap_time_s += self.parser.transition_to(ModelState.WARM_RAM)
                    self.total_swaps += 1

            if self.generator.state != ModelState.HOT_VRAM:
                swap_time_s += self.generator.transition_to(ModelState.HOT_VRAM)
                self.total_swaps += 1

            res = gpu_gen_fn(query) if gpu_gen_fn else f"Answer to '{query}' (GPU)"
        else:
            raise NotImplementedError(f"Policy {pol.value} query handled by specialized module")

        wall_time_s = time.perf_counter() - t0
        self.total_swap_time_s += swap_time_s
        self.queries_processed += 1

        return {
            "status": "success",
            "policy": pol.value,
            "routed_device": routed_device,
            "swap_time_s": round(swap_time_s, 4),
            "wall_time_s": round(wall_time_s, 4),
            "answer": res,
        }

    def get_status(self) -> Dict[str, Any]:
        """Inspects complete hardware, residency, and scheduler status."""
        vram_used = self.dwm_baseline_mb
        if self.parser.state == ModelState.HOT_VRAM:
            vram_used += self.parser.vram_footprint_mb
        if self.generator.state == ModelState.HOT_VRAM:
            vram_used += self.generator.vram_footprint_mb

        return {
            "active_policy": self.active_policy.value,
            "hardware": {
                "total_vram_mb": self.total_vram_mb,
                "vram_used_mb": round(vram_used, 2),
                "vram_free_mb": round(max(0.0, self.total_vram_mb - vram_used), 2),
                "dwm_baseline_mb": self.dwm_baseline_mb,
            },
            "models": {
                "parser": self.parser.to_dict(),
                "generator": self.generator.to_dict(),
            },
            "telemetry": {
                "total_swaps": self.total_swaps,
                "total_swap_time_s": round(self.total_swap_time_s, 4),
                "pages_processed": self.pages_processed,
                "queries_processed": self.queries_processed,
            },
        }
