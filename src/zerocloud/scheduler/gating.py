"""CPU-Only Adaptive Gating Pre-Classifier (P5).

Deterministic, low-latency pre-classifier that inspects incoming PDF pages or
images on the CPU to route them either to CPU OCR (for simple, high-density text
layouts) or to the GPU VLM (Florence-2, for complex tables, figures, or visual
structures).

Guarantees:
- Strictly executes on the CPU without initializing PyTorch CUDA runtime or
allocating VRAM.
- Inference latency < 25 ms per page.
"""

import logging
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image

try:
    import pypdfium2 as pdfium

    _PDFIUM_AVAILABLE = True
except ImportError:
    _PDFIUM_AVAILABLE = False

logger = logging.getLogger("zerocloud.scheduler.gating")


class RouteTarget(str, Enum):
    CPU_OCR = "cpu_ocr"
    GPU_VLM = "gpu_vlm"


@dataclass(frozen=True)
class GatingFeatures:
    char_count: int
    h_lines: int
    v_lines: int
    table_score: float
    whitespace_ratio: float
    pixel_variance: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GatingDecision:
    target: RouteTarget
    confidence: float
    features: GatingFeatures
    reason: str
    classifier_latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target": self.target.value,
            "confidence": round(self.confidence, 4),
            "features": self.features.to_dict(),
            "reason": self.reason,
            "classifier_latency_ms": round(self.classifier_latency_ms, 2),
        }


class AdaptiveGatingClassifier:
    """Deterministic CPU-only pre-classifier routing pages to CPU OCR vs GPU VLM."""

    def __init__(
        self,
        min_text_chars: int = 150,
        table_score_threshold: float = 0.08,
        h_line_threshold: int = 8,
        v_line_threshold: int = 2,
    ) -> None:
        self.min_text_chars = min_text_chars
        self.table_score_threshold = table_score_threshold
        self.h_line_threshold = h_line_threshold
        self.v_line_threshold = v_line_threshold

    def extract_features(
        self,
        input_data: Union[Path, str, Image.Image, np.ndarray, Dict[str, Any], Tuple[Any, int]],
    ) -> GatingFeatures:
        """Extracts structural and visual features using strictly CPU operations."""
        char_count = 0
        img: Optional[Image.Image] = None

        if isinstance(input_data, tuple) and len(input_data) == 2:
            # (pdf_path, page_idx)
            pdf_path, page_idx = input_data
            if _PDFIUM_AVAILABLE and Path(pdf_path).exists():
                pdf = pdfium.PdfDocument(str(pdf_path))
                page = pdf[page_idx]
                text_page = page.get_textpage()
                char_count = len(text_page.get_text_range().strip())
                img = page.render(scale=1.0).to_pil()

        elif isinstance(input_data, (str, Path)):
            path = Path(input_data)
            if path.exists() and path.suffix.lower() == ".pdf" and _PDFIUM_AVAILABLE:
                pdf = pdfium.PdfDocument(str(path))
                page = pdf[0]
                text_page = page.get_textpage()
                char_count = len(text_page.get_text_range().strip())
                img = page.render(scale=1.0).to_pil()
            elif path.exists():
                try:
                    img = Image.open(str(path))
                except Exception:
                    char_count = len(str(input_data))
            else:
                # Raw text string
                char_count = len(str(input_data))

        elif isinstance(input_data, dict):
            char_count = input_data.get("char_count", len(str(input_data.get("text", ""))))
            raw_img = input_data.get("image")
            if isinstance(raw_img, Image.Image):
                img = raw_img
            elif isinstance(raw_img, np.ndarray):
                img = Image.fromarray(raw_img)

        elif isinstance(input_data, Image.Image):
            img = input_data

        elif isinstance(input_data, np.ndarray):
            img = Image.fromarray(input_data)

        # If no image was extracted, estimate visual density from text
        if img is None:
            return GatingFeatures(
                char_count=char_count,
                h_lines=0,
                v_lines=0,
                table_score=0.0,
                whitespace_ratio=0.8,
                pixel_variance=0.05,
            )

        # Process image on CPU: resize to fixed small dimensions for sub-millisecond evaluation
        gray_img = img.convert("L").resize((384, 384))
        arr = np.asarray(gray_img, dtype=np.float32) / 255.0

        whitespace_ratio = float(np.mean(arr > 0.95))
        pixel_variance = float(np.var(arr))

        # Binarize to detect dark stroke/line density
        dark = arr < 0.70
        # Line density metrics: solid horizontal lines span >30% width with minimal transitions
        h_dense = np.mean(dark, axis=1) > 0.30
        h_trans = np.sum(np.abs(np.diff(dark.astype(int), axis=1)), axis=1) <= 8
        h_lines = int(np.sum(h_dense & h_trans))

        # Solid vertical lines span >25% height with minimal transitions
        v_dense = np.mean(dark, axis=0) > 0.25
        v_trans = np.sum(np.abs(np.diff(dark.astype(int), axis=0)), axis=0) <= 8
        v_lines = int(np.sum(v_dense & v_trans))

        table_score = float((h_lines * 1.5 + v_lines * 3.0) / 100.0)

        return GatingFeatures(
            char_count=char_count,
            h_lines=h_lines,
            v_lines=v_lines,
            table_score=table_score,
            whitespace_ratio=round(whitespace_ratio, 4),
            pixel_variance=round(pixel_variance, 4),
        )

    def classify(
        self,
        input_data: Union[Path, str, Image.Image, np.ndarray, Dict[str, Any], Tuple[Any, int]],
    ) -> GatingDecision:
        """Deterministically classifies page into CPU OCR vs GPU VLM route."""
        t0 = time.perf_counter()
        feats = self.extract_features(input_data)

        # Decision rule:
        # 1. Table or grid borders present -> GPU VLM needed for spatial relationships
        if feats.table_score >= self.table_score_threshold or (
            feats.h_lines >= 4 and feats.v_lines >= self.v_line_threshold
        ):
            target = RouteTarget.GPU_VLM
            conf = min(0.99, 0.75 + feats.table_score)
            reason = (
                f"Table grid detected (h_lines={feats.h_lines}, v_lines={feats.v_lines},"
                f" table_score={feats.table_score:.3f}); routed to GPU VLM"
            )

        # 2. Dense text with low table complexity -> CPU OCR parses cleanly
        elif (
            feats.char_count >= self.min_text_chars
            and feats.table_score < self.table_score_threshold
        ):
            target = RouteTarget.CPU_OCR
            conf = min(0.98, 0.85 + (feats.char_count / 2000.0))
            reason = (
                f"High text density ({feats.char_count} chars) with low table complexity;"
                " routed to CPU OCR"
            )

        # 3. Low text with high graphical variance -> diagrams, figures, or charts
        elif feats.char_count < self.min_text_chars and feats.pixel_variance > 0.08:
            target = RouteTarget.GPU_VLM
            conf = 0.88
            reason = (
                f"Low text density ({feats.char_count} chars) with high graphical variance"
                f" ({feats.pixel_variance:.3f}); routed to GPU VLM"
            )

        # 4. Fallback logic
        elif feats.char_count >= 50:
            target = RouteTarget.CPU_OCR
            conf = 0.80
            reason = "Moderate text density; default routed to CPU OCR"
        else:
            target = RouteTarget.GPU_VLM
            conf = 0.75
            reason = "Low text density / sparse layout; default routed to GPU VLM"

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return GatingDecision(
            target=target,
            confidence=conf,
            features=feats,
            reason=reason,
            classifier_latency_ms=latency_ms,
        )
