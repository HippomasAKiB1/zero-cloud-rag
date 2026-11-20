"""Sprint 4 Verifier Implementations: Option A (Self-Judge) & Option B (CPU NLI).

Implements claim-level factual verification against retrieved document context:
- Option A (Self-Judge Generator Mode): Resident Qwen2.5-1.5B generator evaluated in secondary pass.
- Option B (Compact CPU NLI): MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli running on CPU host memory (0 MB GPU VRAM).
"""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass
class VerificationSentenceResult:
    sentence: str
    cited_chunk_ids: List[str]
    label: str  # "Supported" | "Partially Supported" | "Unsupported"
    entailment_prob: float
    latency_ms: float
    raw_response: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationReport:
    sentences: List[VerificationSentenceResult]
    overall_supported: bool
    min_entailment_prob: float
    mean_latency_ms: float
    vram_cost_mb: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseVerifier(ABC):
    """Abstract base class for claim-level verification."""

    @abstractmethod
    def verify_sentence(
        self, sentence: str, context: str, cited_chunk_ids: Optional[List[str]] = None
    ) -> VerificationSentenceResult:
        """Evaluates whether sentence claim is supported by context."""
        pass

    def verify_answer(
        self, sentences_with_citations: List[Tuple[str, List[str]]], context_dict: Dict[str, str]
    ) -> VerificationReport:
        """Verifies multiple sentences in an answer against their cited chunk contexts."""
        results: List[VerificationSentenceResult] = []
        t0 = time.perf_counter()

        for sentence, chunk_ids in sentences_with_citations:
            # Combine contexts of cited chunks
            combined_ctx = " ".join([context_dict.get(cid, "") for cid in chunk_ids])
            if not combined_ctx.strip():
                # If no cited context found, claim is unsupported
                results.append(
                    VerificationSentenceResult(
                        sentence=sentence,
                        cited_chunk_ids=chunk_ids,
                        label="Unsupported",
                        entailment_prob=0.0,
                        latency_ms=0.0,
                        raw_response="No context found for cited chunks",
                    )
                )
                continue

            res = self.verify_sentence(sentence, combined_ctx, cited_chunk_ids=chunk_ids)
            results.append(res)

        total_time_ms = (time.perf_counter() - t0) * 1000.0
        mean_latency = total_time_ms / max(1, len(results))

        probs = [r.entailment_prob for r in results] if results else [0.0]
        min_p = min(probs) if probs else 0.0
        overall_ok = all(r.label == "Supported" for r in results) if results else False

        return VerificationReport(
            sentences=results,
            overall_supported=overall_ok,
            min_entailment_prob=round(min_p, 4),
            mean_latency_ms=round(mean_latency, 2),
            vram_cost_mb=self.get_vram_cost_mb(),
        )

    @abstractmethod
    def get_vram_cost_mb(self) -> float:
        """Returns dedicated VRAM footprint in MB."""
        pass


class OptionASelfJudgeVerifier(BaseVerifier):
    """Option A: Resident Qwen generator self-evaluates claims via secondary prompt."""

    def __init__(self, llm_instance: Any):
        self.llm = llm_instance

    def verify_sentence(
        self, sentence: str, context: str, cited_chunk_ids: Optional[List[str]] = None
    ) -> VerificationSentenceResult:
        safe_ctx = context[:2500] if len(context) > 2500 else context
        prompt = (
            f"<|im_start|>system\n"
            f"You are a factual verification judge. Determine whether the Claim is Supported, Partially Supported, or Unsupported by the provided Context.\n"
            f"Output your decision in the exact format: 'Decision: <Supported|Partially Supported|Unsupported> | Score: <0.0-1.0>'<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Context:\n{safe_ctx}\n\n"
            f"Claim: {sentence}\n<|im_end|>\n"
            f"<|im_start|>assistant\n"
            f"Decision:"
        )

        t0 = time.perf_counter()
        res = self.llm(
            prompt,
            max_tokens=20,
            temperature=0.0,
            stop=["<|im_end|>", "\n"],
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_text = res["choices"][0]["text"].strip()
        full_resp = f"Decision: {raw_text}"

        # Parse decision and score
        label = "Unsupported"
        if "partially supported" in full_resp.lower():
            label = "Partially Supported"
        elif "supported" in full_resp.lower() and "unsupported" not in full_resp.lower():
            label = "Supported"

        # Parse numeric score if present
        score_match = re.search(r"score:\s*([0-9]*\.?[0-9]+)", full_resp.lower())
        if score_match:
            try:
                score = float(score_match.group(1))
            except ValueError:
                score = 1.0 if label == "Supported" else (0.5 if label == "Partially Supported" else 0.0)
        else:
            score = 1.0 if label == "Supported" else (0.5 if label == "Partially Supported" else 0.0)

        return VerificationSentenceResult(
            sentence=sentence,
            cited_chunk_ids=cited_chunk_ids or [],
            label=label,
            entailment_prob=round(score, 4),
            latency_ms=round(latency_ms, 2),
            raw_response=full_resp,
        )

    def get_vram_cost_mb(self) -> float:
        # Zero additional VRAM because Qwen generator is already resident in VRAM
        return 0.0


class OptionBCPUNLIVerifier(BaseVerifier):
    """Option B: Compact Indic/Multilingual NLI Cross-Encoder running strictly on CPU."""

    def __init__(self, model_id: str = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"):
        self.model_id = model_id
        self.device = "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device)
        self.model.eval()

        # Resolve entailment index from config
        self.id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.entailment_idx = 0
        for idx, lbl in self.id2label.items():
            if "entail" in lbl:
                self.entailment_idx = idx
                break

    def verify_sentence(
        self, sentence: str, context: str, cited_chunk_ids: Optional[List[str]] = None
    ) -> VerificationSentenceResult:
        t0 = time.perf_counter()

        # Extract candidate evidence spans (PRD §4.5.2 & §4.5.3: entailment by cited spans S)
        candidates = [c.strip() for c in context.split("\n") if len(c.strip()) > 5]
        if candidates and len(context) > 250:
            # Score candidate lines by lexical token overlap
            sent_tokens = set(re.findall(r"\w+", sentence.lower()))
            scored = []
            for c in candidates:
                c_tokens = set(re.findall(r"\w+", c.lower()))
                overlap = len(sent_tokens.intersection(c_tokens))
                scored.append((overlap, c))
            scored.sort(key=lambda x: x[0], reverse=True)
            top_candidates = [s[1] for s in scored[:4]]
            if context[:400] not in top_candidates:
                top_candidates.append(context[:400])
        else:
            top_candidates = [context[:500]] if context else [""]

        pairs = [[c, sentence] for c in top_candidates]
        encoded = self.tokenizer(
            pairs,
            truncation=True,
            max_length=256,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoded)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1)[:, self.entailment_idx]
            entail_p = float(probs.max().item())

        latency_ms = (time.perf_counter() - t0) * 1000.0

        if entail_p >= 0.60:
            label = "Supported"
        elif entail_p >= 0.30:
            label = "Partially Supported"
        else:
            label = "Unsupported"

        return VerificationSentenceResult(
            sentence=sentence,
            cited_chunk_ids=cited_chunk_ids or [],
            label=label,
            entailment_prob=round(entail_p, 4),
            latency_ms=round(latency_ms, 2),
            raw_response=f"NLI Softmax Entailment: {entail_p:.4f}",
        )

    def get_vram_cost_mb(self) -> float:
        # Strictly on host CPU memory
        return 0.0
