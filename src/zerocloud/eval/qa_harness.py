"""Fixed QA evaluation pipeline for parser A/B testing.

Anchored to PRD v3.1 / METRICS_FREEZE.md:
  - Retrieval: Okapi BM25 baseline only (frozen).
  - Generator: Qwen2.5-1.5B (frozen).
  - Chunking: 300 tokens (naive vs. header-aware split).
  - Metrics: Exact Match (EM) and Semantic F1.
"""

from __future__ import annotations

import math
import re
import string
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


def normalize_answer(text: str) -> str:
    """Standardizes answer text for EM/F1 evaluation per METRICS_FREEZE.md.

    Applies Unicode NFKC normalization, lowercasing, punctuation stripping,
    and whitespace compression.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    # Strip ASCII and Bengali punctuation
    exclude = set(string.punctuation).union({"।", "‘", "’", "“", "”", "—", "–"})
    text = "".join(ch for ch in text if ch not in exclude)
    return re.sub(r"\s+", " ", text).strip()


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """Exact Match (EM) QA metric per METRICS_FREEZE.md.

    Returns 100.0 if normalized strings match identically, else 0.0.
    """
    norm_pred = normalize_answer(prediction)
    norm_gt = normalize_answer(ground_truth)
    return 100.0 if (norm_pred == norm_gt and len(norm_gt) > 0) else 0.0


def compute_semantic_f1(prediction: str, ground_truth: str) -> float:
    """Token-level Semantic F1 QA metric per METRICS_FREEZE.md.

    Computes token harmonic mean over word tokens in [0.0, 100.0].
    """
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()

    if not pred_tokens or not gt_tokens:
        return 100.0 if pred_tokens == gt_tokens else 0.0

    common: Dict[str, int] = {}
    for tok in pred_tokens:
        common[tok] = common.get(tok, 0) + 1

    tp = 0
    gt_counts: Dict[str, int] = {}
    for tok in gt_tokens:
        gt_counts[tok] = gt_counts.get(tok, 0) + 1

    for tok, count in gt_counts.items():
        if tok in common:
            tp += min(count, common[tok])

    if tp == 0:
        return 0.0

    precision = tp / len(pred_tokens)
    recall = tp / len(gt_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return round(f1 * 100.0, 2)


def naive_chunk_text(text: str, chunk_size: int = 300) -> List[str]:
    """Splits flat text into fixed-size word chunks (Condition A - Tesseract)."""
    words = text.split()
    if not words:
        return []
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk.strip())
    return chunks


def header_aware_chunk_markdown(markdown_text: str, chunk_size: int = 300) -> List[str]:
    """Structure-aware chunker splitting on Markdown headers and tables (Condition B)."""
    sections = re.split(r"(^#+\s+.*$)", markdown_text, flags=re.MULTILINE)
    chunks: List[str] = []
    current_chunk: List[str] = []
    current_len = 0

    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        words = sec.split()
        # Boundary trigger: start new chunk on header or when size limit exceeded
        is_header = sec.startswith("#")
        if (is_header and current_chunk) or (
            current_len + len(words) > chunk_size and current_chunk
        ):
            chunks.append("\n\n".join(current_chunk))
            current_chunk = [sec]
            current_len = len(words)
        else:
            current_chunk.append(sec)
            current_len += len(words)

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return chunks if chunks else naive_chunk_text(markdown_text, chunk_size)


class BM25Retriever:
    """Pure-Python Okapi BM25 retriever for zero-dependency retrieval."""

    def __init__(self, documents: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = documents
        self.corpus_size = len(documents)
        self.tokenized_corpus = [normalize_answer(doc).split() for doc in documents]
        self.doc_lengths = [len(doc) for doc in self.tokenized_corpus]
        self.avg_doc_len = sum(self.doc_lengths) / max(1, self.corpus_size)

        self.df: Dict[str, int] = {}
        for doc in self.tokenized_corpus:
            for term in set(doc):
                self.df[term] = self.df.get(term, 0) + 1

        self.idf: Dict[str, float] = {}
        for term, freq in self.df.items():
            # Standard BM25 IDF formulation
            self.idf[term] = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[int, float, str]]:
        query_tokens = normalize_answer(query).split()
        scores = [0.0] * self.corpus_size

        for term in query_tokens:
            if term not in self.idf:
                continue
            idf_val = self.idf[term]
            for doc_idx, doc_tokens in enumerate(self.tokenized_corpus):
                tf = doc_tokens.count(term)
                if tf == 0:
                    continue
                num = tf * (self.k1 + 1.0)
                denom = tf + self.k1 * (
                    1.0 - self.b + self.b * (self.doc_lengths[doc_idx] / self.avg_doc_len)
                )
                scores[doc_idx] += idf_val * (num / denom)

        ranked = sorted(
            [(idx, scores[idx], self.documents[idx]) for idx in range(self.corpus_size)],
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]


def make_qwen_generator(
    model_path: str = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    n_ctx: int = 8192,
) -> Callable[[str, str], str]:
    """Constructs a Qwen2.5-1.5B extractive generation function via llama_cpp."""
    try:
        import torch  # noqa: F401  # Ensure CUDA runtime DLLs in torch/lib are loaded in process
    except ImportError:
        pass
    from llama_cpp import Llama

    llm = Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_gpu_layers=-1,
        verbose=False,
    )

    def qwen_generate(query: str, context: str) -> str:
        safe_ctx = context[:3500] if len(context) > 3500 else context
        prompt = (
            f"<|im_start|>system\n"
            f"You are an extractive reading comprehension model. Extract ONLY the exact answer phrase from the context that answers the question. Do not include full sentences, filler words, or punctuation. Answer in Bengali.<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Context:\n{safe_ctx}\n\n"
            f"Question: {query}\nAnswer:<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        res = llm(prompt, max_tokens=24, temperature=0.0, stop=["<|im_end|>", "\n", "Question:"])
        return res["choices"][0]["text"].strip()  # type: ignore[index,unused-ignore]  # no stream, so never an iterator; unused where llama_cpp is absent (CI)

    return qwen_generate


class FixedQAPipeline:
    """Parser-agnostic fixed QA pipeline for fair A/B testing."""

    def __init__(
        self,
        generator_fn: Optional[Callable[[str, str], str]] = None,
        model_path: Optional[str] = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        top_k: int = 2,
    ):
        if generator_fn is not None:
            self.generator_fn = generator_fn
        elif model_path and Path(model_path).exists():
            self.generator_fn = make_qwen_generator(model_path)
        else:
            self.generator_fn = self._default_mock_generator
        self.top_k = top_k

    def _default_mock_generator(self, query: str, context: str) -> str:
        """Deterministic extractive generator for evaluating QA retrieval across chunked formats."""
        stop_words = {
            "ফরম",
            "এর",
            "সারণীতে",
            "কী",
            "কত",
            "বা",
            "ক্ষেত্রটি",
            "অন্তর্ভুক্ত",
            "আছে",
            "নথি",
            "মূল",
            "প্রশাসনিক",
            "উদ্দেশ্য",
            "খতিয়ান",
            "জমি",
            "জমির",
            "হিস্যা",
            "অংশ",
            "শ্রেণী",
            "বার্ষিক",
            "খাজনা",
        }
        q_norm = normalize_answer(query)
        tokens = [t for t in q_norm.split() if t not in stop_words and len(t) > 1]

        lines = context.splitlines()
        best_line = ""
        best_score = 0
        for line in lines:
            line_norm = normalize_answer(line)
            score = sum(1 for t in tokens if t in line_norm)
            if score > best_score:
                best_score = score
                best_line = line.strip()

        if best_score > 0 and best_line:
            # If line is a markdown table row, extract matching cell or field
            if "|" in best_line:
                cells = [
                    c.strip()
                    for c in best_line.split("|")
                    if c.strip() and not c.strip().startswith("-")
                ]
                for c in cells:
                    c_norm = normalize_answer(c)
                    if any(t in c_norm for t in tokens):
                        return c
            return best_line.strip("# ")

        return context.splitlines()[0].strip("# ") if context.splitlines() else "তথ্য পাওয়া যায়নি"

    def evaluate_query(
        self,
        query: str,
        reference_answer: str,
        retriever: BM25Retriever,
    ) -> Dict[str, Any]:
        results = retriever.retrieve(query, top_k=self.top_k)
        retrieved_texts = [r[2] for r in results]
        combined_context = "\n\n---\n\n".join(retrieved_texts)

        predicted_answer = self.generator_fn(query, combined_context)

        em_score = compute_exact_match(predicted_answer, reference_answer)
        f1_score = compute_semantic_f1(predicted_answer, reference_answer)

        return {
            "query": query,
            "reference_answer": reference_answer,
            "predicted_answer": predicted_answer,
            "em": em_score,
            "f1": f1_score,
            "retrieved_chunks_count": len(retrieved_texts),
        }

    def evaluate_query_with_citations(
        self,
        query: str,
        reference_answer: str,
        retrieved_chunks: List[Tuple[str, str]],  # (chunk_id_or_doc_id, chunk_text)
        verifier: Optional[Any] = None,
        target_doc_id: Optional[str] = None,
        tau_refuse: float = 0.50,
    ) -> Dict[str, Any]:
        """Evaluates query using citation forcing and verifier-guided suppression."""
        from zerocloud.eval.citation import process_citation_forced_answer

        combined_context = "\n\n---\n\n".join([c[1] for c in retrieved_chunks])
        context_dict = {c[0]: c[1] for c in retrieved_chunks}

        raw_pred = self.generator_fn(query, combined_context)

        if verifier is not None:
            processed = process_citation_forced_answer(
                raw_pred,
                verifier=verifier,
                context_dict=context_dict,
                target_doc_id=target_doc_id,
                tau_refuse=tau_refuse,
            )
            final_pred = processed["final_answer"]
            is_abstained = processed["is_abstained"]
            cit_prec = processed["citation_precision"]
            cit_rec = processed["citation_recall"]
            unsupported_rate = processed["unsupported_claim_rate"]
        else:
            final_pred = raw_pred
            is_abstained = "তথ্য অপর্যাপ্ত" in raw_pred
            cit_prec = 1.0
            cit_rec = 1.0
            unsupported_rate = 0.0

        em_score = compute_exact_match(final_pred, reference_answer)
        f1_score = compute_semantic_f1(final_pred, reference_answer)

        return {
            "query": query,
            "reference_answer": reference_answer,
            "predicted_answer": final_pred,
            "raw_answer": raw_pred,
            "em": em_score,
            "f1": f1_score,
            "is_abstained": is_abstained,
            "citation_precision": cit_prec,
            "citation_recall": cit_rec,
            "unsupported_claim_rate": unsupported_rate,
        }

