"""Zero-Cloud RAG Dense Embedder Interface and Implementations.

Implements embedder wrappers for:
- intfloat/multilingual-e5-small (118M params, FP16, ~236 MB)
- intfloat/multilingual-e5-base (278M params, FP16, ~550 MB) - open substitute for gated Gemma-300M
- BAAI/bge-m3 (567M params, FP16, ~1.14 GB) - quality ceiling reference
- nomic-ai/nomic-embed-text-v1.5 (137M params, FP16, ~274 MB) - English-only negative control
"""

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class BaseDenseEmbedder(ABC):
    """Abstract base class for dense document and query embedders."""

    def __init__(self, model_id: str, device: str = "cuda", max_length: int = 512):
        self.model_id = model_id
        self.device = device
        self.max_length = max_length
        self.tokenizer: Optional[Any] = None
        self.model: Optional[Any] = None
        self.load_vram_delta_mb: float = 0.0
        self.peak_vram_mb: float = 0.0

    @abstractmethod
    def load(self) -> None:
        """Load tokenizer and model weights onto target device and measure VRAM delta."""
        pass

    @abstractmethod
    def encode_queries(self, queries: List[str], batch_size: int = 16) -> np.ndarray:
        """Compute normalized dense embeddings for queries."""
        pass

    @abstractmethod
    def encode_documents(self, documents: List[str], batch_size: int = 16) -> np.ndarray:
        """Compute normalized dense embeddings for documents."""
        pass

    def unload(self) -> None:
        """Unload model from device and free memory."""
        self.model = None
        self.tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_vram_stats(self) -> Dict[str, float]:
        """Return memory footprint measurements."""
        return {
            "load_vram_delta_mb": round(self.load_vram_delta_mb, 2),
            "peak_vram_mb": round(self.peak_vram_mb, 2),
        }


class MultilingualE5Embedder(BaseDenseEmbedder):
    """Embedder wrapper for intfloat/multilingual-e5-small and base."""

    def __init__(
        self,
        model_id: str = "intfloat/multilingual-e5-small",
        device: str = "cuda",
        max_length: int = 512,
    ):
        super().__init__(model_id, device, max_length)

    def load(self) -> None:
        if torch.cuda.is_available() and self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            vram_before = torch.cuda.memory_allocated()
        else:
            vram_before = 0

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self.model.eval()

        if torch.cuda.is_available() and self.device == "cuda":
            vram_after = torch.cuda.memory_allocated()
            self.load_vram_delta_mb = (vram_after - vram_before) / (1024**2)
            self.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

    def _average_pool(
        self, last_hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return last_hidden.sum(dim=1) / torch.clamp(attention_mask.sum(dim=1)[..., None], min=1e-9)

    def _encode_prefixed(
        self, texts: List[str], prefix: str, batch_size: int = 16
    ) -> np.ndarray:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Embedder not loaded. Call load() first.")

        prefixed_texts = [f"{prefix}{t}" for t in texts]
        all_embeddings = []

        for i in range(0, len(prefixed_texts), batch_size):
            batch = prefixed_texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**encoded)
                embeddings = self._average_pool(outputs.last_hidden_state, encoded["attention_mask"])
                embeddings = F.normalize(embeddings, p=2, dim=1)
                all_embeddings.append(embeddings.cpu().to(torch.float32).numpy())

        if torch.cuda.is_available() and self.device == "cuda":
            cur_peak = torch.cuda.max_memory_allocated() / (1024**2)
            if cur_peak > self.peak_vram_mb:
                self.peak_vram_mb = cur_peak

        return np.concatenate(all_embeddings, axis=0)

    def encode_queries(self, queries: List[str], batch_size: int = 16) -> np.ndarray:
        return self._encode_prefixed(queries, "query: ", batch_size=batch_size)

    def encode_documents(self, documents: List[str], batch_size: int = 16) -> np.ndarray:
        return self._encode_prefixed(documents, "passage: ", batch_size=batch_size)


class BGEM3FP16Embedder(BaseDenseEmbedder):
    """Embedder wrapper for BAAI/bge-m3 in FP16 precision."""

    def __init__(
        self,
        model_id: str = "BAAI/bge-m3",
        device: str = "cuda",
        max_length: int = 512,
    ):
        super().__init__(model_id, device, max_length)

    def load(self) -> None:
        if torch.cuda.is_available() and self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            vram_before = torch.cuda.memory_allocated()
        else:
            vram_before = 0

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)
        self.model.eval()

        if torch.cuda.is_available() and self.device == "cuda":
            vram_after = torch.cuda.memory_allocated()
            self.load_vram_delta_mb = (vram_after - vram_before) / (1024**2)
            self.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

    def _encode(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Embedder not loaded. Call load() first.")

        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**encoded)
                # BGE-M3 standard dense embedding: normalized CLS token representation
                cls_repr = outputs.last_hidden_state[:, 0]
                embeddings = F.normalize(cls_repr, p=2, dim=1)
                all_embeddings.append(embeddings.cpu().to(torch.float32).numpy())

        if torch.cuda.is_available() and self.device == "cuda":
            cur_peak = torch.cuda.max_memory_allocated() / (1024**2)
            if cur_peak > self.peak_vram_mb:
                self.peak_vram_mb = cur_peak

        return np.concatenate(all_embeddings, axis=0)

    def encode_queries(self, queries: List[str], batch_size: int = 8) -> np.ndarray:
        return self._encode(queries, batch_size=batch_size)

    def encode_documents(self, documents: List[str], batch_size: int = 8) -> np.ndarray:
        return self._encode(documents, batch_size=batch_size)


class NomicEmbedder(BaseDenseEmbedder):
    """Embedder wrapper for nomic-ai/nomic-embed-text-v1.5 (English negative control)."""

    def __init__(
        self,
        model_id: str = "nomic-ai/nomic-embed-text-v1.5",
        device: str = "cuda",
        max_length: int = 512,
    ):
        super().__init__(model_id, device, max_length)

    def load(self) -> None:
        if torch.cuda.is_available() and self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            vram_before = torch.cuda.memory_allocated()
        else:
            vram_before = 0

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()

        if torch.cuda.is_available() and self.device == "cuda":
            vram_after = torch.cuda.memory_allocated()
            self.load_vram_delta_mb = (vram_after - vram_before) / (1024**2)
            self.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

    def _mean_pooling(
        self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask

    def _encode_prefixed(
        self, texts: List[str], prefix: str, batch_size: int = 16
    ) -> np.ndarray:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Embedder not loaded. Call load() first.")

        prefixed_texts = [f"{prefix}{t}" for t in texts]
        all_embeddings = []

        for i in range(0, len(prefixed_texts), batch_size):
            batch = prefixed_texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**encoded)
                embeddings = self._mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])
                embeddings = F.normalize(embeddings, p=2, dim=1)
                all_embeddings.append(embeddings.cpu().to(torch.float32).numpy())

        if torch.cuda.is_available() and self.device == "cuda":
            cur_peak = torch.cuda.max_memory_allocated() / (1024**2)
            if cur_peak > self.peak_vram_mb:
                self.peak_vram_mb = cur_peak

        return np.concatenate(all_embeddings, axis=0)

    def encode_queries(self, queries: List[str], batch_size: int = 16) -> np.ndarray:
        return self._encode_prefixed(queries, "search_query: ", batch_size=batch_size)

    def encode_documents(self, documents: List[str], batch_size: int = 16) -> np.ndarray:
        return self._encode_prefixed(documents, "search_document: ", batch_size=batch_size)


class DenseRetrievalIndex:
    """In-memory dense vector index for fast cosine similarity retrieval."""

    def __init__(self, doc_ids: List[str], doc_embeddings: np.ndarray):
        if len(doc_ids) != doc_embeddings.shape[0]:
            raise ValueError(
                f"Mismatch between doc_ids count ({len(doc_ids)}) and embeddings count ({doc_embeddings.shape[0]})"
            )
        self.doc_ids = doc_ids
        # Normalized embeddings allow inner product to equal cosine similarity
        self.doc_embeddings = doc_embeddings.astype(np.float32)

    def query(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        """Query index with a single normalized query vector, returning (doc_id, score) pairs."""
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        # Cosine similarity is dot product of normalized vectors
        scores = np.dot(self.doc_embeddings, query_embedding.T).squeeze(-1)
        top_indices = np.argsort(-scores)[:top_k]
        return [(self.doc_ids[idx], float(scores[idx])) for idx in top_indices]

    def query_all_ranked(self, query_embedding: np.ndarray) -> List[Tuple[str, float]]:
        """Query index returning all documents ranked by score."""
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        scores = np.dot(self.doc_embeddings, query_embedding.T).squeeze(-1)
        ranked_indices = np.argsort(-scores)
        return [(self.doc_ids[idx], float(scores[idx])) for idx in ranked_indices]


def build_dense_index(
    embedder: BaseDenseEmbedder,
    corpus: Dict[str, str],
    batch_size: int = 16,
) -> Tuple[DenseRetrievalIndex, float, float]:
    """Build dense index for corpus dictionary {doc_id: text}.

    Returns:
        (index, build_time_seconds, peak_vram_mb)
    """
    doc_ids = list(corpus.keys())
    documents = [corpus[doc_id] for doc_id in doc_ids]

    t0 = time.perf_counter()
    embeddings = embedder.encode_documents(documents, batch_size=batch_size)
    build_time = time.perf_counter() - t0

    index = DenseRetrievalIndex(doc_ids, embeddings)
    peak_vram = embedder.peak_vram_mb
    return index, build_time, peak_vram
