"""BM25 Retrieval Engine with Bangla Tokenization Variants.

Evaluates Deliverable A (Tokenization Study):
  - Condition A1 (Naive): Whitespace split without Unicode normalization.
  - Condition A2 (Bangla-Aware): Unicode NFC normalization, ZWJ/ZWNJ stripping,
    Bengali punctuation standardization, and morphological character preservation.
"""

from __future__ import annotations

import math
import string
import unicodedata
from typing import Dict, List, Literal, Tuple


def naive_tokenize(text: str) -> List[str]:
    """Condition A1 Tokenizer: Naive whitespace split with basic ASCII punctuation stripping."""
    # Strip basic ASCII punctuation
    cleaned = text.lower()
    for ch in string.punctuation:
        cleaned = cleaned.replace(ch, " ")
    return [tok for tok in cleaned.split() if tok]


def bangla_aware_tokenize(text: str) -> List[str]:
    """Condition A2 Tokenizer: Bangla-aware Unicode NFC normalization and juktakkhor preservation."""
    # 1. Unicode NFC normalization (composes combining characters)
    normalized = unicodedata.normalize("NFC", text)

    # 2. Strip Zero-Width Joiner (ZWJ \u200D) and Zero-Width Non-Joiner (ZWNJ \u200C)
    # which cause false lexical mismatches in Bengali conjuncts (juktakkhor)
    normalized = normalized.replace("\u200c", "").replace("\u200d", "")

    # 3. Standardize and strip Bengali and ASCII punctuation
    bengali_punct = {"।", "॥", "‘", "’", "“", "”", "—", "–", "…", "•"}
    all_punct = set(string.punctuation).union(bengali_punct)
    cleaned = "".join(" " if ch in all_punct else ch for ch in normalized)

    # 4. Lowercase English tokens, preserve Bengali script as-is
    cleaned = cleaned.lower()

    # 5. Extract word tokens
    tokens = [tok for tok in cleaned.split() if tok]
    return tokens


TokenizerMode = Literal["naive", "bangla_aware"]


class BM25Index:
    """Okapi BM25 Index supporting naive (A1) and Bangla-aware (A2) tokenization."""

    def __init__(
        self,
        corpus: Dict[str, str],
        tokenizer_mode: TokenizerMode = "bangla_aware",
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.k1 = k1
        self.b = b
        self.tokenizer_mode = tokenizer_mode
        self.doc_ids: List[str] = list(corpus.keys())
        self.corpus_size = len(self.doc_ids)

        self._tokenizer = naive_tokenize if tokenizer_mode == "naive" else bangla_aware_tokenize

        # Tokenize corpus
        self.tokenized_corpus: List[List[str]] = [self._tokenizer(corpus[doc_id]) for doc_id in self.doc_ids]
        self.doc_lengths = [len(doc) for doc in self.tokenized_corpus]
        self.avg_doc_len = sum(self.doc_lengths) / max(1, self.corpus_size)

        # Build term frequencies and document frequencies
        self.df: Dict[str, int] = {}
        self.doc_term_freqs: List[Dict[str, int]] = []
        for doc_tokens in self.tokenized_corpus:
            tf_dict: Dict[str, int] = {}
            for tok in doc_tokens:
                tf_dict[tok] = tf_dict.get(tok, 0) + 1
            self.doc_term_freqs.append(tf_dict)
            for term in tf_dict.keys():
                self.df[term] = self.df.get(term, 0) + 1

        # Precompute standard Okapi BM25 IDF
        self.idf: Dict[str, float] = {}
        for term, freq in self.df.items():
            self.idf[term] = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)

    def query(self, query_text: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Queries the index and returns ranked list of (doc_id, bm25_score)."""
        q_tokens = self._tokenizer(query_text)
        scores = [0.0] * self.corpus_size

        for term in q_tokens:
            if term not in self.idf:
                continue
            idf_val = self.idf[term]
            for idx, tf_dict in enumerate(self.doc_term_freqs):
                tf = tf_dict.get(term, 0)
                if tf == 0:
                    continue
                num = tf * (self.k1 + 1.0)
                denom = tf + self.k1 * (
                    1.0 - self.b + self.b * (self.doc_lengths[idx] / self.avg_doc_len)
                )
                scores[idx] += idf_val * (num / denom)

        ranked = sorted(
            [(self.doc_ids[idx], scores[idx]) for idx in range(self.corpus_size)],
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]

    def rank_all(self, query_text: str) -> List[Tuple[str, float]]:
        """Returns rankings for all documents in the corpus."""
        return self.query(query_text, top_k=self.corpus_size)
