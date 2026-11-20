# Sprint 3 (S3) Plan: Retrieval Engine & Embedding Layer

**Author:** Systems Architect & Core Research Team  
**Scope:** Contribution C4 (Retrieval Benchmark) meets C3 (Hybrid Parser) & Empirical Testing of Hypothesis H3  
**Target Hardware:** NVIDIA GeForce GTX 1650 (4,096 MB VRAM, Turing TU117), Intel Core i7, Windows 11  
**Software Environment:** Python 3.11.9 (`zerocloud` conda env), PyTorch 2.6.0+cu124, `llama-cpp-python` 0.3.7  
**Status:** In Progress (Branch: `feat/s3-retrieval`)

---

## 1. Objectives & Research Question RQ3

### Research Question RQ3
> *Can hybrid retrieval with a $\le 0.6\text{ GB}$ multilingual embedder approach heavy-embedder quality on Bangla / code-mixed administrative documents?*

### Pre-Registered Hypothesis H3
> *BM25 + small multilingual dense retrieval (Reciprocal Rank Fusion) lands within 5% of BGE-M3 FP16 nDCG@10; gains over BM25 alone are largest on code-mixed queries ($\ge 3$ nDCG points improvement).*

---

## 2. Deliverables & Execution Plan

### Deliverable A — BM25 Tokenization Study
- **Condition A1 (Naive):** Whitespace split.
- **Condition A2 (Bangla-Aware):** Unicode normalization (NFC, strip ZWJ/ZWNJ, handle combining vowel marks).
- **Decision Rule:** If A2 wins by $\ge 3$ points on nDCG@10, adopt A2 as baseline; otherwise retain A1 (simpler).
- **Metrics:** nDCG@10, Recall@5, Recall@10, MRR.

### Deliverable B — Embedder Comparison & Co-Residency Footprint
Benchmark 5 candidate models from PRD §4.2:
1. `intfloat/multilingual-e5-small` (118M params, FP16, ~236 MB weights) — Primary small embedder candidate.
2. `BAAI/bge-m3` INT8 (~570 MB weights) — Quantized dense representation.
3. `BAAI/bge-m3` FP16 (~1.14 GB weights) — Quality ceiling reference.
4. `google/embeddinggemma-300m` (308M params, FP16, ~616 MB weights) — Modern Gemma-family embedder.
5. `nomic-ai/nomic-embed-text-v1.5` (137M params, FP16, ~274 MB weights) — English-only negative control.

For each:
- Measure exact GPU VRAM allocation delta on load.
- Index all 75 corpus documents (60 BaFCo + 15 Khatian).
- Query Track-1 queries: compute nDCG@10, Recall@5, Recall@10, MRR, latency/query.
- Measure peak VRAM during query phase & co-residency headroom with Qwen2.5-1.5B (measured at 1,742 MB).

### Deliverable C — Fusion Architecture (RRF vs Weighted)
Compare:
1. RRF ($k=60$, standard).
2. RRF ($k=20$, aggressive top-rank weighting).
3. Linear Weighted Fusion ($\alpha=0.5$).
- Evaluate against BM25-only and BGE-M3 FP16 dense-only baselines.
- Test $H_3$ acceptance gates: $\ge +3$ nDCG over BM25-only; within 5% of BGE-M3 FP16.

### Deliverable D — Extended Track-1 Query Set (100 Queries)
Bootstrap 50 additional queries from BaFCo and Khatian ground truth:
- 20 Pure Bangla queries (control).
- 20 Code-mixed queries (Bangla content + English structural terms: "table", "header", "column", "date", "amount").
- 10 English-structured queries (English query, Bangla administrative answer).
- Combined with 50 existing Track-1 queries $\to$ total 100 queries with explicit query types.

### Deliverable E — P5 QA Parity Follow-Up
- Evaluate whether upgrading retriever from BM25-only to BGE-M3 FP16 hybrid shrinks the 16.67-point QA EM gap between P2 (un-gated GPU) and P5 (adaptive CPU gating) on the 12-page administrative stream.

### Deliverable F — Retrieval-Side Pareto Frontier
Construct empirical Pareto tradeoff matrix:
$$\text{Accuracy (nDCG@10)} \quad \text{vs.} \quad \text{Latency (ms)} \quad \text{vs.} \quad \text{VRAM Footprint (MB)} \quad \text{vs.} \quad \text{Co-Residency Viability (P4)}$$

---

## 3. Atomic Commit Roadmap

- **Commit 1:** `docs(s3): verify S2_REPORT cleanups and scaffold S3`
- **Commit 2:** `feat(bench): extend Track-1 query set with code-mixed queries`
- **Commit 3:** `feat(retrieval): BM25 tokenizer with Bangla normalization`
- **Commit 4:** `feat(retrieval): embedder interface with 5 candidates`
- **Commit 5:** `feat(retrieval): RRF and weighted fusion`
- **Commit 6:** `feat(bench): extended query benchmark with all retrieval configurations`
- **Commit 7:** `feat(bench): P5 QA parity follow-up with BGE-M3 retrieval`
- **Commit 8:** `docs(s3): retrieval report and Pareto`
- **Post-Commit 8:** Squash merge to `main`, tag `s3-complete`.
