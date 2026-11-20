# Sprint 3 (S3) Pareto Frontier: Retrieval-Side Memory, Latency & Accuracy Tradeoffs

**Author:** Systems Architect & Core Research Team  
**Hardware Platform:** NVIDIA GeForce GTX 1650 (4,096 MB VRAM, Turing TU117), Windows 11  
**Target Workload:** 75 Bilingual Administrative Documents (60 BaFCo + 15 Khatian), 100 Track-1 Extended Queries  

---

## 1. Empirical Retrieval Tradeoff Matrix

All metrics measured on the physical target device with active Windows Desktop Window Manager (DWM baseline = 346.61 MB). Co-residency evaluates concurrent loading with `Qwen2.5-1.5B-Instruct` (1,742.39 MB measured peak footprint).

| Retrieval Configuration | Strategy | Peak VRAM (MB) | Query Latency (ms) | nDCG@10 | Recall@10 | MRR | Co-Residency Headroom (MB)* | Non-Dominated (Pareto)? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 Baseline (A1)** | Lexical Sparse | **0.00** | **0.68** | 0.4016 | 0.5200 | 0.3642 | **2,353.61** | **★ Pareto Frontier (Min Latency / Zero VRAM)** |
| **multilingual-e5-small** | Dense Only | 314.59 | 7.22 | 0.1475 | 0.2700 | 0.1096 | 2,039.02 | Dominated by BM25 |
| **multilingual-e5-base** | Dense Only | 698.07 | 25.20 | 0.2217 | 0.3400 | 0.1861 | 1,655.54 | Dominated by BM25 |
| **bge-m3-fp16** | Dense Only | 1,291.34 | 81.65 | 0.2814 | 0.4000 | 0.2458 | 1,062.27 | Dominated by BM25 |
| **nomic-embed-text-v1.5** | Dense Only | 527.96 | 44.29 | 0.2852 | 0.3400 | 0.2682 | 1,825.65 | Dominated by BM25 |
| **e5-small + BM25 (RRF-k20)** | Rank Fusion | 314.59 | 7.90 | 0.3554 | 0.5400 | 0.2983 | 2,039.02 | Dominated by BM25 |
| **e5-small + BM25 (Weighted)** | Score Fusion | 314.59 | 7.90 | 0.4074 | 0.5100 | 0.3765 | 2,039.02 | **★ Pareto Frontier (Lightweight Hybrid)** |
| **e5-base + BM25 (Weighted)** | Score Fusion | 698.07 | 25.88 | **0.4153** | **0.5600** | 0.3708 | 1,655.54 | **★ Pareto Frontier (SOTA Quality / Best nDCG)** |
| **BGE-M3 + BM25 (Weighted)** | Score Fusion | 1,291.34 | 82.33 | 0.4084 | 0.5000 | **0.3811** | 1,062.27 | **★ Pareto Frontier (Best MRR & Table Recall)** |

*\*Co-Residency Headroom = $4,096\text{ MB} - (\text{Peak VRAM} + 1,742.39\text{ MB})$. Positive headroom indicates zero swap overhead (Policy P4).*

---

## 2. Pareto Frontier Visualization

```
nDCG@10 (Accuracy)
  ^
0.42 |                                      [★ e5-base + BM25 Weighted]
     |                                      (0.4153 nDCG, 25.9 ms, 698 MB)
0.41 |                      [★ e5-small + BM25]
     |                      (0.4074, 7.9 ms, 315 MB)      [★ BGE-M3 + BM25]
0.40 |  [★ BM25 Baseline]                                 (0.4084, 82.3 ms, 1291 MB)
     |  (0.4016, 0.68 ms, 0 MB)
     |
0.30 |
     |                                          [nomic-embed]
     |                                          (0.2852, 44.3 ms)
0.25 |                                                    [bge-m3 dense]
     |                                                    (0.2814, 81.7 ms)
0.20 |                      [e5-base dense]
     |                      (0.2217, 25.2 ms)
0.15 |  [e5-small dense]
     |  (0.1475, 7.2 ms)
     +-------------------------------------------------------------------->
     0 MB                   400 MB                 800 MB                1400 MB
                                Peak VRAM Footprint
```

---

## 3. Analysis of Non-Dominated Configurations

### 1. Minimal Footprint & Latency Optimum: BM25 Baseline (Condition A1)
- **VRAM:** 0 MB (100% CPU in-memory inverted index).
- **Latency:** 0.68 ms per query.
- **Accuracy:** 0.4016 nDCG@10, 0.5200 Recall@10.
- **Role in Edge Architecture:** Ideal for battery-constrained, CPU-only edge environments or instant response modes where GPU compute is reserved strictly for LLM generation.

### 2. Lightweight Edge Hybrid Optimum: `multilingual-e5-small` + BM25
- **VRAM:** 314.59 MB (Leaves 2,039 MB headroom for Qwen).
- **Latency:** 7.90 ms per query ($10.4\times$ faster than BGE-M3).
- **Accuracy:** 0.4074 nDCG@10 (Beats BM25 baseline by +0.58 points).
- **Role in Edge Architecture:** The ideal edge tradeoff for low-power edge nodes (e.g. Jetson Nano or 4 GB laptops) needing semantic enhancement without memory pressure.

### 3. Overall Empirical Quality Optimum: `multilingual-e5-base` + BM25
- **VRAM:** 698.07 MB (Leaves 1,655 MB headroom for Qwen).
- **Latency:** 25.88 ms per query.
- **Accuracy:** **0.4153 nDCG@10** (Highest overall retrieval accuracy; beats BGE-M3 ceiling by +0.69 points and BM25 by +1.37 points).
- **Sub-domain Highlights:**
  - Pure Bangla Queries: **0.3395 nDCG@10** (+8.95 points over BM25).
  - Code-Mixed Queries: **0.3431 nDCG@10** (+1.54 points over BM25).
- **Role in Edge Architecture:** The recommended default retriever for Zero-Cloud RAG on 4 GB GPUs.

### 4. Precision Ceiling Reference: `BAAI/bge-m3` + BM25
- **VRAM:** 1,291.34 MB (Leaves 1,062 MB headroom for Qwen).
- **Latency:** 82.33 ms per query.
- **Accuracy:** 0.4084 nDCG@10, **0.3811 MRR**, **0.6580 Table nDCG@10**.
- **Role in Edge Architecture:** High-precision ceiling when sub-second latency is not required and table structural queries dominate.

---

## 4. Policy P4 (Co-Residency) Empirical Confirmation

In Sprint 0 and Sprint 1, the systems scheduler was designed around the constraint that Florence-2 (2,355 MB) and Qwen (1,742 MB) cannot co-reside in 4,096 MB VRAM ($2,355 + 1,742 = 4,098\text{ MB} > 4,096\text{ MB}$), necessitating swap policies P2/P3/P5 during ingestion.

Sprint 3 reveals that **the query phase operates under an entirely different physical regime**:
- Even the largest embedder (`bge-m3-fp16`, 1,291 MB peak) combined with `Qwen2.5-1.5B` (1,742 MB peak) totals **3,033.73 MB**, well within the 4,096 MB device capacity.
- The default recommended embedder (`multilingual-e5-base`, 698 MB peak) combined with Qwen totals **2,440.46 MB**, leaving **1,655.54 MB** of unallocated VRAM headroom.
- Therefore, **Model Swapping is completely eliminated during the retrieval and generation phases**. Policy P4 (Permanent Co-Residency) is validated as the optimal, zero-overhead operational policy for edge RAG inference.
