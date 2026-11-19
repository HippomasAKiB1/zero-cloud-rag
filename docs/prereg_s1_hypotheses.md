# Formal Pre-Registration Extension: Hypothesis $H_{\text{gating}}$ (v3.3-prereg-s1-ext / v3.3.1-prereg-s1-ext-threshold)

- **Date:** 2026-11-19
- **Tag:** `v3.3.1-prereg-s1-ext-threshold` (Amending `v3.3-prereg-s1-ext`)
- **Scope:** Pre-registration extension introducing Policy P5 (Adaptive Gating) and formal hypothesis $H_{\text{gating}}$, amended under v3.3.1 to restore the pre-registered threshold to $\ge 3.0\times$ ingestion throughput over Policy P2.
- **Frozen Protocol Anchor:** Extends PRD v3.1 without altering frozen hypotheses $H_{\text{residency}}$, $H_{\text{swap}}$, $H_{\text{amort}}$, $H_{\text{degrade}}$, or $H_{\text{hybrid}}$ (frozen at `v3.1-prereg-frozen` / `v3.2-prereg-revised`).

---

## 1. Motivation and Empirical Genesis

During the S0 calibration benchmark on the target hardware (NVIDIA GeForce GTX 1650 4 GB, Windows 11), two key physical systems findings were established:

1. **Physical Co-Residency Impossibility:**
   - Windows Desktop Window Manager (DWM) baseline: $346.61\text{ MB}$.
   - Florence-2-large VLM parser peak: $2,355.71\text{ MB}$.
   - Qwen2.5-1.5B generator peak (2048 ctx): $1,742.39\text{ MB}$.
   - Total co-residency memory demand: $346.61 + 2,355.71 + 1,742.39 = 4,444.71\text{ MB} > 4,096.0\text{ MB}$.
   - Even disregarding DWM overhead entirely: $2,355.71 + 1,742.39 = 4,098.10\text{ MB} > 4,096.0\text{ MB}$. The parser and generator cannot physically co-reside in GPU VRAM under any operational regime on 4 GB hardware.

2. **Empirical Swap Latency Overhead:**
   - Physical PCIe/NVMe model swap latency was measured at $1.24\text{ s}$, which is $2.07\times$ higher than the preliminary frozen estimate ($0.60\text{ s}$, PRD §4.4.3).
   - Because document parsing accounts for $\sim 17.6\text{ s}$ of compute per 10-page document, amortizing a $1.24\text{ s}$ swap latency over a single document yields an empirical speedup of $\sim 1.06\times$, which fails to meet the aggressive $3.0\times$ threshold specified in $H_{\text{hybrid}}$.
   - Per pre-registration discipline, $H_{\text{hybrid}}$ remains frozen and will be reported as an honest pre-registered falsification.

To address the latency penalty of full-model swapping without sacrificing visual document understanding on tabular/graphical structures, we propose **Policy P5 (Adaptive Gating)**, governed by a new pre-registered hypothesis: $H_{\text{gating}}$.

---

## 2. Hypothesis Formulation: $H_{\text{gating}}$

> **Hypothesis $H_{\text{gating}}$ (Adaptive Gating Ingestion Acceleration):**  
> Under adaptive gating (Policy P5), routing text-dense document pages to CPU-only OCR (Tesseract / direct text extraction) and routing table-, form-, and figure-dense pages to the GPU VLM (Florence-2-large) achieves $\ge 3.0\times$ ingestion throughput (pages per minute) over Policy P2 (per-request exclusive swapping) on mixed multimodal document corpora comprising $\ge 60\%$ text-dense pages, while maintaining end-to-end multimodal question-answering retrieval-augmented extraction accuracy (Exact Match / F1) within $2.0\%$ of full-VLM parsing (Policies P2 / P3), and completely eliminating CUDA out-of-memory (OOM) errors on 4 GB physical VRAM edge hardware.

---

## 3. Mathematical Formalization

Let a multimodal document corpus $D$ consist of $N_{\text{pages}}$ pages, where each page $p_i$ is classified by a CPU-only deterministic pre-classifier $G(p_i) \in \{0, 1\}$:
$$
G(p_i) = \begin{cases} 
0 & \text{if page } p_i \text{ is routed to CPU-only OCR (text-dense)} \\
1 & \text{if page } p_i \text{ is routed to GPU VLM (table/figure-dense)}
\end{cases}
$$

Let the fraction of text-dense pages be $\alpha_{\text{text}} = \frac{1}{N_{\text{pages}}} \sum_{i=1}^{N_{\text{pages}}} (1 - G(p_i))$. The pre-registration requires $\alpha_{\text{text}} \ge 0.60$.

### 3.1. Ingestion Latency and Throughput Formulation

Under Policy P2 (Per-Request Swapping):
$$
T_{\text{ingest, P2}} = \sum_{i=1}^{N_{\text{pages}}} \left( T_{\text{swap,parser}} + T_{\text{infer,parser}}(p_i) + T_{\text{evict,parser}} \right)
$$
$$
\text{Throughput}_{\text{ingest, P2}} = \frac{N_{\text{pages}}}{T_{\text{ingest, P2}}} \times 60 \quad (\text{pages / min})
$$

Under Policy P5 (Adaptive Gating):
$$
T_{\text{ingest, P5}} = \sum_{i=1}^{N_{\text{pages}}} T_{\text{classify}}(p_i) + \mathbb{I}\left(\sum_{i} G(p_i) > 0\right) \cdot T_{\text{swap,parser}} + \sum_{i=1}^{N_{\text{pages}}} \left[ G(p_i) T_{\text{infer,parser}}(p_i) + (1 - G(p_i)) T_{\text{infer,CPU}}(p_i) \right]
$$
$$
\text{Throughput}_{\text{ingest, P5}} = \frac{N_{\text{pages}}}{T_{\text{ingest, P5}}} \times 60 \quad (\text{pages / min})
$$
where $T_{\text{classify}} \le 25\text{ ms}$ (deterministic CPU feature extraction).

### 3.2. Verification Criteria

1. **Ingestion Throughput Speedup Ratio:**
   $$
   S_{\text{gating}} = \frac{\text{Throughput}_{\text{ingest, P5}}}{\text{Throughput}_{\text{ingest, P2}}} = \frac{T_{\text{ingest, P2}}}{T_{\text{ingest, P5}}} \ge 3.00
   $$
2. **Multimodal Extraction Accuracy Bound:**
   $$
   \Delta F_1 = F_{1,\text{P2}} - F_{1,\text{P5}} \le 0.02 \quad (2.0\%)
   $$
   $$
   \Delta \text{EM} = \text{EM}_{\text{P2}} - \text{EM}_{\text{P5}} \le 0.02 \quad (2.0\%)
   $$
3. **Hardware Safety Ceiling:**
   $$
   \max_{t} \text{VRAM}(t) \le 4,096.0\text{ MB} \quad (\text{zero OOM events})
   $$

---

## 4. Falsification Conditions

Hypothesis $H_{\text{gating}}$ is **falsified** if any of the following occur during formal evaluation on the physical benchmark corpus:

1. **Ingestion Throughput Falsification:** $S_{\text{gating}} < 3.00$ on any evaluated mixed document test split where $\alpha_{\text{text}} \ge 0.60$.
2. **Accuracy Falsification:** End-to-end question-answering $F_1$ or Exact Match drops by $> 2.0\%$ relative to the full-VLM baseline (P2 or P3).
3. **Safety Falsification:** Any CUDA Out-of-Memory exception (`torch.cuda.OutOfMemoryError` or CUDA error 2) is raised during P5 pipeline execution.
4. **Classifier Overhead Violation:** Mean CPU pre-classifier latency exceeds $25\text{ ms}$ per page, introducing measurable pipeline stalling.

---

## 5. Non-Interference Declaration

This pre-registration extension strictly supplements the existing research plan without revising historical documents:
- Tag `v3.1-prereg-frozen` (`6670c5a`) remains immutable.
- Tag `v3.2-prereg-revised` (`bbbccfa`) remains immutable.
- Hypotheses $H_{\text{residency}}$, $H_{\text{swap}}$, $H_{\text{amort}}$, $H_{\text{degrade}}$, and $H_{\text{hybrid}}$ retain their verbatim text and evaluation criteria.
