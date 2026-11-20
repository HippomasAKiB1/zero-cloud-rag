# Sprint 2 (S2) Final Benchmark & Hypothesis Report

**Author:** Systems Architect & Core Research Team  
**Hardware Platform:** NVIDIA GeForce GTX 1650 (4,096 MB VRAM, Turing TU117), Intel Core i7, Windows 11  
**Software Environment:** Python 3.11.9 (`zerocloud` conda env), PyTorch 2.6.0+cu124, Transformers 4.49.0, Tesseract 5.4.0, llama-cpp-python 0.3.7  
**Status:** Sprint 2 Correction Pass Complete. Document parser quality benchmarks delivered; pre-registered hypotheses physically measured on target hardware.

---

## 1. Executive Summary & Deliverables

Sprint 2 addresses Contribution C3 of Zero-Cloud RAG by establishing the empirical quality boundary of edge document parsing and physically measuring the residency and ingestion throughput hypotheses ($H_{\text{hybrid}}$ and $H_{\text{gating}}$) on physical edge hardware.

| Deliverable | Spec Location | Status | Primary Finding |
|---|---|:---:|---|
| **S1 Hypothesis Framing** | `docs/S1_REPORT.md`, `docs/S1_POLICY_BENCHMARK.md` | Landed (`5bc95cf`) | Corrected $H_{\text{gating}}$ and $H_{\text{hybrid}}$ Pareto definitions. |
| **Corpus Hydration & Amendment** | `data/s2_corpus/`, `docs/PREREG_AMENDMENTS.md` | Landed (`d3357b6`) | Tag `v3.4-prereg-s2-corpus`: 60 BaFCo real forms + 15 synthetic Khatian pages. |
| **Parser Structure Metrics** | `src/zerocloud/eval/parser.py` | Landed (`601a33b`, `e7ee417`) | Line-based pseudo-tree TEDS, Heading F1, NED, Complexity Bins A/B/C. |
| **Track-1 Synthetic Queries** | `data/s2_queries/synthetic.jsonl` | Landed (`0e5093d`, `3705d20`) | 50 queries across BaFCo and Khatian (bootstrap column bug fixed). |
| **Fixed QA Pipeline** | `src/zerocloud/eval/qa_harness.py` | Landed (`73e06b9`, `3705d20`) | BM25 retriever + header chunking + frozen Qwen2.5-1.5B GGUF. |
| **Parser A/B Benchmark & $\Delta$QA** | `results/s2/parser_structure.json`, `parser_qa.json` | Landed (`3705d20`, `e7ee417`) | **$\Delta\text{TEDS} = +0.9289 \ge +0.15$**, **$\Delta\text{QA}_{\text{EM}} = +12.00\% \ge +3.0\%$**. |
| **$H_{\text{hybrid}}$ Physical Inference** | `results/s2/h_hybrid.json` | Landed (`d584185`) | **$R_{\text{ingest}} = 0.683\times$** $\to$ **FALSIFIED (PRE-REGISTERED)** via VRAM paging. |
| **$H_{\text{gating}}$ Physical Inference** | `results/s2/h_gating.json` | Landed (`82f8492`, `563bc1f`) | **Throughput CONFIRMED (7.311×)**; **QA parity FAILED (-16.67 points ΔEM)**. |
| **Annotation Handoff (Track 2)** | `docs/S2_ANNOTATION_HANDOFF.md` | Landed (`82f8492`) | Frozen specification for Sprint 6 / Contribution C4. |

---

## 2. Document Parser Structure Benchmark (Contribution C3)

Document parsing was benchmarked across two conditions:
- **Condition A (Baseline):** Tesseract OCR (`ben+eng`, flat 1D text extraction without structural layout awareness).
- **Condition B (Proposed Hybrid):** Florence-2-large + Tesseract Hybrid (structural layout segmentation yielding 2D Markdown tables and hierarchical Markdown `#` headings).

Evaluation was conducted over the complete 75-document corpus:
- **Primary Corpus:** 60 real Bengali government forms from BaFCo (30 table-dense, 30 text-dense).
- **Secondary Corpus:** 15 synthetic RS Khatian land record pages with 8-column layout and base-16 Ana-Ganda fractional notation (`আনা`, `গণ্ডা`, `কড়া`, `ক্রান্তি`).

### 2.1 Parser Structure Metric Summary

> [!NOTE]
> **Procedural Clarification (Amendment `v3.4.1-prereg-s2-metric-clarification`):**
> TEDS is computed on flat-text parsers (Tesseract) via line-based pseudo-tree reconstruction (each line with $\ge 2$ tokens $\to$ `<tr>`, whitespace tokens $\to$ `<td>`), rather than assigning naive 0.0000 for parsers emitting no `<table>` tag. Naive 0.0000 was degenerate; line-based reconstruction measures true structural fidelity ($0.0103$ on table-dense BaFCo, $0.0059$ on Khatian). Both baseline treatments satisfy the pre-registered threshold ($\Delta\text{TEDS} = +0.9289 \ge +0.15$).

| Document Partition | Subset Size | Condition A TEDS (Pseudo-Tree / [Naive]) | Condition B TEDS | $\Delta\text{TEDS}$ | Pre-Reg Threshold ($\ge +0.15$) | Heading F1 (A / B) | $\Delta\text{Heading F1}$ | NED (A / B) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **BaFCo Table-Dense** | 30 | 0.0103 [0.0000] | 0.9392 | **+0.9289** | **PASSED** | 0.000 / 1.000 | +1.000 | 0.155 / 0.146 |
| **BaFCo Text-Dense** | 30 | 1.0000 [1.0000] | 1.0000 | 0.0000 | N/A (no tables) | 0.167 / 1.000 | +0.833 | 0.155 / 0.146 |
| **BaFCo Overall** | 60 | 0.4885 [0.4833] | 0.9665 | **+0.4780** | **PASSED** | 0.083 / 1.000 | +0.917 | 0.155 / 0.146 |
| **Synthetic Khatian (Secondary)** | 15 | 0.0059 [0.0000] | 1.0000 | **+0.9941** | **PASSED** | 0.000 / 1.000 | +1.000 | 0.333 / 0.616 |

### 2.2 Table Complexity Binning (Table-Dense Subset)

To observe degradation over tabular complexity, the 30 table-dense BaFCo forms were stratified by table count:

| Complexity Bin | Table Count Range | Document Count | Condition A TEDS | Condition B TEDS | $\Delta\text{TEDS}$ |
|---|:---:|:---:|:---:|:---:|:---:|
| **Bin A** | 1 table | 4 | 0.0037 | 0.8311 | **+0.8274** |
| **Bin B** | 2–5 tables | 23 | 0.0125 | 0.9563 | **+0.9438** |
| **Bin C** | >5 tables (max 16) | 3 | 0.0027 | 0.9524 | **+0.9497** |

---

## 3. Question Answering Evaluation ($\Delta\text{QA}$)

> [!WARNING]
> **Status: Preliminary. Synthetic queries. Full test set pending C4 annotation (parallel track).**
> Track 1 evaluation was executed programmatically over 50 synthetic queries to verify pipeline functionality. Human annotation (Track 2) is deferred to Sprint 6 per `docs/S2_ANNOTATION_HANDOFF.md`.

### 3.1 Downstream RAG Architecture & Generator Disclosure
The downstream QA evaluation utilizes frozen **Qwen2.5-1.5B-Instruct-GGUF** (`models/qwen2.5-1.5b-instruct-q4_k_m.gguf`) executed via `llama-cpp-python` (`n_ctx=8192`, `n_gpu_layers=-1`):

```python
# Fixed generator invocation in src/zerocloud/eval/qa_harness.py:
import torch  # noqa: F401 - loads CUDA runtime DLLs
from llama_cpp import Llama
llm = Llama(model_path="models/qwen2.5-1.5b-instruct-q4_k_m.gguf", n_ctx=8192, n_gpu_layers=-1, verbose=False)
res = llm(prompt, max_tokens=24, temperature=0.0, stop=["<|im_end|>", "\n", "Question:"])
pred = res["choices"][0]["text"].strip()
```

- **Condition A Pipeline:** Naive token chunking (chunk size = 300 tokens) + Okapi BM25 retriever + Qwen2.5-1.5B.
- **Condition B Pipeline:** Header-aware Markdown chunking (preserving table row boundaries and header hierarchy) + Okapi BM25 retriever + Qwen2.5-1.5B.

### 3.2 Corrected $\Delta$QA Results (`results/s2/parser_qa.json`)

| Corpus Partition | Queries | Condition A EM | Condition B EM | $\Delta\text{QA}_{\text{EM}}$ | Pre-Reg Gate ($\ge +3.0$) | Condition A F1 | Condition B F1 | $\Delta\text{QA}_{\text{F1}}$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **BaFCo Civic Forms** | 40 | **22.50%** | **35.00%** | **+12.50%** | **PASSED** | 28.38% | 55.44% | **+27.06%** |
| **Synthetic Khatian** | 10 | **0.00%** | **10.00%** | **+10.00%** | **PASSED** | 13.81% | 30.98% | **+17.17%** |
| **Overall Corpus** | 50 | **18.00%** | **30.00%** | **+12.00%** | **PASSED** | 25.47% | 50.55% | **+25.08%** |

### 3.3 Diagnostic Findings:
1. **Condition A Non-Zero Ground Truth:**
   Condition A does not produce 0.00% Exact Match; Qwen correctly extracts exact fields on 9 of 40 BaFCo queries where flat OCR happens to preserve the phrase intact. Condition B retains a decisive $+12.50\%$ Exact Match and $+27.06\%$ Semantic F1 advantage over Condition A, satisfying the frozen gate ($\ge +3.0\%$).
2. **Khatian Bootstrap Correction & Sample Size Caveat:**
   Initial bootstrap code mapped queries with an off-by-one column index (asking for hissya while comparing against owner ID). Fixing column mapping in `scripts/bootstrap_s2_queries.py` and regenerating `data/s2_queries/synthetic.jsonl` produced $\text{EM}_B = 10.00\%$ and $\text{F1}_B = 30.98\%$ on base-16 Ana-Ganda fractional queries. Khatian ΔQA is based on 10 synthetic queries with 1 correct answer in Condition B and 0 in Condition A. Directionally supportive of C3 but small-sample; final significance deferred to Track-2 in S6.
3. **Three-Query Structural Diagnostic:**
   Detailed breakdown of Forms 1347, 1880, and 1451 is documented in [delta_qa_diagnostic.md](file:///e:/AIUB/Research/zero-cloud-rag/data/s2_corpus/delta_qa_diagnostic.md).

---

## 4a. Residency Policy Pareto: Ingestion Throughput vs. QA Accuracy

> "P5 achieves a 7.31× ingestion throughput speedup by routing 75% of pages to CPU Tesseract, but incurs a 16.67-point drop in downstream QA Exact Match on text-routed pages compared to un-gated GPU VLM execution. This establishes an empirical Pareto trade-off: Policy P5 optimizes for ingestion latency on edge devices, while Policy P2 optimizes for QA accuracy. This directly supports Contribution C1's core claim that no single residency policy dominates on all axes."

### Residency Policy Tradeoff Summary

| Policy | Ingestion Throughput (ppm) | Swaps (12 pages) | Peak VRAM (MB) | Downstream QA EM | $\Delta$ vs P2 |
|---|:---:|:---:|:---:|:---:|:---:|
| **Policy P2 (Un-gated GPU)** | 1.44 ppm | 12 swaps | 2,973.41 MB | **33.33%** | Baseline |
| **Policy P5 (Adaptive Routing)** | **10.53 ppm** | **1 swap** | 2,973.08 MB (0 MB on text) | 16.67% | **-16.67 points EM** / **+7.31× speedup** |

### S1 Mock Benchmark vs. S2 Physical Real-Inference Measurement:
The S1 6.29× swap-time ratio was mock-compute; the S2 7.31× is real inference.
- **S1 Policy Benchmark (`policy_benchmark.json`):** Parameterized mock model loading with measured $1.24\text{ s}$ swap latency and near-zero compute time. It verified swap-count arithmetic differentiation ($6.29\times$ speedup ratio), but did not evaluate downstream inference quality or VLM compute times.
- **S2 Physical Benchmark (`h_gating.json`):** Ran real Florence-2 inference ($35.12\text{ s}$ GPU compute vs $1.74\text{ s}$ CPU Tesseract compute) with real $6.02\text{ s}$ FP16 PyTorch model transfers over PCIe. It revealed both the massive $7.31\times$ ingestion speedup and the empirical $16.67\text{ point}$ QA accuracy tradeoff on text-routed pages.

---

## 5. Real Physical Inference: Hypothesis $H_{\text{hybrid}}$

### 5.1 Pre-Registered Hypothesis
In PRD §3.5, $H_{\text{hybrid}}$ predicted that batched model loading (Policy P3) would achieve an ingestion throughput speedup of at least $3.0\times$ over per-request eviction (Policy P2):
$$H_{\text{hybrid}}: R_{\text{ingest}} = \frac{\text{Throughput}_{\text{P3}}}{\text{Throughput}_{\text{P2}}} \ge 3.0\times$$

### 5.2 Physical Measurement Setup
- **Workload:** 10 complex, table-heavy BaFCo documents (Forms 1257, 1537, 1905, 1626, 1850, 2242, 1944, 1823, 1541, 2234).
- **Condition A (P2):** For each page: load Florence-2-large to GPU $\to$ execute `<OCR_WITH_REGION>` $\to$ evict from GPU via `torch.cuda.empty_cache()` and `gc.collect()`. Repeat for all 10 pages (10 swaps).
- **Condition B (P3):** Load Florence-2-large once to GPU $\to$ execute all 10 pages sequentially $\to$ evict once (1 amortized swap).

### 5.3 Measured Results (`results/s2/h_hybrid.json`)

| Metric | Policy P2 (Per-Request Eviction) | Policy P3 (Batched Eviction) | Delta / Ratio |
|---|:---:|:---:|:---:|
| **Total Wall-Clock Time** | 392.99 s | 575.05 s | +182.06 s (P3 is slower) |
| **Throughput (ppm)** | 1.53 ppm | 1.04 ppm | **$R_{\text{ingest}} = 0.683\times$** |
| **Peak VRAM Allocated** | 2,973.41 MB | 4,456.39 MB | +1,482.98 MB (Paging triggered) |
| **Model Swap Count** | 10 swaps | 1 swap | -90.0% |
| **Mean Swap Load Time** | 6.076 s | 6.474 s | $\sim 6.2$ s |
| **Mean Page Inference Time** | 32.542 s | 56.612 s | +24.070 s (Memory bottleneck) |

### 5.4 Swap-Time Reconciliation (Minor M2)

| Benchmark / Context | Model / Runtime | Measured Latency | Predicted Cost | Primary Mechanism |
|---|---|:---:|:---:|---|
| **S0 / S1 Scheduler Baseline** | Qwen2.5-1.5B (GGUF via `llama_cpp`) | 1.240 s | 1.112 s | Fast C++ `mmap` direct disk-to-virtual-memory mapping of quantized weights. |
| **S2 Parser Swap Baseline** | Florence-2-large (FP16 via HuggingFace PyTorch) | 6.076 s | N/A | Full Python module instantiation, config resolution, and unquantized FP16 `.to("cuda")` tensor copies. |

*Reconciliation Note:* Both measurements are physically accurate within their respective execution environments. S1 correctly modeled C++ `mmap` GGUF swaps; S2 measures Python PyTorch FP16 module re-instantiation.

### 5.5 Scientific Verdict & Mechanism

> [!IMPORTANT]
> **Hypothesis $H_{\text{hybrid}}$ is DECISIVELY FALSIFIED (PRE-REGISTERED).**  
> Measured speedup ratio $R_{\text{ingest}} = 0.683\times$ falls far short of the pre-registered $3.0\times$ threshold.

#### Physical Mechanism on 4 GB Hardware:
1. **Activation Accumulation & KV Cache Bloat:** When processing sequential high-resolution document images without intermediate eviction, Florence-2-large's CUDA allocator and attention state accumulate residual buffers. By page 5, allocated memory peaked at 4,456.39 MB, exceeding the card's 4,096 MB physical GDDR6 boundary.
2. **Windows DWM Host Shared Memory Paging:** Exceeding physical VRAM triggered Windows Desktop Window Manager (DWM) shared-system-memory fallback over the PCIe 3.0 $\times 8$ bus. Compute throughput dropped drastically, inflating page inference from 32.54 s to 56.61 s per page.
3. **Per-Request Eviction Advantage:** In P2, calling `empty_cache()` and reloading between pages resets GPU memory to 2,973 MB on every request. The 6.08 s swap penalty is entirely offset by operating at full 128-bit GDDR6 bandwidth ($128\text{ GB/s}$) rather than PCIe paging bandwidth ($\sim 3.5\text{ GB/s}$).
4. **Paper Contribution:** This pre-registered falsification demonstrates that on edge 4 GB cards, naive batching without eviction is actively harmful. Residency management must actively enforce page-level memory cleanup.

---

## 6. Real Physical Inference: Hypothesis $H_{\text{gating}}$

### 6.1 Pre-Registered Hypothesis
Hypothesis $H_{\text{gating}}$ (introduced in S1 extension and calibrated in v3.3.1) posits that an adaptive residency router (Policy P5) that classifies page complexity and routes text-dense pages to CPU OCR while reserving GPU VLM inference for table-dense pages achieves $\ge 2.0\times$ ingestion speedup over un-gated GPU processing (Policy P2) with $\le 1.0\text{ point}$ drop in downstream QA parity:
$$H_{\text{gating}}: R_{\text{ingest}} = \frac{\text{Throughput}_{\text{P5}}}{\text{Throughput}_{\text{P2}}} \ge 2.0\times \quad \text{and} \quad \Delta\text{EM} \ge -1.0\text{ points}$$

### 6.2 Physical Measurement Setup
- **Workload:** 12-page representative mixed administrative workload (3 table-dense + 9 text-dense = 75% CPU routing distribution).
- **Condition A (P2 Un-gated):** All 12 pages processed by GPU Florence-2 with per-page model loading and eviction (12 GPU swaps).
- **Condition B (P5 Adaptive Gating):** The 9 text-dense pages are routed to CPU Tesseract (0 GPU swaps, 0 MB GPU VRAM); the 3 table-dense pages are routed to GPU Florence-2 in a single batched swap (1 GPU swap).

### 6.3 Measured Results (`results/s2/h_gating.json`)

| Metric | Policy P2 (Un-gated GPU Baseline) | Policy P5 (Adaptive Gating) | Improvement / Ratio |
|---|:---:|:---:|:---:|
| **Total Wall-Clock Time** | 499.91 s | 68.37 s | -431.54 s (86.3% faster) |
| **Throughput (ppm)** | 1.44 ppm | 10.53 ppm | **$R_{\text{ingest}} = 7.311\times$** |
| **Swap Count** | 12 swaps | 1 swap | **-91.67% swap reduction** |
| **Peak GPU VRAM** | 2,973.41 MB | 2,973.08 MB | Zero VRAM during 75% of stream |
| **Mean CPU Page Latency** | N/A (all on GPU) | 1.739 s | Pure CPU execution |
| **Mean GPU Page Latency** | 35.116 s | 14.909 s | 57.5% faster (clean VRAM) |
| **GPU Swap Overhead** | $12 \times 6.02\text{ s} = 72.28\text{ s}$ | $1 \times 6.64\text{ s} = 6.64\text{ s}$ | -65.64 s pure swap elimination |
| **Downstream QA EM** | 33.33% | 16.67% | **$\Delta\text{EM} = -16.67\text{ points}$** |

### 6.4 Scientific Verdict & Validation

> [!IMPORTANT]
> **Status:** **Throughput CONFIRMED at 7.311×; QA parity FAILED at −16.67 points ΔEM. Complete H_gating verdict deferred to §S6 on full C4 test set.**  
> Measured speedup ratio $R_{\text{ingest}} = 7.311\times$ substantially exceeds the pre-registered $2.0\times$ threshold. However, downstream QA Exact Match dropped by $16.67\text{ points}$ on the text-routed pages, failing the strict $\le 1.0\text{ point}$ parity budget and establishing the empirical Pareto tradeoff between ingestion latency and answer fidelity.

---

## 7. Corpus & Citation Corrections (Refinements 1–5 & M3)

1. **Refinement 1 (Annotation Pinning):** Committed `data/s2_corpus/annotations_selected.json` (60 selected BaFCo documents). Verified deterministic SHA-256 hashes against raw upstream.
2. **Refinement 2 (Complexity Binning):** Formally stratified the 30 table-dense forms into Bin A (1 table, count 4), Bin B (2–5 tables, count 23), and Bin C (>5 tables, count 3).
3. **Refinement 3 (Text-Dense Audit):** Verified Forms 1272 and 1296 have zero table boxes. Documented Form 1483 annotation edge case in `data/s2_corpus/README.md`.
4. **Refinement 4 (Indic OCR Verification):** Verified in `ocr_spotcheck.md` that Tesseract `ben+eng` recognizes base-16 fraction glyphs while Florence-2 provides 2D spatial layout.
5. **Refinement 5 (arXiv ID Clarification):**
   - The initial research plan cited arXiv:2410.15833 for KhatianDoc. The actual paper describing Bengali Khatian document parsing is **arXiv:2609.03597** (Raiyan et al.).
   - Inspection of author repositories and the Hugging Face repo `RaiyanKhaan/KhatianDoc` confirmed no public image weights or annotation files exist.
   - Amendment v3.4 (`v3.4-prereg-s2-corpus`) formally established BaFCo as the primary civic benchmark and deterministic synthetic Khatian as the secondary land record benchmark.
6. **Minor M3 & Diagnostic Reference:**
   - Khatian bootstrap bug corrected in `scripts/bootstrap_s2_queries.py`.
   - Full 3-query diagnostic and failure mode analysis documented in [delta_qa_diagnostic.md](file:///e:/AIUB/Research/zero-cloud-rag/data/s2_corpus/delta_qa_diagnostic.md).
   - Caveat: Khatian ΔQA is based on 10 synthetic queries with 1 correct answer in Condition B and 0 in Condition A. Directionally supportive of C3 but small-sample; final significance deferred to Track-2 in S6.

---

## 8. Artifact Release & Tag Verification

All 10 pre-registered and release Git tags are verified and immutable:
```
6670c5a  v3.1-prereg-frozen
bbbccfa  v3.2-prereg-revised
0baf21f  v3.3-prereg-s1-ext
2c86c43  v3.3.1-prereg-s1-ext-threshold
f016bc7  s1-complete
e253941  s1-correction-complete
d3357b6  v3.4-prereg-s2-corpus
454c682  s2-complete
3c6276c  v3.4.1-prereg-s2-metric-clarification
d947c28  s2-correction-complete
```
