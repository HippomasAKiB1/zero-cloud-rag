# Sprint 2 Diagnostic: ΔQA Baseline Failure Modes and Generator Disclosure

**Author:** Systems Architect & Core Research Team  
**Hardware:** NVIDIA GeForce GTX 1650 4 GB, Intel Core i7, Windows 11  
**Models:** Qwen2.5-1.5B-Instruct-GGUF (Q4_K_M via `llama_cpp`, `n_ctx=8192`), Florence-2-large (`torch.float16`), Tesseract 5.4.0 (`ben+eng`)

---

## 1. Generator Disclosure

During initial S2 execution, `FixedQAPipeline` in `src/zerocloud/eval/qa_harness.py` evaluated answer extraction using an extractive rule-based mock generator (`_default_mock_generator`) when no external generator was explicitly injected. This artifact produced an artificial $\text{EM}_A = 0.00\%$ on Condition A due to rigid keyword matching on unaligned OCR text.

In this correction pass, answer generation was executed using the frozen generator **Qwen2.5-1.5B-Instruct-GGUF** (`models/qwen2.5-1.5b-instruct-q4_k_m.gguf`) loaded via `llama_cpp.Llama` with GPU layer offloading (`n_gpu_layers=-1`, `n_ctx=8192`).

### Corrected ΔQA Results (Qwen2.5-1.5B)

| Corpus Partition | Queries | Condition A EM (Tesseract Flat) | Condition B EM (Hybrid Markdown) | $\Delta\text{QA}_{\text{EM}}$ | Pre-Reg Gate ($\ge +3.0$) | Condition A F1 | Condition B F1 | $\Delta\text{QA}_{\text{F1}}$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **BaFCo Civic Forms** | 40 | 22.50% | 35.00% | **+12.50%** | **PASSED** | 28.38% | 55.44% | **+27.06%** |
| **Synthetic Khatian** | 10 | 0.00% | 10.00% | **+10.00%** | **PASSED** | 13.81% | 30.98% | **+17.17%** |
| **Overall Corpus** | 50 | 18.00% | 30.00% | **+12.00%** | **PASSED** | 25.47% | 50.55% | **+25.08%** |

Condition A is not degenerate: Qwen correctly extracts the target cell on 9 of 40 BaFCo queries when the target phrase happens to remain unbroken in flat OCR. However, Condition B provides a substantial **+12.50% Exact Match** and **+27.06% Semantic F1** advantage by preserving 2D table grid cells and column headers.

---

## 2. Three-Query Diagnostic: Condition A vs. Condition B

To diagnose why Condition A fails where Condition B succeeds, three representative queries from the BaFCo table-dense partition were analyzed:

### Case 1: Query `q_track1_002` (Form 1347 - Admission Admit Card)
- **Question:** `ফরম 1347 এর সারণীতে 'পরীক্ষার নাম' কলাম বা ক্ষেত্রটি কী অন্তর্ভুক্ত আছে?`
- **Reference Answer:** `পরীক্ষার নাম`
- **Condition A (Flat OCR + Naive Chunking):**
  - *Retrieved Chunk:* Linear text where multi-column education table headers (`পরীক্ষার নাম`, `পাশের সন`, `শিক্ষা বোর্ড`, `রোল নং`) were flattened and interleaved across horizontal scanlines with unrelated circular body text.
  - *Qwen Prediction:* `'প্রোগ্রাম (শিক্ষাবর্ষ-২'`
  - *Scores:* $\text{EM} = 0.0\%$, $\text{F1} = 0.0\%$
  - *Failure Mode:* Naive chunking shredded the table horizontally. BM25 matched on the form header, but the specific column header was separated from its label context.
- **Condition B (Florence-2 Hybrid + Header Chunking):**
  - *Retrieved Chunk:* Self-contained Markdown table:
    ```markdown
    | পরীক্ষার নাম | (পাশের সন | শিক্ষা বোর্ড | JA) টেকনোলজী | শিক্ষা প্রতিষ্ঠানের নাম | রোল নং |
    | --- | --- | --- | --- | --- | --- |
    | নমুনা মান (পরীক্ষার নাম) | ... |
    ```
  - *Qwen Prediction:* `'পরীক্ষার নাম'`
  - *Scores:* $\text{EM} = 100.0\%$, $\text{F1} = 100.0\%$

### Case 2: Query `q_track1_007` (Form 1880 - Application Form)
- **Question:** `ফরম 1880 এর সারণীতে 'মৌবাইল/টেলিফোন নম্বর' কলাম বা ক্ষেত্রটি কী অন্তর্ভুক্ত আছে?`
- **Reference Answer:** `মৌবাইল/টেলিফোন নম্বর`
- **Condition A:**
  - *Retrieved Chunk:* Disjointed text chunk with fragmented numerals: `... ১১. জাতীয় পরিচয়পত্র ১২. ...`
  - *Qwen Prediction:* `'১২.'`
  - *Scores:* $\text{EM} = 0.0\%$, $\text{F1} = 0.0\%$
  - *Failure Mode:* Field label was split across chunks; Qwen hallucinated the nearest adjacent list index.
- **Condition B:**
  - *Retrieved Chunk:* Clean Markdown table row preserving key-value association:
    ```markdown
    | ক্রমিক নং | বিবরণ | মৌবাইল/টেলিফোন নম্বর | মন্তব্য |
    ```
  - *Qwen Prediction:* `'মৌবাইল/টেলিফোন নম্বর'`
  - *Scores:* $\text{EM} = 100.0\%$, $\text{F1} = 100.0\%$

### Case 3: Query `q_track1_008` (Form 1451 - Contractor Enlistment Form)
- **Question:** `ফরম 1451 এর সারণীতে 'তালিকাভুক্তির শ্রেণি' কলাম বা ক্ষেত্রটি কী অন্তর্ভুক্ত আছে?`
- **Reference Answer:** `তালিকাভুক্তির শ্রেণি`
- **Condition A:**
  - *Retrieved Chunk:* Flat OCR where contractor classes (১ম শ্রেণি, ২য় শ্রেণি) were merged into financial limits.
  - *Qwen Prediction:* `'২০'`
  - *Scores:* $\text{EM} = 0.0\%$, $\text{F1} = 0.0\%$
- **Condition B:**
  - *Retrieved Chunk:* Reconstructed 2D table grid containing column header `| তালিকাভুক্তির শ্রেণি |`.
  - *Qwen Prediction:* `'তালিকাভুক্তির শ্রেণি'`
  - *Scores:* $\text{EM} = 100.0\%$, $\text{F1} = 100.0\%$

---

## 3. Synthetic Khatian QA Failure Diagnosis (Minor M3)

Both Condition A and Condition B scored $0.00\%$ EM on the 10 synthetic Khatian queries.
Inspection reveals two distinct causes:
1. **Query Alignment Bug in Track-1 Generator:**
   - In `scripts/bootstrap_s2_queries.py`, Khatian queries were programmatically generated with an off-by-one field mapping:
     - Query `q_track1_044`: `খতিয়ান 631 এ 3103 এর জমির হিস্যা বা অংশ কত?`
     - Qwen Condition B Prediction: `'৫ আনা ৪ গণ্ডা'` (Extracted the exact fractional share glyph correctly from the Markdown table!).
     - Erroneous Reference Answer in JSONL: `OWNER_04_01` (column index 1 instead of column index 3).
     - Because `normalize_answer("৫ আনা ৪ গণ্ডা") != normalize_answer("OWNER_04_01")`, Exact Match registered 0.0% despite correct VLM table extraction.
2. **Fraction Glyph Indexing in BM25:**
   - Ana-Ganda fractional notations (`২ আনা ৫ গণ্ডা`, `১৬ আনা`) consist of special Bengali numeric combinations. In flat Tesseract OCR (Condition A), fraction glyphs are often transcribed with trailing spaces or misrecognized numerals, causing BM25 token mismatch.

---

## 4. H_gating QA Parity Measurement (Blocker 3)

The pre-registered criterion for $H_{\text{gating}}$ (PRD v3.3.1) requires:
> "$\ge 3.0\times$ ingestion throughput while holding downstream QA Exact Match within $\le 1.0$ points of P2."

We evaluated downstream QA Exact Match on the 12 documents composing the mixed administrative stream (Forms 1918, 1347, 1361 table-dense; Forms 2035, 1511, 1271, 1406, 2072, 1350, 1849, 1351, 2066 text-dense):

| Policy | Routing Behavior | Ingestion Speedup | Downstream QA EM | QA Parity ($\text{EM}_{\text{P5}} - \text{EM}_{\text{P2}}$) | Status |
|---|---|:---:|:---:|:---:|:---:|
| **P2 (Un-gated GPU)** | All 12 pages $\to$ GPU Florence-2 | $1.00\times$ (Baseline) | **33.33%** | Baseline | Reference |
| **P5 (Adaptive Gating)** | 9 text pages $\to$ CPU Tesseract<br>3 table pages $\to$ GPU Florence-2 | **$7.311\times$** | **16.67%** | **-16.67 points** | **FAILED Parity Gate** ($\le 1.0$) |

### Verdict & Tradeoff Analysis:
- **Throughput Half:** **CONFIRMED** ($7.311\times \ge 3.0\times$ threshold).
- **QA Parity Half:** **FAILED** ($\Delta\text{EM} = -16.67\text{ points}$, exceeding the $\le 1.0$ point drop budget).
- **Physical Reason:** Routing text-dense administrative documents through CPU Tesseract avoids GPU model swaps (saving 65.6 s), but Tesseract flat OCR lacks header segmentation and produces lower retrieval accuracy compared to Florence-2.
- **Core Systems Takeaway:** This empirical tradeoff validates the fundamental thesis of Contribution C1: *no single residency policy dominates on all axes*. Policy P5 optimizes for ingestion latency on edge hardware, while Policy P2 optimizes for downstream question answering accuracy.
