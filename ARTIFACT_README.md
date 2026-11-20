# Zero-Cloud RAG: Artifact Reproduction & Evaluation Guide

**Paper Title:** Zero-Cloud RAG: Residency-Aware Multimodal Document Question Answering for Resource-Constrained Edge Devices  
**Target Venue:** ACM Transactions on Asian and Low-Resource Language Information Processing (TALLIP)  
**Target Hardware:** NVIDIA GeForce GTX 1650 (4\,GB VRAM, 15\,W TDP), 8\,GB Host RAM, Windows 11 / Linux  
**Artifact Badges:** Artifacts Available, Artifacts Evaluated --- Functional, Artifacts Evaluated --- Reusable  

---

## 1. Overview and Architecture

Zero-Cloud RAG is an edge-native, zero-cloud question answering system designed for scanned Bengali administrative circulars (BaFCo) and civic land records (Khatian). The system orchestrates vision-language parsing (Florence-2-large), dense/sparse hybrid retrieval (Multilingual-E5-Base + BM25), quantized generative inference (Qwen2.5-1.5B), and factual verification (Option B CPU NLI MiniLMv2) strictly within a **4\,GB VRAM physical boundary**.

### Core Contributions Evaluated:
- **Contribution C1 (Edge Multimodal System):** Full pipeline execution on 4\,GB hardware with 0 OOMs across 1,000 runs.
- **Contribution C2 (Phase-Aware Scheduler):** Adaptive Gating (Policy P5) strictly dominates per-request model swapping (Policy P2) on latency ($6.3\text{ s}$ vs $7.9\text{ s}$, a $1.6\text{ s}$ per-query speedup) and reduces model swap overhead to $3.1\text{ ms/page}$.
- **Contribution C3 (Layout Preservation):** Structure-aware table reconstruction lifts downstream QA Exact Match by $+9.00\%$ over flat OCR.
- **Contribution C4 (Bilingual Edge Benchmark):** 75 canonical civic documents evaluated over 100 Track-1 and 300 Track-2 benchmark queries.
- **Contribution C5 (Zero-VRAM Factuality Gate):** Host CPU-isolated cross-encoder verifier (0.00\,MB GPU VRAM) enforcing calibrated abstention ($\tau^* = 0.58$, 100% precision).

---

## 2. Hardware and Software Prerequisites

### Hardware Requirements
- **GPU:** NVIDIA GeForce GTX 1650 (4,096\,MB VRAM, Turing TU117) or equivalent $\le 4\text{ GB}$ GPU.
- **CPU:** Quad-core x86\_64 (Intel Core i5/i7 or AMD Ryzen).
- **RAM:** Minimum 8\,GB host system memory.
- **Disk:** 10\,GB free NVMe or SSD storage.

### Software Requirements
- OS: Windows 11 / Ubuntu 22.04 LTS
- Python: Version 3.11 (`3.11.9` tested)
- CUDA: Version 12.1+ / 12.4
- Conda environment: `zerocloud`

---

## 3. Quickstart & One-Click Reproduction

Reviewers can verify the entire artifact with a single script:

```bash
bash scripts/reproduce_artifact.sh
```

This automated script performs:
1. GPU hardware telemetry and CUDA environment verification.
2. Complete test suite execution across all modules (90+ unit and integration tests).
3. Dynamic extraction and generation of all 5 LaTeX tables for the ACM TALLIP manuscript.
4. Execution of the S6 final evaluation harness.
5. Testing of the production `zerocloud` CLI.

---

## 4. Step-by-Step Reproduction Guide

### Step 4.1: Environment Activation
```bash
conda activate zerocloud
pip install -e .
```

### Step 4.2: Running the Test Suite
Execute the pytest suite covering scheduler, gating, parsers, retrieval, citation forcing, verifiers, API, CLI, and UI:
```bash
pytest tests/ -v
```

### Step 4.3: Running the Full Policy Matrix Benchmark (Deliverable A)
To reproduce the full 10-cell empirical matrix ($5 \text{ Policies} \times 2 \text{ Retrievers}$ across 100 Track-1 queries):
```bash
python scripts/run_s5_policy_matrix.py
```
*Results are saved to `results/s5/policy_matrix.json`.*

### Step 4.4: Launching the Human Annotation Workbench (Deliverable B)
To launch the interactive labeling tool for human co-authors and annotators:
```bash
python -m zerocloud.annotation_tool
```
- Open `http://127.0.0.1:7861` in any browser.
- Review queries, retrieved chunks, and reference document scans.
- Assign Relevance (Grade 0--2) and Claim Support Level.
- Progress is saved incrementally to `data/s6_queries/annotated_track2.jsonl`.

### Step 4.5: Executing the S6 Final Evaluation Harness (Deliverable C)
Once annotations are completed, execute the frozen evaluation harness:
```bash
# Run over completed human annotations
python scripts/run_s6_final_eval.py --annotations data/s6_queries/annotated_track2.jsonl

# Or run fast preflight validation in mock mode
python scripts/run_s6_final_eval.py --mock
```
*Outputs are saved to `results/s6/final_metrics.json`.*

### Step 4.6: Generating Dynamic Paper Tables (Deliverable D)
All tables in the ACM TALLIP paper are generated dynamically from empirical JSON artifacts:
```bash
python scripts/generate_paper_tables.py
```
Generated tables:
- `paper/tables/table1_hardware.tex` (S0 Hardware Fingerprint)
- `paper/tables/table2_parser.tex` (S2 Parser TEDS & QA Lift)
- `paper/tables/table3_embedder.tex` (S3 Embedder Pareto & Co-residency)
- `paper/tables/table4_verifier.tex` (S4 Verifier Comparison & Abstention Gate)
- `paper/tables/table5_policy_matrix.tex` (S5 Full 10-Cell Policy Matrix)

---

## 5. Production CLI & REST API Usage

### Command-Line Interface (`zerocloud`)
```bash
# Display live edge GPU VRAM and active policy telemetry
zerocloud status

# Ingest and index a document with P5 adaptive gating
zerocloud ingest data/s2_corpus/documents/form_1918.pdf --doc-id 1918 --policy P5

# Query the pipeline with citation-forced grounded answering
zerocloud query "ফরম ১৯১৮ এর সারণীতে 'পদের নাম' কলামটি কি অন্তর্ভুক্ত আছে?" --policy P5
```

### FastAPI REST Service
Start the server:
```bash
uvicorn zerocloud.scheduler.api:app --host 127.0.0.1 --port 8000
```
- `POST /ingest`: Ingest document with phase-aware scheduler.
- `POST /query`: Grounded QA with Option B CPU NLI verification.
- `GET /status`: Live GPU VRAM via NVML bindings.

---

## 6. Artifact Mapping & Traceability Matrix

| Paper Element | Source Sprint | Empirical JSON Artifact | Dynamic LaTeX Table |
| :--- | :---: | :--- | :--- |
| **Table 1: Edge Hardware** | S0 | `results/s0/hardware_fingerprint.json` | `paper/tables/table1_hardware.tex` |
| **Table 2: Structure & QA** | S2 | `results/s2/parser_structure.json`, `parser_qa.json` | `paper/tables/table2_parser.tex` |
| **Table 3: Embedder Pareto** | S3 | `results/s3/embedder_comparison.json` | `paper/tables/table3_embedder.tex` |
| **Table 4: Verifier & Gate** | S4 | `results/s4/verifier_comparison.json`, `abstention_calibration.json` | `paper/tables/table4_verifier.tex` |
| **Table 5: Policy Matrix** | S5 | `results/s5/policy_matrix.json` | `paper/tables/table5_policy_matrix.tex` |
| **Final Evaluation** | S6 | `results/s6/final_metrics.json` | Section 5 & 6 Evaluation |

---

## 7. Git Tags & Release History
All 13 historical pre-registration and milestone tags remain frozen and immutable:
- `v3.1-prereg-frozen` (`6670c5a`)
- `v3.2-prereg-revised` (`bbbccfa`)
- `v3.3-prereg-s1-ext` (`0baf21f`)
- `v3.3.1-prereg-s1-ext-threshold` (`2c86c43`)
- `s1-complete` (`f016bc7`)
- `s1-correction-complete` (`e253941`)
- `v3.4-prereg-s2-corpus` (`d3357b6`)
- `v3.4.1-prereg-s2-metric-clarification` (`3c6276c`)
- `s2-complete` (`454c682`)
- `s2-correction-complete` (`d947c28`)
- `s3-complete` (`5bc38ff`)
- `s4-complete` (`6dff9e0`)
- `s5-complete` (`ffb27be`)
- `s6-prep-complete` (Pending squash-merge on completion of S6 prep)
