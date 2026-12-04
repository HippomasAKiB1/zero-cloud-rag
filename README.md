# Zero-Cloud RAG: Residency-Aware Multimodal Document QA on 4 GB Edge Devices

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![ACM TALLIP](https://img.shields.io/badge/Manuscript-Under_Review_(ACM_TALLIP)-orange.svg)](https://github.com/HippomasAKiB1/zero-cloud-rag)
[![4GB VRAM](https://img.shields.io/badge/Hardware-GTX_1650_(4GB_VRAM)-red.svg)](results/s0/hardware_fingerprint.json)

Accompanying codebase, pre-registration telemetry, and human-adjudicated Track-2 benchmark for **Zero-Cloud RAG** *(Accompanying ACM TALLIP manuscript is currently under peer review; the camera-ready PDF will be linked upon publication)*.

---

## Abstract

Retrieval-Augmented Generation (RAG) over visually complex, non-Latin, and multi-column documents is critical for civic, legal, and administrative workflows across South Asia. However, state-of-the-art vision-language pipelines mandate 12–16 GB of dedicated VRAM, precluding deployment on commodity edge laptops (e.g., NVIDIA GeForce GTX 1650, 4 GB VRAM, 15 W TDP). We present **Zero-Cloud RAG**, an autonomous, edge-native framework executing grounded QA over scanned Bengali administrative forms (BaFCo) and land records (Khatian) with zero cloud reliance. A phase-aware residency scheduler orchestrates layout-preserving multimodal parsing (`Florence-2-large` + `Tesseract` hybrid) and quantized generation (`Qwen2.5-1.5B`) strictly within 4 GB VRAM, incurring zero out-of-memory (OOM) failures across all hardware benchmarks. On the Track-1 suite, adaptive gating (Policy P5) strictly dominates per-request swapping (Policy P2), cutting end-to-end latency from `7,935.6 ms` to `6,337.5 ms` (and from `9,306.9 ms` under BM25) while amortizing swap overhead to `3.1 ms/page`. We further isolate factual verification onto host CPU memory via a multilingual NLI cross-encoder (Option B, `0.00 MB` GPU VRAM), achieving `100.0%` abstention precision on the Track-1 calibration split ($\tau^* = 0.58$). Crucially, however, expanding evaluation to 300 exhaustively human-adjudicated Track-2 queries reveals a severe out-of-distribution abstention gap: abstention precision drops from `100.0%` to `50.0%` ($F_{0.5}$ dropping from `0.8511` to `0.4327$) when blank administrative templates induce lexical overlap without factual content. Thus, while 4 GB edge hardware is physically sufficient for multimodal RAG, semantic reliability in 1B–2B non-Latin edge models remains bottlenecked by template-induced hallucination and refusal calibration.

---

## System Architecture

![Zero-Cloud RAG Architecture](docs/architecture.png)

---

## Key Features

- **Zero-Cloud 4 GB VRAM Execution (`0` OOMs):** Deterministic four-state model residency finite-state machine (`COLD` $\leftrightarrow$ `WARM_RAM` $\leftrightarrow$ `HOT_VRAM` $\leftrightarrow$ `SLEEPING`) preventing WDDM PCIe paging thrashing on commodity Windows 11 laptops.
- **P5 Adaptive Gating (`6.3s` E2E Latency):** CPU-only morphological layout classifier ($<25\text{ ms}$) dispatches $75\%$ text-dense civic pages to CPU Tesseract ($0\text{ MB}$ VRAM) and complex tabular scans to GPU Florence-2-large, cutting swap overhead from `1,240.0 ms/page` (P2) to `3.1 ms/page` (P5).
- **Option B Zero-VRAM Factual Verifier:** Host-CPU-isolated cross-encoder NLI (`MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`) operating at `0.00 MB` GPU memory cost ($66.7\times$ faster than LLM self-judging), enforcing inline `[DocID]` citation anchoring and calibrated abstention ($\tau^* = 0.58$).
- **BaFCo & Khatian Multilingual Benchmark:** 75 canonical administrative & civic land documents paired with 100 Track-1 development queries and **300 exhaustively human-adjudicated trilingual Track-2 queries** (Bangla, English, Code-Mixed) capturing real-world empty-form unanswerables (`64.0%`).
- **Pre-Registered Empirical Rigor:** Full Git provenance across 16 pre-registration tags (`v3.1-prereg-frozen` through `s6-final`) with machine-generated paper tables (`scripts/generate_paper_tables.py`) traceable directly to frozen JSON artifacts.

---

## Quickstart & Installation

### 1. Environment Setup (Conda + Pip)
```bash
git clone https://github.com/HippomasAKiB1/zero-cloud-rag.git
cd zero-cloud-rag

conda create -n zerocloud python=3.11.9 -y
conda activate zerocloud

# Install core package and optional subsystems (parser, generator, scheduler, dev)
pip install -e ".[s0,scheduler,parser,generator]"
```

*(Note: Ensure [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) with `ben` + `eng` traineddata is installed on `PATH`, and place the quantized `qwen2.5-1.5b-instruct-q4_k_m.gguf` model inside `models/` per `models/README.md`.)*

### 2. Command-Line Interface (CLI)
```bash
# Check hardware status and scheduler telemetry
zerocloud status

# Ingest a scanned administrative document using Policy P5 (Adaptive Gating)
zerocloud ingest data/s2_corpus/bafco_table/bafco_table_01_id1918.jpg --doc-id 1918 --policy P5

# Query the grounded RAG pipeline
zerocloud query "ফরম নং 1737 অনুযায়ী সংশ্লিষ্ট কার্যালয় বা কর্তৃপক্ষের প্রাতিষ্ঠানিক নাম কী?" --policy P5 --top-k 2
```

### 3. FastAPI Residency Scheduler Service
```bash
uvicorn zerocloud.scheduler.api:app --host 127.0.0.1 --port 8000
```

### 4. Gradio Human-Adjudication Workbench
```bash
python -m zerocloud.annotation_tool
```

### 5. Reproduce Evaluations & Paper PDF
```bash
# Run unit test suite (96 tests)
pytest tests/

# Run Sprint 6 evaluation on the 300 human-adjudicated Track-2 queries
python scripts/run_s6_final_eval.py --annotations data/s6_queries/annotated_track2.jsonl

# Regenerate dynamic LaTeX tables and compile the 16-page ACM TALLIP PDF
python scripts/generate_paper_tables.py
python scripts/generate_figures.py
powershell -ExecutionPolicy Bypass -File scripts/compile_paper.ps1
```

---

## Accompanying Manuscript & Citation

The accompanying ACM TALLIP manuscript is currently under peer review and excluded from the public repository prior to publication.

If you use this codebase, benchmark, or empirical findings in your research, please cite:

```bibtex
@article{pyil2026zerocloud,
  author    = {Pyil, Akib Hasan and Hasan, Mahedy},
  title     = {Zero-Cloud {RAG}: Residency-Aware Multimodal Document Question Answering for Resource-Constrained Edge Devices},
  journal   = {ACM Transactions on Asian and Low-Resource Language Information Processing (TALLIP)},
  year      = {2026},
  url       = {https://github.com/HippomasAKiB1/zero-cloud-rag}
}
```

---

## License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.
