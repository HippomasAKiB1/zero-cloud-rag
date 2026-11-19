# S0 Execution Guide: Physical Benchmarking on NVIDIA GTX 1650

This runbook guides you through executing **Sprint 0 (S0) — Instrumentation and Reproducibility Skeleton** on the physical edge laptop (NVIDIA GeForce GTX 1650, 4 GB VRAM, 8 GB RAM, Windows 11).

Executing S0 produces empirical hardware fingerprints and execution metrics that replace every `[ESTIMATED]` and `[CLAIMED]` placeholder in the pre-registration PRD (`docs/prereg_v3.1.md`) with definitive `[MEASURED]` data.

---

## Pre-run reminders (do these first)

1. **Verify Appendix A DOIs.** Open every DOI in `docs/prereg_v3.1.md` Appendix A in a browser. For each row, confirm the paper exists with the claimed authors, venue, year, and headline number. If any DOI does not resolve, strike it through in Appendix A with a note "(removed before S2 — did not resolve as of 2026-11-XX)". This is a hard prerequisite for S2 and can be done in parallel with S0 execution.

2. **Freeze the 30-document list (§5.2.1).** Before S1 begins, the user must select and record the 30 complementary documents (Portals A/B/C) in a `docs/s0_document_list.md` file, with URL and SHA-256 per document. That list is part of the freeze for §5.2.1 and cannot be changed after annotation starts.

---

## Step 1: Python Environment & Hardware Prerequisites

### 1.0 Using conda instead of venv (optional)
To establish the frozen Python 3.11.9 runtime using Conda:
```powershell
conda create -n zerocloud python=3.11.9 -y
conda run -n zerocloud python -m pip install --upgrade pip setuptools wheel
conda run -n zerocloud python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
conda run -n zerocloud python -m pip install -e ".[s0,parser,generator]"
conda run -n zerocloud python -c "import torch; print(torch.cuda.is_available())"
```

### 1.1 Verify GPU and Driver
Open PowerShell and verify NVIDIA drivers and NVML availability:
```powershell
nvidia-smi
```
Expected output:
- Product: `NVIDIA GeForce GTX 1650` (or `NVIDIA GeForce GTX 1650 with Max-Q Design`)
- Memory: `4096 MiB`
- Driver Version: `552.22` or newer (CUDA 12.x compatible)

### 1.2 Install the Package in Editable Mode with All Extras
From the repository root `e:\AIUB\Research\zero-cloud-rag`:

**Using Conda (Recommended):**
```powershell
conda run -n zerocloud python -m pip install -e ".[s0,parser,generator]"
```

**Using Standard venv (if conda is not available):**
```powershell
# Upgrade pip and build tools
python -m pip install --upgrade pip setuptools wheel

# Install zerocloud with s0, parser, and generator dependencies
python -m pip install -e ".[s0,parser,generator]"
```

### 1.3 Preflight Dependency Check
Verify that all core, parser, and telemetry libraries import cleanly without errors:
```powershell
python -c "import pynvml, psutil, gguf, pydantic, transformers, timm, einops, pytesseract, pypdfium2, PIL; print('all deps OK')"
```

---

## Step 2: Download Model Artifacts & Place Test PDF

### 2.1 Florence-2-large Multimodal Vision-Language Model
Florence-2-large (`microsoft/Florence-2-large`, 0.77B parameters) serves as the primary multimodal document parser. It is loaded in FP16 on CUDA to perform vision layout analysis, table boundary detection, and localized region proposals:

```powershell
# Cache Florence-2-large weights and processor into local Hugging Face cache (~1.5 GB)
python -c "from transformers import AutoProcessor, AutoModelForCausalLM; AutoProcessor.from_pretrained('microsoft/Florence-2-large', trust_remote_code=True); AutoModelForCausalLM.from_pretrained('microsoft/Florence-2-large', trust_remote_code=True); print('Florence-2 weights cached!')"
```

### 2.1b Tesseract OCR (Bengali + English Hybrid Text Extractor)
To guarantee high-precision OCR on complex Bengali script conjuncts (*juktakkhor*) and administrative forms, Zero-Cloud RAG employs a hybrid vision-language pipeline: Florence-2 detects bounding box regions on GPU, and Tesseract transcribes text inside those regions on CPU.

1. **Verify Tesseract Binary:**
   Ensure Tesseract 5.x is available at `%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe` or `C:\Program Files\Tesseract-OCR\tesseract.exe`, or on your system `PATH`:
   ```powershell
   tesseract --version
   ```

2. **Bengali Language Pack (`ben.traineddata`):**
   Ensure `ben.traineddata` is located in your `tessdata` directory (e.g. `%LOCALAPPDATA%\Programs\Tesseract-OCR\tessdata\ben.traineddata`).

3. **Verify OCR via Python:**
   ```powershell
   python -c "import pytesseract, pypdfium2; print('Tesseract and pypdfium2 ready')"
   ```

### 2.2 Qwen2.5-1.5B-Instruct GGUF (Q4_K_M)
Download the quantized Qwen2.5-1.5B-Instruct GGUF model into the `models/` directory (per PRD v3.1 §4.3 and `models/README.md`):
- **Repository:** `Qwen/Qwen2.5-1.5B-Instruct-GGUF`
- **File:** `qwen2.5-1.5b-instruct-q4_k_m.gguf`
- **Direct Hugging Face URL:** `https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf`

```powershell
# Create models directory
mkdir -Force models

# Download via curl (Windows native)
curl.exe -L -o "models/qwen2.5-1.5b-instruct-q4_k_m.gguf" "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
```

### 2.3 Place the 10-Page Test PDF (BaFCo Sample or Synthetic Fallback)
The test PDF represents Bangladeshi Government Forms and Gazettes (PRD v3.1 §5.1):
```powershell
# Option A: Generate synthetic 10-page benchmark document (instant, zero network)
python scripts/make_synthetic_pdf.py --output data/s0_corpus/s0_test_10pp.pdf --pages 10

# Option B: Hydrate from BaFCo shards (select a representative 10-page government document)
# See data/s0_corpus/README.md for instructions.
```

Verify the file exists:
```powershell
Get-Item data/s0_corpus/s0_test_10pp.pdf
```

---

## Step 3: Run the Test Suite

Execute the unit tests to verify NVML sampling, VRAM guard logic, and citation validation schema:

```powershell
python -m pytest tests/ -v
```

All 9 tests should pass:
- `test_sampler_reproducibility` (from `tests/test_harness_reproducibility.py`)
- `test_missing_gguf_layer_count_fallback` (from `tests/test_vram_guard.py`)
- `test_vram_guard_dispatch_hot_vram` (from `tests/test_vram_guard.py`)
- `test_vram_guard_dispatch_partial_offload` (from `tests/test_vram_guard.py`)
- `test_vram_guard_dispatch_cpu_fallback` (from `tests/test_vram_guard.py`)
- `test_measure_dwm_headroom` (from `tests/test_vram_guard.py`)
- `test_unanchored_citation_triggers_forced_abstention` (from `tests/test_safety_guard.py`)
- `test_empty_citations_triggers_forced_abstention` (from `tests/test_safety_guard.py`)
- `test_valid_anchored_citation_passes` (from `tests/test_safety_guard.py`)

---

## Step 4: Run Hardware & Software Fingerprint

Generate the cryptographic machine fingerprint:

```powershell
python -m zerocloud.bench.fingerprint --output results/s0/hardware_fingerprint.json
```

Output:
- Prints CPU, RAM, GPU, Driver, and NVML metrics.
- Computes SHA-256 fingerprint hash for pre-registration locking.
- Saves structured record to `results/s0/hardware_fingerprint.json`.

---

## Step 4.5 — Run preflight check (MANDATORY)

Before starting the calibration, verify every dependency:

```powershell
conda run -n zerocloud python scripts/preflight_check.py
```

Expected output: `"ALL PREFLIGHT CHECKS PASSED — ready for S0"`

If any check fails, follow the printed remediation and do NOT proceed to Step 5.

---

## Step 5: Execute S0 Calibration Harness

Run the full automated multi-scenario calibration suite:

```powershell
python -m zerocloud.bench.calibrate --config configs/s0_calibration.yaml
```

### What Happens During Calibration:
1. **Idle Baseline (30s):** Samples Windows 11 Desktop Window Manager (DWM) baseline at 10 Hz to determine real dynamic headroom.
2. **Florence-2-large Hybrid Parsing:** Warms up for 2 cycles, then measures 3 iterations over `s0_test_10pp.pdf` (Florence-2 on GPU + Tesseract on CPU).
3. **Thermal Cooldown (180s):** Waits for GPU temperature to subside below 74°C to eliminate thermal throttling variance.
4. **Qwen2.5-1.5B Generator:** Warms up for 3 cycles, then measures 5 iterations with 2,048 context tokens.
5. **JSONL Log Streaming:** Real-time 100ms ticks recorded to `results/s0/raw/<scenario_id>_run<N>.jsonl`.
6. **Summary Generation:** Aggregates median, p95, and CoV (%) into `results/s0/s0_calibration_summary.json`.

---

## Step 6: Fill Out `S0_REPORT_TEMPLATE.md`

> **IMPORTANT:** `results/s0/hardware_fingerprint.json` does not yet exist in this repo. It will be created when you run Step 4. Do not proceed to Step 6 until Step 4 has completed successfully.

1. Open `results/s0/hardware_fingerprint.json` and `results/s0/s0_calibration_summary.json`.
2. Open `S0_REPORT_TEMPLATE.md` in your text editor.
3. Replace the named placeholders:
   - `<OS_VERSION_BUILD>` with OS string from `hardware_fingerprint.json`.
   - `<GPU_NAME>` with GPU name (e.g., `NVIDIA GeForce GTX 1650`).
   - `<IDLE_VRAM_MB_MEDIAN>` with idle baseline median VRAM.
   - `<FLORENCE2_VRAM_PEAK_MB>` with Florence-2-large peak VRAM.
   - `<QWEN_VRAM_PEAK_MB>` with Qwen2.5-1.5B peak VRAM.
   - `<FLORENCE2_COV_PCT>` and `<QWEN_COV_PCT>` with the computed CoV percentages.
4. Review the **S0 Acceptance Checklist** (Section 5) and mark each gate **PASS** or **FAIL**.
5. Save the populated report as `docs/S0_REPORT_MEASURED.md`.

---

## Step 7: Troubleshooting Acceptance Gate Failures

| Failure Mode | Probable Root Cause | Remediation Protocol |
| :--- | :--- | :--- |
| **Gate 1 Fails:** Idle VRAM > 450 MB | Web browser (Chrome/Edge/Brave) hardware acceleration or background game launcher active | Close all electron/browser windows; disable hardware acceleration in Windows display settings; disconnect external 4K monitor if attached. |
| **Gate 2 Fails:** Florence-2 VRAM > 3,000 MB | Batch size too aggressive or memory fragmentation | Verify `batch_size: 1` in `configs/s0_calibration.yaml`; set environment variable `$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"`. |
| **Gate 3 Fails:** Qwen2.5 VRAM > 1,600 MB | Context length or KV cache quantization mismatch | Ensure GGUF quantization is `Q4_K_M` and KV cache is set to `q8_0` or `f16`. |
| **Gate 4 Fails:** CoV > 5.0% | Thermal throttling or background Windows Defender scan | Increase `cooldown_s: 240`; verify laptop is connected to wall AC power and fan profile is set to Performance mode. |
| **Gate 5 Fails:** CUDA OOM crash | System exceeded 4,096 MB physical boundary | Verify VRAM guard is running; verify `torch.cuda.empty_cache()` was invoked between runs. |

---

## Step 8: Parallel Research Task (While Calibration Runs)

While the 180s thermal cooldown cycles run, complete the parallel pre-registration task:
- Open `Appendix A` in `docs/prereg_v3.1.md`.
- Inspect each literature citation URL and DOI for live status.
- Confirm claim correspondence against primary PDFs.
- Update verification status in Appendix A.
