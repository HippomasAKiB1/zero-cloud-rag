# Models Inventory & Provenance Record

This repository adheres to strict pre-registration discipline under ACM TALLIP. Model weights and large binary GGUF files are excluded from git tracking via `.gitignore`. This file specifies the frozen provenance, download endpoint, file size, and cryptographic hash for each evaluated edge artifact.

---

## 1. Primary Edge Generator: Qwen2.5-1.5B-Instruct (GGUF Q4_K_M)

- **Model Identifier:** `Qwen2.5-1.5B-Instruct`
- **Hugging Face Hub Repository:** [`Qwen/Qwen2.5-1.5B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)
- **Direct Download URL:** `https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf`
- **Target Local Path:** `models/qwen2.5-1.5b-instruct-q4_k_m.gguf`
- **Quantization Format:** `Q4_K_M` (4-bit medium k-quant, 32-layer block count)
- **Reported Parameter Count:** 1.54B parameters
- **Expected File Size:** ~1,048,576,000 bytes (0.98 GB)
- **SHA-256 Hash:** `86b6250e7b411ffc117d9834ea5d71a815a5105b63aa6e18be177b6058e57467` `[USER CONFIRM upon download]`
- **Upstream License:** Apache 2.0 / Qwen Community License

### CLI Acquisition Command
```powershell
# Create target directory
mkdir -Force models

# Download via curl (Windows native)
curl.exe -L -o "models/qwen2.5-1.5b-instruct-q4_k_m.gguf" "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
```

---

## 2. Document Parser (S0 Calibration Baseline): Tesseract OCR 5.x

- **Framework:** `pytesseract` / Tesseract OCR v5.4.0 (UB-Mannheim Windows 64-bit build)
- **Architecture:** Traditional hybrid OCR engine (LSTM line recognizer + Leptonica binarizer)
- **Execution Target:** CPU-only (0.00 GB GPU VRAM footprint)
- **Weights Acquisition:** Tesseract traineddata language models (e.g. `eng.traineddata`, `ben.traineddata` from `tessdata_fast`)
- **License:** Apache 2.0

> **Note on Surya OCR Replacement & S2 Deferral:**
> In the initial S0 design, Surya OCR (`surya-ocr 0.24.0`) was designated for layout segmentation benchmarking. However, upstream `surya-ocr 0.24.0` architectural changes require Docker or an external `llama-server` background daemon on Windows, rendering it architecturally unusable on bare-metal legacy Windows laptops without container virtualization. Alternative edge candidates were evaluated: `dots.ocr` requires FlashAttention-2 / bfloat16 / 3B VRAM (incompatible with Turing TU117 CC 7.5 and 4 GB VRAM), while `PaddleOCR-VL` triggers a fatal `_gpuDeviceProperties` pybind11 symbol collision with PyTorch CUDA under Windows.
>
> Per pre-registration amendment (see `docs/PREREG_AMENDMENTS.md`), the S0 calibration harness benchmarks Tesseract OCR as the pre-registered zero-VRAM CPU baseline (§4.1 Table 2), while VLM parser GPU VRAM characterization is formally deferred to Sprint 2 (S2).
