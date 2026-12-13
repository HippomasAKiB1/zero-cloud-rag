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
- **Expected File Size:** 1,117,320,736 bytes (1.04 GB / 1065.56 MB)
- **SHA-256 Hash:** `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`
- **Upstream License:** Apache 2.0 / Qwen Community License

### CLI Acquisition Command
```powershell
# Create target directory
mkdir -Force models

# Download via curl (Windows native)
curl.exe -L -o "models/qwen2.5-1.5b-instruct-q4_k_m.gguf" "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
```

---

## 2. Document Parser (S0 Primary Model): Florence-2-large

- **Model Identifier:** `microsoft/Florence-2-large`
- **Hugging Face Hub Repository:** [`microsoft/Florence-2-large`](https://huggingface.co/microsoft/Florence-2-large)
- **Architecture:** DaViT vision backbone + standard encoder-decoder language model (0.77B parameters)
- **Execution Target:** NVIDIA GPU (FP16 via PyTorch CUDA)
- **Measured VRAM Footprint:** 1,550.25 MB load delta; 2,317.24 MB peak during inference (@ batch=1)
- **Expected Weight Download Size:** ~1.54 GB (safetensors format)
- **License:** MIT License
- **Text Extraction Support:** Combined with Tesseract OCR 5.4.0 (`ben.traineddata` on CPU) in a hybrid pipeline: Florence-2 predicts vision layout bounding boxes (`<OCR_WITH_REGION>`), and Tesseract transcribes text within the localized regions.

---

## 3. Evaluated Edge Candidates (S2 Ablation Log)

The following candidates were evaluated on the physical GTX 1650 device and are catalogued for Sprint 2 (S2) ablation studies:

1. **Surya OCR 0.4.15 (`vikp/surya_det3` + `vikp/surya_rec`)**:
   - *Status:* Deferred to S2 ablation.
   - *Empirical Finding:* Native PyTorch without daemons. However, on Turing TU117 (Compute Capability 7.5, no native FP16 Tensor Cores), the EfficientViT detection convolutions underflow in `float16` producing NaNs and 0 bounding boxes. Forcing `float32` restores accuracy but requires 3,982.74 MB peak VRAM (97.2% of 4 GB capacity), leaving only 113 MB headroom before device crash.

2. **Qwen2-VL-2B-Instruct (`Qwen/Qwen2-VL-2B-Instruct`)**:
   - *Status:* Excluded from 4 GB edge baseline.
   - *Empirical Finding:* While the LLM backbone quantizes to 4-bit NF4 via bitsandbytes (1,652 MB load delta), the 2D dynamic patch Vision Transformer (ViT) remains unquantized. On document pages ($>2,000$ visual tokens), the ViT scaled-dot-product attention activation allocates 1.83 GiB, triggering immediate CUDA OOM. Downscaling the resolution avoids OOM but destroys document legibility, collapsing into repetitive token hallucination.

3. **PaddleOCR-VL 0.9B (`paddlepaddle-gpu 2.6.2`)**:
   - *Status:* Incompatible with Windows PyTorch runtime.
   - *Empirical Finding:* Windows DLL and pybind11 ABI collision: importing `torch` then `paddle` triggers duplicate `_gpuDeviceProperties` registration; importing `paddle` then `torch` breaks dynamic symbol resolution for `torch\lib\shm.dll` (`WinError 127`).

4. **Tesseract OCR 5.4.0 (CPU Baseline)**:
   - *Status:* Retained as localized text extraction engine in hybrid pipeline and classical CPU baseline.
   - *Empirical Finding:* 0.00 GB GPU VRAM footprint; 243 ms/page CPU throughput on Bengali/English script. Flattens reading order and multi-column tables if run without visual bounding box guidance.

---

## Re-run addition (amendment A-2026-12-13): Qwen2.5-3B-Instruct (GGUF Q4_K_M)

- **Hugging Face Hub Repository:** `Qwen/Qwen2.5-3B-Instruct-GGUF`, file `qwen2.5-3b-instruct-q4_k_m.gguf`
- **Local Path:** `models/qwen2.5-3b-instruct-q4_k_m.gguf`
- **File Size:** 2,104,932,768 bytes
- **SHA-256 Hash:** `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`
- **Upstream License:** Qwen Research License (check the model card before redistribution)
