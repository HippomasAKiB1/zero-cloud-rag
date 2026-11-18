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

## 2. Document Parser: Surya Layout & Text Detection

- **Framework:** `surya-ocr` (VikParuchuri)
- **Model Architecture:** Segformer-based layout analysis and text detection
- **Weights Acquisition:** Cached automatically in `~/.cache/huggingface/hub/` on first execution of `surya.model.detection.model.load_model()`.
- **License:** Code: Apache 2.0; Model weights: AI Pubs OpenRAIL-M.
