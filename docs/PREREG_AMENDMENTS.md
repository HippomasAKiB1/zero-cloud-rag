# Pre-Registration Amendments Log

This document tracks all formal modifications to the pre-registered protocol after the initial freeze at tag `v3.1-prereg-frozen`. Any modification to hypotheses, models, hardware bounds, decision thresholds, or metric formulations must be logged here prior to evaluation execution.

| Date (UTC) | Tag | Section | Change Description | Empirical Rationale | Sign-Off |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *(None - Initial Freeze)* | `v3.1-prereg-frozen` | N/A | Protocol baseline frozen for ACM TALLIP pre-registration | Baseline release | Research Team |
| 2026-11-18 | HEAD | §4.1 / S0 Calibration Harness | Swap S0 parser scenario from Surya layout to Tesseract OCR CPU baseline | surya-ocr 0.24.0 requires Docker/daemons on Windows; dots.ocr requires FlashAttention-2 / bfloat16 / 3B VRAM (incompatible with Turing CC 7.5 and 4 GB VRAM); PaddleOCR-VL conflicts with PyTorch CUDA runtime (_gpuDeviceProperties pybind11 symbol collision). Tesseract establishes the §4.1 Table 2 zero-VRAM CPU baseline; VLM parser GPU VRAM characterization deferred to S2. | Research Team |
