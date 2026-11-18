"""scripts/preflight_check.py.

Strict preflight verification gate for Zero-Cloud RAG Sprint 0 (S0).
Verifies hardware, driver, python environment, CUDA tensor allocation,
local cache weights, and calibration artifacts before S0 execution.
Exits 0 if all checks pass; non-zero if any check fails.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def print_check(idx: int, description: str, passed: bool, message: str = "") -> None:
    status = "[PASS]" if passed else "[FAIL]"
    print(f"Check {idx}: {description:<45} {status}")
    if message:
        print(f"         >> {message}")


def main() -> int:
    print("=" * 70)
    print(" Zero-Cloud RAG: S0 Calibration Preflight Gate")
    print("=" * 70)

    all_passed = True

    # Check 1: Python version is exactly 3.11.9
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    c1_pass = py_ver == "3.11.9"
    if not c1_pass:
        all_passed = False
        print_check(1, "Python version is 3.11.9", False, f"Detected: {py_ver} (Expected: 3.11.9)")
    else:
        print_check(1, "Python version is 3.11.9", True, f"Detected: {py_ver}")

    # Check 2: PyTorch CUDA availability
    c2_pass = False
    c2_msg = ""
    try:
        import torch
        c2_pass = torch.cuda.is_available()
        c2_msg = f"torch {torch.__version__} | CUDA available: {c2_pass} (CUDA {torch.version.cuda})"
    except ImportError as e:
        c2_msg = f"PyTorch import failed: {e}"
    if not c2_pass:
        all_passed = False
    print_check(2, "PyTorch CUDA acceleration available", c2_pass, c2_msg)

    # Check 3: nvidia-smi reports GTX 1650 with >= 4096 MB VRAM
    c3_pass = False
    c3_msg = ""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            line = res.stdout.strip().splitlines()[0]
            name, mem_str = [p.strip() for p in line.split(",")]
            mem_mb = float(mem_str)
            if "1650" in name and mem_mb >= 4000.0:
                c3_pass = True
                c3_msg = f"{name} ({mem_mb:.0f} MB VRAM)"
            else:
                c3_msg = f"Device mismatch or insufficient VRAM: {name} ({mem_mb:.0f} MB)"
        else:
            c3_msg = f"nvidia-smi failed or returned empty: {res.stderr.strip()}"
    except Exception as e:
        c3_msg = f"nvidia-smi check exception: {e}"
    if not c3_pass:
        all_passed = False
    print_check(3, "NVIDIA GTX 1650 (>=4096 MB) detected", c3_pass, c3_msg)

    # Check 4: llama_cpp.Llama imports successfully
    c4_pass = False
    c4_msg = ""
    try:
        from llama_cpp import Llama
        c4_pass = True
        import llama_cpp
        c4_msg = f"llama_cpp from {llama_cpp.__file__}"
    except Exception as e:
        c4_msg = f"llama_cpp import failed: {e}"
    if not c4_pass:
        all_passed = False
    print_check(4, "llama_cpp.Llama importable", c4_pass, c4_msg)

    # Check 5: llama_cpp built with CUDA offload capability
    c5_pass = False
    c5_msg = ""
    gguf_path = Path("models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
    if not c4_pass:
        c5_msg = "Skipped because llama_cpp failed to import (Check 4)."
    elif not gguf_path.exists():
        c5_msg = (
            f"Cannot verify CUDA offload: Model file {gguf_path} is missing.\n"
            "         Follow RUN_S0.md §2.2 to download the model GGUF artifact first."
        )
    else:
        try:
            import gc
            import pynvml
            from llama_cpp import Llama

            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            used_before = pynvml.nvmlDeviceGetMemoryInfo(h).used / (1024 ** 2)

            llm = Llama(model_path=str(gguf_path), n_gpu_layers=-1, n_ctx=512, verbose=False)
            used_after = pynvml.nvmlDeviceGetMemoryInfo(h).used / (1024 ** 2)
            delta = used_after - used_before

            del llm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            pynvml.nvmlShutdown()

            if delta < 800.0:
                c5_msg = (
                    f"llama-cpp-python is CPU-only (allocated only {delta:.1f} MB on GPU, expected ≥ 800 MB).\n"
                    "         Reinstall with a CUDA wheel:\n"
                    "           pip uninstall -y llama-cpp-python\n"
                    "           pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121\n"
                    "         Or download prebuilt llama.cpp Windows binaries and use llama-cli via PATH."
                )
            else:
                c5_pass = True
                c5_msg = f"Allocated {delta:.1f} MB on GPU (HOT_VRAM verified)"
        except Exception as e:
            c5_msg = (
                f"llama_cpp GPU allocation failed: {e}\n"
                "         llama-cpp-python is CPU-only. Reinstall with a CUDA wheel:\n"
                "           pip uninstall -y llama-cpp-python\n"
                "           pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121\n"
                "         Or download prebuilt llama.cpp Windows binaries and use llama-cli via PATH."
            )

    if not c5_pass:
        all_passed = False
    print_check(5, "llama_cpp CUDA hardware offload active", c5_pass, c5_msg)

    # Check 6: Tesseract OCR binary and CPU execution
    c6_pass = False
    c6_msg = ""
    try:
        import shutil
        import pypdfium2 as pdfium
        import pytesseract

        candidates = [
            os.environ.get("TESSERACT_CMD"),
            shutil.which("tesseract"),
            str(Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
            "C:/Program Files/Tesseract-OCR/tesseract.exe",
            "C:/Program Files (x86)/Tesseract-OCR/tesseract.exe",
        ]
        tcmd = next((c for c in candidates if c and Path(c).exists() and c.lower().endswith(".exe")), None)
        if not tcmd:
            c6_msg = (
                "Tesseract executable not found. Install Tesseract OCR (e.g. via UB-Mannheim installer) "
                "or set TESSERACT_CMD environment variable."
            )
        else:
            pytesseract.pytesseract.tesseract_cmd = tcmd
            pdf_path = Path("data/s0_corpus/s0_test_10pp.pdf")
            if not pdf_path.exists():
                c6_msg = f"Cannot verify OCR: {pdf_path} not found."
            else:
                doc = pdfium.PdfDocument(str(pdf_path))
                img = doc[0].render(scale=1.5).to_pil()
                text = pytesseract.image_to_string(img)
                c6_pass = True
                c6_msg = f"Tesseract OCR verified on CPU (binary: {tcmd}, page 1 extracted {len(text)} chars)"
    except Exception as e:
        c6_msg = f"Tesseract OCR check failed: {e}"

    if not c6_pass:
        all_passed = False
    print_check(6, "Tesseract OCR binary present & runs on CPU", c6_pass, c6_msg)

    # Check 7: data/s0_corpus/s0_test_10pp.pdf exists and starts with b"%PDF-"
    pdf_path = Path("data/s0_corpus/s0_test_10pp.pdf")
    c7_pass = False
    c7_msg = ""
    if not pdf_path.exists():
        c7_msg = f"Missing {pdf_path}. Run `python scripts/make_synthetic_pdf.py`."
    else:
        try:
            with open(pdf_path, "rb") as f:
                header = f.read(5)
            if header == b"%PDF-":
                c7_pass = True
                c7_msg = f"Valid PDF header verified ({pdf_path.stat().st_size} bytes)"
            else:
                c7_msg = f"File {pdf_path} does not start with b'%PDF-' header."
        except Exception as e:
            c7_msg = f"Error reading {pdf_path}: {e}"
    if not c7_pass:
        all_passed = False
    print_check(7, "S0 test 10pp PDF exists & valid", c7_pass, c7_msg)

    # Check 8: models/qwen2.5-1.5b-instruct-q4_k_m.gguf exists and size >= 900 MB
    c8_pass = False
    c8_msg = ""
    if not gguf_path.exists():
        c8_msg = f"Missing {gguf_path}. Follow RUN_S0.md §2.2 to download."
    else:
        size_mb = gguf_path.stat().st_size / (1024 * 1024)
        if size_mb >= 900.0:
            c8_pass = True
            c8_msg = f"Verified GGUF file size: {size_mb:.1f} MB (≥ 900 MB)"
        else:
            c8_msg = f"File size too small: {size_mb:.1f} MB (< 900 MB). Corrupted or incomplete download."
    if not c8_pass:
        all_passed = False
    print_check(8, "Qwen2.5 GGUF exists & size >= 900 MB", c8_pass, c8_msg)

    print("=" * 70)
    if all_passed:
        print("ALL PREFLIGHT CHECKS PASSED — ready for S0")
        print("=" * 70)
        return 0
    else:
        print("PREFLIGHT CHECKS FAILED — do NOT proceed to S0 calibration")
        print("Follow the remediation instructions printed above for failed checks.")
        print("=" * 70)
        return 1


if __name__ == "__main__":
    sys.exit(main())
