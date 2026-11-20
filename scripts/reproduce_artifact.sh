#!/usr/bin/env bash
# ==============================================================================
# Zero-Cloud RAG: Artifact Reproduction & Verification Script
# Target: NVIDIA GeForce GTX 1650 (4 GB VRAM, 15 W TDP)
# ACM TALLIP Submission Artifact
# ==============================================================================

set -euo pipefail

echo "=================================================================="
echo " Starting Zero-Cloud RAG Artifact Reproduction"
echo " Date: $(date)"
echo "=================================================================="

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
    if [ -f "E:/Anaconda/envs/zerocloud/python.exe" ]; then
        PYTHON_BIN="E:/Anaconda/envs/zerocloud/python.exe"
    elif [ -f "/mnt/e/Anaconda/envs/zerocloud/python.exe" ]; then
        PYTHON_BIN="/mnt/e/Anaconda/envs/zerocloud/python.exe"
    elif [ -n "${CONDA_PREFIX:-}" ] && [ -f "$CONDA_PREFIX/python.exe" ]; then
        PYTHON_BIN="$CONDA_PREFIX/python.exe"
    elif [ -n "${CONDA_PREFIX:-}" ] && [ -f "$CONDA_PREFIX/bin/python" ]; then
        PYTHON_BIN="$CONDA_PREFIX/bin/python"
    elif command -v python &> /dev/null && python -c "import torch" &> /dev/null; then
        PYTHON_BIN="python"
    elif command -v python3 &> /dev/null && python3 -c "import torch" &> /dev/null; then
        PYTHON_BIN="python3"
    else
        PYTHON_BIN="python"
    fi
fi

# 1. Environment and Hardware Verification
echo "[Step 1/5] Verifying Python and PyTorch CUDA Environment..."
"$PYTHON_BIN" -c "
import sys, torch
print('  Python version :', sys.version.split()[0])
print('  PyTorch version:', torch.__version__)
print('  CUDA Available :', torch.cuda.is_available())
if torch.cuda.is_available():
    print('  Device Name    :', torch.cuda.get_device_name(0))
    print('  Total VRAM (MB):', round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1))
"

# 2. Run Comprehensive Test Suite
echo ""
echo "[Step 2/5] Running Complete Automated Test Suite (pytest)..."
"$PYTHON_BIN" -m pytest tests/ -q

# 3. Dynamic Paper Tables Generation
echo ""
echo "[Step 3/5] Generating Dynamic LaTeX Tables from Empirical Results..."
"$PYTHON_BIN" scripts/generate_paper_tables.py

# 4. Execute S6 Final Evaluation Harness
echo ""
echo "[Step 4/5] Executing S6 Evaluation Harness..."
if [ -f "data/s6_queries/annotated_track2.jsonl" ]; then
    echo "  Running evaluation on completed human annotations..."
    "$PYTHON_BIN" scripts/run_s6_final_eval.py --annotations data/s6_queries/annotated_track2.jsonl
else
    echo "  Human annotation file not yet generated. Running dry-run validation harness..."
    "$PYTHON_BIN" scripts/run_s6_final_eval.py --mock
fi

# 5. CLI Verification
echo ""
echo "[Step 5/5] Testing Production CLI (zerocloud)..."
"$PYTHON_BIN" -m zerocloud.cli status

echo ""
echo "=================================================================="
echo " Zero-Cloud RAG Artifact Reproduction Complete! (ALL CHECKS PASSED)"
echo " Tables generated in: paper/tables/"
echo " Evaluation output in: results/s6/final_metrics.json"
echo "=================================================================="
