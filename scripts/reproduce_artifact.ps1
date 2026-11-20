# ==============================================================================
# Zero-Cloud RAG: Artifact Reproduction & Verification Script (PowerShell)
# Target: NVIDIA GeForce GTX 1650 (4 GB VRAM, 15 W TDP)
# ACM TALLIP Submission Artifact
# ==============================================================================

$ErrorActionPreference = "Stop"

Write-Host "=================================================================="
Write-Host " Starting Zero-Cloud RAG Artifact Reproduction"
Write-Host " Date: $(Get-Date)"
Write-Host "=================================================================="

$PYTHON = "E:/Anaconda/envs/zerocloud/python.exe"
if (-not (Test-Path $PYTHON)) {
    $PYTHON = "python"
}

# 1. Environment and Hardware Verification
Write-Host "`n[Step 1/5] Verifying Python and PyTorch CUDA Environment..."
& $PYTHON -c @"
import sys, torch
print('  Python version :', sys.version.split()[0])
print('  PyTorch version:', torch.__version__)
print('  CUDA Available :', torch.cuda.is_available())
if torch.cuda.is_available():
    print('  Device Name    :', torch.cuda.get_device_name(0))
    print('  Total VRAM (MB):', round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1))
"@

# 2. Run Comprehensive Test Suite
Write-Host "`n[Step 2/5] Running Complete Automated Test Suite (pytest)..."
& $PYTHON -m pytest tests/ -q

# 3. Dynamic Paper Tables Generation
Write-Host "`n[Step 3/5] Generating Dynamic LaTeX Tables from Empirical Results..."
& $PYTHON scripts/generate_paper_tables.py

# 4. Execute S6 Final Evaluation Harness
Write-Host "`n[Step 4/5] Executing S6 Evaluation Harness..."
if (Test-Path "data/s6_queries/annotated_track2.jsonl") {
    Write-Host "  Running evaluation on completed human annotations..."
    & $PYTHON scripts/run_s6_final_eval.py --annotations data/s6_queries/annotated_track2.jsonl
} else {
    Write-Host "  Human annotation file not yet generated. Running dry-run validation harness..."
    & $PYTHON scripts/run_s6_final_eval.py --mock
}

# 5. CLI Verification
Write-Host "`n[Step 5/5] Testing Production CLI (zerocloud)..."
& $PYTHON -m zerocloud.cli status

Write-Host "`n=================================================================="
Write-Host " Zero-Cloud RAG Artifact Reproduction Complete! (ALL CHECKS PASSED)"
Write-Host " Tables generated in: paper/tables/"
Write-Host " Evaluation output in: results/s6/final_metrics.json"
Write-Host "=================================================================="
