# Compile ACM TALLIP Manuscript (pdflatex -> bibtex -> pdflatex -> pdflatex)
$ErrorActionPreference = "Stop"

$PaperDir = Join-Path $PSScriptRoot "..\paper"
Push-Location $PaperDir

try {
    Write-Host "=== Step 1: pdflatex (pass 1) ==="
    pdflatex -interaction=nonstopmode -halt-on-error tallip_main.tex
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed with exit code $LASTEXITCODE" }

    Write-Host "=== Step 2: bibtex ==="
    bibtex tallip_main
    if ($LASTEXITCODE -ne 0) { throw "bibtex failed with exit code $LASTEXITCODE" }

    Write-Host "=== Step 3: pdflatex (pass 2) ==="
    pdflatex -interaction=nonstopmode -halt-on-error tallip_main.tex
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed with exit code $LASTEXITCODE" }

    Write-Host "=== Step 4: pdflatex (pass 3) ==="
    pdflatex -interaction=nonstopmode -halt-on-error tallip_main.tex
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 3 failed with exit code $LASTEXITCODE" }

    Write-Host "=== Build Complete: paper\tallip_main.pdf ==="
}
finally {
    Pop-Location
}
