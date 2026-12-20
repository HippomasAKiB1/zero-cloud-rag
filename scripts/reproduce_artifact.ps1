# Rebuilds every table and figure from the stored records: section 1 of ARTIFACT_README.md. Run it in the zerocloud environment.
Set-Location (Join-Path $PSScriptRoot "..")
function Invoke-Step { param([string[]]$a) & python @a; if ($LASTEXITCODE -ne 0) { throw "failed: $a" } }
Invoke-Step "-X", "utf8", "analysis/rerun_analysis.py"
$env:RERUN_DEDUP = "1"
Invoke-Step "-X", "utf8", "analysis/rerun_analysis.py"
Remove-Item Env:RERUN_DEDUP
$env:REP = "test"
Invoke-Step "-X", "utf8", "analysis/lookup_baseline.py"
Remove-Item Env:REP
Invoke-Step "-X", "utf8", "analysis/retrieval_split.py"
$env:REP = "test"
Invoke-Step "-X", "utf8", "analysis/replication.py"
Remove-Item Env:REP
Invoke-Step "-X", "utf8", "analysis/misc_numbers.py"
Invoke-Step "-X", "utf8", "analysis/make_paper_assets.py"
Invoke-Step "-m", "pip", "install", "matplotlib==3.10.6"
Invoke-Step "analysis/fig_track3.py"
Invoke-Step "-X", "utf8", "analysis/check_claims.py"
git diff --stat paper_vjai_v2/tables
