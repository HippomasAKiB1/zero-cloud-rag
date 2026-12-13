# Samples Windows "GPU Adapter Memory" counters every 2 s (dedicated and shared usage, all adapters).
# NVML reports only the dedicated pool; WDDM can spill CUDA allocations into shared system memory without an OOM,
# so this log is the evidence for or against a 4 GB fit (amendment A-2026-12-13, monitoring addition).
# Usage: powershell -File scripts/rerun/gpu_mem_sampler.ps1 [-Out results/rerun/gpu_mem_counters.csv] [-Hours 16]
param([string]$Out = "results/rerun/gpu_mem_counters.csv", [double]$Hours = 16)
$end = (Get-Date).AddHours($Hours)
if (-not (Test-Path $Out)) { "timestamp,adapter,counter,bytes" | Out-File -FilePath $Out -Encoding ascii }
while ((Get-Date) -lt $end) {
    $ts = (Get-Date).ToString("yyyy-MM-ddTHH:mm:ss.fff")
    try {
        $s = Get-Counter '\GPU Adapter Memory(*)\Shared Usage', '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop
        $lines = foreach ($c in $s.CounterSamples) {
            $p = $c.Path -replace '^.*gpu adapter memory\(', '' -replace '\)\\', ','
            "$ts,$p,$([int64]$c.CookedValue)"
        }
        $lines | Out-File -FilePath $Out -Append -Encoding ascii
    } catch { "$ts,error,$($_.Exception.Message -replace ',', ';'),0" | Out-File -FilePath $Out -Append -Encoding ascii }
    Start-Sleep -Seconds 2
}
