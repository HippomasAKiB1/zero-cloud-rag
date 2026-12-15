#!/usr/bin/env bash
# Runs after run_queue2.sh has finished.
cd "$(dirname "$0")/../.."
while powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { \$_.Name -eq 'bash.exe' -and \$_.CommandLine -match 'run_queue2' }) { exit 0 } else { exit 1 }"; do sleep 60; done
bash scripts/rerun/run_robust.sh >> results/rerun/logs/run_robust.log 2>&1; echo "run_robust exit $? $(date +%H:%M)"
