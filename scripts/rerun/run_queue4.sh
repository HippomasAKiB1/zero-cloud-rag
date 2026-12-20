#!/usr/bin/env bash
# Surya on the laptop after the half-precision probe returned no lines (amendment row of 2026-12-16). Runs after run_queue3.sh.
cd "$(dirname "$0")/../.."
L=results/rerun/logs/surya_local_stage2.log
SPY="${SPY:-E:/envs/surya0171/Scripts/python.exe} -X utf8"; PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
while powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { \$_.Name -eq 'bash.exe' -and \$_.CommandLine -match 'run_queue[23]' }) { exit 0 } else { exit 1 }"; do sleep 60; done
gate() { $PY -c "
import json,statistics as st,sys
r=[json.loads(l) for l in open(sys.argv[1],encoding='utf-8')]
ok=len(r)==3 and all(x.get('lines') and not x['oom'] for x in r) and st.median(x['s'] for x in r)<=180
print('gate', sys.argv[1], [(x['page_id'],len(x.get('lines',[])),x['s'],x['nvml_peak_mb_so_far'],x['oom']) for x in r], 'PASS' if ok else 'FAIL'); sys.exit(not ok)" "$1"; }
for v in "cuda_fp32 --fp32" "cuda_detfp32 --det-fp32" "cpu --device cpu"; do
  set -- $v; tag=$1; shift
  timeout 3600 $SPY scripts/rerun/surya_local.py --stage 1 "$@" >> $L 2>&1; echo "probe $tag exit $? $(date +%H:%M)"
  gate results/rerun/surya_local_${tag}_probe.jsonl || continue
  $SPY scripts/rerun/surya_local.py --stage 2 "$@" >> $L 2>&1; echo "stage2 $tag exit $? $(date +%H:%M)"
  $PY scripts/rerun/build_surya_corpus.py results/rerun/surya_local_$tag.jsonl && $PY scripts/rerun/e3_query.py --track t3 --corpus SL --retriever e5h --max-tokens 48 >> $L 2>&1
  echo "SL exit $? $(date +%H:%M)"; break
done
