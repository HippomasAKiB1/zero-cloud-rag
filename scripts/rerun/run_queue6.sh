#!/usr/bin/env bash
# Exploratory runs of the amendment row 2026-12-16 08:29. Start only after run_queue5.sh has ended. Every step resumes.
cd "$(dirname "$0")/../.."
L=results/rerun/logs; R=results/rerun; PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
step() { n=$1; shift; "$@" >> "$L/$n.log" 2>&1; echo "$n exit $? $(date +%H:%M)"; }
q() { $PY scripts/rerun/e3_query.py --track t3 --retriever e5h --max-tokens 48 "$@"; }
for c in SF SR B A; do step 3b_$c q --corpus $c --gen 3b; done
if [ -d $R/parse/SL ]; then  # SL exists only if the local probe passed
  step surya_degraded E:/envs/surya0171/Scripts/python.exe -X utf8 scripts/rerun/surya_local.py --stage 2 --fp32 --degraded
  step build_SLd $PY scripts/rerun/build_surya_corpus.py $R/surya_local_cuda_fp32.jsonl $R/surya_local_cuda_fp32_degraded.jsonl
  step build_SLFd $PY scripts/rerun/build_flat_surya.py
  for c in SLd SLFd; do step t3_$c q --corpus $c; done
fi
# amendment row 2026-12-16, detector in FP32 and recogniser in half precision: does Surya fit without shared memory?
SPY="${SPY:-E:/envs/surya0171/Scripts/python.exe} -X utf8"
step surya_detfp32_probe $SPY scripts/rerun/surya_local.py --stage 1 --det-fp32
$PY -c "
import json,statistics as st,sys
r=[json.loads(l) for l in open('$R/surya_local_cuda_detfp32_probe.jsonl',encoding='utf-8')]
print([(x['page_id'],len(x.get('lines',[])),x['s'],x['nvml_peak_mb_so_far'],x['oom']) for x in r])
sys.exit(not (len(r)==3 and all(x.get('lines') and not x['oom'] for x in r) and st.median(x['s'] for x in r)<=180))" \
  && step surya_detfp32 $SPY scripts/rerun/surya_local.py --stage 2 --det-fp32
echo "queue6 done $(date +%H:%M)"
