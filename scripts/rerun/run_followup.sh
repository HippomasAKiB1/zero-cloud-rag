#!/usr/bin/env bash
# Follow-up runs after run_all.sh (amendment rows X1 and B4k). Stage 1: X1 grid-routed corpus G + the B4k pilot gate.
# Stage 2 (only if the pilot passed, started by hand): bash scripts/rerun/run_followup.sh b4k
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
snap() { echo "$(nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,enforced.power.limit,clocks.sm,pstate,clocks_event_reasons.active --format=csv,noheader), $*" >> results/rerun/gpu_state.csv; }
q() { snap e3 "$@"; $PY scripts/rerun/e3_query.py "$@"; }
if [ "${1:-stage1}" = "stage1" ]; then
  $PY scripts/rerun/x1_grid_routes.py
  q --track t2 --corpus G --retriever e5h
  q --track t1 --corpus G --retriever e5h
  if [ -f results/rerun/kaggle_surya/surya_lines.json ]; then   # exploratory arm S (Surya lines from Kaggle)
    $PY scripts/rerun/build_surya_corpus.py
    q --track t2 --corpus S --retriever e5h
    q --track t2 --corpus S --retriever gold
    q --track t1 --corpus S --retriever e5h
  fi
  snap pilot_b4k; FLORENCE_MAX_NEW_TOKENS=4096 RERUN_OUT=results/rerun/pilot_b4k $PY scripts/rerun/pilot_b4k.py
elif [ "$1" = "b4k" ]; then
  snap e1 P3 4k; FLORENCE_MAX_NEW_TOKENS=4096 $PY scripts/rerun/e1_parse.py --policy P3
  q --track t2 --corpus B4k --retriever e5h
  q --track t2 --corpus B4k --retriever gold
fi
