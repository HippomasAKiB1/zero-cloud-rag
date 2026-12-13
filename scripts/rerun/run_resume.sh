#!/usr/bin/env bash
# Tail of run_all.sh, from the step that was interrupted on 2026-12-13 22:47 (t2 P5 gold, 54/300 done).
# Skips the e1 parse/ingest steps on purpose: re-running them rewrites their summary JSONs (see EXPERIMENT_LOG).
# Every q step resumes by query_id, so this is safe to re-run after another interruption.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
snap() { echo "$(nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,enforced.power.limit,clocks.sm,pstate,clocks_event_reasons.active --format=csv,noheader), resume $*" >> results/rerun/gpu_state.csv; }
q() { snap e3 "$@"; $PY scripts/rerun/e3_query.py "$@"; }

for c in P5 A B L; do q --track t2 --corpus $c --retriever gold; done   # exploratory gold-document arm
for p in P0 P1 P2; do q --track t1 --corpus P5 --retriever e5h --placement $p; done
for r in 1 2 3 4 5; do for p in RES P0 P1 P2; do q --track t1 --corpus P5 --retriever e5h --placement $p --subset lat20 --repeat $r; done; done
q --track t2 --corpus P5 --retriever e5h --gen 3b
q --track t1 --corpus P5 --retriever e5h --gen 3b
$PY analysis/rerun_analysis.py
