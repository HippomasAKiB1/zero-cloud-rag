#!/usr/bin/env bash
# Replaces run_queue2-4 (2026-12-16 05:20): the same steps in a new order, with the H9 arm first. Every step resumes.
cd "$(dirname "$0")/../.."
L=results/rerun/logs; PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
step() { n=$1; shift; "$@" >> "$L/$n.log" 2>&1; echo "$n exit $? $(date +%H:%M)"; }
step sf_hybrid $PY scripts/rerun/e3_query.py --track t3 --corpus SF --retriever e5h --max-tokens 48
step sf_gold $PY scripts/rerun/e3_query.py --track t3 --corpus SF --retriever gold --max-tokens 48
step sr_hybrid $PY scripts/rerun/e3_query.py --track t3 --corpus SR --retriever e5h --max-tokens 48
step sr_gold $PY scripts/rerun/e3_query.py --track t3 --corpus SR --retriever gold --max-tokens 48
step run_robust bash scripts/rerun/run_robust.sh
bash scripts/rerun/run_queue4.sh
step run_track3_fresh bash scripts/rerun/run_track3_fresh.sh
step run_followup bash scripts/rerun/run_followup.sh
step run_m96 bash scripts/rerun/run_m96.sh
step time_psm11 env RERUN_OUT=results/rerun/time_psm11 $PY scripts/rerun/parse_psm11.py
