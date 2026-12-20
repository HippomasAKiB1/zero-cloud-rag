#!/usr/bin/env bash
# Condition C on the development pages (amendment row 2026-12-16, C). Every step resumes.
cd "$(dirname "$0")/../.."
L=results/rerun/logs; PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
step() { n=$1; shift; "$@" >> "$L/$n.log" 2>&1; echo "$n exit $? $(date +%H:%M)"; }
q() { $PY scripts/rerun/e3_query.py --track t3 --max-tokens 48 "$@"; }
step parse_c $PY scripts/rerun/parse_cells.py
step c_hybrid q --corpus C --retriever e5h
step c_gold q --corpus C --retriever gold
step cd_hybrid q --corpus Cd --retriever e5h
step c_3b q --corpus C --retriever e5h --gen 3b
echo "run_c done $(date +%H:%M)"
