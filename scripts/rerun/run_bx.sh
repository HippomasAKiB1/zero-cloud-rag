#!/usr/bin/env bash
# Condition BX (amendment row 2026-12-16, BX): Florence-2 with a 4,096-token cap on the Khatian pages. Every step resumes.
cd "$(dirname "$0")/../.."
L=results/rerun/logs; PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
step() { n=$1; shift; "$@" >> "$L/$n.log" 2>&1; echo "$n exit $? $(date +%H:%M)"; }
q() { $PY scripts/rerun/e3_query.py --track t3 --max-tokens 48 "$@"; }
step parse_bx $PY scripts/rerun/parse_bx.py
step bx_hybrid q --corpus BX --retriever e5h
step bx_gold q --corpus BX --retriever gold
step bxd_hybrid q --corpus BXd --retriever e5h
step bx_3b q --corpus BX --retriever e5h --gen 3b
echo "run_bx done $(date +%H:%M)"
