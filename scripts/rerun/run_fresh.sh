#!/usr/bin/env bash
# S and SF on the replication pages with the generator loaded for every question (amendment, section R.5). Every step resumes.
cd "$(dirname "$0")/../.."
export REP=test
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe -X utf8}"; L=results/replication/test/logs
step() { n=$1; shift; "$@" >> "$L/$n.log" 2>&1; r=$?; echo "$n exit $r $(date +%H:%M)"; return $r; }
for c in S SF; do step "q_${c}_fresh_1.5b" $PY scripts/rerun/e3_query.py --track t4 --corpus $c --gen 1.5b --retriever e5h --placement P2 --max-tokens 48 --nfc || exit 1; done
step analysis $PY analysis/replication.py
