#!/usr/bin/env bash
# Real-form questions (amendment R.7). Every step resumes.
cd "$(dirname "$0")/../.."
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe -X utf8}"; L=results/rerun/logs
step() { n=$1; shift; "$@" >> "$L/$n.log" 2>&1; r=$?; echo "$n exit $r $(date +%H:%M)"; return $r; }
q() { step "t5_$1_$2_$3" $PY scripts/rerun/e3_query.py --track t5 --corpus $1 --gen $2 --retriever $3 --max-tokens 96 --nfc || exit 1; }
for c in S SF SR L; do q $c 1.5b e5h; done
for c in S SF SR L; do q $c 1.5b gold; done
for c in S SF SR L; do q $c 3b e5h; done
# Scoring is separate (R.7a): run "$PY analysis/realforms.py" only after the merged reference file and its SHA-256 are committed.
