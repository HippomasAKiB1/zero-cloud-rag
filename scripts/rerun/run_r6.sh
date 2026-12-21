#!/usr/bin/env bash
# Second model family, plain default Tesseract text and a second prompt wording on the replication pages (amendment, section R.6).
# usage: GEMMA_GGUF=/path/to/gemma-2-2b-it-Q4_K_M.gguf run_r6.sh dev|test. Every step resumes.
cd "$(dirname "$0")/../.."
export REP=$1; [ "$REP" = dev ] || [ "$REP" = test ] || exit 1
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe -X utf8}"; L=results/replication/$REP/logs
step() { n=$1; shift; "$@" >> "$L/$n.log" 2>&1; r=$?; echo "$n exit $r $(date +%H:%M)"; return $r; }
q() { c=$1; g=$2; t=$3; shift 3; step "q_${c}_${t}_$g$(printf '%s' "$@" | tr -d -)" $PY scripts/rerun/e3_query.py --track $t --corpus $c --gen $g --retriever e5h --max-tokens 48 --nfc "$@" || exit 1; }
step parse_A $PY scripts/rerun/rep_prepare.py A || exit 1
for c in S SF SR L; do q $c gemma2b t4; done
for c in S SF SR; do q $c 1.5b t4 --w2; done
q S 1.5b t4x --w2
q A 1.5b t4
[ "$REP" = test ] && q A 3b t4
step analysis $PY analysis/replication.py
