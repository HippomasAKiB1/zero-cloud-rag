#!/usr/bin/env bash
# Condition ST, Surya's own table recogniser (amendment, section R.4). usage: run_st.sh dev|test. Every step resumes.
cd "$(dirname "$0")/../.."
export REP=$1; [ "$REP" = dev ] || [ "$REP" = test ] || exit 1
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"; SURYA="${SURYA:-E:/envs/surya0171/Scripts/python.exe} -X utf8"; L=results/replication/$REP/logs
step() { n=$1; shift; "$@" >> "$L/$n.log" 2>&1; r=$?; echo "$n exit $r $(date +%H:%M)"; return $r; }
step parse_ST $SURYA scripts/rerun/surya_table.py $ST_FLAGS || exit 1
step lookup $PY analysis/lookup_baseline.py || exit 1
for g in 1.5b $([ "$REP" = test ] && echo 3b); do step "q_ST_t4_$g" $PY scripts/rerun/e3_query.py --track t4 --corpus ST --gen $g --retriever e5h --max-tokens 48 --nfc || exit 1; done
step analysis $PY analysis/replication.py
