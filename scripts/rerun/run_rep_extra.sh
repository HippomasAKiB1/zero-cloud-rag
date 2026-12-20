#!/usr/bin/env bash
# Exploratory runs after the second internal review (amendment, section R.3). Every step resumes.
cd "$(dirname "$0")/../.."
export REP=test
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"; L=results/replication/test/logs
q() { n="q_$1_t4_$2_$3"; $PY scripts/rerun/e3_query.py --track t4 --corpus "$1" --gen "$2" --retriever "$3" --max-tokens 48 --nfc >> "$L/$n.log" 2>&1; echo "$n exit $? $(date +%H:%M)"; }
q SR 1.5b e5h
q SR 1.5b gold
q L 3b e5h
q SR 3b e5h
$PY analysis/replication.py >> "$L/analysis.log" 2>&1; echo "analysis exit $? $(date +%H:%M)"
