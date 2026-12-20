#!/usr/bin/env bash
# Replication, Track-4 (amendment 2026-12-16, section R). usage: run_rep.sh dev|test. Every step resumes; nobody opens the test pages before the end.
cd "$(dirname "$0")/../.."
export REP=$1; [ "$REP" = dev ] || [ "$REP" = test ] || exit 1
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"; SURYA="${SURYA:-E:/envs/surya0171/Scripts/python.exe} -X utf8"
O=results/replication/$REP; L=$O/logs; mkdir -p "$L"
step() { n=$1; shift; "$@" >> "$L/$n.log" 2>&1; r=$?; echo "$n exit $r $(date +%H:%M)"; return $r; }
q() { step "q_$1_$2_$3_${4:-e5h}" $PY scripts/rerun/e3_query.py --track "$2" --corpus "$1" --gen "$3" --retriever "${4:-e5h}" --max-tokens 48 --nfc; }
[ -f "data/s8_replication/$REP/questions.jsonl" ] || step build $PY scripts/rerun/rep_build.py "$REP" || exit 1
step seed $PY scripts/rerun/rep_prepare.py seed || exit 1
step parse_L $PY scripts/rerun/rep_prepare.py L || exit 1
step parse_psm11 $PY scripts/rerun/parse_psm11.py || exit 1
step parse_C $PY scripts/rerun/parse_cells.py || exit 1
step parse_S $SURYA scripts/rerun/surya_local.py --stage 2 --det-fp32 || exit 1
step build_S $PY scripts/rerun/build_surya_corpus.py "$O/surya_local_cuda_detfp32.jsonl" || exit 1
step build_SF_SK $PY scripts/rerun/build_flat_surya.py || exit 1
step parse_BX $PY scripts/rerun/parse_bx.py || exit 1
for c in S SF L11 A11 L BX C SK CK; do q $c t4 1.5b; done
q S t4x 1.5b
step lookup $PY analysis/lookup_baseline.py || exit 1
step analysis $PY analysis/replication.py || exit 1
[ "$REP" = dev ] && { echo "run_rep dev done $(date +%H:%M)"; exit 0; }
echo "registered part ended"
for c in S SF SK C L11 A11 L; do q $c t4 1.5b gold; done
step analysis $PY analysis/replication.py
for c in S SF SK L11 C A11; do q $c t4 3b; done
step analysis $PY analysis/replication.py
echo "run_rep $REP done $(date +%H:%M)"
