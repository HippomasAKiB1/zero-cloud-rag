#!/usr/bin/env bash
# Post-hoc arm M96 (see the amendment): gold-document context with a 96-token answer limit, plus O gold at 24 tokens.
# Run after run_followup.sh stage 1 (needs parse/S). Every step resumes by query_id.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
$PY scripts/rerun/e3_query.py --track t2 --corpus O --retriever gold
for c in A L B O S; do $PY scripts/rerun/e3_query.py --track t2 --corpus $c --retriever gold --max-tokens 96; done
