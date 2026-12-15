#!/usr/bin/env bash
# Track-3 robustness: a fresh generator per query (placement P2), so no prompt cache carries over. Resumes by query_id.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
for c in A L B; do $PY scripts/rerun/e3_query.py --track t3 --corpus $c --retriever e5h --placement P2 --max-tokens 48; done
