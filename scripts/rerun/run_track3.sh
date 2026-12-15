#!/usr/bin/env bash
# Track-3 (registered 2026-12-15): confirmatory H7/H7b on e5h, then the gold-document arms. Needs parse/S. Resumes by query_id.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
for r in e5h gold; do for c in A L B S O; do $PY scripts/rerun/e3_query.py --track t3 --corpus $c --retriever $r --max-tokens 48; done; done
