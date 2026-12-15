#!/usr/bin/env bash
# Post-hoc arm NFC (see the amendment): Unicode-normalised page texts and queries. Resumes by query_id.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
for r in gold e5h; do $PY scripts/rerun/e3_query.py --track t3 --corpus O --retriever $r --max-tokens 48 --nfc; done
for c in A L B O; do $PY scripts/rerun/e3_query.py --track t2 --corpus $c --retriever e5h --nfc; done
