#!/usr/bin/env bash
# Sparse-text Tesseract conditions (H8, H8b; see the amendment row of 2026-12-15). Resumes by page and query_id.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
$PY scripts/rerun/parse_psm11.py
q() { $PY scripts/rerun/e3_query.py "$@"; }
for c in L11 A11 L11x2; do q --track t3 --corpus $c --retriever e5h --max-tokens 48; done
for c in L11 A11; do q --track t3 --corpus $c --retriever gold --max-tokens 48; done
for c in L11 A11; do q --track t3 --corpus $c --retriever e5h --placement P2 --max-tokens 48; done
for c in L11 A11; do q --track t2 --corpus $c --retriever e5h; done
