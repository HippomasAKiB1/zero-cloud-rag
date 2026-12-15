#!/usr/bin/env bash
# Exploratory robustness of H8/H8b (amendment row of 2026-12-15): 3B generator, and scan-like degradation of the Khatian pages.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
q() { $PY scripts/rerun/e3_query.py --track t3 --retriever e5h --max-tokens 48 "$@"; }
for c in L11 A11 S L; do q --corpus $c --gen 3b; done
[ "$(ls results/rerun/parse/Bd/khatian* 2>/dev/null | wc -l)" = 15 ] || $PY scripts/rerun/parse_degraded.py
for c in L11d A11d Ld Bd; do q --corpus $c; done
