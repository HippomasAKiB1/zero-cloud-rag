#!/usr/bin/env bash
# Amendment A-2026-12-13 re-runs, in order. Every step resumes (skips finished pages/queries).
# Usage: bash scripts/rerun/run_all.sh        (needs the zerocloud conda env, GTX 1650, Tesseract ben+eng)
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-E:/Anaconda/envs/zerocloud/python.exe} -X utf8"
mkdir -p results/rerun
# GPU state before each step (this laptop runs power-capped at 30 W and thermally limited; see EXPERIMENT_LOG)
snap() { echo "$(nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,enforced.power.limit,clocks.sm,pstate,clocks_event_reasons.active --format=csv,noheader), $*" >> results/rerun/gpu_state.csv; }
q() { snap e3 "$@"; $PY scripts/rerun/e3_query.py "$@"; }
e1() { snap e1 "$@"; $PY scripts/rerun/e1_parse.py "$@"; }

# E1/E2 parsing + measured ingestion policies
e1 --policy P0      # A (flat Tesseract) and L (Tesseract layout)
e1 --policy P3      # B (Florence-2 loaded once)
e1 --policy P5      # classifier routing
e1 --policy P2      # Florence-2 load/free per page
e1 --probe          # co-residency probe

# E3 accuracy passes (resident generator, primary retriever e5h)
for c in P5 A B L O; do q --track t2 --corpus $c --retriever e5h; done
for c in P5 A B O L; do q --track t1 --corpus $c --retriever e5h; done
for c in P5 A; do q --track t2 --corpus $c --retriever bm25; done
for c in P5 A B L; do q --track t2 --corpus $c --retriever gold; done   # exploratory gold-document arm

# E3 placement latency (Track-1, n=100) + 5 repeats on a fixed 20-query subset
for p in P0 P1 P2; do q --track t1 --corpus P5 --retriever e5h --placement $p; done
for r in 1 2 3 4 5; do for p in RES P0 P1 P2; do q --track t1 --corpus P5 --retriever e5h --placement $p --subset lat20 --repeat $r; done; done

# E5 generator size
q --track t2 --corpus P5 --retriever e5h --gen 3b
q --track t1 --corpus P5 --retriever e5h --gen 3b

$PY analysis/rerun_analysis.py
