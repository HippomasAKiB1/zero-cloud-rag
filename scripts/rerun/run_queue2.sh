#!/usr/bin/env bash
# Remaining runs in order of need (2026-12-15 22:30). Every step resumes; a failed step does not stop the next one.
cd "$(dirname "$0")/../.."
L=results/rerun/logs
step() { n=$1; shift; "$@" >> "$L/$n.log" 2>&1; echo "$n exit $? $(date +%H:%M)"; }
step run_psm11 bash scripts/rerun/run_psm11.sh
step run_nfc bash scripts/rerun/run_nfc.sh
step surya_local_probe E:/envs/surya0171/Scripts/python.exe -X utf8 scripts/rerun/surya_local.py --stage 1
step run_track3_fresh bash scripts/rerun/run_track3_fresh.sh
step run_followup bash scripts/rerun/run_followup.sh
step run_m96 bash scripts/rerun/run_m96.sh
step time_psm11 env RERUN_OUT=results/rerun/time_psm11 E:/Anaconda/envs/zerocloud/python.exe -X utf8 scripts/rerun/parse_psm11.py
