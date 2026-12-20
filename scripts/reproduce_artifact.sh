#!/usr/bin/env bash
# Rebuilds every table and figure from the stored records: section 1 of ARTIFACT_README.md. Run it in the zerocloud environment.
set -euo pipefail
cd "$(dirname "$0")/.."
python -X utf8 analysis/rerun_analysis.py
RERUN_DEDUP=1 python -X utf8 analysis/rerun_analysis.py
REP=test python -X utf8 analysis/lookup_baseline.py
python -X utf8 analysis/retrieval_split.py
REP=test python -X utf8 analysis/replication.py
python -X utf8 analysis/misc_numbers.py
python -X utf8 analysis/make_paper_assets.py
pip install matplotlib==3.10.6
python analysis/fig_track3.py
python -X utf8 analysis/check_claims.py
git diff --stat paper_vjai_v2/tables   # prints nothing when the rebuilt tables equal the committed ones
