# Reproducing the study

## 1. Tables and figures from the stored records (CPU, about 15 minutes)

```bash
conda env create -f environment.yml && conda activate zerocloud
pip install -e . --no-deps

python -X utf8 analysis/rerun_analysis.py                    # verdicts and exploratory analyses, about 7 minutes
RERUN_DEDUP=1 python -X utf8 analysis/rerun_analysis.py      # the same without duplicate Track-2 queries
REP=test python -X utf8 analysis/lookup_baseline.py           # key lookup on the replication pages
python -X utf8 analysis/retrieval_split.py                   # which retriever misses the page on Track-2
REP=test python -X utf8 analysis/replication.py               # the replication: R1 to R8 and the exploratory breakdowns
python -X utf8 analysis/misc_numbers.py                      # numbers that appear only in the text
python -X utf8 analysis/make_paper_assets.py                 # LaTeX tables in paper_vjai_v2/tables/
pip install matplotlib==3.10.6                               # not part of the environment the runs used
python analysis/fig_track3.py                                # replication and development figures
python -X utf8 analysis/check_claims.py                      # the ledger of numbers against the records
bash scripts/package_paper.sh OUTDIR                           # PDFs, journal source and arXiv source, built in a new folder (needs XeLaTeX)
```

`git diff --stat paper_vjai_v2/tables` should then be empty. `paper_vjai_v2/CLAIMS.tsv` lists the main numbers in the text with the
JSON file and key that hold it; the check compares the ledger with the records and does not read the manuscript. In PowerShell, set the variable first: `$env:RERUN_DEDUP = 1`.

The manuscript (`paper_vjai_v2/`) is not yet in the public repository; it is added on submission. Until then the steps that
write to it or read `CLAIMS.tsv` need that folder. The manuscript builds with `xelatex main.tex; bibtex main; xelatex main.tex; xelatex main.tex` in `paper_vjai_v2/`.

## 2. Repeating the runs (NVIDIA GPU with 4 GB)

1. Install Tesseract 5.4 with the `ben` and `eng` models, and put the two GGUF files in `models/` (hashes in `models/README.md`).
2. Parsing and ingestion: `python -X utf8 scripts/rerun/e1_parse.py --policy P0` (also `P2`, `P3`, `P5`, and `--probe`).
3. Queries: `python -X utf8 scripts/rerun/e3_query.py --track t3 --corpus L11 --retriever e5h --max-tokens 48`. Every run resumes.
4. The shell scripts in `scripts/rerun/` hold the exact run order. Set `PY` (and `SURYA` or `SPY` for the Surya environment, `MODEL_CACHE_DIR` for its checkpoints) to your own paths.
5. The replication: `bash scripts/rerun/run_rep.sh test` (pages are rebuilt from the seed, which needs the fonts Kalpurush and Nirmala UI; the images are also in the repository; about 15 hours), then `run_rep_extra.sh` (SR, and L with the 3B generator), `run_st.sh test` (ST), `run_fresh.sh` (S and SF with the generator
   loaded for every question) and `GEMMA_GGUF=<file> run_r6.sh test` (Gemma 2, second prompt wording, condition A). `scripts/rerun/border_check.py` repeats the
   check of the page frame (CPU, under a minute).
6. Surya OCR runs in its own environment, `environment-surya.yml` (`scripts/rerun/surya_local.py`).

Answers depend on llama-cpp-python 0.3.4: the Unicode result in the paper is about that version. Latency and memory depend on the
machine. The paper's laptop ran under a 30 W GPU power limit.

## 3. Registration

| Hypotheses | Document | Tag |
|---|---|---|
| H1 to H6 | `docs/prereg_amendment_2026-12-13.md` | `v3.6-prereg-audit-reruns` |
| H7, H7b | same file, row 2026-12-15 (Track-3) | `v3.7-prereg-h7` |
| H8, H8b | same file, row 2026-12-15 (A11, L11) | `v3.8-prereg-h8` |
| H9 | same file, row 2026-12-16 05:20 | `v3.9-prereg-h9` |
| R1 to R8 | same file, sections R and R.1 | commits `ff3ceae` and `e4df7e9` |
| page-frame check (post hoc) | same file, section R.2 | commit `16af55b` |
| SR, L with 3B, digit split (exploratory) | same file, section R.3 | commit `322ebc5` |
| ST, Surya's table recogniser (exploratory) | same file, section R.4 | commit `65a1839` |
| fresh generator, Gemma 2, second wording, condition A (exploratory) | same file, sections R.5 and R.6 | commit `8924258` |

The dates are those of local commits. They were not deposited with a third party before the runs.
