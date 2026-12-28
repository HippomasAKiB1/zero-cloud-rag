# What a Table Loses When Its Words Survive

OCR arrangement and small language models on synthetic Bengali land records, measured offline on a 4 GB laptop.

Code, questions, dated registration and per-query records for a study of an offline question-answering pipeline on Bengali
forms: page parsing, hybrid retrieval, a quantised 1.5B or 3B generator and an entailment check, all on one GTX 1650 laptop.

**What the study asks.** How much the arrangement of OCR text decides whether a small generator can look up a cell in a table,
what a GPU parser and model placement cost on a 4 GB card, and whether an entailment check can decide when to abstain.

**What to keep in mind.** The positive question-answering results come from synthetic land-record (Khatian) tables: 15 pages for
development and 48 new pages for the registered replication. On the 60 real BaFCo forms, no parser could be told apart from
another. Verdicts, including the tests that failed, are in `results/rerun/analysis/verdicts.json` and
`results/replication/test/analysis/replication.json`.

**Still open.** A registered test on 120 hand-written questions about the real forms (Track-5) has its model answers generated
but not scored. It is scored once a second annotator, who has not seen the first annotator's answers, has answered the same
questions. Until then the first annotator's answers and the model outputs are withheld from this repository; their SHA-256
hashes are public (`results/rerun/qa/t5_answers.sha256` and the amendment, R.7 to R.7c).

> **Earlier version withdrawn.** Commits and tags up to `s6-final`, `results/s0` to `results/s6` and the scripts
> that write to `paper/` belong to an earlier draft. An internal audit found that its parser results came from annotations and
> that its latency figures were modelled (`AUDIT.md`). They are kept for the record. Please do not cite those numbers.

## Where things are

| Path | Content |
|---|---|
| `paper_vjai_v2/` | manuscript source, tables, figures, `CLAIMS.tsv` (the main numbers and their sources); not yet public, added on submission |
| `PREREGISTRATION.md`, `docs/prereg_amendment_2026-12-13.md` | registration index and the dated amendment with H1 to H9, the replication (R1 to R8) and every exploratory run |
| `EXPERIMENT_LOG.md`, `AUDIT.md` | runs, deviations and corrections; audit of the earlier draft |
| `data/s2_corpus/` | 60 BaFCo pages (CC BY-NC 4.0) and 15 synthetic Khatian pages with their tables |
| `data/s6_queries/`, `data/s7_track3/` | Track-1, Track-2 and Track-3 questions |
| `data/s8_replication/`, `results/replication/` | pages, questions, parsed text, answers and analysis of the replication (`dev`: practice pages, `test`: the 48 pages) |
| `data/s9_realforms/` | Track-5: which BaFCo form each question refers to; the 120 questions and their answers are added after the blind second annotation |
| `results/rerun/` | parsed text per condition, per-page and per-query records, derived analysis |
| `docs/history_rewrite_2026-12-29.tsv` | old-to-new commit hashes: the unpushed history was rewritten once before its first push, so hashes cited in older files map through this table |
| `scripts/rerun/` | parsing, query and timing runs; `analysis/` holds the statistics and table scripts |

## Rebuild the tables and figures (no GPU needed)

See [ARTIFACT_README.md](ARTIFACT_README.md) for the commands, the expected time and how to repeat the runs themselves.

## Licences

The code is under Apache 2.0 (`LICENSE`). BaFCo images, annotations and any text derived from them stay under CC BY-NC 4.0, and
the models have their own licences. `NOTICE` lists them. The authors' own data (questions, labels, synthetic pages and the records
derived from them) are under CC BY 4.0.

## Citation

See `CITATION.cff`.
