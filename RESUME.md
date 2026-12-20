# RESUME (state of 2026-12-21 00:55)

Review round 3 (area chair 64/100) is answered in the text and in `reviews/REBUTTAL.md`; main text 9,822 words, ledger 510 rows, 24 pages plus a 3-page supplement.
1. Running since 00:36: `run_r6.sh dev`, `run_fresh.sh`, then `run_r6.sh test` only if the practice run ended well. Every step resumes. `analysis/replication.py` stops on unfinished files, so run it with REP=test only when all test runs are done.
2. Then: apply the rules of R.5 and R.6 in `docs/prereg_amendment_2026-12-13.md`, write the results into the paper whichever way they turn out, ledger, build, commit; pytest and mypy with the GPU idle.
3. Cover letter, humanizer on changed paragraphs, round 4 with new reviewers, then phases 7 and 8 without pushing.

---

# RESUME (state of 2026-12-21 00:08)

Review round 2 is answered in `reviews/REBUTTAL.md` (area chair 63/100, `reviews/round2/META_REVIEW.md`). R.3 and R.4 are complete and in the paper (24 pages, ledger 472 rows). No run is pending.
One GPU job at a time:
2. `analysis/make_paper_assets.py`, `analysis/fig_track3.py`, `analysis/check_claims.py`, build, word count (at most 10,000; now 9,987), abstract at most 300.
3. Real-form questions: the first draft from the co-author is in `handoff/` (not in git). Nothing may be run on it until its origin is confirmed, a second native speaker has answered it blind, and the final file is registered with its hash.
4. Round 3 with new reviewers. Then Gate 2, Phase 7 and 8 without pushing. Leave stale files (`sections/08_future_work.tex`, old tables) out of the source package.
Waiting on the authors: whether a tool wrote any of the form questions, how the tag `Chat_Adjudicator` arose, how to handle private details in the unpushed history, an archive for the editors.

---

> **Update 2026-12-16 21:13 (read this first; it replaces everything below).**
> Review round 1 is done: area chair 52/100 (`reviews/round1/META_REVIEW.md`). Its ranked list is the work plan. Runs, one GPU job at a time, every step resumes:
> 1. `bash scripts/rerun/run_bx.sh`, then `bash scripts/rerun/run_c.sh` (development pages).
> 2. `bash scripts/rerun/run_rep.sh dev` (practice run of the replication; must end with `analysis exit 0`).
> 3. `bash scripts/rerun/run_rep.sh test` (the replication, registered as Section R of the amendment in ff3ceae; 8 to 13 h). **Do not open anything under
>    `data/s8_replication/test` or `results/replication/test` before its first `analysis` step has ended.** Add the SHA-256 of the test questions to Section R after it starts.
> Then: score BX and apply its withdrawal rule; `analysis/retrieval_split.py`; `analysis/rerun_analysis.py` (also with `RERUN_DEDUP=1`), `misc_numbers.py`, `make_paper_assets.py`,
> `fig_track3.py`; run the tests; rewrite abstract, introduction, results 5.1 to 5.4, discussion, conclusion and highlights around the replication; new rows in CLAIMS.tsv;
> humanizer and `prose_guard.py` against `.before_humanizer/round2`; cover letter; `reviews/REBUTTAL.md`; review round 2 with new agents.
> Sections 3, 4, 9 and the systems part of 5 are already revised (78275a8).

> **Update 2026-12-16 20:18 (read this first; it replaces everything below).**
> All experiments are finished, analysed and in the paper. No GPU job is left to run. CLAIMS.tsv passes, the PDF builds (23 pages).
> Phase 6 is under way: reviews are in `reviews/roundN/` (kept out of git through `.git/info/exclude`). After each round: fix, `reviews/REBUTTAL.md`, `check_claims.py`, build, commit.
> Then Phase 7 and 8 without pushing. `cover_letter.md` is still old.

> **Update 2026-12-16 09:49 (read this first; it replaces everything below).**
> The GPU queue is `bash scripts/rerun/run_queue5.sh`, then `bash scripts/rerun/run_queue6.sh` (never both at once; every step resumes).
> The memory sampler must run beside them: `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/rerun/gpu_mem_sampler.ps1 -Hours 14`.
> The last step of queue5, `time_psm11`, is a timing run: keep the machine idle while it runs.
> Then: if `results/rerun/pilot_b4k/pilot_b4k.json` passes, `run_followup.sh b4k`; `analysis/rerun_analysis.py` (also with `RERUN_DEDUP=1`), `analysis/misc_numbers.py`,
> `analysis/make_paper_assets.py`, `E:/Anaconda/python.exe analysis/fig_track3.py`; fill the `% PENDING` marks (`grep -rn PENDING paper_vjai_v2/sections`);
> `check_claims.py paper_vjai_v2/CLAIMS.tsv`; humanizer with `prose_guard.py`; Phase 6 reviews; Phases 7 and 8 without pushing.
> The text, abstract and highlights are current as of this time. `cover_letter.md` is still old.

> **Update 2026-12-15 22:30 (read this first; it replaces the run order below).**
> Track-3 is done: H7 and H7b not supported. New registered work: A11/L11 (H8, H8b), arm NFC, local Surya probe.
> All remaining runs: `bash scripts/rerun/run_queue2.sh` (every step resumes; run one GPU job at a time).
> After it: stage 2 of the Surya probe only if its gate passes (see the amendment), and `run_followup.sh b4k` only if the B4k pilot passed.
> Then: `analysis/rerun_analysis.py`, the same with `RERUN_DEDUP=1`, `analysis/make_paper_assets.py`, and write sections 1 and 5 to 8 and the abstract (still old text with wrong claims).

# RESUME HERE (updated 2026-12-15 18:17 BST)

**Resumed 2026-12-15 18:06.** `run_resume.sh` (remaining queue) and the GPU memory sampler are running. The 2026-12-13 notes below still
hold except where this block differs:

- Kaggle Surya v2 is complete and committed; `parse/S` is built (step 3 done).
- O corpus keys are fine (step 4 done), but O is only a partial oracle, and Track-2 has design defects that stop it telling parsers
  apart (unlinkable BaFCo queries, answers over the 24-token limit, ambiguous share questions, duplicates). See EXPERIMENT_LOG.md.
- New, registered before running: **Track-3** (H7, H7b; `run_track3.sh`) and the post-hoc **M96** arm (`run_m96.sh`).
- Order after `run_resume.sh` finishes, one GPU job at a time: `run_track3.sh`, `run_followup.sh`, `run_m96.sh`, then the `b4k` stage
  only if its pilot passes. All resume by query_id.
- Sections 3 and 4 of the manuscript are updated for the above. Results onwards are still the old text; section 5 needs the label
  `sec:res_attain`.

---

# RESUME HERE (paused 2026-12-13 22:47 BST: device switched off)

Read this file first, then `RESEARCH_STATE.md` (decisions D1–D20), `EXPERIMENT_LOG.md` and `AUDIT.md`.
The task is still the `/rigorpaper` run: make `paper_vjai_v2/` publishable, without pushing.

## 1. State at pause

**Finished and on disk** (`results/rerun/`):
- E1/E2 parsing and ingestion: P0, P3, P5, P2, the co-residency probe, and the exploratory G arm (`routes_grid.json`).
- Track-2 e5h runs: P5, A, B, L, O.
- Track-1 e5h runs: P5, A, B, O, L.
- Track-2 bm25 runs: P5, A.

**Interrupted:**
- `qa/t2_P5_gold_RES_1.5b.jsonl` has 54 of 300 queries. Every line parses, and the run resumes by query_id.

**Not started:**
- The gold arm for A, B and L.
- Placements P0, P1 and P2.
- lat20 repeats r1–5 for RES, P0, P1 and P2.
- The 3B generator on t2 and t1.
- `rerun_analysis.py`.

**Stopped:**
- `run_all.sh`.
- The GPU memory sampler (`gpu_mem_counters.csv` covers everything up to 22:47).
- The Kaggle watcher.

**Kaggle Surya v2** (`ACCOUNT/zcr-surya-ocr`, a teammate's account, transformers pinned to 4.56.2):
- It was QUEUED on Kaggle at the pause and runs on Kaggle's side.
- The files now in `results/rerun/kaggle_surya/` are from the **failed v1** (`pad_token_id` error, no `surya_lines.json`). Do not use them.

**Uncommitted:** the result folders listed by `git status`, and this file plus `scripts/rerun/run_resume.sh`. They are committed together with this note.

## 2. Next steps, in order

1. **Restart the memory sampler** in the background, so the new runs are monitored the same way:
   ```
   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/rerun/gpu_mem_sampler.ps1 -Hours 16
   ```
2. **Finish the queue**, about 6–7 h on the GTX 1650:
   ```
   bash scripts/rerun/run_resume.sh > results/rerun/logs/run_resume.log 2>&1
   ```
   - Do not re-run `run_all.sh`: its e1 steps rewrite the ingestion summaries.
   - Log in `EXPERIMENT_LOG.md` that the P5 gold arm was split across two sessions at query 54. The arm is exploratory; its latencies are not comparable across the break.
3. **Check Kaggle v2**:
   ```
   export KAGGLE_CONFIG_DIR="<teammate credentials folder>" PYTHONUTF8=1 PYTHONIOENCODING=utf-8
   /e/Anaconda/Scripts/kaggle kernels status ACCOUNT/zcr-surya-ocr
   /e/Anaconda/Scripts/kaggle kernels output ACCOUNT/zcr-surya-ocr -p results/rerun/kaggle_surya --force
   ```
   - On COMPLETE: check that `surya_lines.json` has 75 pages and that `env.json` shows transformers 4.56.2 on a T4. Commit and log.
   - On ERROR: make one more minimal fix. If it fails again, report the S arm as "not run" in the paper.
   - Kaggle gives accuracy only: never report timing or memory measured there.
4. **Check the O corpus**: the partial R@1 was 0.03, which is suspicious. Confirm that the keys from `build_full_corpora` match the ids from `pages()` before trusting the O numbers.
5. **Follow-up queue**, after step 2:
   ```
   bash scripts/rerun/run_followup.sh
   ```
   - It runs G, the S query runs (if `surya_lines.json` exists) and the B4k pilot.
   - Read `results/rerun/pilot_b4k/pilot_b4k.json`. Only if it passes, run `bash scripts/rerun/run_followup.sh b4k`. Otherwise report truncation as a limitation.
6. **Analysis**:
   ```
   python analysis/rerun_analysis.py
   RERUN_DEDUP=1 python analysis/rerun_analysis.py
   python analysis/make_paper_assets.py
   ```
   Use the zerocloud env with `-X utf8`.
7. **Write the paper**:
   - Write Results, Discussion with limitations, Introduction, Abstract (150–300 words), keywords, highlights and Conclusion in `paper_vjai_v2/sections/`.
   - Remove the stale old tables and figures from the `main.tex` inputs.
   - Reach ≥ 6,000 words.
   - Then run `CLAIMS.tsv` + `check_claims.py`, the humanizer with `prose_guard.py`, and an xelatex/bibtex build.
8. **Phase 6**: three fresh reviewers (methods, domain, reproducibility) plus the area chair each round, and `reviews/REBUTTAL.md`. Commit after each round.
9. **Phase 7/8, no push**:
   - Build the PDF and source in a clean folder, plus the arXiv tarball checked with `arxiv_check.py`.
   - Write the cover letter, 3–5 reviewers without conflicts, the submission checklist and the release commands.
   - Flag that VJAI is not Q1 and the possible dual submission with TALLIP.

## 3. Results so far (preliminary; full numbers in EXPERIMENT_LOG.md)

- **Verdicts:** H1, H1b and H4 are not supported; H2 is falsified (speedup 1.17, classifier 52.9 ms); H6 is supported. H3 and H5 are still pending.
- **Story:** the honest negative result. The VLM parser improves structure (Khatian TEDS +0.24) but not QA:
  - EM is 0–4.6% on 108 answerable queries;
  - Track-2 has 52 duplicated queries;
  - the failures are at retrieval and parsing.
- **What the user said** (2026-12-13):
  - Make the negative paper Q1-grade the rigorpaper way.
  - Kaggle is allowed only through a teammate's account (`<teammate credentials folder>`), with consent. Never use the user's own account.

## 4. Waiting on the user

- A second native Bengali speaker to fill in `data/s6_queries/iaa_sample_blind.csv`, saved as `iaa_sample_labelled.csv`. Then run `analysis/iaa.py`.
