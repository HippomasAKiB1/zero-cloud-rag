> **Start from [RESUME.md](RESUME.md).**

# RESEARCH_STATE

Started: 2026-12-13 (rigorpaper session). Owner of decisions below: lead-researcher agent, logged for the authors.

## Phase
Phase 0 (audit) done -> fixing (Phases 2-4 re-runs) -> Phase 6 review loop -> Phase 7/8 (no push).

## Repository map

### Manuscript packages (kept unchanged)
| Folder | Tracked in git | Template / venue | Built | Status |
|---|---|---|---|---|
| `paper/` (`tallip_main.tex`, `tallip_submission.zip`) | **No** (`.gitignore: paper/`) | ACM TALLIP (acmart) | 2026-12-04 12:16 | older package |
| `paper_vjai/` (`main.tex` + `config/`, `frontmatter/`, `sections/01..09`, `tables/`, `figures/`, `cover_letter.md`, `vjai_submission.zip`) | Yes (commit 9a71ca3) | Vietnam Journal of Artificial Intelligence (VJAI), LaTeX recreation of the journal Word template, xelatex, IEEEtran refs | 2026-12-04 12:49 | **latest -> working base** |

Target journal: **VJAI** (clear from the latest package and its cover letter). New improved package goes to `paper_vjai_v2/` (tracked).

VJAI author guide (read 2026-12-13, vjai.org.vn/en/vjai/guide-for-authors): Original Research 6,000-10,000 words excl. refs/tables/figs;
abstract 150-300 words; 5-7 keywords; 3-5 highlights optional; IEEE references; Data Availability Statement required (4 allowed forms);
code/model availability encouraged; funding + competing-interest statements required; AI-use disclosure required; single-blind, >=2 reviewers;
no fees (diamond OA), CC BY 4.0; cover letter and suggested reviewers optional; OJS submission only.
VJAI is a new journal (Vol 1 Issue 1 published 2026-12-08); no indexing database listed. **It is not a Q1-ranked journal**; the Q1 rubric is used
as the quality bar only.

### Where each table and figure of `paper_vjai/` comes from
| Item | Source file | Producer | Audit finding |
|---|---|---|---|
| Table 1 hardware (`table1_hardware.tex`) | `results/s0/hardware_fingerprint.json` | `scripts/generate_paper_tables.py` | real |
| Table 2 parser (`table2_parser.tex`) | `results/s2/parser_structure.json`, `parser_qa.json` | `scripts/run_s2_parser_benchmark.py` | **Condition B = ground truth copied in (A1)** |
| Table 3 embedder (`table3_embedder.tex`) | `results/s3/embedder_comparison.json` | `scripts/run_s3_retrieval_benchmark.py` | hybrid row uses GT-injected corpus |
| Table 4 verifier (`table4_verifier.tex`) | `results/s4/verifier_comparison.json`, `abstention_calibration.json` | `scripts/compare_verifiers.py`, `calibrate_abstention.py` | in-sample threshold |
| Table 5 policy matrix (`table5_policy_matrix.tex`) | `results/s5/policy_matrix.json` | `scripts/run_s5_policy_matrix.py` | **latency/VRAM/OOM modelled, not measured (A3)** |
| Table 6 Track-2 (`table6_track2_eval.tex`) | `results/s6/final_metrics.json` | `scripts/run_s6_final_eval.py` | **policy is a label; EM counts abstentions (A4)** |
| Inline tables (query-type, parser bins, fusion, ingestion, tau sweep) in `sections/05_results.tex` | s4 `end_to_end.json`, s2, s3 `fusion_comparison.json`, s2 `h_*.json`, s4 calibration | typed by hand in .tex | |
| Fig. VRAM ceiling (TikZ in `01_introduction.tex`) | S0 aggregates + hand values | hand | mixes measured and assumed values |
| Fig. architecture, state machine, Algorithm 1 (TikZ) | - | hand | describes classifier not used in experiments |
| Fig. qualitative_parser.pdf | `scripts/generate_figures.py` | HTML | **Condition B panel hand-typed (A2)** |
| Fig. pareto_front.pdf | `results/s5/policy_matrix.json` | `scripts/generate_figures.py` | inherits A3 |

Raw evidence that is real: S0 NVML calibration (3 runs/scenario), S2 H_hybrid and H_gating per-page timings (single run, 10/12 pages),
Track-1 retrieval on Condition A (Tesseract), S4 per-query records, verifier latency.

## Decisions log
- 2026-12-13 D1: Work on `paper_vjai/` (newest, committed). Do not touch `paper/` or `paper_vjai/`; new package in `paper_vjai_v2/`.
- 2026-12-13 D2: Target VJAI and its author guide; report its non-Q1 status to the user; Q1 rubric = internal bar.
- 2026-12-13 D3: Amendments follow repo convention: append dated rows to `docs/PREREG_AMENDMENTS.md` (+ root `PREREGISTRATION.md` pointer
  file per skill), local tag per amendment, committed **before** each new run. Tags are local only (no push).
- 2026-12-13 D4: Generator is greedy (temperature 0) -> accuracy is deterministic; uncertainty = bootstrap/McNemar over queries;
  latency uncertainty = >=5 repeated timed passes.
- 2026-12-13 D5: The GT-injected "Condition B" corpus is retained only as a labelled *oracle upper bound*, never as a parser result.

- 2026-12-13 D6: User answered Q1: a native-speaker co-author checked all 300 Track-2 labels against the scans
  ("Chat_Adjudicator" is the tool tag). Paper: "human-adjudicated by a single annotator after an LLM pre-fill; no IAA".
- 2026-12-13 D7: E5 runs on CPU (documents and queries) in the re-runs: keeps the GPU for the generator, makes query-encoding
  latency part of E2E, and removes the unmeasured "E5 on GPU, 542.8 MB" figure.
- 2026-12-13 D8: Citation attached = top-1 retrieved id (the old harness attached the gold id when it was in the top-2).
- 2026-12-13 D9: BaFCo "ground truth" text is Tesseract on human boxes (silver) and its table cells are placeholders, so BaFCo
  structure is scored by column-header recall only; true TEDS only on the 15 synthetic Khatian pages.
- 2026-12-13 D10: Amendment + frozen code committed 9d6ee0c, local tag `v3.6-prereg-audit-reruns` (not pushed).
- 2026-12-13 D11: Literature: 1 citation-verifier + 2 scouts launched (edge serving; Bengali doc QA + abstention).
  Five references in the old bib look fabricated or mis-identified (BaFCo/KhatianDoc arXiv ids, MaestroRAG, Selim 2026, Kim 2026).
- 2026-12-13 D12: Verified bib done (`paper_vjai_v2/lit/references_verified.bib`, report `verify_report_final.md`): 31 ok, 22 fixed,
  1 dropped (kim2026offline4gb: no primary record), 8 added. Spot-check by me: arXiv 2607.05614 = "BaFCo…" by Azad et al. (matches);
  DOI 10.1007/978-3-032-37335-9_22 resolves at Crossref (Springer). Manuscript must: re-scope MaestroRAG sentences (edge devices),
  MobileRAG first author Loo, cite wang2024me5 for multilingual-E5, RRF → cormack2009rrf. KhatianDoc data unreleased.
- 2026-12-13 D13: Florence loader OOM was sporadic; per-tensor fallback added before any data (b4181d4). P0 launched.

- 2026-12-13 D14: Frozen classifier routes 75/75 scans to GPU (no text layer -> char_count 0); P5 = B. Logged before P5 data. Exploratory X1 grid-routing (G) registered.
- 2026-12-13 D15: GPU runs power-capped (30 W of 50 W) and thermally limited; not changed; reported as operating state. Shared-memory sampler added (WDDM sysmem fallback) -> no spill observed (shared max 125-146 MB in every step).
- 2026-12-13 D16: Track-2 has 52 duplicate queries (72 distinct answerable). Confirmatory on pre-registered set; post-hoc dedup sensitivity (RERUN_DEDUP=1 -> analysis_dedup/).
- 2026-12-13 D17: EM hits on Track-2 hybrid come only from wrong pages (shared synthetic Khatian values); post-hoc em_gold_page reported.
- 2026-12-13 D18: Florence-2 hits 1,024-token cap on 67/75 pages. Post-hoc B4k arm (4,096 cap) gated by a 3-page pilot; runs after run_all on the laptop. Confirmatory H1 stays on B.
- 2026-12-13 D19: Post-hoc failure breakdown: BaFCo answerables fail at retrieval or parse, never reach generation; Khatian mixes parse and generation. -> Exploratory Surya OCR arm S on Kaggle (user authorised a teammate's account; private dataset/kernel), accuracy only.
- 2026-12-13 D20: Blind IAA sample (60 distinct queries) + analysis/iaa.py registered; needs a second native Bengali speaker (user action).
- 2026-12-15 D22: New framing after H8/H8b. The paper no longer claims a residency scheduler or a parser gain. Main message: on clean Bengali record tables, what limits offline QA is first whether the OCR reads the key cells, then whether the text keeps rows together, then whether a 1.5B model picks the right row; Tesseract's sparse-text setting does more than a GPU region detector. Systems part (placement, memory, gating) stays as measured support. Surya is exploratory evidence, not the headline. Working title: "Readable Text First: OCR, Layout and Model Placement in Offline Bengali Form Question Answering on a 4 GB Laptop". To be confirmed by the user at Gate 2.
- 2026-12-15 D23: H1/H1b verdicts stay as registered, but the text says next to them that their baseline used Tesseract's default segmentation and that B's structure advantage disappears against L11. H8 is claimed for clean tables only; BaFCo header recall shows no clear L11 gain. H8b is called a layout effect only if the gold-page runs agree.

- 2026-12-16 D24: H8b keeps its verdict, but the text says that 17 of its 20 gained questions ask for the rent. H9 (S against the same words without table structure, outside the rent column) was registered to separate the explanations; supported.
- 2026-12-16 D25: SR shows that rows on one line and marked cells both matter, so the claim is about table structure. Working title: "Readable Cells and Intact Rows: ..." (to confirm with the user at Gate 2).
- 2026-12-16 D26: The sparse-text mode lowers Track-2 F1 and fails on damaged pages. Both are in the abstract; it is not recommended as a default.
- 2026-12-16 D27: "Flat readable text scores 5 % or less" is limited to the 1.5B generator, because the 3B model gets 25.8 % from A11.
- 2026-12-16 D28: Surya reads all pages on the laptop but overflows 4 GB by about 2.4 GB. Reported as "runs, does not fit". The half-precision recogniser is queued.
- 2026-12-16 D29: `paper_vjai_v2/CLAIMS.tsv` ties 212 numbers to their sources; `analysis/misc_numbers.py` reproduces the ones no table carries.
- 2026-12-16 D30: D28 was wrong. Surya's shared-memory use comes in bursts (19 % of samples above 200 MiB), not during the whole run. Text corrected.
- 2026-12-16 D31: Working title is now "Readable Cells and Table Structure: ...", because rows without cell marks do not help the 3B model. Confirm at Gate 2.
- 2026-12-16 D32: Phase 6 round 1 started: three independent reviewers (methods, domain, reproducibility), then an area chair.
- 2026-12-16 D33: Round 1 area chair: 52/100, not ready. Main causes: region detector cut off by its token limit, one page template, no baseline without a language model. All three are being tested.
- 2026-12-16 D34: The replication (Track-4, 48 new pages, four layouts) becomes the main evidence of the paper if it runs through; the old 15 pages count as development data.
- 2026-12-16 D35: Registration of the replication is a local commit only. A third-party deposit (OSF or Zenodo) would publish material, which the user has not allowed, so the paper says that no third party stamped the dates.
- 2026-12-16 D36: Condition C keeps `ben+eng`; Bengali alone read 77 % instead of 78 % of the practice cells.
- 2026-12-17 D37: Replication outcomes applied as registered: R1, R2, R5, R6, R7 supported; R3, R4, R8 not. The paper leads with keeping a row's cells together (R1, R2, R6), cell crops (R5) and lookup (R7); the sparse-mode and detector-against-Tesseract claims are withdrawn.
- 2026-12-19 D38: The failed R3 is explained by the double frame around the first 15 pages (R.2); reported as a post hoc finding.
- 2026-12-19 D39: New working title "Rows Kept Together: ..." with "Synthetic" in it; to be confirmed by the user at Gate 2.
- 2026-12-19 D40: The per-column table of Track-3 and the old factorial figure left the paper for length; scripts still produce them.
- 2026-12-19 D41: The user confirmed that the earlier version was never submitted anywhere (ACM TALLIP included) and that both authors have reviewed the code and text and will review everything again before submission.
- 2026-12-19 D42: Title chosen after the user asked for a less typical one: "What a Table Loses When Its Words Survive: ...".
- 2026-12-19 D43: Real-form questions: Mahedy writes about 100 questions by hand on the 60 BaFCo pages (handoff/Mahedy_form_questions.zip, not tracked). A second native speaker answers them blind. The tests are registered after the questions are fixed and before any system run on them.

## Open questions for the user
- (answered) Q1 Track-2 adjudication: human, all 300.
- Is the earlier manuscript still under review at ACM TALLIP? It must be withdrawn or decided before this one is submitted.
- Second native Bengali speaker for `data/s6_queries/iaa_sample_blind.csv`.
- New questions on the real forms, checked by two native speakers. This is the largest remaining gap.
- Title (Gate 2); target journal: VJAI is new and not Q1.

## Next step
(as of 2026-12-28 14:16) Waiting for the blind second annotator (new co-author; pack handoff/blind_annotation_task.zip). Then, in order:
1. Time stamp: done by the push of 2026-12-28 19:40 UTC (D65); OSF/Zenodo optional.
2. `make_track5.py --merge <filled sheet>` writes data/s9_realforms/track5_merged.jsonl; commit it with its SHA-256 as a dated line under R.7c; only then `python analysis/realforms.py` (scoring, once).
2b. Remove the Track-5 block from .gitignore and commit the 38 withheld files (D62), check them against t5_answers.sha256 and the two hashes in the amendment (R.7, note under R.7c). Manuscript edits are committed in paper_vjai_v2/.git (D63).
3. Fill every \TBA (abstract, intro, 5.6, 6.5, 7, author list, CRediT, cover letter x2) in the registered wording; report agreement, primary n, T5-1 with interval, all R.7/R.7c exploratory sets; ledger rows; keep body <= 10,000 (now 9,793) and abstract <= 300 (now 280).
4. Round 5 with fresh reviewers + area chair; humanize changed paragraphs; prose_guard; check_claims; rebuild.
5. History rewrite (D53) after the time stamp; Phase 7/8 (arxiv_check, release commands, checklist, final report).

- D21 (2026-12-15 18:17): Track-2 is kept and its verdicts stand, but it is not used as evidence that parsers do or do not differ, because its
  questions cannot show it. Track-3 (registered before running) carries the parser comparison. M96 and the attainability table are exploratory.

- 2026-12-21 04:28 D50: Authors' statements received. Track-2 pre-fill and the tag `Chat_Adjudicator` came from an Antigravity session; the first author checked every label. The co-author wrote the real-form questions by hand and used an AI tool only to tidy the sheet. Both are now stated in 4.3, Supplement S2 and the declarations.
- 2026-12-21 04:28 D51: R.5 passes its rule (fresh generator: S-SF +35.9, 31.0 to 41.2, page p < .001); written into 5.1.
- 2026-12-21 04:28 D52: Real-form test registered as R.7 (a9e15e7) before any run and before blind second answers: 120 questions, 60 BaFCo pages, token F1 primary because many answers are lists, 96 tokens, rule T5-1 on S-SF with 1.5B. Blind sheet in `handoff/akib_blind_check.zip`.
- 2026-12-21 04:28 D53: Unpushed history will be rewritten to remove the teammate's account name and paths, as the authors decided ("do what's best"); done last, after round 4 and with the GPU idle, in a fresh clone, keeping dates; an old-to-new hash table goes into the repository.
- 2026-12-21 09:51 D54: R.6 passes both registered rules (Gemma S-SF +42.2, second wording +39.6); no claim narrows. Added checks go into Table 13 as rows marked "+", apart from R1-R8, because the amendment's R.5/R.6 names would clash with the replication's R5/R6. The fresh-generator upper bound is printed 41.1 (stored 41.15), as in the table. The discussion heading becomes "One machine, small models".
- 2026-12-21 10:00 D55: Track-5 generation started before the second annotator's answers, under R.7a: generation does not read the references and analysis/realforms.py re-scores raw answers from the reference file present when it runs; outputs stay unopened until the merged file's SHA-256 is committed. Reason: the GPU was idle and the annotator's timing is not ours to set.
- 2026-12-21 10:00 D56: Word convention for VJAI's 6,000-10,000 limit: sections 1-8 without tables, figures, captions, references and declarations (scratchpad wc.py); stated in the submission checklist.
- 2026-12-21 14:31 D57: Track-5 generation complete; SHA-256 of all answers, summaries and logs committed unopened (dd10934).
- 2026-12-28 13:23 D58: The first author has seen the first annotator's answers, so is not blind. A new native-speaker co-author will be the blind second annotator, as R.7 requires (no amendment needed: R.7 names a second native speaker who has not seen the answers). Pack: handoff/coauthor_blind_annotation(.zip), the unchanged blank sheet (SHA-256 817c846e…) with plain instructions, a no-AI-tools rule and an author-information form.
- 2026-12-28 13:23 D59: Manuscript finalised for the supervisor with Track-5 described in full (design, rule T5-1) and its results marked \TBA in red: abstract last sentence, introduction, Section 5 (sec:res_t5), the real-forms limitation, conclusion, cover letter, third author in metadata and CRediT. CRediT corrected: the first author, not the second, checked the Track-2 labels (matches Section 4 and the user's statement).
- 2026-12-28 14:16 D60: Round 4 (reviewers 77/77/72.5, area chair 70, about 78 expected after list (a)). List (a) done in e459c0c; pre-scoring code and registration in R.7b (26a3546) and R.7c (7050e09), written although D58 judged no amendment necessary, because the analysis code, merge path and stored bytes changed. Round 5 deferred until Track-5 is scored, since the area chair cleared the draft for the supervisor and the remaining points depend on Track-5 and outside actions. Supervisor pack: handoff/for_supervisor_2026-12-28.zip (clean build in handoff/supervisor_draft_2026-12-28/).
- 2026-12-29 01:19 D61: Blind second annotator chosen (a teammate of the first author who does not use GitHub). Pack rebuilt as handoff/blind_annotation_task.zip (SHA-256 2934332e414cbb94...), same 63 files as coauthor_blind_annotation.zip with forward-slash paths so it unpacks on any OS; README gains two lines (no tools needed; how to send back). Blind sheet unchanged (817c846e). The old zip is kept.
- 2026-12-29 01:31 D62: The user asked for origin/main to be brought up to date. Before the first push of the 117 local commits the unpushed range was rewritten once (git-filter-repo, --refs origin/main..main, dates kept): a teammate's Kaggle account name and path replaced by placeholders (D53 done), and the 38 Track-5 answer files (track5.jsonl, the co-author's question sheet, 12 answer files, 12 summaries, 12 logs) removed from history, so the public repository does not show the first annotator's answers while the second annotation is blind. t5_answers.sha256 and the amendment stay; all 36 hashes and track5.jsonl (8eef0aae) re-checked on disk. The files stay on disk, are ignored in .gitignore, and are added back in an ordinary commit after the merge. Old-to-new map: docs/history_rewrite_2026-12-29.tsv; tags v3.7, v3.8, v3.9 moved; backup: branch backup/pre-rewrite-2026-12-29 and a bundle outside the repository. The draft manuscript with its TBAs becomes public with the push (superseded by D63).
- 2026-12-29 01:39 D63: The user asked not to push the manuscript and left the rest to us ("do whats best"). A second filter-repo pass over the unpushed range removed paper_vjai/ and paper_vjai_v2/ (92 files; commits that touched only them kept, now empty); both folders are ignored and stay on disk. paper_vjai_v2/ keeps its history in its own local repository (paper_vjai_v2/.git, 51 commits, built with --subdirectory-filter), where later drafts are committed; it is added to the public repository on submission. README and ARTIFACT_README say so. docs/history_rewrite_2026-12-29.tsv now maps the original hashes to the final ones; tags v3.6, v3.7, v3.8 and v3.9 (cited in the declarations) moved. Parsed BaFCo text is pushed unmasked: the same e-mails and numbers are on the BaFCo images already public, masking would change files the analysis hashes, and the data statement discloses them.
- 2026-12-29 01:50 D64: After the first push: CI (first run ever) failed on mypy's unused-ignore in qa_harness.py (llama_cpp absent in CI); ignore code widened. analysis/fig_arrangements.py had a backslash inside an f-string, a syntax error on Python 3.11; moved out. Hash of questions_coauthor.xlsx recorded under R.7c (it was nowhere); -text for track5_merged.jsonl added before the merge. README brought up to date (Track-5 still open and withheld, data/s9_realforms row, hash map, CC BY 4.0 for own data, paper_vjai/ no longer named). Answer strings of track5.jsonl occur in pushed files only as OCR text of the forms and earlier query files, not as the annotation.
- 2026-12-29 01:56 D65: GitHub's server-side push record (activity API) is the public time stamp of the registration through R.7c, t5_answers.sha256 and the two amendment hashes, before any scoring: 2026-12-28T19:40:36Z a2acc81->157a430; 2026-12-28T19:50:11Z 157a430->f6a1397; 2026-12-28T19:52:12Z f6a1397->76a6486; 2026-12-28T19:54:41Z 76a6486->a24795f. OSF/Zenodo remains optional. CI green from a24795f (parser extra and CPU torch in CI; repository root on the test path; two mypy fixes). Never push with --all, --mirror or --tags: backup/pre-rewrite-2026-12-29, rewritten-main and rewritten-main-2 hold removed content.
