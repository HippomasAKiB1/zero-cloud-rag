# EXPERIMENT_LOG

Protocol: `PREREGISTRATION.md` → `docs/prereg_amendment_2026-12-13.md`. Earlier sprint logs: `docs/S0_REPORT_MEASURED.md` … `docs/S5_REPORT.md`.
Every crash, rerun and deviation is logged here with date and reason.

## 2026-12-13
- Audit (`AUDIT.md`) found modelled/oracle numbers in the manuscript; amendment A-2026-12-13 written and committed before re-runs.
- Model weights (public HF repos) re-downloaded: the HF cache had been cleared. Windows denied hub symlinks (WinError 1314),
  so snapshots were placed in plain folders under `E:/hf_models/` (`florence2large`, `e5base`, `nli`); scripts use these when present.
- GPU idles at ~79 °C on this laptop; the harness pauses above 87 °C until < 80 °C and logs pauses in `results/rerun/thermal_pauses.jsonl`.
- First P0 attempt stalled in the thermal guard (GPU idle 87 °C > 87 °C rule, release < 80 °C never reached); no page parsed, killed. Thermal rule moved to ≥ 92 / ≤ 88 °C (slowdown 94 °C); P0 exempt (CPU only). Logged in the amendment §8 before re-launch.
- GPU pilot (2 pages, scratch output, not used in any result): bulk `model.to("cuda")` for Florence-2 raised OutOfMemoryError once with ~1.8 GB reported free (WDDM); a retry loaded in 7.4 s. `load_florence` now falls back to per-tensor moves on OOM (same weights, same dtype; no effect on outputs). Pilot pages hit the frozen 1024-token Florence cap (n_tokens 1025), so B can be truncated on dense pages; truncation rate will be reported, cap not changed.
- P0 (Tesseract A + L, 75 pages) finished: 0 errors, median 1.77 s/page, total 140.6 s.
- Query pilot (Track-1 lat20, corpus A, scratch dir, not used): 0 errors, peak 1814 MB; generation dominates e2e (0.4-7.8 s).
  Prompt check: 3850-token Bengali prompt took 18.2 s with all layers on GPU vs 24.9 s on CPU (Qwen tokenises Bengali at about one token per character).
- GPU operating state (nvidia-smi, on AC, Windows "Balanced"): enforced power limit 30 W (default 50 W), "SW Power Cap" and "SW Thermal Slowdown" active, 88-89 °C near idle, SM clock 1380 of 1785 MHz.
  This is the machine's own power management; not changed. `run_all.sh` now appends a GPU-state line before each step to `results/rerun/gpu_state.csv`. All latencies are reported as measured under this state.
- Qwen2.5-3B GGUF SHA-256 recorded in `models/README.md`.
- 2026-12-13 ~15:00, during P3, before `ingest_P5.jsonl` existed: dry classification of all 75 pages with the frozen
  `AdaptiveGatingClassifier` routes 75/75 to the GPU. Reason (code behaviour, not a deviation): `char_count` is read only from a
  PDF text layer, so it is 0 for the `.jpg`/`.png` scans; the CPU branches (char_count >= 150, or >= 50) never fire and 55 pages
  take the "low text density" GPU fallback. The grid rule (table_score >= 0.08 or h_lines >= 4 and v_lines >= 2) fires on
  20 pages: 15/15 Khatian, 3/30 BaFCo table-dense, 2/30 BaFCo text-dense. `h_line_threshold=8` is defined but unused (literal 4).
  Consequence: the P5 corpus equals B, so every `--corpus P5` query arm duplicates its B arm (kept: a determinism check);
  H2's accuracy conditions hold by construction and its speedup reflects load-once, not gating. Rule applied as written.
- Monitoring addition (no effect on any result): `scripts/rerun/gpu_mem_sampler.ps1` logs Windows "GPU Adapter Memory"
  dedicated/shared usage every 2 s to `results/rerun/gpu_mem_counters.csv`, started 14:58 during P3 (P0 not covered, P3 partly).
  Reason: a pre-run diagnostic showed cudaMalloc succeeding to 6000 MiB on the 4 GB card (WDDM sysmem fallback), so NVML
  peak <= 4096 MB and 0 OOM cannot show oversubscription. NVIDIA adapter = luid ..._00018101 (shared ~130 MB at P3 start).
- Pre-fill provenance: `data/s6_queries/unannotated_track2.jsonl` has empty answers and null support levels (300/300); the
  LLM pre-fills were not saved. Only question-type agreement is recomputable (168/300 = 56%); the manuscript's 98% / 6/300 / 55% are dropped.
- Text errata in the amendment (code unchanged, the frozen code is what runs): §2 describes the classifier as
  "S_table >= 0.08 or N_h >= 8"; the frozen `gating.py` uses s_table = (1.5 N_h + 3 N_v)/100 >= 0.08 or (N_h >= 4 and N_v >= 2),
  then text-density branches (see entry above). §6 lists `scripts/rerun/e2_ingest.py`; ingestion was implemented inside
  `e1_parse.py --policy` from the start (tag v3.6-prereg-audit-reruns contains no e2_ingest.py). §3 "temperature > 87 °C" was superseded by the logged ≥92/≤88 rule.
- Analysis fix before any query data (15:05): `abst_metrics(tau)` and cross-fitting now use p < max(tau, 0.30), because the
  verifier also drops answers it labels Unsupported (p < 0.30); without this, re-thresholding below 0.30 misstated abstentions.
  Added `exploratory()` (per-partition/language breakdowns, Track-1 answer-in-query split, X1 pairs, P5-vs-B identity check,
  routing confusion, Florence-2 token-cap rate, lat20 repeat spread, shared-memory rise per step) -> `analysis/exploratory.json`.
- 2026-12-13 19:49, after the first Track-2 runs (A, L, B, P5) were read: Track-2 contains duplicate queries. Only 248 of 300
  (doc_id, query text) pairs are distinct (42 groups, 52 extra copies); answerable 72 distinct of 108 (Khatian 27 of 62),
  unanswerable 176 of 192; 2 duplicate groups carry conflicting labels. Greedy decoding gives duplicates identical outputs, so
  they add weight but no information. Decision: confirmatory verdicts stay on the pre-registered set (n = 108 / 300 as listed);
  a POST-HOC sensitivity analysis (first occurrence of each (doc_id, query text) kept) re-computes every verdict and headline
  number; any verdict that changes is reported as not robust. Labelled post hoc because the duplicates were found after data were seen.
- Ingestion results: P2 3049 s (75 loads), P3 2815 s, P5 2599 s (75/75 GPU, as predicted), 0 OOM, 0 errors, NVML peak <= 2373 MB.
  Co-residency probe: Florence-2 + Qwen-1.5B resident together, 3272 MB after both loaded, NVML peak 3734 MB, no OOM.
  X1 composed ingestion (20 GPU pages): 877.8 s.
- 19:55: H6 evidence check: Windows shared usage on the NVIDIA adapter peaked at 125-146 MB in every step (same range for
  1.6 GB query steps and the 3.6 GB co-residency probe), so no spill to shared memory was observed. B's Track-2 zero EM was
  inspected: answers fail on crop-OCR character errors (e.g. "AS", "গণ্তা" for "গণ্ডা"), not on normalisation.
- `e1_parse.py` takes FLORENCE_MAX_NEW_TOKENS (default 1024 = frozen B; 4096 writes parse/B4k and ingest_P3_4k*) and now also
  records `ended_eos` and `dup_quads` per page (new fields only). `scripts/rerun/run_followup.sh` (stage 1: G arms + B4k pilot gate;
  stage b4k: only if the pilot passes) runs after run_all.sh.
- 20:05 POST-HOC metric `em_gold_page` (EM and the cited top-1 page is the gold page), added after reading Track-2 outputs:
  the synthetic Khatian pages reuse share values across pages, so EM can be hit from a wrong page (e.g. q_track2_145 answered
  exactly from khatian_synthetic_12, gold _05; the verifier passed it at 0.71 because it checks the cited page). On hybrid
  retrieval, em_gold_page = 0 for A, L and B (all 3, 5 and 0 EM hits come from wrong pages). Reported as post hoc.
- 20:20 Kaggle (a teammate's account, with the user's statement of consent; credentials only via KAGGLE_CONFIG_DIR, never copied):
  private dataset `ACCOUNT/zcr-rerun-pages` (75 page images + pages.json) and private kernel `ACCOUNT/zcr-surya-ocr`
  (scripts/kaggle/surya_ocr/, Surya 0.17.1, T4 requested). Output goes to results/rerun/kaggle_surya/; condition S is built
  locally by scripts/rerun/build_surya_corpus.py; S query runs are queued in run_followup.sh stage 1.
- Failure breakdown (post hoc, e5h runs, answerable Track-2): A BaFCo {retrieval 31, parse 15}, Khatian {parse 23, retrieval 13,
  generation 26}; L BaFCo {retrieval 29, parse 16, generation 1}, Khatian {parse 33, retrieval 8, generation 21}; B BaFCo
  {retrieval 21, parse 25}, Khatian {parse 38, retrieval 11, generation 13}. No query fails at the 3,500-character cut.
- Kaggle kernel v1 failed before any page (transformers 5.x on the Kaggle image: `SuryaDecoderConfig` has no `pad_token_id`);
  v2 pins transformers==4.56.2 (within surya 0.17.1's `>=4.56.1`). Environment: Tesla T4, Python 3.13, torch 2.11.0+cu130.
- 2026-12-15 18:13 Resumed after the pause of 2026-12-13 22:47 (device off). The exploratory P5 gold arm is split across two sessions at query 54;
  its latencies are not used. About 0.9 GB RAM was free at the restart (browser, editor and chat client open).
- Kaggle kernel v2 completed: 75/75 pages, transformers 4.56.2, surya 0.17.1, Tesla T4. Condition S built locally (median 57 lines/page).
- O corpus check: keys match all 75 pages. The R@1 of 0.03 seen part-way was query order (BaFCo queries run first). Per partition,
  answerable R@1 is 0.58 (Khatian) and 0.02 (BaFCo).
- FINDING (benchmark validity): BaFCo queries name the page only by dataset index ("Form 1424"), which is printed on no page, so
  page retrieval from text is impossible for any parser. 33 of 108 answerable references exceed the 24-token generation limit.
  33 of 62 Khatian references are composites that are not verbatim even in perfect text. EM is therefore near its floor by
  construction and cannot separate parsers well. See the amendment row of the same time; O is mislabelled as an upper bound on BaFCo.
- 2026-12-15 18:16 Correction: the 18:13 entry says 33 Khatian references are composites "not verbatim even in perfect text". Wrong cause: the O text omits
  mouza and J.L. number (30 queries ask for them; Surya's text contains the fields on all 15 pages). Many share references are lists of
  values, and share questions do not say which of the 6-8 tenants they mean. Track-3 (data/s7_track3) was registered in response.
- `e3_query.py` gained --max-tokens (default 24, unchanged behaviour) and --track t3 while run_resume.sh was running; existing arms unaffected.
- 2026-12-15 18:20 The user closed other applications (editor still open). RAM during t2 A gold: 1.16 GB available, page-ins at most 104 pages/s
  (about 0.4 MB/s) over 20 s, page file 8 %: no memory pressure. No working-set trimming was done, because it would page the models out.
- 2026-12-15 21:17 run_resume.sh finished, exit 0. Verdicts: H1, H1b, H4, H5 not supported; H2 falsified; H3, H6 supported. H5 is 0 vs 0 EM (floor).
  H4: abstaining on every query would give precision 192/300 = 0.64, so 0.706 is only a little above that.
- H3 check: the 100-query RES run is from 2026-12-13 and the placement runs from 2026-12-15, so it is confounded with the session. The five
  interleaved lat20 repeats are not: RES is faster on 20/20 queries against P0, P1 and P2 (median ratios 1.31, 1.24, 1.34).
- 2026-12-15 21:18 FINDING: a resident generator's output depends on query order (llama.cpp prefix cache). RES vs P2: 20/100 Track-1 answers differ, EM 8 %
  in both. Generation with the same top page as the previous query: 0.9 s (RES) vs 4.1 s (P2); otherwise 3.8 s vs 4.0 s. The manuscript
  sentence that decoding is deterministic is wrong across query orders. Track-3 fresh-generator runs registered.
- 2026-12-15 22:22 Track-3 finished 22:19, exit 0, 10 arms x 120 records, data hash unchanged. VERDICTS: H7 and H7b NOT SUPPORTED. EM (e5h): A 0, L 0, B .050, S .525, O .275;
  B vs A and B vs L both +5.0 points, 6 vs 0 discordant, McNemar p = .03125, Holm p = .0625 (page-clustered CI 0 to +10.8). Gold page: A .017, L .033, B .083, S .625, O .358.
  Key loss: both lookup numbers are on the parsed gold page for 0/120 questions in A and L, 44/120 in B, 120/120 in S and O; the answer itself for 13, 13, 50, 113, 120.
- 2026-12-15 22:22 OBSERVATION (encoding fault in O): O scores 0 on all 37 rent questions because its generator records write U+09DF (precomposed) while A, L, B and S carry the
  decomposed form U+09AF U+09BC. llama.cpp does not normalise, U+09DF becomes one token, and generation stops after the preceding letter
  ("10 টাকা 75 প"). BM25 and the scorer normalise (NFC/NFKC), so retrieval and scoring are unaffected. Precomposed characters: O 231 (15 Khatian pages), S 1, A/L/B 0;
  queries: Track-1 46/100, Track-2 167/300, Track-3 0/120 (the same for every condition). O is therefore not a ceiling on Track-3. Cause is inferred; a normalised O arm would test it.
- 2026-12-15 22:28 OBSERVATION: Tesseract's default page segmentation drops the khatian and plot number columns on every Khatian page; --psm 11 reads them (2 pages checked, CPU, about 1 s per page). A11/L11 and H8/H8b registered. Queue reordered: the running chain is stopped at whatever query it has reached (all steps resume) and psm11 runs first.
- 2026-12-15 23:05 VERDICTS H8 and H8b SUPPORTED (Track-3, e5h, raw EM). L11 .200 vs L .000: +20.0 points, 24 vs 0 discordant, Holm p < .001, page CI 13.3 to 27.5.
  L11 .200 vs A11 .042: +15.8 points, 20 vs 1, Holm p = .000021, page CI 10.0 to 21.7. On the 13 pages not looked at: +19.2 and +15.4. Secondary: L11 vs B +15.0 (22 vs 4, p = .0005);
  S vs L11 +32.5 (41 vs 2). A11 and L11 read the same content (both keys 110/120 in each; answer 79 and 78), so H8b compares arrangement, not recognition.
  TEDS L11 .560 (L .146, B .249, S .990). BaFCo header recall L11 .420 vs L .383 (CI of the difference -.073 to .160), B .171, S .564.
  CPU time for 75 pages: L11 169 s, measured while a package install was running; a quiet re-timing is queued last. L11x2 reads all keys but only 32/120 answers.
- The fresh-generator, gold-page and Track-2 runs of A11/L11, and the NFC arm, are still running.
- 2026-12-15 23:24 Track-3 with the gold page: L11 .225, A11 .075, L .033, B .083. L11 vs A11 +15.0 (24 vs 6, p = .0014, page CI 5.0 to 25.8), so the H8b gain is not a retrieval effect.
  L11 vs L +19.2 (24 vs 1), L11 vs B +14.2 (22 vs 5, p = .0015). L11x2 (image enlarged twice) falls to .050 with hybrid retrieval, 15.0 points below L11 (3 vs 21): it reads
  all keys but garbles the answers (32/120 readable). The benefit of --psm 11 therefore depends on the image size.
- 2026-12-16 05:14 NFC ARM (post-hoc): CAUSE ACCEPTED by its registered rule. Rent EM of O on the gold page 0/37 -> 19/37, answers cut after "প" 36/37 -> 0/37 (hybrid 0 -> 17, cut 37 -> 0).
  Remarks also recover ("দখলী" -> "দখলীয়"): gold 12 -> 26 of 32. O overall: gold .358 -> .658, hybrid .275 -> .467. No Khatian page of A, L, B, A11, L11 or S and no Track-3 question
  carries U+09DC, U+09DD or U+09DF, so H7, H7b, H8 and H8b are unaffected. Track-2 under NFC: EM unchanged in A (3), L (5), B (0), O (13 of 108); B vs A F1 -.056 [-.110, -.004],
  B vs L F1 -.020 [-.088, .049]; 82 to 104 of 300 raw answers and 100 to 143 rankings change. Normalising matters for the answers but not for the Track-2 verdicts.
- 2026-12-16 05:14 Surya probe, default precision (FP16 on cuda): 0 lines on 3 of 3 pages, 4.7/1.3/1.4 s, NVML peak 3,155 MB, no OOM. Failure (empty detector output). Fallbacks registered, queue4 waits for queue3.
- 2026-12-16 05:15 MECHANISM of the U+09DF fault checked (results/rerun/tokenizer_check.json, scripts/rerun/tokenizer_check.py): the original Qwen2.5 tokenizer has an NFC normaliser and gives both
  forms of U+09DC, U+09DD and U+09DF the same tokens. llama-cpp-python 0.3.4 does not normalise and gives the precomposed forms other tokens (U+09DF: 149527 instead of 146834 11125 120).
- 2026-12-16 05:20 FINDING (post hoc, limits H8b): the L11 vs A11 gain is almost all in the rent column. Hybrid: rent 17 gained, 0 lost (of 37); land class 1:0 (26), remark 2:1 (32), share 0:0 (25);
  outside rent 3:1, p = .63. Gold page: rent 17:0, outside rent 7:6. Fresh generator: rent 17:0, outside rent 2:3. A11 answers rent questions with a number copied from a key column.
  L11 vs B: rent 15:0, outside rent 7:4. L11 vs L: rent 17:0, outside rent 7:0 (p = .016). S vs L11 outside rent 34:0. H8b verdict unchanged; the claim in the text must be narrowed.
- 2026-12-16 05:20 FINDING: sparse-text mode is WORSE than the default mode on Track-2 (hybrid). EM A11 0 vs A .028, L11 0 vs L .046. F1 after the verifier: L11 - L -.149 [-.219, -.082], A11 - A -.088 [-.143, -.034].
  Cause seen so far: share questions that accept any tenant's share. Default mode loses the other columns, so a share is almost all the model can return; L11 returns numbers from other columns, and it reads "গণ্ডা" as "AGT" in 28 places.
- 2026-12-16 05:20 The queue was stopped (queue tasks run_queue2-4) and restarted as run_queue5.sh with the SF arm first. Resident runs that had started (Track-2 G, 46 of 300) resume with an empty prompt cache.
- 2026-12-16 05:22 CORRECTION to the Track-2 entry above: misreading of "গণ্ডা" does not explain the loss. The default mode spells it correctly 12 times on the Khatian pages and sparse-text mode 40 times.
  What the records show: of the 32 Khatian share questions, the raw answer contains a share in 30 (A), 26 (L), 22 (A11) and 11 (L11). These questions carry 73 % of the L to L11 loss in F1. Before the verifier L11 - L is -.114 [-.192, -.039].
- 2026-12-16 05:37 VERDICT H9 SUPPORTED. Outside the rent column (83 questions, hybrid) S 41 vs SF 6 correct: +42.2 points, 36 vs 1, p < .001, page CI 30.4 to 52.9. All 120: S .525 vs SF .050 (58:1);
  rent 22:0, class 12:0, remark 13:1, share 11:0. Gold page: S .625 vs SF .092 (65:1); outside rent 44:1. SF errors (hybrid): another column 67, another row 20, other 27. R@1 SF .742, S .825.
  Reading: complete text alone is not enough (SF .050, below L11 .200). Layout gains are small when cells are misread (L11 vs A11 outside rent 3:1) and large when they are not.
- 2026-12-16 05:57 SR (exploratory): hybrid .200, gold .375. SR vs SF +15.0 (22:4, p = .0005) and +28.3 with the gold page (40:6); S vs SR +32.5 (45:6, p < .001) and +25.0 (40:10). Rows on one line help, and
  marked cell boundaries help again. SR errors (hybrid): no cell of the table 67, another column 20, another row 9. Outside rent, hybrid: SR vs SF 8:4, S vs SR 32:1.
  The claim is therefore about table structure (rows and marked cells), not about rows alone.
- 2026-12-16 08:30 3B GENERATOR (exploratory, hybrid, 4 x 120, no errors or OOM): EM L .008, A11 .258, L11 .442, S .808. L11 - A11 +18.3 [10.8, 25.8], 25:3, p < .001 (outside rent 9:1, p = .021, post hoc);
  L11 - L +43.3 (52:0); S - L11 +36.7 [30.0, 43.3], 46:2. The directions of H8 and H8b hold. NEW LIMIT: "readable cells without rows score 5 % or less" is a statement about the 1.5B generator. The 3B model gets 25.8 % from flat A11
  (rent 54 %, land class 31 %, remark 9 %, share 0). Title, abstract and discussion must say so.
- 2026-12-16 08:30 DAMAGED PAGES (exploratory, hybrid, 1.5B): EM Ld 0, A11d .033, L11d .042, Bd .033. L11d - A11d +0.8 (2:1), L11d - Ld +4.2 (5:0, p = .0625), L11d - Bd +0.8 (4:3) and F1 -11.9 [-17.0, -6.0].
  The gain from sparse text and rows is gone. Readability explains it: both keys 90 of 120, but the answer only 10 of 120 in A11d and L11d (clean: 79 and 78). No layout rule could have scored above 8.3 %.
- 2026-12-16 08:30 SURYA ON THE LAPTOP: the FP32 probe passes the gate (3/3 pages with text, 57.6 / 29.8 / 27.1 s, NVML peak 3,997 of 4,096 MB, no OOM). Stage 2 (75 pages) is running.
- 2026-12-16 08:30 Follow-ups registered (amendment row 08:29): 3B on SF, SR, B, A; SLd and SLFd. The text builder was checked: parse/SF, SR and S rebuild byte-identical.
- 2026-12-16 09:46 SURYA ON THE LAPTOP (SL, exploratory, FP32): 75 of 75 pages, median 42.5 s per page (Khatian 32.4, BaFCo 46.7, max 149.3), 3,507 s of page time plus 11.9 s load, no OOM, 25 s of cooling pauses, NVML peak 4,002 MB.
  IT DOES NOT FIT IN 4 GB: the Windows counters show up to 2,510 MiB of shared memory during the run (about 0.1 GB at rest). Text identical to the Kaggle run on 53 of 75 pages and on all 15 Khatian pages. TEDS .990 and header recall .564, as S.
  Track-3 hybrid EM .525, the same questions correct as with S (0 discordant). The first pages were read while the analysis and a LaTeX build were also running.
- 2026-12-16 09:46 FIX: counters_rise() followed one adapter id, but Windows gives the GPU a new id after a reboot. From commit 8346226 until now the shared-memory column of the ingestion table was empty. It now uses both ids. Largest shared usage in any other sampled step: 212 MiB.
- 2026-12-16 09:46 Registered: recogniser in half precision with the detector in FP32 (does Surya fit?), last step of run_queue6.sh.
- 2026-12-16 16:30 queue5 finished, all steps exit 0 (results in results/rerun/qa and analysis/misc.json, keys t2_by_page_type and t2_pairs).
  Fresh generator (P2) on Track-3: L 0, A 0.8, B 3.3, A11 5.8, L11 19.2 %. L11-L 23:0, L11-A11 19:3, B-A 4:1 (p=.375), B-L 4:0 (p=.125).
  G (grid-routed): Track-2 EM 0, F1 -.100 vs A [-.157, -.048]; Track-1 4 vs 2 %. S: Track-2 hybrid EM 0 (Khatian top-1 10/62 vs 32/62 for A), Track-1 13 vs 2 % (12:1, p=.003).
  Gold page, 96 tokens (M96): S 22, L 15, A 9, B 4 of 108; S-A 14:1 (p=.001), B-L 3:14 (p=.013). Split by page type after the results were seen: the S gain is all synthetic (Khatian 12:0);
  on the 46 real-form questions A 6, L 7, B 4, S 7 and no pair separates.
  B4k pilot FAILED its gate: the dense table page reached the 4,096-token cap (214 s). Arm dropped, truncation reported as a limitation.
  time_psm11: L11 199 s against 169 s the first time. The laptop was hot, so it is not the clean timing it was meant to be; a rotated-order timing is registered (16:19).
  ROUNDING fixed: rerun_analysis.py rounded to 4 decimals and the tables rounded again (2/108 printed as 1.8 %, now 1.9 %). Now 6 decimals. No verdict changed.
- 2026-12-16 19:45 — queue6 (amendment rows 08:29 and 09:38) ended at 19:41, all steps exit 0. 3B, Track-3 hybrid EM: A 0.8, B 12.5, SF 43.3, SR 45.8 % (L 0.8, A11 25.8, L11 44.2, S 80.8 before). S-SF +37.5 (48:3); SR-SF +2.5 (27:24; outside rent 5:23); B-A +11.7 (14:0), B-L +11.7 (15:1). Scan-like pages, 1.5B: SLd 19.2, SLFd 2.5 %; SLd-SLFd 21:1, SLd-L11d 23:5; answer readable for 62 of 120. Surya with only the detector in FP32: probe passed, 75/75 pages, no OOM, median 62.3 s, total 88.8 min, NVML peak 4,050 MB; text equal to SL on 68/75 pages including all 15 Khatian pages, so Track-3 was not repeated (as registered). CORRECTION: the amendment row of 09:38, the log and the paper said that SL used about 2.4 GB of shared memory during the whole run. The counters show otherwise: median 97 MiB, above 200 MiB in 19 % of samples, bursts up to 2,510 MiB; 0 % on the 15 damaged Khatian pages; 1 % (max 938 MiB) with only the detector in FP32. Paper corrected; counters_rise() now reports the median and the share above 200 MiB. Title changed from 'Readable Cells and Intact Rows' to 'Readable Cells and Table Structure', because rows without cell marks do not help the 3B model; to be confirmed at Gate 2.
- 2026-12-16 21:09 — Section R (replication) registered and committed as ff3ceae before any test page exists. After that commit, and before any run that uses them: an unused import removed from `surya_local.py` and `analysis/replication.py`; `common.py` now takes the model folder from `$HF_MODELS` and no longer falls back to unpinned hub names (same folder, same files on this laptop). The oracle text O is saved as `results/rerun/parse/O/*.md` and read from there by the analysis, so Table 10 no longer depends on the OCR cache. Post-hoc additions to `rerun_analysis.py`: page-level test and page-clustered interval for Track-2 pairs, exact match on the 72 Track-3 questions whose answer occurs once in its column (L11 18, A11 2, S 38, SF 2; outside rent 2, 2, 17, 2 of 36), and conditions C and Cd. Page-level p for the Track-2 pairs: B-A 1.00, B-L .50 (query-level McNemar .25 and .063), O-P5 .0625 (McNemar .0002): the Track-2 oracle gain comes from few pages.
- 2026-12-16 21:09 — `parse_cells.py` was started by hand on the development pages just before 21:00 while the Florence-2 run was still going, to save time; the queued step skips finished pages. Seconds per page of C and of the last BX pages are therefore not clean timings.
- 2026-12-16 21:17 — Condition C parsed on all development pages (75 clean, 15 scan-like, 90 log rows, no duplicates). A grid was found on all 30 Khatian images and on 26 of the 60 BaFCo pages. Key lookup on Track-3: C 70.0 % (84 of 120), Cd 30.0 % (36), against S 91.7, SLd 31.7, L11 19.2, L11d 0 and BX 0 %. Development scores; thresholds were not changed after page 01. BX: the lookup finds the right row for 42 questions and never the column, because the headers are garbled.
- 2026-12-16 22:03 — BX finished (all steps exit 0). One of the 15 Khatian pages (05) still reached 4,096 tokens. Track-3 EM, 1.5B: BX 5.0 % hybrid (B 5.0, L11 20.0), 10.0 % gold page (B 8.3, L11 22.5), BXd 0.8 %; 3B: BX 15.8 % (B 12.5, L11 44.2). L11-BX +15.0 points (10.8 to 20.0; 19:1), page-level p .0002. The withdrawal rule of 2026-12-16 20:39 (at least 3 points and page-level p < .05) is therefore NOT triggered and the claim stays, as exploratory. Both keys are readable for 48 questions in BX against 44 in B, so the token limit was not what held B back on these pages. Presence for C: both keys 120, answer 84; Cd 82 and 65.
- 2026-12-17 00:02 — Condition C answered by the generator (Track-3, development scores): 1.5B hybrid 43.3 %, gold page 42.5 %, scan-like 19.2 %; 3B hybrid 61.7 %. C-L11 +23.3 points (31:3, page p .001), outside rent 21:1; S-C +9.2 (21:10, page p .21) with hybrid retrieval and +20.0 (30:6, p .0001) with the gold page; Cd-L11d +15.0 (23:5, p .004); SLd-Cd 0.0 (16:16). All exploratory, page p unadjusted.
- 2026-12-17 00:23 — Practice run of the replication ended at 00:05, all steps exit 0. It exposed a bug in SK (page heading taken for column names); the faulty answers are kept as `results/replication/dev/qa/superseded_SK_heading_bug.jsonl`. R.1 registered (bug fix, R8, CK, gold-page runs) before the test pages exist.
- 2026-12-17 10:18 — Registered part of the replication read for the first time (it ended at 07:26; 48 new pages, 384 questions, 1.5B, hybrid retrieval). EM: L 19.5, A11 1.0, L11 15.1, BX 12.2, C 26.8, CK 29.4, SF 3.4, S 38.5, SK 41.1 %; key lookup on S 76.6, C 54.4, L11 27.1, L 25.8 %. Verdicts by the written rules: R1 S-SF +35.2 (30.2 to 40.4; 138:3) SUPPORTED; R2 L11-A11 +14.1 (10.4 to 18.0; 56:2) SUPPORTED; R3 L11-L -4.4 (-9.4 to 0.8; 31:48; page p .12) NOT supported; R4 L11-BX +2.9 (-1.6 to 7.3; 37:26; page p .25) NOT supported; R5 C-L11 +11.7 (7.0 to 16.7; 60:15; page p .00002) SUPPORTED; R6 (outside rent) +29.9 (89:3) SUPPORTED; R7 lookup-generator on S +38.0 (159:13) SUPPORTED; R8 SK-S +2.6 (-2.3 to 7.6; 67:57; page p .37) NOT supported. Consequences as registered: the sparse-mode advice is withdrawn from abstract, highlights and conclusion and reported as specific to the old template; nothing is claimed about region detectors against Tesseract; cell crops are recommended over sparse mode for ruled forms; lookup is named the better tool when keys are known and text is good; name-value lines are not recommended. Gold page (secondary, unadjusted): SK 53.4, S 39.3, C 31.8, L 21.4, L11 19.0, SF 3.6, A11 3.1 %. The 3B runs are still going.
- 2026-12-19 13:02 — The 3B part of the replication had ended on 2026-12-17 15:07, all steps exit 0. EM, 3B, hybrid retrieval: SK 73.7, S 68.5, C 52.9, L11 35.9, SF 19.3, A11 13.3 %. S-SF +49.2 (43.8 to 55.0; 197:8), L11-A11 +22.7 (17.5 to 28.1; 101:14), C-L11 +16.9 (12.0 to 21.9; 82:17), S-C +15.6 (99:39). Secondary, unadjusted. L, BX and CK were not run with 3B.
- 2026-12-19 13:09 — Page-frame check (R.2, registered in 16af55b before the run; CPU, condition L). Old pages: both numbers readable for 0 of 120 questions as drawn and 114 with the double frame painted over. New T1 pages: 95 of 96 as drawn and 0 with the frame added. Both halves of the rule hold, so the paper names the frame as the cause of the dropped key columns on the first 15 pages, and of the failed R3. Exploratory; no verdict changes.
- 2026-12-19 13:14 — Post hoc analyses: (a) replication without the old layout T1: S-SF +29.5, L11-A11 +14.2, C-L11 only +4.9 points with 1.5B (0.7 to 9.0) and +12.9 with 3B; (b) lookup against 3B: S +8.1, C +1.6, L11 -8.9; (c) retrieval split on Track-2: on S, BM25 and E5 both put a BaFCo form first more often (43 and 35 of 62 Khatian queries, against 24 and 10 on A). H6 peak is now 2,842 MiB because the 3B run on C is included; verdict unchanged. Condition O is now read from results/rerun/parse/O (identical for all 75 pages). Unit tests and ruff pass.
- 2026-12-19 13:32 — Second internal review, two of three reports in (methods 71.5, domain 69 of 100; both major revision). R.3 registered (322ebc5, 13:24) and started: SR with 1.5B hybrid and gold page, L and SR with 3B. R.4 registered (65a1839, 13:28) and not yet run: ST, Surya's own table recogniser on the stored words of S; layout and table weights downloaded from the vendor's public store. Post hoc measures added to `analysis/replication.py`: split by digit script, plot numbers read per digit script, pairs restricted to questions whose key and answer are shown under both conditions; tested on the practice set, the confirmatory code is untouched. Fingerprints: `questions.jsonl` and `pages.json` of Track-4 were committed with converted line ends, so the registered SHA-256 failed on a clone with LF; they are now stored byte for byte (9eab162) and the committed blobs match the registration. Checked by count: L11 and A11 hold the same words on all 48 pages (on 8 a "|" became "/"), in the same order on 5.
- 2026-12-19 13:42 — Reproducibility report of round 2: 69 of 100, major revision. In a clone it rebuilt all tables, all verdicts and all 387 ledger rows. Corrected: the paper had called the tag `Chat_Adjudicator` the name of the annotation tool, which no file supports (tool default: `Human_Adjudicator`; no script writes the other). Counted against the pre-filled file of 90b7106: 294 of 300 references, 135 support labels and 132 question types were changed. The teammate's name, account and credentials path are replaced by placeholders in the current files; they remain in the unpushed history.
- 2026-12-19 13:54 — Area chair, round 2: 63 of 100 (round 1: 52). Post hoc additions to `analysis/replication.py`, confirmatory results unchanged: digit split within T2 to T4 (20 ASCII and 16 Bengali pages; lookup on S 89.4 and 50.0 %, S 36.9 and 27.3 % with 1.5B, 69.4 and 57.8 % with 3B); S - SF on the 291 questions whose plot number and answer are shown in both forms: +43.0 points (127:2). `replication.json` was recomputed without SR, whose run is unfinished; the R.3 runner rewrites it at the end.
- 2026-12-19 14:01 — R.3, first part (ended 14:00, exit 0, 384 answers): SR with the 1.5B generator, hybrid retrieval, EM 6.2 % (24 of 384; T1 to T4: 9.4, 3.1, 7.3, 5.2). SR-SF +2.9 (0.3 to 5.5; 19:8; page p .070); S-SR +32.3 (27.1 to 37.2; 134:10; p < .001), +27.4 without T1; SK-SR +34.9. By the R.3 rule, keeping rows together is NOT enough for this generator, and cell marks matter in addition. Checked for a scoring artefact: counting every answer that contains the reference gives SR 32, SF 14, S 149 of 384; S-SR +30.5, S-SF +35.2. Added to `analysis/replication.py` as `contains`. Gold page, L with 3B and SR with 3B still running.
- 2026-12-20 21:54 — R.3 complete (runs ended 2026-12-19 16:08, all exit 0; `analysis/replication.json`). SR with the 3B generator 41.1 % (158 of 384): SR-SF +21.9 (15.6 to 27.9; p < .001), S-SR +27.3 (22.4 to 32.3; p < .001); so rows on one line help the larger generator, and cell marks matter in addition for both. SR on the correct page, 1.5B: 12.2 %, SR-SF +8.6, S-SR +27.1. L with 3B 44.0 %: C-L +8.9 (3.1 to 14.3; p .005), without T1 +8.7 (1.4 to 15.6; p .031), so by the R.3 rule cell crops may be recommended over default Tesseract for the 3B generator only; L11-L -8.1 (-14.1 to -2.1); lookup on L 18.2 points below the 3B generator on L. Sections 5.1, 6.1, 7, the abstract, Table 12 and Fig. replication updated; ledger 460 rows, 0 failing. R.4 practice run started 21:53.
- 2026-12-20 21:57 — R.4 practice (8 practice pages): the table model returned rows and columns on every page in the library's default precision, so no switch to FP32. The question step stopped (exit 2) because `e3_query.py` did not list ST as a corpus name; the name was added in both places, nothing else changed. The runner is restarted on the practice pages; the 48 test pages follow only if every practice step ends with exit 0.
