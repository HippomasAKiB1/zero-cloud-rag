# Pre-registration amendment A-2026-12-13 (tag `v3.6-prereg-audit-reruns`)

- **Date:** 2026-12-13, written and committed **before** any of the runs E1–E7 below were started.
- **Frozen anchors (unchanged):** `docs/prereg_v3.1.md` (SHA-256 `54493be3…6db33`), `docs/prereg_s1_hypotheses.md`, amendments v3.2–v3.5.
- **Why:** an internal audit (`AUDIT.md`) found that the numbers reported for the structure-aware parser, the policy matrix
  and the Track-2 policy comparison were not produced by the systems they describe (oracle ground-truth corpus; latency,
  VRAM and OOM values filled from constants; a policy argument that did not change execution; EM counting correct
  abstentions). These runs replace those numbers with measurements. They are designed after the earlier results were
  seen, so the paper labels them **"amendment-registered re-runs"**; the decision rules below are fixed before the new
  data exist.

## 1. Corpus, queries, labels (unchanged inputs)
- 75 pages from `data/s2_corpus/selection.json`: 30 BaFCo table-dense, 30 BaFCo text-dense, 15 synthetic Khatian (SHA-256 per file in selection.json / ground_truth.json).
- Track-1: `data/s3_queries/extended.jsonl` (100 synthetic queries; 30 contain their reference answer verbatim — reported separately).
- Track-2: `data/s6_queries/annotated_track2.jsonl` (300 queries; labels adjudicated by one native-speaker co-author after an LLM pre-fill; no inter-annotator agreement). **Primary QA test set = the 108 answerable Track-2 queries** (question_type ∈ {factoid, tabular}); the 192 unanswerable ones are the abstention test set.
- Ground truth for structure: Khatian = true cell-level GT (rendered data). BaFCo = silver headers (Tesseract on human-drawn boxes); BaFCo cell values are not available.

## 2. Parsing conditions (E1)
- **A — flat OCR:** Tesseract 5 `ben+eng`, default PSM, full page (existing `tesseract_cache/`; 3 pages re-OCR'd to confirm identity).
- **L — CPU layout baseline:** Tesseract word boxes (`image_to_data`) → frozen `zerocloud.parsing.layout_md.boxes_to_markdown` (row clustering by vertical centre, cells split at horizontal gaps; runs of ≥2 consecutive multi-cell rows become a Markdown table; other rows become text lines).
- **B — VLM layout (real Florence-2):** Florence-2-large FP16 `<OCR_WITH_REGION>` line/region boxes → each box cropped and re-read by Tesseract `ben+eng` (`--psm 7`) because Florence-2 has no Bengali vocabulary → same `boxes_to_markdown`.
- **O — oracle upper bound:** the previous GT-injected corpus (`build_full_corpora` condition B), labelled oracle everywhere.
- **P5-real:** the page-image classifier `AdaptiveGatingClassifier` (S_table ≥ 0.08 ∨ N_h ≥ 8) routes each page: GPU route → B text, CPU route → A text.
- The parser code never opens a ground-truth file. GT is read only by the scorer.

## 3. Policies as executed (E2 ingestion, E3 query serving)
Ingestion over all 75 pages:
- P0/P1: all pages Tesseract (CPU). P2: all pages Florence-2, model loaded to GPU and freed for **every page**. P3: Florence-2 loaded once for all pages. P5: classifier, Florence-2 loaded once for GPU-routed pages only.

Query serving (generator Qwen2.5-1.5B-Instruct Q4_K_M, llama.cpp, greedy, `max_tokens=24`, prompt and context truncation as in `make_qwen_generator`):
- P0: `n_gpu_layers=0`. P1: `n_gpu_layers=14`. P2: model loaded to GPU and freed **for every query**. P3/P5: loaded once, resident.
- Verifier: Option B NLI (`MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`) on CPU, τ = 0.58 frozen from Track-1 (as pre-registered, §4.5.2).
- Citation: the top-1 retrieved document id is attached when the generator emits none (no use of the gold doc id). Citation precision = cited id equals the gold doc id.
- Retrieval: primary = E5-base hybrid (min-max linear fusion α = 0.5 with BM25, naive tokenizer) at document level; secondary = BM25 alone (run for A and P5-real only); context = top-2 documents.

Measurement: NVML sampler at 50 ms (device memory used, temperature); OOM = any CUDA out-of-memory exception caught and counted (the run continues with the next item); wall-clock with `perf_counter`.
Latency: every query timed once per placement on Track-1 (n = 100); plus **5 repeated passes** over a fixed 20-query subset (seed 13) per placement for run-to-run variance. GPU temperature is logged; if it exceeds 87 °C the harness pauses until it is below 80 °C (pauses are excluded from timings and logged).

## 4. Hypotheses and decision rules (α = 0.05; Holm within each family)
Unit of analysis = query (QA, latency) or page (parsing). Intervals: paired bootstrap, 10,000 resamples over the unit, percentile 95% CI, seed 2026.

- **H1 (re-test of v3.1 §4.1 parser rule), family F-parse = {H1, H1b}.** B vs A. *Supported* iff ΔTEDS on the 15 Khatian pages ≥ +0.15 **and** ΔEM on Track-2 answerable (E5 hybrid = primary retriever, resident generator) ≥ +3.0 points **and** the Holm-adjusted exact McNemar p < 0.05 for that ΔEM. Otherwise not supported.
- **H1b (is the VLM needed?).** B vs L, same rule.
- **H2 (re-test of H_gating as written in prereg_s1_hypotheses.md §3.2/§4, with the real classifier).** *Supported* iff T_ingest(P2)/T_ingest(P5) ≥ 3.00 on the 75-page corpus **and** EM(P2 corpus = B on all pages) − EM(P5-real corpus) ≤ 2.0 points and F1 likewise on Track-2 answerable **and** zero OOM in P5 **and** mean classifier latency ≤ 25 ms. Any failed condition → falsified.
- **H3 (query placement), family F-lat = {P0, P1, P2 vs resident}.** Resident placement has lower per-query end-to-end latency than each of P0, P1, P2: one-sided paired Wilcoxon over the 100 Track-1 queries, Holm over the three. *Supported* iff all three adjusted p < 0.05.
- **H4 (abstention transfer; v3.1 §4.5.2 constraint).** On Track-2 (P5-real, E5 hybrid) at τ = 0.58: abstention precision ≥ 0.85. *Supported* iff the point estimate ≥ 0.85; the bootstrap CI is reported.
- **H5 (generator size).** Qwen2.5-3B-Instruct Q4_K_M vs 1.5B (resident, P5-real, E5 hybrid) on Track-2 answerable EM: *supported* iff ΔEM > 0 and exact McNemar p < 0.05.
- **H6 (memory safety).** Every executed policy keeps NVML peak device memory ≤ 4,096 MB with 0 OOM. A direct co-residency probe (Florence-2 and Qwen2.5-1.5B loaded together, one page + one query) is run and reported whatever happens.

## 5. Exploratory (labelled as such; uncorrected unless stated)
Oracle corpus O as upper bound; BM25 vs E5 hybrid; per-language and per-partition breakdowns; Track-1 with and without answer-in-query items; a **gold-document arm** (the user has selected the form: context = the gold document only, no retrieval) for A, L, B and P5-real on Track-2, which separates parser effects from retrieval misses (form ids such as `ফরম 1918` are dataset indices that do not occur in the page text, so the query's form number cannot be matched);
5-fold cross-fitted τ on Track-2 (10 fold seeds) to separate threshold choice from verifier ability; classifier routing confusion vs `document_class`.

## 6. Frozen artefacts committed with this amendment
`src/zerocloud/parsing/layout_md.py` (+ test), `scripts/rerun/e1_parse.py`, `scripts/rerun/e2_ingest.py`, `scripts/rerun/e3_query.py`,
`analysis/rerun_analysis.py` (with `--selftest`). Results go to `results/rerun/`.

## 7. Compute plan (single machine: GTX 1650 4 GB, i5-12500H)
E1 parse B ≈ 75 × ~35 s ≈ 45 min; E2 ingestion P2/P3/P5 ≈ 2 h; E3 placements ≈ 2 h; accuracy passes (A, L, B, O, P5-real × 400 queries with E5 hybrid, + BM25 for A and P5-real, resident generator) ≈ 5 h; E5 3B generator ≈ 1.5 h. gold-document arm ≈ 2 h. Total ≈ 12 h. Cut first if over budget: the BM25 arms, then Track-1 for condition L.

## 8. Amendment rows
- 2026-12-13 — this document — reason: audit A1–A9 — affected runs not yet started: yes.
- 2026-12-13 (later the same day, before any data were recorded) — thermal rule changed from "pause above 87 °C until below 80 °C" to "pause at ≥ 92 °C until ≤ 88 °C", and not applied to the CPU-only P0 ingestion — reason: this laptop's GPU idles at 79–87 °C (NVML target 87 °C, slowdown 94 °C), so the first rule never released and the first P0 attempt stalled before parsing any page — affected runs not yet started: yes.
- 2026-12-13 (before any data were recorded) — `load_florence` falls back to moving parameters one tensor at a time when the bulk `.to("cuda")` raises OOM (sporadic under WDDM during the pilot) — reason: robustness only, identical weights and outputs — affected runs not yet started: yes.
- 2026-12-13 ~15:00 (P3 running; no P5 data, no query data) — monitoring addition: Windows GPU-adapter shared/dedicated memory counters sampled every 2 s; H6 is additionally reported as "max rise in shared usage on the NVIDIA adapter per step over its idle value" (descriptive; H6 rule unchanged) — reason: WDDM sysmem fallback makes NVML peak and OOM counts blind to oversubscription — affected runs not yet started: P5, P2, probe and all query runs (P3 partly covered).
- 2026-12-13 ~15:00 — EXPLORATORY arm X1 "grid-only routing" (G), registered before computing it: pages on which the frozen classifier's grid rule fires (table_score >= 0.08 or h_lines >= 4 and v_lines >= 2; 20 pages) use parse B, all others parse A. Track-2 and Track-1 accuracy with e5h, resident 1.5B, compared with A and with B by exact McNemar on EM and paired bootstrap on F1, reported without Holm and labelled exploratory. Ingestion throughput for G is COMPOSED from measured per-page times (P0 Tesseract time for A pages + classifier time + P3 Florence time for G pages + one measured Florence load), labelled as composed — reason: the frozen classifier routes every scanned page to the GPU (char_count = 0 without a text layer), so the pre-registered P5 cannot test gating — affected runs not yet started: yes.
- 2026-12-13 19:51 — POST-HOC sensitivity arm B4k, registered after B's Track-2 results and the Florence-2 truncation rate (67/75 pages at the 1,024-token cap) were seen, before any B4k output exists: Florence-2 `<OCR_WITH_REGION>` with max_new_tokens = 4,096 (decoder max_position_embeddings = 4,096), otherwise identical to B (crops → Tesseract psm 7 → same layout routine), written to `parse/B4k/` (B is not overwritten). Gate: a 3-page scratch pilot (one capped page per label) must show generation ending at EOS below the new cap and no repeat loop (duplicate box coordinates or repeated text lines); if it fails, the arm is dropped and truncation is reported as a limitation. If it passes: full 75-page ingestion with Florence loaded once, then Track-2 e5h and gold arms on B4k, compared with A, L and B by exact McNemar and paired bootstrap F1, no Holm, labelled post hoc. The confirmatory H1/H1b verdicts remain those of B at the 1,024 cap. Runs only after `run_all.sh` has finished, so no measurement shares the GPU.
- 2026-12-13 20:10 — POST-HOC diagnostic (no new compute), registered after the first Track-2 results were seen and before it was computed: failure attribution for every answerable Track-2 query and corpus (A, L, B, O, and G/B4k if run), using the e5h run and the parse files. A reference (or listed alternative) "is present" when a substring of the gold page's parse matches it with normalised edit similarity >= 0.8 (NFKC, lower-case, whitespace collapsed; approximate-substring edit distance). Each query is assigned to the first failing stage: (1) parse: absent from the gold page's parse; (2) context cut: present, but not within the first 3,500 characters of the gold page as placed in the prompt; (3) retrieval: visible, but top-1 is not the gold page; (4) generation: visible and top-1 correct, but EM = 0; else correct. Reported for BaFCo and Khatian separately, descriptive only, no tests.
- 2026-12-13 20:12 — EXPLORATORY arm S, "Bengali-capable OCR" (registered before any Surya output exists; prompted by the post-hoc failure breakdown, in which a large share of answerable queries fail because the answer is absent from every parse, and by v3.1 §4.1, which named Surya as the structural baseline that was later dropped only because it would not run on Windows, amendment 2026-11-18). Surya OCR 0.17.1 (`bn`/`en` recognition; text-line detection + foundation recogniser, as in its README) runs on a Kaggle GPU (a different machine; accuracy only, no timing, memory or fit claim is made for S). Its text lines and boxes are downloaded and turned into Markdown locally by the same frozen `layout_md` routine as L and B, giving condition S. Local runs on S: Track-2 e5h and gold arms, Track-1 e5h; Khatian TEDS and BaFCo header recall. Comparisons S vs A and S vs L by exact McNemar on EM, paired bootstrap on F1 and TEDS; the H1 rule (ΔTEDS ≥ 0.15, ΔEM ≥ 3 points, p < .05) is applied descriptively and labelled exploratory, without Holm. Failure breakdown is recomputed for S. Kaggle hygiene: private dataset (BaFCo is CC BY-NC), private kernel, credentials only through KAGGLE_CONFIG_DIR, environment versions recorded with the output.
- 2026-12-13 20:18 — Inter-annotator agreement (IAA), registered before any second label exists: 60 distinct Track-2 queries (30 answerable and 30 unanswerable under the current labels; seed 2026; duplicates removed) in `data/s6_queries/iaa_sample_blind.csv`, to be labelled blind (no existing labels shown) by a second native Bengali speaker who did not adjudicate Track-2, from the page images. Reported: Cohen's κ on answerability with a 95 % bootstrap CI (10,000 resamples, seed 2026), and, on items both label answerable, normalised exact-match and token-F1 agreement of the answers (`analysis/iaa.py`). No threshold is set; the result is reported whatever it is. If no second label is collected, the paper states that IAA is unavailable.
