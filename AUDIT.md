# AUDIT.md — Phase 0 audit of the VJAI manuscript (`paper_vjai/`, commit 9a71ca3)

Date: 2026-12-13. Recomputations: `analysis/audit_recompute.py` → `analysis/audit_recompute.json` (no GPU needed).
There are no venue reviews in the repository; this audit is built from the code, records and the frozen pre-registration
(`docs/prereg_v3.1.md`, SHA-256 `54493be3…6db33`, verified unchanged).

**Overall verdict:** the manuscript, as written, cannot be submitted. Three of its five contributions (C2, C3, and the
quality side of C1) rest on numbers that were not measured from a real system: an oracle parser built from ground truth,
a latency/VRAM matrix filled from constants, and a three-policy comparison in which the policy argument does nothing.
The engineering and several real measurements are salvageable, and a narrower, honest paper is possible after re-running.

## 0. Recomputed facts

| Fact | Paper says | Recomputed / found | Evidence |
|---|---|---|---|
| Source of "Condition B (Florence-2 + Tesseract hybrid)" text | VLM layout parse | Ground-truth headings + column names (BaFCo) and full GT table rows (Khatian) written as Markdown, plus placeholder rows `নমুনা মান (…)`, plus the Tesseract cache. **Florence-2 is never called.** | `scripts/run_s2_parser_benchmark.py:82-158`; `scripts/run_s3_p5_followup.py:59-109` |
| TEDS(B) = 0.9392 / Khatian 1.0000; Heading-F1(B) = 1.0000 | parser quality | GT scored against itself | same |
| EM lift from structure (C3) | +9.00% (intro, ARTIFACT_README) and +12.50% (results) — the two disagree | +12.5 points on 40 BaFCo queries **with the oracle corpus**; exact McNemar p = 0.33 (6 vs 11 discordant); paired bootstrap 95% CI [−7.5, +32.5] points | `audit_recompute.json: s2_parser_qa_bafco` |
| Track-1 answers contained in the query | not mentioned | 30/100 queries (26/40 table queries) contain the reference answer verbatim; 9/9 Condition-A EM hits and 8/12 S4 EM hits are such queries | `track1_answer_in_query`, `s4_track1` |
| S4 answers that are the injected placeholder | — | 5/100 S4 answers contain `নমুনা মান` | `s4_track1` |
| P0 / P1 latency | measured CPU / partial offload | GPU generation time × 1.95 / × 1.25 (P0/P1 ratio 1.547 ≈ 1.56); all cells used the full-GPU generator | `scripts/run_s5_policy_matrix.py:132-170, 287-291` |
| Swap latency 1240 / 12.4 / **3.1 ms/page** | measured | constants: 1240, 1240/100, 1240×0.25/100. P2−P3 E2E difference = 1227.6 ms = exactly 1240−12.4 | `s5_modelled` |
| Peak VRAM per policy | measured | literals 273.13 (baseline), 1199.32, 1899.20, 2355.71; S2's measured batched P3 peak was 4,456.39 MB | `run_s5_policy_matrix.py:134-170`; `results/s2/h_hybrid.json` |
| "0 OOM across 1,000 evaluations" | measured | `oom_count: 0` literal; no OOM handler | `run_s5_policy_matrix.py:313` |
| Hardware in S5 record | i5-12500H | `"cpu": "Intel Core i7"` literal | `results/s5/policy_matrix.json` |
| Track-2 P5 vs P2 vs P0 | three policies | `ZeroCloudPipeline.query()` uses `policy` only in the returned dict; one corpus (P5-routed, GT-injected), BM25-only retrieval (not E5 hybrid), top-k=5 (hence R@5 = R@10) | `src/zerocloud/pipeline.py:241-391`; `s6_track2_p5` |
| Track-2 EM 20.67% | QA accuracy | EM = 1 for every correct abstention. 62 EM hits, 54 from abstentions → **answerable-only EM = 7.41% (8/108), F1 = 12.56%** | `s6_track2_p5` |
| "+8.67% EM OOD shift" | Track-2 better than Track-1 | artefact of the abstention-as-EM rule above | Table 6 |
| False refusals on answerable Track-2 | — | 54 of 108 answerable queries refused | `s6_track2_p5` |
| Citation precision 1.0000 (Track-2) | faithfulness | checked against `retrieved_ids[0]` — the citation is attached to the top doc and then checked against the top doc | `pipeline.py:340-347` |
| Per-query Track-2 predictions | — | **not saved**; no number in Table 6 can be re-derived | `run_s6_final_eval.py` |
| H_gating routing | morphological classifier S_table ≥ 0.08 ∨ N_h ≥ 8 | oracle: `document_class` label | `scripts/run_s2_h_gating.py:104-110` |
| H_gating verdict | "throughput confirmed; parity gap later bridged" | pre-registered rule: falsified if ΔEM > 2.0 points (any condition falsifies). ΔEM = −16.67 on 12 queries → **falsified**. Record still shows the superseded 2.0× threshold | `docs/prereg_s1_hypotheses.md §4`; `results/s2/h_gating.json` |
| Abstention τ* = 0.58, precision 100% | calibrated safety gate | chosen and evaluated on the same 50 queries (in-sample); τ = 0 already yields 15/16 of the true abstentions, so the NLI gate adds one; 20 "answerable" dev items are Track-1 queries | `results/s4/abstention_calibration.json`; `scripts/calibrate_abstention.py:42-160` |
| Track-2 labels | "native-speaker human co-author exhaustively adjudicated" | `annotator_id = Chat_Adjudicator` on all 300; single annotator; no IAA; type mix 74/34/0/192 vs pre-registered 90/90/60/60 | `data/s6_queries/annotated_track2.jsonl` |
| Qualitative parser figure, panel (c) | Florence-2 output | hand-typed HTML table | `scripts/generate_figures.py:285-300` |
| Seeds / repeats | — | greedy decoding (temp 0, `max_tokens=24`, stop at newline): accuracy deterministic; latency single pass per cell; no CIs, no tests anywhere in the paper although S6 pre-registered bootstrap p<0.01 | `src/zerocloud/eval/qa_harness.py:182-196`; `prereg_v3.1.md §6.1` |
| Baselines | — | No external system baseline (e.g. a different generator, a real layout parser, a cloud upper bound); pre-registered generators TigerLLM-1B / TituLM-1B / Gemma-3-1B never run | `prereg_v3.1.md §4.3` |
| "H3 partial falsification, +8.2% vs +2.1% dense lift" | pre-registered H3 | no H3 in the pre-registration; numbers not found in any results file | grep over `docs/`, `results/` |
| P5 "strictly dominates" P2 | Pareto dominance | P5-BM25 EM 12% < P2-BM25 EM 15%; P5-E5 F1 21.9 < P2-E5 22.3 | `results/s5/policy_matrix.json` |
| E5-Base "outperforming BGE-M3" | Table 3 text | dense-only: BGE-M3 0.2814 > E5-Base 0.2217; only hybrid differs (0.4153 vs 0.4084, n=100, untested) | Table 3 |
| Pareto caption nDCG 0.4167 vs abstract/table 0.4153 | — | both exist (P5 vs P2 cells) and are used interchangeably | Tables 5–6 |
| RRF citation | Lewis et al. 2020 | RRF is Cormack et al. 2009 | `03_materials_methods.tex` |

## 1. What reviewers said
No venue reviews exist in the repository. Nothing to copy to `private/`.

## 2. Defects nobody named (ranked by effect on conclusions)
- **A1 (critical) Oracle parser presented as Florence-2.** Every C3 number and every Condition-B/P2/P3/P5 retrieval and QA number in S3-S6 uses a corpus that contains the gold annotations the queries were generated from.
- **A2 (critical) Hand-made figure presented as model output** (qualitative parser panel c).
- **A3 (critical) Modelled efficiency matrix presented as measured** (Table 5, Fig. Pareto, abstract, highlights, C1/C2, conclusion).
- **A4 (critical) Track-2 policy comparison is one run labelled three ways; EM inflated by counting abstentions; no per-query records.**
- **A5 (major) Pre-registered verdicts misreported:** H_gating falsified (accuracy condition), H_hybrid falsified (correctly reported), H_residency / H_swap / H_amort / H_degrade not reported; invented "H3".
- **A6 (major) Label provenance:** "human-adjudicated" claim not supported by the records; no inter-annotator agreement (pre-registered κ ≥ 0.70 dropped by amendment v3.5).
- **A7 (major) Track-1 is a copy task for 30% of queries** (answer in query); EM on Track-1 mostly measures copying.
- **A8 (major) In-sample abstention calibration** reported as 100% precision; no cross-fitting; the NLI gate contributes 1 of 16 abstentions.
- **A9 (major) No uncertainty anywhere** (n = 12 to 300, no CI, no test), despite pre-registered bootstrap testing.
- **A10 (major) Internal contradictions:** +9.00% vs +12.50%; 0.4167 vs 0.4153; "75% text pages" is a corpus-construction ratio (by design 30/30 + 15 Khatian), not a property of archives.
- **A11 (minor) Unverified/odd citations** (2026 edge-RAG papers, RRF misattribution) — see `paper_vjai_v2/lit/verify_report_original.md`.
- **A12 (minor) Overclaims:** "first fully autonomous", "eliminates hallucinations", "strictly dominates", "decisive architectural guidance".
- **A13 (minor) Parallel TALLIP package** vs. the cover letter's "not under review elsewhere": authors must submit to one venue at a time.

## 3. What is salvageable
- Code: residency state machine, scheduler, VRAM guard, BM25 / E5 / fusion, NLI verifier, citation forcing, harness, 300-query Track-2 file, tests.
- Real measurements: S0 NVML calibration (idle 346.6 MB, Florence-2-large peak 2,355.7 MB, Qwen2.5-1.5B 2k-ctx peak 1,742.4 MB, 3 runs each,
  CoV ≤ 1.2%) → co-residency does not fit in 4 GB; H_hybrid real per-page timings (P3 batching spilled to 4,456 MB and ran 0.68× P2);
  H_gating real timings (with oracle routing); Condition-A (Tesseract) retrieval; Option A vs B verifier latency; Track-1 S4 records.
- Must be redone: any number that used Condition B, the S5 matrix, the S6 evaluation, the calibration evaluation, the qualitative figure.

## 4. Implications → design rules for the re-run (amendment A-2026-12-13)
| Defect | Rule |
|---|---|
| A1 | A real structure-aware parser produces Condition B from pixels only; no GT file is opened by the parser; GT used only for scoring. The GT-injected corpus is reported only as "oracle upper bound". |
| A2 | Every figure panel is rendered from a saved model output file. |
| A3 | Latency, peak VRAM (NVML sampler) and OOMs are measured per policy with the real device placement; ≥5 timed repeats; no constants. |
| A4 | Policies change device placement and/or corpus; per-query records saved; EM/F1 on answerable queries only; abstention metrics separate. |
| A5 | A verdict table for every pre-registered hypothesis, applied as written. |
| A6 | Report the label provenance exactly as recorded; author confirms. |
| A7 | Report Track-1 results also on the 70 queries without answer-in-query; label Track-1 a synthetic diagnostic. |
| A8 | τ chosen on Track-1 only (as pre-registered); Track-2 is the held-out test; plus 5-fold cross-fitted τ on Track-2 (exploratory) with fold-seed sensitivity. |
| A9 | Paired bootstrap (10,000 resamples over queries) and exact McNemar; Holm within families. |
