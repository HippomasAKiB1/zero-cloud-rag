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
