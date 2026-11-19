"""
Metric Aggregator for S0 Benchmark Runs.

Computes median, 95th percentile, and Coefficient of Variation (CoV)
across raw JSONL run logs.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np


def compute_stats(values: List[float]) -> Dict[str, float]:
    """Computes median, p95, and CoV (%) for a series of observations."""
    if not values:
        return {"median": 0.0, "p95": 0.0, "cov_pct": 0.0}

    arr = np.array(values, dtype=np.float64)
    median_val = float(np.median(arr))
    p95_val = float(np.percentile(arr, 95))
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

    cov_pct = (std_val / mean_val * 100.0) if mean_val > 1e-6 else 0.0

    return {
        "median": round(median_val, 2),
        "p95": round(p95_val, 2),
        "cov_pct": round(cov_pct, 2),
    }


def parse_run_jsonl(jsonl_path: Path | str) -> Dict[str, Any]:
    """Parses a single run JSONL file, extracting ticks and the summary footer."""
    path = Path(jsonl_path)
    ticks = []
    footer = None

    if not path.exists():
        raise FileNotFoundError(f"JSONL run file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            if data.get("type") == "footer":
                footer = data
            else:
                ticks.append(data)

    # Derive duration if ticks exist
    wall_time_s = 0.0
    if len(ticks) >= 2:
        wall_time_s = round((ticks[-1]["ts_unix_ms"] - ticks[0]["ts_unix_ms"]) / 1000.0, 2)

    # Fallback peak values if footer was not written
    if footer is None and ticks:
        gpu_vals = [t["gpu_mem_used_mb"] for t in ticks]
        rss_vals = [t["host_rss_mb"] for t in ticks]
        footer = {
            "type": "footer",
            "sample_count": len(ticks),
            "peak_gpu_mem_used_mb": float(np.max(gpu_vals)),
            "median_gpu_mem_used_mb": float(np.median(gpu_vals)),
            "p95_gpu_mem_used_mb": float(np.percentile(gpu_vals, 95)),
            "peak_host_rss_mb": float(np.max(rss_vals)),
            "median_host_rss_mb": float(np.median(rss_vals)),
            "p95_host_rss_mb": float(np.percentile(rss_vals, 95)),
        }

    return {
        "ticks": ticks,
        "footer": footer or {},
        "wall_time_s": wall_time_s,
    }


def aggregate_scenario_runs(
    run_paths: Sequence[Path | str],
    oom_count: int = 0,
    temp_abort_count: int = 0,
) -> Dict[str, Any]:
    """Aggregates multiple repetitions of a scenario into standardized benchmark metrics."""
    peak_vrams = []
    peak_rsss = []
    wall_times = []

    for p in run_paths:
        try:
            parsed = parse_run_jsonl(p)
            footer = parsed["footer"]
            if "peak_gpu_mem_used_mb" in footer:
                peak_vrams.append(footer["peak_gpu_mem_used_mb"])
            if "peak_host_rss_mb" in footer:
                peak_rsss.append(footer["peak_host_rss_mb"])
            if parsed["wall_time_s"] > 0:
                wall_times.append(parsed["wall_time_s"])
        except Exception:
            continue

    vram_stats = compute_stats(peak_vrams)
    rss_stats = compute_stats(peak_rsss)
    wall_median = round(float(np.median(wall_times)), 2) if wall_times else 0.0

    return {
        "peak_vram_mb_median": vram_stats["median"],
        "peak_vram_mb_p95": vram_stats["p95"],
        "peak_vram_mb_cov_pct": vram_stats["cov_pct"],
        "peak_rss_mb_median": rss_stats["median"],
        "peak_rss_mb_p95": rss_stats["p95"],
        "peak_rss_mb_cov_pct": rss_stats["cov_pct"],
        "wall_time_s_median": wall_median,
        "oom_count": oom_count,
        "temp_abort_count": temp_abort_count,
        "valid_runs_count": len(peak_vrams),
    }
