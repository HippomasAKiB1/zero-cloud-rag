"""
Test harness reproducibility and sampling integrity.

Allocates synthetic buffers across 3 repetitions and asserts that
peak memory measurement has CoV <= 5.0%, and JSONL format complies
with S0 requirements.
"""

import time
from pathlib import Path

import numpy as np

from zerocloud.bench.aggregate import parse_run_jsonl
from zerocloud.bench.harness import Sampler


def test_sampler_reproducibility(tmp_path: Path):
    """Asserts that Sampler captures synthetic allocations with peak CoV <= 5.0%."""
    run_peaks = []

    # Synthetic allocator state
    simulated_used = [200.0]

    def synthetic_gpu_alloc():
        return {
            "used_mb": simulated_used[0],
            "total_mb": 4096.0,
            "util_pct": 50.0,
            "temp_c": 52.0,
            "power_w": 25.0,
        }

    for r in range(3):
        jsonl_path = tmp_path / f"synthetic_run_{r}.jsonl"
        with Sampler(
            jsonl_path,
            interval_sec=0.05,
            synthetic_gpu_allocator=synthetic_gpu_alloc,
        ):
            # Idle baseline
            simulated_used[0] = 250.0
            time.sleep(0.15)
            # Allocation peak: simulate 750 MB allocation
            simulated_used[0] = 750.0
            time.sleep(0.20)
            # Free back down
            simulated_used[0] = 250.0
            time.sleep(0.15)

        assert jsonl_path.exists()
        parsed = parse_run_jsonl(jsonl_path)
        assert len(parsed["ticks"]) >= 5
        assert parsed["footer"]["type"] == "footer"
        peak_vram = parsed["footer"]["peak_gpu_mem_used_mb"]
        assert peak_vram >= 700.0
        run_peaks.append(peak_vram)

        # Validate all 8 mandatory fields per tick
        first_tick = parsed["ticks"][0]
        for required_key in [
            "ts_unix_ms",
            "gpu_mem_used_mb",
            "gpu_mem_total_mb",
            "gpu_util_pct",
            "gpu_temp_c",
            "gpu_power_w",
            "host_rss_mb",
            "host_avail_mb",
        ]:
            assert required_key in first_tick

    # Assert Gate 0: Peak VRAM CoV <= 5.0% across 3 repetitions
    mean_peak = np.mean(run_peaks)
    std_peak = np.std(run_peaks, ddof=1)
    cov_pct = (std_peak / mean_peak) * 100.0

    assert cov_pct <= 5.0, f"Peak VRAM CoV ({cov_pct:.2f}%) exceeds 5.0% threshold"
