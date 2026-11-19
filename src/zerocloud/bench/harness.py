"""
NVML + RSS Sampling Harness.

High-frequency (10 Hz) metric logger capturing GPU and host memory footprint.
Context manager API with zero external network dependencies.
"""

import json
import logging
import threading
import time
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import psutil

try:
    import pynvml

    _PYNVML_AVAILABLE = True
except ImportError:
    _PYNVML_AVAILABLE = False

from zerocloud.bench.protocols import SAMPLING_INTERVAL_SEC

logger = logging.getLogger("zerocloud.harness")


class Sampler(AbstractContextManager):
    """Background 10 Hz sampler logging GPU (via NVML) and host RSS (via psutil) to JSONL."""

    def __init__(
        self,
        output_path: Path | str,
        interval_sec: float = SAMPLING_INTERVAL_SEC,
        device_index: int = 0,
        synthetic_gpu_allocator: Optional[Any] = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.interval_sec = interval_sec
        self.device_index = device_index
        self.synthetic_gpu_allocator = synthetic_gpu_allocator

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._handle = None
        self._nvml_initialized = False

        self.samples: List[Dict[str, Any]] = []
        self.summary: Dict[str, Any] = {}

        self._process = psutil.Process()

    def _init_nvml(self) -> None:
        if not _PYNVML_AVAILABLE:
            logger.warning("pynvml is not installed; falling back to synthetic GPU.")
            return
        try:
            pynvml.nvmlInit()
            self._nvml_initialized = True
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        except Exception as e:
            logger.warning(
                f"NVML initialization failed: {e}. Running in synthetic fallback" " mode."
            )
            self._handle = None

    def _shutdown_nvml(self) -> None:
        if self._nvml_initialized and _PYNVML_AVAILABLE:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_initialized = False

    def _sample_tick(self) -> Dict[str, Any]:
        ts_unix_ms = int(time.time() * 1000)

        # Host RSS and available memory (MB)
        try:
            host_rss_mb = round(self._process.memory_info().rss / (1024 * 1024), 2)
            host_avail_mb = round(psutil.virtual_memory().available / (1024 * 1024), 2)
        except Exception:
            host_rss_mb = 0.0
            host_avail_mb = 0.0

        # GPU metrics: synthetic allocator hook takes precedence for deterministic unit tests
        if self.synthetic_gpu_allocator is not None:
            synthetic_stats = self.synthetic_gpu_allocator()
            gpu_mem_used_mb = synthetic_stats.get("used_mb", 0.0)
            gpu_mem_total_mb = synthetic_stats.get("total_mb", 4096.0)
            gpu_util_pct = synthetic_stats.get("util_pct", 0.0)
            gpu_temp_c = synthetic_stats.get("temp_c", 50.0)
            gpu_power_w = synthetic_stats.get("power_w", 15.0)
        elif self._handle is not None and _PYNVML_AVAILABLE:
            try:
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                gpu_mem_used_mb = round(mem_info.used / (1024 * 1024), 2)
                gpu_mem_total_mb = round(mem_info.total / (1024 * 1024), 2)

                try:
                    gpu_util_pct = float(pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)
                except Exception:
                    gpu_util_pct = 0.0

                try:
                    gpu_temp_c = float(
                        pynvml.nvmlDeviceGetTemperature(self._handle, pynvml.NVML_TEMPERATURE_GPU)
                    )
                except Exception:
                    gpu_temp_c = 0.0

                try:
                    # Power in milliwatts to Watts
                    gpu_power_w = round(pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0, 2)
                except Exception:
                    gpu_power_w = 0.0

            except Exception as e:
                logger.debug(f"Tick query failed: {e}")
                gpu_mem_used_mb = 0.0
                gpu_mem_total_mb = 4096.0
                gpu_util_pct = 0.0
                gpu_temp_c = 0.0
                gpu_power_w = 0.0
        else:
            gpu_mem_used_mb = 0.0
            gpu_mem_total_mb = 4096.0
            gpu_util_pct = 0.0
            gpu_temp_c = 0.0
            gpu_power_w = 0.0

        return {
            "ts_unix_ms": ts_unix_ms,
            "gpu_mem_used_mb": gpu_mem_used_mb,
            "gpu_mem_total_mb": gpu_mem_total_mb,
            "gpu_util_pct": gpu_util_pct,
            "gpu_temp_c": gpu_temp_c,
            "gpu_power_w": gpu_power_w,
            "host_rss_mb": host_rss_mb,
            "host_avail_mb": host_avail_mb,
        }

    def _run_loop(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            start_time = time.perf_counter()
            tick_count = 0
            while not self._stop_event.is_set():
                record = self._sample_tick()
                self.samples.append(record)
                f.write(json.dumps(record) + "\n")
                f.flush()

                tick_count += 1
                target_next = start_time + (tick_count * self.interval_sec)
                sleep_duration = target_next - time.perf_counter()
                if sleep_duration > 0:
                    time.sleep(sleep_duration)

            # Write summary footer on exit
            if self.samples:
                gpu_used_vals = [s["gpu_mem_used_mb"] for s in self.samples]
                host_rss_vals = [s["host_rss_mb"] for s in self.samples]

                self.summary = {
                    "type": "footer",
                    "sample_count": len(self.samples),
                    "peak_gpu_mem_used_mb": round(float(np.max(gpu_used_vals)), 2),
                    "median_gpu_mem_used_mb": round(float(np.median(gpu_used_vals)), 2),
                    "p95_gpu_mem_used_mb": round(float(np.percentile(gpu_used_vals, 95)), 2),
                    "peak_host_rss_mb": round(float(np.max(host_rss_vals)), 2),
                    "median_host_rss_mb": round(float(np.median(host_rss_vals)), 2),
                    "p95_host_rss_mb": round(float(np.percentile(host_rss_vals, 95)), 2),
                }
                f.write(json.dumps(self.summary) + "\n")
                f.flush()

    def __enter__(self) -> "Sampler":
        self._init_nvml()
        self._stop_event.clear()
        self.samples.clear()
        self.summary.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._shutdown_nvml()
