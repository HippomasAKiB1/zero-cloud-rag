"""Hardware-dependent NVML tests for physical edge GPU characterization.

These tests query physical NVML handles directly and are skipped in CI environments
without an attached NVIDIA GPU via `@pytest.mark.requires_gpu`.
"""

from pathlib import Path
import time
import pytest

try:
  import pynvml
  _PYNVML_AVAILABLE = True
except ImportError:
  _PYNVML_AVAILABLE = False

from zerocloud.bench.aggregate import parse_run_jsonl
from zerocloud.bench.fingerprint import collect_hardware_fingerprint
from zerocloud.bench.harness import Sampler


@pytest.mark.requires_gpu
def test_real_nvml_sampler(tmp_path: Path):
  if not _PYNVML_AVAILABLE:
    pytest.skip("NVML not installed on test host")

  try:
    pynvml.nvmlInit()
    device_count = pynvml.nvmlDeviceGetCount()
    pynvml.nvmlShutdown()
    if device_count == 0:
      pytest.skip("No physical NVIDIA GPU devices detected")
  except Exception as e:
    pytest.skip(f"Physical NVML initialization failed: {e}")

  jsonl_path = tmp_path / "real_gpu_sample.jsonl"
  with Sampler(jsonl_path, interval_sec=0.05):
    time.sleep(0.30)

  assert jsonl_path.exists()
  parsed = parse_run_jsonl(jsonl_path)
  assert len(parsed["ticks"]) >= 2
  assert parsed["footer"]["type"] == "footer"
  assert parsed["footer"]["peak_gpu_mem_used_mb"] > 0.0


@pytest.mark.requires_gpu
def test_real_hardware_fingerprint():
  if not _PYNVML_AVAILABLE:
    pytest.skip("NVML not installed on test host")

  fp = collect_hardware_fingerprint()
  assert "gpu_name" in fp
  assert "fingerprint_sha256" in fp
  assert len(fp["fingerprint_sha256"]) == 64
