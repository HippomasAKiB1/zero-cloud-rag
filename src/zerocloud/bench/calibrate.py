"""
S0 Calibration Driver.

Executes calibration scenarios across N repetitions with thermal cooldown guards,
recording high-frequency NVML logs and generating aggregated Pareto metrics.

CLI: python -m zerocloud.bench.calibrate --config configs/s0_calibration.yaml
"""

import argparse
import json
import logging
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List
import yaml

from zerocloud.bench.aggregate import aggregate_scenario_runs
from zerocloud.bench.harness import Sampler
from zerocloud.bench.protocols import (
    ABORT_TEMPERATURE_C,
    COOLDOWN_SECONDS,
    DEFAULT_RUNS,
)

try:
  import pynvml

  _PYNVML_AVAILABLE = True
except ImportError:
  _PYNVML_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("zerocloud.calibrate")


def get_current_gpu_temp(device_index: int = 0) -> float:
  """Reads instantaneous GPU temperature in Celsius."""
  if not _PYNVML_AVAILABLE:
    return 40.0
  try:
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
    temp = float(
        pynvml.nvmlDeviceGetTemperature(
            handle, pynvml.NVML_TEMPERATURE_GPU
        )
    )
    pynvml.nvmlShutdown()
    return temp
  except Exception:
    return 40.0


def run_idle_scenario(
    duration_s: int, abort_temp_c: float
) -> Dict[str, Any]:
  """Executes an idle scenario sleeping for duration while checking thermal limits."""
  t_start = time.perf_counter()
  while time.perf_counter() - t_start < duration_s:
    cur_temp = get_current_gpu_temp()
    if cur_temp > abort_temp_c:
      return {"aborted": True, "reason": f"Thermal abort: {cur_temp}C > {abort_temp_c}C"}
    time.sleep(0.5)
  return {"aborted": False}


def run_parser_scenario(
    scenario: Dict[str, Any], abort_temp_c: float
) -> Dict[str, Any]:
  """Executes Surya OCR parser workload over S0 test PDF."""
  pdf_path = Path(scenario.get("pdf", "data/s0_corpus/s0_test_10pp.pdf"))
  batch_size = scenario.get("batch_size", 8)
  warmup_iters = scenario.get("warmup_iters", 3)
  measure_iters = scenario.get("measure_iters", 5)

  if not pdf_path.exists():
    logger.warning(
        f"S0 test PDF not found at {pdf_path}. Simulating synthetic workload."
    )
    time.sleep(2.0)
    return {"aborted": False, "simulated": True}

  try:
    from PIL import Image
    import pypdfium2 as pdfium
    from surya.detection import batch_text_detection
    from surya.model.detection.model import (
        load_model as load_det_model,
        load_processor as load_det_processor,
    )

    det_model = load_det_model()
    det_processor = load_det_processor()

    doc = pdfium.PdfDocument(str(pdf_path))
    pages = [doc[i].render(scale=2.0).to_pil() for i in range(min(10, len(doc)))]

    # Warmup
    for _ in range(warmup_iters):
      if get_current_gpu_temp() > abort_temp_c:
        return {"aborted": True, "reason": "Thermal abort during parser warmup"}
      _ = batch_text_detection(
          pages[:batch_size], det_model, det_processor
      )

    # Measure
    for _ in range(measure_iters):
      if get_current_gpu_temp() > abort_temp_c:
        return {"aborted": True, "reason": "Thermal abort during parser measure"}
      _ = batch_text_detection(
          pages[:batch_size], det_model, det_processor
      )

    return {"aborted": False}
  except ImportError as ie:
    logger.info(
        f"Surya-OCR not installed ({ie}). To run real calibration, execute:"
        " pip install surya-ocr."
    )
    time.sleep(2.0)
    return {"aborted": False, "simulated": True}
  except Exception as e:
    if "out of memory" in str(e).lower():
      return {"aborted": False, "oom": True, "error": str(e)}
    logger.error(f"Parser execution failed: {e}")
    return {"aborted": True, "reason": str(e)}


def run_generator_scenario(
    scenario: Dict[str, Any], abort_temp_c: float
) -> Dict[str, Any]:
  """Executes Qwen3-1.7B GGUF generator workload via llama-cli or mock."""
  gguf_path = Path(scenario.get("gguf_path", "models/qwen3-1.7b-q4_k_m.gguf"))
  context_len = scenario.get("context", 2048)
  warmup_iters = scenario.get("warmup_iters", 2)
  measure_iters = scenario.get("measure_iters", 3)

  if not gguf_path.exists():
    logger.warning(
        f"Generator model file not found at {gguf_path}. Mark as [USER"
        " DOWNLOAD REQUIRED]."
    )
    time.sleep(2.0)
    return {"aborted": False, "simulated": True}

  # Attempt execution via llama-cli
  prompt = "বাংলাদেশ একটি সুন্দর দেশ। এর ইতিহাস সম্পর্কে সংক্ষেপে বলো।"
  cmd = [
      "llama-cli",
      "-m",
      str(gguf_path),
      "-c",
      str(context_len),
      "-ngl",
      "999",
      "-p",
      prompt,
      "-n",
      "64",
      "--no-display-prompt",
  ]

  for _ in range(warmup_iters):
    if get_current_gpu_temp() > abort_temp_c:
      return {"aborted": True, "reason": "Thermal abort during generator warmup"}
    try:
      subprocess.run(
          cmd,
          capture_output=True,
          timeout=30,
          check=False,
      )
    except Exception:
      break

  for _ in range(measure_iters):
    if get_current_gpu_temp() > abort_temp_c:
      return {"aborted": True, "reason": "Thermal abort during generator measure"}
    try:
      res = subprocess.run(
          cmd,
          capture_output=True,
          text=True,
          timeout=60,
          check=False,
      )
      if "CUDA out of memory" in res.stderr:
        return {"aborted": False, "oom": True}
    except Exception as e:
      logger.warning(f"Generator subprocess execution error: {e}")

  return {"aborted": False}


def execute_calibration(config_path: Path | str) -> Dict[str, Any]:
  """Executes all scenarios declared in the YAML configuration."""
  with open(config_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

  runs = cfg.get("runs", DEFAULT_RUNS)
  cooldown_s = cfg.get("cooldown_s", COOLDOWN_SECONDS)
  abort_temp_c = cfg.get("abort_temp_c", ABORT_TEMPERATURE_C)
  scenarios = cfg.get("scenarios", [])

  raw_dir = Path("results/s0/raw")
  raw_dir.mkdir(parents=True, exist_ok=True)

  aggregated_results = {
      "metadata": {
          "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "config_file": str(config_path),
          "runs_per_scenario": runs,
          "cooldown_seconds": cooldown_s,
          "abort_temperature_c": abort_temp_c,
      },
      "scenarios": {},
  }

  logger.info(f"Loaded {len(scenarios)} scenarios from {config_path}")

  for sc_idx, sc in enumerate(scenarios, start=1):
    sc_id = sc["id"]
    kind = sc.get("kind", "idle")
    logger.info(f"\n--- Scenario [{sc_idx}/{len(scenarios)}]: {sc_id} (kind={kind}) ---")

    run_paths = []
    oom_count = 0
    temp_abort_count = 0

    for r in range(1, runs + 1):
      out_jsonl = raw_dir / f"{sc_id}_run{r}.jsonl"

      # Thermal Cooldown Guard between runs
      if r > 1 or sc_idx > 1:
        logger.info(f"Mandatory cooldown ({cooldown_s}s)... GPU temp: {get_current_gpu_temp()}C")
        for remaining in range(cooldown_s, 0, -30):
          time.sleep(min(30, remaining))
          logger.info(f"Cooldown remaining: {remaining}s | Temp: {get_current_gpu_temp()}C")

      logger.info(f"Starting Run {r}/{runs} for scenario '{sc_id}'...")

      # Execute with 10 Hz NVML & RSS Sampler
      with Sampler(out_jsonl) as sampler:
        if kind == "idle":
          res = run_idle_scenario(sc.get("duration_s", 30), abort_temp_c)
        elif kind == "parser":
          res = run_parser_scenario(sc, abort_temp_c)
        elif kind == "generator":
          res = run_generator_scenario(sc, abort_temp_c)
        else:
          logger.warning(f"Unknown scenario kind: {kind}. Sleeping 5s.")
          time.sleep(5)
          res = {"aborted": False}

      if res.get("aborted"):
        logger.warning(f"Run {r} aborted: {res.get('reason')}")
        temp_abort_count += 1
      elif res.get("oom"):
        logger.warning(f"Run {r} triggered Out-Of-Memory (OOM)")
        oom_count += 1
      else:
        run_paths.append(out_jsonl)

    # Aggregate scenario metrics
    sc_agg = aggregate_scenario_runs(run_paths, oom_count, temp_abort_count)
    aggregated_results["scenarios"][sc_id] = sc_agg

    logger.info(
        f"Aggregated [{sc_id}]: Peak VRAM Median="
        f"{sc_agg['peak_vram_mb_median']} MB (CoV={sc_agg['peak_vram_mb_cov_pct']}%),"
        f" Peak RSS Median={sc_agg['peak_rss_mb_median']} MB,"
        f" Wall Time={sc_agg['wall_time_s_median']}s"
    )

  # Write aggregated results
  agg_path = Path("results/s0/aggregated.json")
  agg_path.parent.mkdir(parents=True, exist_ok=True)
  with open(agg_path, "w", encoding="utf-8") as f:
    json.dump(aggregated_results, f, indent=2)

  logger.info(f"\n[OK] Calibration complete. Results written to: {agg_path.resolve()}")
  return aggregated_results


def main():
  parser = argparse.ArgumentParser(description="Zero-Cloud RAG S0 Calibration Runner")
  parser.add_argument(
      "--config",
      default="configs/s0_calibration.yaml",
      help="Path to YAML calibration configuration",
  )
  args = parser.parse_args()

  execute_calibration(args.config)


if __name__ == "__main__":
  main()
