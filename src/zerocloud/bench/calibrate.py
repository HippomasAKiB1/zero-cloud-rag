"""
S0 Calibration Driver.

Executes calibration scenarios across N repetitions with thermal cooldown guards,
recording high-frequency NVML logs and generating aggregated Pareto metrics.

CLI: python -m zerocloud.bench.calibrate --config configs/s0_calibration.yaml
"""

import argparse
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict

import yaml  # type: ignore[import-untyped]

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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("zerocloud.calibrate")


def get_current_gpu_temp(device_index: int = 0) -> float:
    """Reads instantaneous GPU temperature in Celsius."""
    if not _PYNVML_AVAILABLE:
        return 40.0
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        temp = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
        pynvml.nvmlShutdown()
        return temp
    except Exception:
        return 40.0


def get_current_vram_used_mb(device_index: int = 0) -> float:
    """Reads instantaneous GPU used VRAM in MB."""
    if not _PYNVML_AVAILABLE:
        return 0.0
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        used_mb = float(mem.used / (1024 * 1024))
        pynvml.nvmlShutdown()
        return used_mb
    except Exception:
        return 0.0


def run_idle_scenario(duration_s: int, abort_temp_c: float) -> Dict[str, Any]:
    """Executes an idle scenario sleeping for duration while checking thermal limits."""
    t_start = time.perf_counter()
    while time.perf_counter() - t_start < duration_s:
        cur_temp = get_current_gpu_temp()
        if cur_temp > abort_temp_c:
            return {"aborted": True, "reason": f"Thermal abort: {cur_temp}C > {abort_temp_c}C"}
        time.sleep(0.5)
    return {"aborted": False, "measured": True}


def _configure_tesseract_cmd() -> str:
    """Locates Tesseract binary on PATH or standard Windows install locations."""
    candidates = [
        os.environ.get("TESSERACT_CMD"),
        shutil.which("tesseract"),
        str(Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
        "C:/Program Files/Tesseract-OCR/tesseract.exe",
        "C:/Program Files (x86)/Tesseract-OCR/tesseract.exe",
    ]
    for c in candidates:
        if c and Path(c).exists() and c.lower().endswith(".exe"):
            return str(c)
    return "tesseract"


def run_parser_scenario(scenario: Dict[str, Any], abort_temp_c: float) -> Dict[str, Any]:
    """Executes Florence-2-large + Tesseract hybrid parser workload over S0 test PDF."""
    pdf_path = Path(scenario.get("pdf", "data/s0_corpus/s0_test_10pp.pdf"))
    model_id = scenario.get("model", "microsoft/Florence-2-large")
    batch_size = scenario.get("batch_size", 1)
    warmup_iters = scenario.get("warmup_iters", 2)
    measure_iters = scenario.get("measure_iters", 3)

    if not pdf_path.exists():
        raise RuntimeError(
            f"S0 test PDF not found at {pdf_path}. "
            "Place the 10-page BaFCo document or generate fallback via `python scripts/make_synthetic_pdf.py`."
        )

    try:
        import pypdfium2 as pdfium
        import pytesseract
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor
    except ImportError as e:
        raise RuntimeError(
            f"Failed to import parser dependencies: {e}. "
            "Ensure transformers, timm, einops, pytesseract, and pypdfium2 are installed via `pip install -e '.[parser]'`."
        )

    tcmd = _configure_tesseract_cmd()
    pytesseract.pytesseract.tesseract_cmd = tcmd

    vram_before_load_mb = get_current_vram_used_mb()

    try:
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to("cuda")  # type: ignore[arg-type,unused-ignore]  # transformers stubs differ across versions
    except Exception as e:
        raise RuntimeError(
            f"Failed to load {model_id} on CUDA: {e}. "
            "Ensure CUDA is available and model weights are cached in Hugging Face Hub."
        )

    vram_after_load_mb = get_current_vram_used_mb()
    load_delta_mb = vram_after_load_mb - vram_before_load_mb

    if load_delta_mb < 800.0:
        raise RuntimeError(
            f"Florence-2 loaded but only {load_delta_mb:.1f} MB was allocated on GPU "
            f"(expected >= 800 MB for Florence-2-large). Model is running on CPU or weights failed to load."
        )

    logger.info(
        f"Loaded {model_id} on GPU: baseline={vram_before_load_mb:.1f} MB, "
        f"loaded={vram_after_load_mb:.1f} MB (load delta={load_delta_mb:.1f} MB)"
    )

    doc = pdfium.PdfDocument(str(pdf_path))
    pages = [doc[i].render(scale=2.0).to_pil() for i in range(min(10, len(doc)))]
    batch = pages[:batch_size]

    task_prompt = "<OCR_WITH_REGION>"
    vram_peak_seen_mb = vram_after_load_mb

    try:
        # Warmup
        for _ in range(warmup_iters):
            if get_current_gpu_temp() > abort_temp_c:
                return {
                    "aborted": True,
                    "reason": f"Thermal abort during parser warmup: temp > {abort_temp_c}C",
                }
            for page_img in batch:
                w, h = page_img.size
                inputs = processor(text=task_prompt, images=page_img, return_tensors="pt")
                inputs = {k: v.to("cuda") if torch.is_tensor(v) else v for k, v in inputs.items()}
                if "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

                with torch.no_grad():
                    generated_ids = model.generate(
                        input_ids=inputs["input_ids"],
                        pixel_values=inputs["pixel_values"],
                        max_new_tokens=1024,
                        do_sample=False,
                        num_beams=3,
                    )
                cur_vram = get_current_vram_used_mb()
                if cur_vram > vram_peak_seen_mb:
                    vram_peak_seen_mb = cur_vram

                gen_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
                parsed = processor.post_process_generation(
                    gen_text, task=task_prompt, image_size=(w, h)
                )

                # Tesseract regional OCR on cropped boxes (CPU)
                quad_boxes = parsed.get(task_prompt, {}).get("quad_boxes", [])
                for box in quad_boxes[:5]:
                    if len(box) == 8:
                        x_min, y_min = (
                            min(box[0], box[2], box[4], box[6]),
                            min(box[1], box[3], box[5], box[7]),
                        )
                        x_max, y_max = (
                            max(box[0], box[2], box[4], box[6]),
                            max(box[1], box[3], box[5], box[7]),
                        )
                    elif len(box) == 4:
                        x_min, y_min, x_max, y_max = box
                    else:
                        continue
                    crop = page_img.crop((x_min, y_min, x_max, y_max))
                    _ = pytesseract.image_to_string(crop, lang="ben+eng")

        # Measure
        for _ in range(measure_iters):
            if get_current_gpu_temp() > abort_temp_c:
                return {
                    "aborted": True,
                    "reason": f"Thermal abort during parser measure: temp > {abort_temp_c}C",
                }
            for page_img in batch:
                w, h = page_img.size
                inputs = processor(text=task_prompt, images=page_img, return_tensors="pt")
                inputs = {k: v.to("cuda") if torch.is_tensor(v) else v for k, v in inputs.items()}
                if "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

                with torch.no_grad():
                    generated_ids = model.generate(
                        input_ids=inputs["input_ids"],
                        pixel_values=inputs["pixel_values"],
                        max_new_tokens=1024,
                        do_sample=False,
                        num_beams=3,
                    )
                cur_vram = get_current_vram_used_mb()
                if cur_vram > vram_peak_seen_mb:
                    vram_peak_seen_mb = cur_vram

                gen_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
                parsed = processor.post_process_generation(
                    gen_text, task=task_prompt, image_size=(w, h)
                )

                # Tesseract regional OCR on cropped boxes (CPU)
                quad_boxes = parsed.get(task_prompt, {}).get("quad_boxes", [])
                for box in quad_boxes[:5]:
                    if len(box) == 8:
                        x_min, y_min = (
                            min(box[0], box[2], box[4], box[6]),
                            min(box[1], box[3], box[5], box[7]),
                        )
                        x_max, y_max = (
                            max(box[0], box[2], box[4], box[6]),
                            max(box[1], box[3], box[5], box[7]),
                        )
                    elif len(box) == 4:
                        x_min, y_min, x_max, y_max = box
                    else:
                        continue
                    crop = page_img.crop((x_min, y_min, x_max, y_max))
                    _ = pytesseract.image_to_string(crop, lang="ben+eng")

        infer_delta_mb = vram_peak_seen_mb - vram_before_load_mb
        logger.info(
            f"Florence-2 parser measured successfully: load delta={load_delta_mb:.1f} MB, "
            f"peak infer VRAM={vram_peak_seen_mb:.1f} MB (infer delta={infer_delta_mb:.1f} MB)"
        )
        return {
            "aborted": False,
            "measured": True,
            "parser_kind": "florence2_hybrid",
            "load_delta_mb": load_delta_mb,
            "peak_vram_mb": vram_peak_seen_mb,
        }
    finally:
        del model
        del processor
        del batch
        del pages
        del doc
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def run_generator_scenario(scenario: Dict[str, Any], abort_temp_c: float) -> Dict[str, Any]:
    """Executes Qwen2.5-1.5B GGUF generator workload via llama_cpp.Llama Python API."""
    gguf_path = Path(scenario.get("gguf_path", "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"))
    context_len = scenario.get("context", 2048)
    warmup_iters = scenario.get("warmup_iters", 3)
    measure_iters = scenario.get("measure_iters", 5)

    if not gguf_path.exists():
        raise RuntimeError(
            f"Generator model file not found at {gguf_path}. "
            "Follow RUN_S0.md §2.2 to download the model GGUF artifact."
        )

    try:
        try:
            import torch  # Ensure CUDA runtime DLLs in torch/lib are loaded in process
        except ImportError:
            pass
        from llama_cpp import Llama
    except ImportError as e:
        raise RuntimeError(
            f"Failed to import llama_cpp: {e}. Ensure llama-cpp-python is installed "
            "via `pip install -e '.[generator]'`."
        )

    vram_before_mb = get_current_vram_used_mb()
    llm = Llama(
        model_path=str(gguf_path),
        n_ctx=context_len,
        n_gpu_layers=-1,  # -1 = all layers on GPU
        verbose=False,
    )

    vram_after_mb = get_current_vram_used_mb()
    delta_mb = vram_after_mb - vram_before_mb
    if delta_mb < 800.0:
        raise RuntimeError(
            f"llama-cpp-python loaded but only {delta_mb:.0f} MB were "
            f"allocated on GPU (expected >= 800 MB for Qwen2.5-1.5B "
            f"Q4_K_M). llm is running on CPU. Reinstall from a CUDA "
            f"wheel per scripts/preflight_check.py Check 5."
        )

    prompt = "বাংলাদেশ একটি সুন্দর দেশ। এর ইতিহাস সম্পর্কে সংক্ষেপে বলো।"

    try:
        # Warmup
        for _ in range(warmup_iters):
            if get_current_gpu_temp() > abort_temp_c:
                return {
                    "aborted": True,
                    "reason": f"Thermal abort during generator warmup: temp > {abort_temp_c}C",
                }
            _ = llm("test", max_tokens=8)

        # Measure
        for _ in range(measure_iters):
            if get_current_gpu_temp() > abort_temp_c:
                return {
                    "aborted": True,
                    "reason": f"Thermal abort during generator measure: temp > {abort_temp_c}C",
                }
            _ = llm(prompt, max_tokens=64)

        return {"aborted": False, "measured": True}
    finally:
        del llm
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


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
        run_results = []
        oom_count = 0
        temp_abort_count = 0

        for r in range(1, runs + 1):
            out_jsonl = raw_dir / f"{sc_id}_run{r}.jsonl"

            # Thermal Cooldown Guard between runs
            if r > 1 or sc_idx > 1:
                logger.info(
                    f"Mandatory cooldown ({cooldown_s}s)... GPU temp: {get_current_gpu_temp()}C"
                )
                for remaining in range(cooldown_s, 0, -30):
                    time.sleep(min(30, remaining))
                    logger.info(
                        f"Cooldown remaining: {remaining}s | Temp: {get_current_gpu_temp()}C"
                    )

            logger.info(f"Starting Run {r}/{runs} for scenario '{sc_id}'...")

            # Execute with 10 Hz NVML & RSS Sampler
            with Sampler(out_jsonl):
                if kind == "idle":
                    res = run_idle_scenario(sc.get("duration_s", 30), abort_temp_c)
                elif kind == "parser":
                    res = run_parser_scenario(sc, abort_temp_c)
                elif kind == "generator":
                    res = run_generator_scenario(sc, abort_temp_c)
                else:
                    logger.warning(f"Unknown scenario kind: {kind}. Sleeping 5s.")
                    time.sleep(5)
                    res = {"aborted": False, "measured": True}

            run_results.append(res)
            if res.get("aborted"):
                logger.warning(f"Run {r} aborted: {res.get('reason')}")
                temp_abort_count += 1
            elif res.get("oom"):
                logger.warning(f"Run {r} triggered Out-Of-Memory (OOM)")
                oom_count += 1
            else:
                run_paths.append(out_jsonl)

        valid_runs = sum(1 for r_res in run_results if r_res.get("measured") is True)
        if valid_runs < runs:
            raise RuntimeError(
                f"Scenario {sc_id} produced only {valid_runs}/{runs} valid runs. "
                f"Refusing to aggregate. This prevents silent S0 contamination. "
                f"Fix the underlying failure and re-run."
            )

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
