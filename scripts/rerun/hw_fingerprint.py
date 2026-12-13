"""Hardware/software fingerprint of the re-run machine -> results/rerun/hardware.json (amendment A-2026-12-13)."""
import json, platform, subprocess, sys
from pathlib import Path
import torch, transformers, llama_cpp, pytesseract, psutil
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT

def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, shell=True).stdout.strip()

q = "name,memory.total,driver_version,power.default_limit,enforced.power.limit,clocks.max.sm,temperature.gpu"
gpu = dict(zip(q.split(","), [x.strip() for x in sh(f"nvidia-smi --query-gpu={q} --format=csv,noheader").split(",")]))
rec = {
    "gpu": gpu,
    "cpu": sh('powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).Name"'),
    "cpu_cores_threads": [psutil.cpu_count(logical=False), psutil.cpu_count()],
    "ram_gb": round(psutil.virtual_memory().total / 2**30, 2),
    "os": platform.platform(), "os_version": platform.version(),
    "power_plan": sh("powercfg /getactivescheme"),
    "python": platform.python_version(), "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
    "transformers": transformers.__version__, "llama_cpp_python": llama_cpp.__version__,
    "llama_gpu_offload": bool(llama_cpp.llama_supports_gpu_offload()),
    "tesseract": str(pytesseract.get_tesseract_version()), "tesseract_langs": sorted(pytesseract.get_languages()),
}
(OUT / "hardware.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
print(json.dumps(rec, indent=1))
