"""Shared helpers for the amendment A-2026-12-13 re-runs (measured, not modelled)."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pynvml

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "s2_corpus"
REP = os.environ.get("REP")  # "dev" or "test": the replication pages (rep_build.py) take the place of the 15 Khatian pages
assert REP in (None, "dev", "test"), REP
REP_DATA = ROOT / "data" / "s8_replication" / str(REP)
OUT = Path(os.environ.get("RERUN_OUT", ROOT / "results" / ("replication/" + REP if REP else "rerun")))  # pilot runs write elsewhere
OUT.mkdir(parents=True, exist_ok=True)
PARSE_DIR = OUT / "parse"
THERMAL_LOG = OUT / "thermal_pauses.jsonl"
# Model locations: local snapshot folders if present (Windows without symlink privilege), else hub ids.
_LOCAL = Path("E:/hf_models")
FLORENCE = str(_LOCAL / "florence2large") if (_LOCAL / "florence2large").exists() else "microsoft/Florence-2-large"
E5 = str(_LOCAL / "e5base") if (_LOCAL / "e5base").exists() else "intfloat/multilingual-e5-base"
NLI = str(_LOCAL / "nli") if (_LOCAL / "nli").exists() else "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"


def pages() -> List[Dict[str, Any]]:
    """The 75 pages: 60 BaFCo (selection.json) + 15 synthetic Khatian; with REP set, 60 BaFCo + the replication pages."""
    sel = json.loads((CORPUS / "selection.json").read_text(encoding="utf-8"))
    out = [{"page_id": str(d["form_id"]), "path": CORPUS / d["relative_path"], "label": d["document_class"]}
           for d in sel["documents"]]
    if REP:
        new = json.loads((REP_DATA / "pages.json").read_text(encoding="utf-8"))
        assert len(out) == 60 and len(new) == {"dev": 8, "test": 48}[REP]
        return out + [{"page_id": p["page_id"], "path": REP_DATA / f"{p['page_id']}.png", "label": "khatian_synthetic"} for p in new]
    kh = json.loads((CORPUS / "khatian_synthetic" / "ground_truth.json").read_text(encoding="utf-8"))
    out += [{"page_id": k["page_id"], "path": CORPUS / k["relative_path"], "label": "khatian_synthetic"} for k in kh]
    assert len(out) == 75, len(out)
    return out


class NvmlPeak:
    """Polls NVML device memory every 50 ms; .peak_mb and .base_mb in MiB. Fails loudly without NVML."""

    def __init__(self, interval: float = 0.05):
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.interval = interval
        self.peak_mb = 0.0
        self.max_temp = 0
        self._stop = threading.Event()

    def used_mb(self) -> float:
        return pynvml.nvmlDeviceGetMemoryInfo(self.h).used / 2**20

    def temp(self) -> int:
        return pynvml.nvmlDeviceGetTemperature(self.h, pynvml.NVML_TEMPERATURE_GPU)

    def _run(self):
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, self.used_mb())
            self.max_temp = max(self.max_temp, self.temp())
            time.sleep(self.interval)

    def __enter__(self):
        self.base_mb = self.used_mb()
        self.peak_mb = self.base_mb
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak_mb = max(self.peak_mb, self.used_mb())
        return False


def thermal_guard(nv: NvmlPeak, tag: str, hi: int = 92, lo: int = 88) -> float:
    """Pause at >= `hi` °C (GTX 1650 slowdown = 94 °C) until <= `lo` °C. Returns paused seconds (logged)."""
    if nv.temp() < hi:
        return 0.0
    t0 = time.perf_counter()
    start = nv.temp()
    while nv.temp() > lo:  # this laptop idles at 79-87 °C, so lo must sit above idle
        time.sleep(5)
    paused = time.perf_counter() - t0
    append_jsonl(THERMAL_LOG, {"tag": tag, "start_c": start, "end_c": nv.temp(), "paused_s": round(paused, 1),
                               "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return paused


def append_jsonl(path: Path, rec: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def done_keys(path: Path, key: str) -> set:
    return {r[key] for r in read_jsonl(path)}


def is_oom(e: BaseException) -> bool:
    s = f"{type(e).__name__} {e}".lower()
    return "out of memory" in s or "outofmemory" in s or "cuda error 2" in s or "failed to allocate" in s


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def chunks(xs: Iterable, n: int):
    xs = list(xs)
    for i in range(0, len(xs), n):
        yield xs[i:i + n]
