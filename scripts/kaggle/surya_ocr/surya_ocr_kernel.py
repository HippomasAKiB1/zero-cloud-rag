"""Kaggle kernel for exploratory arm S (amendment row 20:12): Surya OCR 0.17.1 text lines for the 75 pages.
Accuracy only: outputs (text + line boxes) are downloaded and turned into Markdown locally by the frozen layout routine.
Input: private dataset zcr-rerun-pages (images + pages.json). Output: /kaggle/working/surya_lines.json, env.json."""
import json, subprocess, sys, time, platform
from pathlib import Path

# transformers pinned: 5.x removed SuryaDecoderConfig.pad_token_id handling (kernel v1 failed on Kaggle default 5.x)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "surya-ocr==0.17.1", "transformers==4.56.2"], check=True)

import torch  # noqa: E402
from PIL import Image  # noqa: E402

IN = next(p for p in Path("/kaggle/input").rglob("pages.json")).parent
OUT = Path("/kaggle/working")
env = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
       "transformers": subprocess.run([sys.executable, "-c", "import transformers;print(transformers.__version__)"], capture_output=True, text=True).stdout.strip(),
       "surya": subprocess.run([sys.executable, "-m", "pip", "show", "surya-ocr"], capture_output=True, text=True).stdout.split("\n")[1]}
print(env, flush=True)
(OUT / "env.json").write_text(json.dumps(env, indent=1))

from surya.foundation import FoundationPredictor  # noqa: E402
from surya.recognition import RecognitionPredictor  # noqa: E402
from surya.detection import DetectionPredictor  # noqa: E402

rec = RecognitionPredictor(FoundationPredictor())
det = DetectionPredictor()
idx = json.loads((IN / "pages.json").read_text())
res = {}
for i, p in enumerate(idx):
    img = Image.open(IN / p["file"]).convert("RGB")
    t = time.perf_counter()
    pred = rec([img], det_predictor=det)[0]
    lines = [{"text": l.text, "bbox": [float(v) for v in l.bbox], "confidence": float(l.confidence)} for l in pred.text_lines]
    res[p["page_id"]] = {"size": [img.width, img.height], "lines": lines, "s": round(time.perf_counter() - t, 2)}
    print(i, p["page_id"], len(lines), res[p["page_id"]]["s"], flush=True)
    (OUT / "surya_lines.json").write_text(json.dumps(res, ensure_ascii=False))
print("DONE", len(res), flush=True)
