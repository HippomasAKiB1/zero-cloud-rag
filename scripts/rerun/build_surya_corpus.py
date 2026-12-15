"""Exploratory arm S (amendment row 20:12): Surya text lines (from the Kaggle kernel) -> frozen layout_md -> parse/S/<page>.md.
With a path to a stage-2 file of surya_local.py as argument: the same for the lines read on the laptop -> parse/SL/<page>.md."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))
from common import OUT, PARSE_DIR, pages  # noqa: E402
from zerocloud.parsing.layout_md import Box, boxes_to_markdown  # noqa: E402

cond = "SL" if len(sys.argv) > 1 else "S"
if cond == "SL":
    res = {r["page_id"]: r for r in map(json.loads, Path(sys.argv[1]).read_text(encoding="utf-8").splitlines())}
else:
    res = json.loads((OUT / "kaggle_surya" / "surya_lines.json").read_text(encoding="utf-8"))
assert len(res) == 75, len(res)
(PARSE_DIR / cond).mkdir(parents=True, exist_ok=True)
for p in pages():
    lines = res[p["page_id"]]["lines"]
    boxes = [Box(*l["bbox"], l["text"]) for l in lines if l["text"].strip()]
    (PARSE_DIR / cond / f"{p['page_id']}.md").write_text(boxes_to_markdown(boxes), encoding="utf-8")
print(cond, "pages", len(res), "median lines", sorted(len(v["lines"]) for v in res.values())[37])
