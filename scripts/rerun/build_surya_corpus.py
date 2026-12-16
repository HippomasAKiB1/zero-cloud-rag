"""Exploratory arm S (amendment row 20:12): Surya text lines (from the Kaggle kernel) -> frozen layout_md -> parse/S/<page>.md.
With a path to a stage-2 file of surya_local.py as argument: the same for the lines read on the laptop -> parse/SL/<page>.md.
With a second path, the damaged Khatian pages of surya_local.py --degraded replace the clean ones -> parse/SLd/<page>.md."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))
from common import OUT, PARSE_DIR, REP, pages  # noqa: E402
from zerocloud.parsing.layout_md import Box, boxes_to_markdown  # noqa: E402

cond = "S" if REP else ("S", "SL", "SLd")[len(sys.argv) - 1]  # in the replication S is read on the laptop
if sys.argv[1:]:
    files = [[json.loads(x) for x in Path(f).read_text(encoding="utf-8").splitlines()] for f in sys.argv[1:]]
    assert len(files[0]) == len(pages()) and all(len(f) == 15 for f in files[1:]), [len(f) for f in files]
    res = {r["page_id"]: r for f in files for r in f}
else:
    res = json.loads((OUT / "kaggle_surya" / "surya_lines.json").read_text(encoding="utf-8"))
assert len(res) == len(pages()), len(res)
(PARSE_DIR / cond).mkdir(parents=True, exist_ok=True)
for p in pages():
    lines = res[p["page_id"]].get("lines", [])
    boxes = [Box(*l["bbox"], l["text"]) for l in lines if l["text"].strip()]
    (PARSE_DIR / cond / f"{p['page_id']}.md").write_text(boxes_to_markdown(boxes), encoding="utf-8")
print(cond, "pages", len(res), "median lines", sorted(len(v.get("lines", [])) for v in res.values())[len(res) // 2])
