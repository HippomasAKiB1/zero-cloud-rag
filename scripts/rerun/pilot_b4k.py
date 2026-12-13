"""Gate for the post-hoc B4k arm (amendment row 19:51): 3 pages that hit the 1,024 cap in P3, one per label, parsed
with FLORENCE_MAX_NEW_TOKENS=4096 into RERUN_OUT (a scratch folder). Pass iff every page ends at EOS below the cap and
shows no repeat loop (duplicate quads <= 2 and no text line repeated > 3 times)."""
import collections, json, os, sys, time
from pathlib import Path
assert os.environ.get("FLORENCE_MAX_NEW_TOKENS") == "4096" and "RERUN_OUT" in os.environ
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e1_parse as e  # noqa: E402
from common import ROOT, pages, read_jsonl  # noqa: E402
p3 = read_jsonl(ROOT / "results" / "rerun" / "ingest_P3.jsonl")
pick = {}
for r in p3:
    if r.get("n_tokens", 0) >= 1024 and r["label"] not in pick:
        pick[r["label"]] = r["page_id"]
pg = {p["page_id"]: p for p in pages()}
from PIL import Image  # noqa: E402
m, proc = e.load_florence()
out = []
for label, pid in pick.items():
    t = time.perf_counter()
    md, info = e.parse_b(m, proc, Image.open(pg[pid]["path"]))
    lines = [l for l in md.splitlines() if l.strip()]
    rep = max(collections.Counter(lines).values()) if lines else 0
    ok = info["ended_eos"] and info["n_tokens"] < 4096 and info["dup_quads"] <= 2 and rep <= 3
    out.append({"label": label, "page_id": pid, **info, "max_line_repeat": rep, "page_s": round(time.perf_counter() - t, 1),
                "chars_B1k": len((ROOT / "results/rerun/parse/B" / f"{pid}.md").read_text(encoding="utf-8")), "chars_B4k": len(md), "pass": ok})
    print(out[-1], flush=True)
Path(os.environ["RERUN_OUT"]).mkdir(parents=True, exist_ok=True)
(Path(os.environ["RERUN_OUT"]) / "pilot_b4k.json").write_text(json.dumps({"pages": out, "pass": all(o["pass"] for o in out)}, indent=2))
print("PILOT", "PASS" if all(o["pass"] for o in out) else "FAIL")
