"""Post hoc: is the double frame around the first 15 Khatian pages why Tesseract's default mode dropped their key columns? (amendment, section R.2)
Reads each page with condition L as it is and with the frame removed (old pages) or added (new T1 pages). CPU only, no generator."""
import json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT / "analysis")]
from PIL import Image, ImageDraw, ImageOps  # noqa: E402
from e1_parse import parse_l  # noqa: E402
from lookup_baseline import norm  # noqa: E402

read = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]  # noqa: E731


def without(img):
    """The frame is drawn at 30 and 36 px from the edge, 3 and 1 px wide; nothing else lies within 45 px."""
    img = img.convert("RGB")
    out = Image.new("RGB", img.size, "white")
    box = (45, 45, img.width - 45, img.height - 45)
    out.paste(img.crop(box), box[:2])
    return out


def with_frame(img):
    img = ImageOps.expand(img.convert("RGB"), 45, "white")
    d = ImageDraw.Draw(img)
    for m, w in ((30, 3), (36, 1)):
        d.rectangle([m, m, img.width - m, img.height - m], outline="black", width=w)
    return img


def keys(text, pairs):
    toks = set(re.split(r"[^\w]+", norm(text)))
    return sum(all(norm(k) in toks for k in p) for p in pairs)


old, new = {}, {}
for q in read(ROOT / "data/s7_track3/track3.jsonl"):
    old.setdefault(q["doc_id"], []).append(re.findall(r"\d+", norm(q["query"]))[:2])
for q in read(ROOT / "data/s8_replication/test/questions.jsonl"):
    if q["kind"] == "main" and q["layout"] == "T1":
        new.setdefault(q["doc_id"], []).append(re.findall(r"\d+", norm(q["query"]))[:2])
out = {}
for name, pages, d, change in (("old", old, ROOT / "data/s2_corpus/khatian_synthetic", without), ("new_T1", new, ROOT / "data/s8_replication/test", with_frame)):
    rows = {}
    for pid, pairs in sorted(pages.items()):
        img = Image.open(d / f"{pid}.png")
        rows[pid] = {"n": len(pairs), "as_drawn": keys(parse_l(img), pairs), "changed": keys(parse_l(change(img)), pairs)}
        print(pid, rows[pid], flush=True)
    out[name] = {"pages": rows, **{k: sum(r[k] for r in rows.values()) for k in ("n", "as_drawn", "changed")}}
(ROOT / "results/replication/test/analysis/border_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print({k: {a: b for a, b in v.items() if a != "pages"} for k, v in out.items()})
