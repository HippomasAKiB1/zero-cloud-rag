"""Track-3: cell-lookup questions on the synthetic Khatian pages, keyed on printed numbers, answers from the generator's records.

Frozen before any run (amendment row of 2026-12-15). Per page: 4 rows (seed 2026), each asked for 2 of 4 columns -> 8 questions.
"""
import collections
import hashlib
import json
import random
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
nfc = lambda s: unicodedata.normalize("NFC", s)  # noqa: E731  (the records and this file encode য় differently)
ASK = {3: "অংশ / হিস্যা কত?", 4: "জমির শ্রেণী কী?", 5: "বার্ষিক খাজনা কত?", 6: "মন্তব্য কী লেখা আছে?"}
pages = json.loads((ROOT / "data/s2_corpus/khatian_synthetic/ground_truth.json").read_text(encoding="utf-8"))
keys = collections.Counter((r[0], r[1]) for p in pages for r in p["row_data"])
assert len(pages) == 15 and max(keys.values()) == 1, "each (khatian, plot) pair must name exactly one row in the corpus"
rnd = random.Random(2026)
out = []
for p in pages:
    assert [nfc(c) for c in p["columns"][:2]] == [nfc("খতিয়ান নং"), nfc("দাগ নং")] and len(p["row_data"]) >= 4
    for i in sorted(rnd.sample(range(len(p["row_data"])), 4)):
        r = p["row_data"][i]
        for c in sorted(rnd.sample(sorted(ASK), 2)):
            assert r[c].strip()
            out.append({"query_id": f"t3_{len(out):03d}", "doc_id": p["page_id"], "row": i, "column": p["columns"][c],
                        "query": nfc(f"খতিয়ান নং {r[0]}, দাগ নং {r[1]} এর {ASK[c]}"), "reference": r[c].strip()})
assert len({q["query"] for q in out}) == len(out) == 120
f = ROOT / "data/s7_track3/track3.jsonl"
f.parent.mkdir(parents=True, exist_ok=True)
f.write_bytes("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in out).encode("utf-8"))
print(len(out), hashlib.sha256(f.read_bytes()).hexdigest(), collections.Counter(q["column"] for q in out))
