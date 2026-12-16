"""Replication pages and questions (Track-4). 48 test pages in 4 layouts (12 each), 8 questions per page; 8 development pages from another seed.

  python scripts/rerun/rep_build.py dev | test

Layouts: T1 the old template (all rules, key columns on the left); T2 other column order, keys inside the table; T3 the khatian number only in
the page header, rows named by plot number; T4 no vertical rules and no rules between rows. Rows, row height, font, font size and digits vary.
Values are drawn without replacement within a column, so an answer from a wrong row is always wrong. All text is NFC."""
import collections, hashlib, json, random, sys, unicodedata
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, features

ROOT = Path(__file__).resolve().parents[2]
nfc = lambda s: unicodedata.normalize("NFC", s)  # noqa: E731
BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
KH, DAG, OWN, SHARE, CLS, RENT, REM = (nfc(x) for x in ("খতিয়ান নং", "দাগ নং", "মালিকের নাম", "অংশ / হিস্যা", "জমির শ্রেণী", "বার্ষিক খাজনা", "মন্তব্য"))
ASK = {SHARE: "অংশ / হিস্যা কত?", CLS: "জমির শ্রেণী কী?", RENT: "বার্ষিক খাজনা কত?", REM: "মন্তব্য কী লেখা আছে?"}
PARA = {SHARE: "জমিতে মালিকের ভাগ কতটুকু?", CLS: "জমিটি কী ধরনের?", RENT: "জন্য বছরে কত টাকা খাজনা দিতে হয়?", REM: "পাশে মন্তব্যের ঘরে কী আছে?"}
ORDER = {"T1": [KH, DAG, OWN, SHARE, CLS, RENT, REM], "T2": [OWN, CLS, RENT, KH, SHARE, DAG, REM],
         "T3": [DAG, CLS, OWN, SHARE, REM, RENT], "T4": [KH, DAG, OWN, SHARE, CLS, RENT, REM]}
CLASSES = "নাল ভিটি বাগান পুকুর বাড়ি চালা ডোবা নালা রাস্তা কবরস্থান বাঁশঝাড় দোকান হালট গোচারণ".split() + ["ধানী জমি", "পতিত জমি", "চর জমি", "খেলার মাঠ"]
REMARKS = ["দখলীয়", "রেকর্ডীয়", "পৈতৃক সূত্রে প্রাপ্ত", "খাস খতিয়ানভুক্ত", "বিক্রয় সূত্রে প্রাপ্ত", "ইজারাকৃত", "বন্ধকী", "দান সূত্রে প্রাপ্ত", "হেবা দলিল মূলে",
           "নিলাম সূত্রে প্রাপ্ত", "বর্গা চাষকৃত", "অর্পিত সম্পত্তি", "মামলাধীন", "বণ্টননামা মূলে", "ওয়াকফ সম্পত্তি", "এওয়াজ সূত্রে প্রাপ্ত"]
FIRST = "করিম রহিম সালাম জব্বার রফিক শফিক কামাল জামাল হাসান হোসেন নাসির মতিন সুমন বাদল রতন মিলন আনোয়ার দেলোয়ার".split()
LAST = "মিয়া শেখ মোল্লা খান তালুকদার সরকার মন্ডল প্রামানিক হাওলাদার ভূঁইয়া".split()
PLACES = ["মুন্সিগঞ্জ", "ঢাকা", "কুমিল্লা", "নারায়ণগঞ্জ", "ময়মনসিংহ", "ফরিদপুর", "বগুড়া", "যশোর"]
FONTS = ["C:/Windows/Fonts/kalpurush.ttf", "C:/Windows/Fonts/Nirmala.ttc"]


def render(pid, layout, rnd, used):
    bengali, n = rnd.random() < 0.5, rnd.randint(6, 8) if layout == "T1" else rnd.randint(4, 14)
    size, row_h = rnd.randint(17, 24), rnd.randint(44, 110 if n <= 8 else 64)
    if layout == "T1":
        bengali, size, row_h = False, 17, 810 // n
    dig = lambda x: str(x).translate(BN) if bengali else str(x)  # noqa: E731

    def fresh(a, b):
        while (x := rnd.randint(a, b)) in used:
            pass
        used.add(x)
        return x
    share = lambda: " ".join(f"{dig(v)} {u}" for v, u in ((rnd.randint(1, 15), "আনা"), (rnd.randint(0, 19), "গণ্ডা"), (rnd.randint(1, 3), "কড়া"))[:rnd.randint(2, 3)])  # noqa: E731
    rent = lambda: f"{dig(rnd.randint(3, 95))} টাকা {dig(rnd.choice(['00', '25', '50', '75']))} পয়সা"  # noqa: E731

    def distinct(f):
        out = []
        while len(out) < n:
            if (v := f()) not in out:
                out.append(v)
        return out
    kh = fresh(101, 4999)
    cols = {KH: [dig(kh)] * n if layout == "T3" else [dig(kh)] + [dig(fresh(101, 4999)) for _ in range(n - 1)], DAG: [dig(fresh(5001, 9999)) for _ in range(n)],
            OWN: distinct(lambda: f"{rnd.choice(FIRST)} {rnd.choice(LAST)}"), SHARE: distinct(share), CLS: rnd.sample(CLASSES, n), RENT: distinct(rent), REM: rnd.sample(REMARKS, n)}
    cols = {k: [nfc(v) for v in vs] for k, vs in cols.items()}
    order = ORDER[layout]
    font, big = (ImageFont.truetype(FONTS[0 if layout == "T1" else rnd.randrange(2)], s) for s in (size, size + 8))
    w = [int(max(font.getlength(t) for t in [c] + cols[c])) + 2 * 14 + rnd.randint(0, 40) for c in order]
    x0, top, head = 60, 190, 56
    W, H = sum(w) + 2 * x0, top + head + n * row_h + 80
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    title = nfc("বাংলাদেশ ফরম নং ৫৪৬৩ / খতিয়ান (স্বত্বলিপি)")
    d.text(((W - big.getlength(title)) / 2, 40), title, fill="black", font=big)
    meta = [f"জেলা: {rnd.choice(PLACES)}", f"মৌজা: {rnd.choice(PLACES)}", f"জে. এল. নং: {dig(rnd.randint(12, 99))}"] + ([f"{KH}: {dig(kh)}"] if layout == "T3" else [])
    d.text((x0, 110), nfc("     ".join(meta)), fill="black", font=font)
    xs, ys = [x0], [top, top + head] + [top + head + (i + 1) * row_h for i in range(n)]
    for v in w:
        xs.append(xs[-1] + v)
    for i, y in enumerate(ys):
        if layout != "T4" or i in (0, 1, len(ys) - 1):
            d.line([xs[0], y, xs[-1], y], fill="black", width=2 if i in (0, 1, len(ys) - 1) else 1)
    for x in xs if layout != "T4" else []:
        d.line([x, ys[0], x, ys[-1]], fill="black", width=2)
    for c, x in zip(order, xs):
        for t, y, h in [(c, ys[0], head)] + [(v, ys[i + 1], row_h) for i, v in enumerate(cols[c])]:
            d.text((x + 14, y + h / 2), t, fill="black", font=font, anchor="lm")
    return img, {"page_id": pid, "layout": layout, "bengali_digits": bengali, "font_size": size, "n_rows": n, "columns": order, "cells": cols}


def questions(page, rnd, k0):
    q = lambda r, c, ask: nfc(f"{KH} {page['cells'][KH][r]}, {DAG} {page['cells'][DAG][r]} এর {ask[c]}")  # noqa: E731
    n, out = page["n_rows"], []
    slots = [c for c in ASK for _ in range(2)]
    rows = [r for _ in range(8 // n + 1) for r in rnd.sample(range(n), n)][:8]
    for r, c in zip(rows, rnd.sample(slots, 8)):
        while any(o["row"] == r and o["column"] == c for o in out):
            r = rnd.randrange(n)
        out.append({"kind": "main", "row": r, "column": c, "query": q(r, c, ASK), "reference": page["cells"][c][r]})
    r, c = rnd.randrange(n), rnd.choice(list(ASK))
    out.append({"kind": "paraphrase", "row": r, "column": c, "query": q(r, c, PARA), "reference": page["cells"][c][r]})
    r, c = rnd.randrange(n), rnd.choice(list(ASK))  # a plot number that is on no page
    out.append({"kind": "absent", "row": r, "column": c, "reference": "", "query": nfc(f"{KH} {page['cells'][KH][r]}, {DAG} {absent(page, rnd)} এর {ASK[c]}")})
    return [{"query_id": f"t4_{k0 + i:03d}", "doc_id": page["page_id"], "layout": page["layout"], **o} for i, o in enumerate(out)]


def absent(page, rnd):
    x = str(rnd.randint(10001, 19999))  # printed plot numbers have four digits
    return x.translate(BN) if page["bengali_digits"] else x


if __name__ == "__main__":
    which = sys.argv[1]
    assert which in ("dev", "test") and features.check("raqm"), "Bengali shaping needs Pillow with raqm"
    per, seed, prefix = (2, 7001, "repdev") if which == "dev" else (12, 20261216, "rep")
    rnd, used = random.Random(seed), set()
    out = ROOT / "data/s8_replication" / which
    out.mkdir(parents=True, exist_ok=True)
    layouts = [t for t in ORDER for _ in range(per)]
    rnd.shuffle(layouts)
    pages, qs = [], []
    for i, t in enumerate(layouts, 1):
        img, p = render(f"{prefix}_{i:02d}", t, rnd, used)
        img.save(out / f"{p['page_id']}.png")
        p["sha256"] = hashlib.sha256((out / f"{p['page_id']}.png").read_bytes()).hexdigest()
        for c in ASK:
            assert len(set(p["cells"][c])) == p["n_rows"]
        pages.append(p)
        qs += questions(p, rnd, len(qs))
    main = [q for q in qs if q["kind"] == "main"]
    assert len({q["query"] for q in main}) == len(main) == 8 * len(pages) and len(set(collections.Counter(q["column"] for q in main).values())) == 1
    (out / "pages.json").write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "questions.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs), encoding="utf-8")
    print(which, len(pages), "pages", len(main), "main questions", collections.Counter(layouts), hashlib.sha256((out / "questions.jsonl").read_bytes()).hexdigest()[:16])
