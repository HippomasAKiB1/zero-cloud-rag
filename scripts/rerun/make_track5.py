"""Track-5: real-form questions written by a co-author on the 60 BaFCo pages (amendment R.7).

Reads data/s9_realforms/source/ (the co-author's spreadsheet and the picture-to-page table) and writes
data/s9_realforms/track5.jsonl, one record per question with the co-author's answer and accepted variants.
With --blind OUTDIR it also writes a sheet without answers, plus the page images, for the second annotator.
"""
import argparse, csv, json, re, shutil, sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/s9_realforms/source"
OUT = ROOT / "data/s9_realforms/track5.jsonl"


def records():
    pages = {int(re.search(r"\d+", r["pic"]).group()): r["image"] for r in csv.DictReader(open(SRC / "pic_to_image.csv", encoding="utf-8"))}
    d = pd.read_excel(SRC / "questions_coauthor.xlsx").fillna("")
    pic, out = None, []
    for _, r in d.iterrows():
        q = str(r["Question"]).strip()
        if re.fullmatch(r"(?i)pic\W*\d+.*", q):
            pic = int(re.search(r"\d+", q).group()); continue
        if not q:
            continue
        alts = [a.strip() for c in ("Other Correct Ways", "Unnamed: 3", "Unnamed: 4") for a in str(r[c]).split(";") if a.strip()]
        ans = str(r["Answer"]).strip()
        assert ans and pic in pages, (pic, q)
        out.append({"query_id": f"t5_{len(out) + 1:03d}", "pic": pic, "image": pages[pic], "doc_id": pages[pic].rsplit("_id", 1)[1],
                    "query": q, "refs": [ans] + [a for a in dict.fromkeys(alts) if a != ans]})
    assert len(out) == 120 and len({r["pic"] for r in out}) == 60, len(out)
    return out


def merge(recs, sheet):
    """Add the second annotator's blind answers: agreement is token F1 (digits folded) between their answer and the first annotator's references."""
    from openpyxl import load_workbook
    sys.path.insert(0, str(ROOT / "src"))
    from zerocloud.eval.qa_harness import compute_semantic_f1
    fold = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    rows = {str(r[0]): r for r in load_workbook(sheet).active.iter_rows(min_row=2, values_only=True) if r[0]}
    yes = lambda v: str(v or "").strip().lower() in ("y", "yes", "হ্যাঁ")  # noqa: E731
    for q in recs:
        r = rows[q["query_id"]]
        ans2 = str(r[3] or "").strip()
        refs2 = [ans2] + [x.strip() for x in str(r[4] or "").split(";") if x.strip()] if ans2 else []
        f = max((compute_semantic_f1(ans2.translate(fold), x.translate(fold)) for x in q["refs"]), default=0.0) if ans2 else 0.0
        q.update(refs1=q["refs"], refs2=refs2, refs=list(dict.fromkeys(q["refs"] + refs2)), f1_between=round(f, 2), agree=f >= 50,
                 verbatim=yes(r[5]), in_table=yes(r[6]))
    return recs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--blind"); ap.add_argument("--merge", help="second annotator's filled sheet"); a = ap.parse_args()
    recs = records()
    if a.merge:
        recs = merge(recs, a.merge)
    with open(OUT.with_name("track5_merged.jsonl") if a.merge else OUT, "w", encoding="utf-8", newline="\n") as f:  # never overwrite the registered file (R.7b)
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    print(f"{len(recs)} questions on {len({r['doc_id'] for r in recs})} pages -> {OUT.with_name('track5_merged.jsonl') if a.merge else OUT}")
    if a.blind:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font
        o = Path(a.blind); (o / "images").mkdir(parents=True, exist_ok=True)
        wb = Workbook(); ws = wb.active; ws.title = "answers"
        head = ["No.", "Image file", "Question", "Your answer (as printed on the form)", "Other correct ways to write it (separate with ;)",
                "Is the answer printed word for word on the form? (y/n)", "Is the answer inside a table cell? (y/n)", "Comment"]
        ws.append(head)
        for r in recs:
            img = f"pic{r['pic']:02d}_{r['image']}.jpg"
            shutil.copy(ROOT / "data/s2_corpus" / "_".join(r["image"].split("_")[:2]) / f"{r['image']}.jpg", o / "images" / img)
            ws.append([r["query_id"], img, r["query"], "", "", "", "", ""])
        for row in ws.iter_rows():
            for c in row:
                c.font = Font(name="Arial", bold=c.row == 1); c.alignment = Alignment(wrap_text=True, vertical="top")
        for col, w in zip("ABCDEFGH", (8, 34, 60, 40, 40, 18, 18, 25)):
            ws.column_dimensions[col].width = w
        ws.freeze_panes = "D2"
        wb.save(o / "realform_blind_sheet.xlsx")
        print("blind sheet ->", o)


if __name__ == "__main__":
    sys.exit(main())
