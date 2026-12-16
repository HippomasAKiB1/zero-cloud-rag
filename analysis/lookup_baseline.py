"""Non-LLM baseline for the cell-lookup tracks: find the table row that holds both printed numbers, return the asked column.

It reads the same parsed pages as the generator, searches every page of the corpus, and never sees a reference.
Header match: the nearest row above with a cell that resembles the asked column name (similarity >= 0.6).
Output per condition: answers and exact match, scored as in rerun_analysis.track3 (digits folded, raw answer)."""
import difflib, json, re, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
from zerocloud.parsing.layout_md import markdown_tables  # noqa: E402

DIG = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
norm = lambda s: " ".join(unicodedata.normalize("NFC", s).translate(DIG).split())  # noqa: E731
sim = lambda a, b: difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()  # noqa: E731


def index(corpus):
    """{page_id: markdown} -> [(page_id, rows so far on the page, this row, words per cell)], in page order."""
    out = []
    for pid, md in corpus.items():
        rows = []
        for t in markdown_tables(md):
            for line in t.splitlines():
                r = [c.strip() for c in line.strip().strip("|").split("|")]
                if set("".join(r)) - set("- "):
                    out.append((pid, list(rows), r, [set(re.split(r"[^\w]+", norm(c))) for c in r]))
                    rows.append(r)
    return out


def lookup(idx, keys, column):
    """Returns (answer, page_id), or ("", None) when no table row holds both keys. The header is the nearest row above that names the column."""
    keys = [norm(k) for k in keys]
    for pid, above, r, words in idx:
        if all(any(k in w for w in words) for k in keys):
            for h in reversed(above):
                c = max(range(len(h)), key=lambda i: sim(h[i], column))
                if sim(h[c], column) >= 0.6:
                    return (r[c] if c < len(r) else ""), pid
            return "", pid
    return "", None


_T = "x\n| নং | দাগ | খাজনা |\n| --- | --- | --- |\n| 12 | 34 | ৫ টাকা |\n| 12 | 35 | 6 টাকা |\n"
assert lookup(index({"p": _T}), ("12", "35"), "খাজনা") == ("6 টাকা", "p") and lookup(index({"p": _T}), ("1", "35"), "খাজনা") == ("", None)


def answer(corpus, idx, keys, column):
    """Both keys in one row; else, for forms that print the khatian number once in the heading, the plot number in a row of a page that shows the
    khatian number anywhere."""
    a, pid = lookup(idx, keys, column)
    if pid is None:
        has = {p for p, md in corpus.items() if norm(keys[0]) in re.split(r"[^\w]+", norm(md))}
        a, pid = lookup([x for x in idx if x[0] in has], keys[1:], column)
    return a, pid


_H = "খতিয়ান নং: ৭৭\n\n| দাগ | খাজনা |\n| --- | --- |\n| 34 | ৫ টাকা |\n"
assert answer({"q": _T, "p": _H}, index({"q": _T, "p": _H}), ("77", "34"), "খাজনা") == ("৫ টাকা", "p")


def main():
    """Scores every condition with a parse folder. REP=dev|test: the replication pages; unset: Track-3 (first rule only, as first run)."""
    sys.path.insert(0, str(ROOT / "scripts/rerun"))
    from common import OUT, PARSE_DIR, REP, REP_DATA, pages
    from zerocloud.eval.qa_harness import compute_exact_match
    load = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]  # noqa: E731
    if REP:
        rows = {p["page_id"]: p["cells"] for p in json.loads((REP_DATA / "pages.json").read_text(encoding="utf-8"))}
        qs = [dict(q, keys=[rows[q["doc_id"]][c][q["row"]] for c in list(rows[q["doc_id"]])[:2]]) for q in load(REP_DATA / "questions.jsonl") if q["kind"] == "main"]
    else:
        rows = {p["page_id"]: p["row_data"] for p in json.loads((ROOT / "data/s2_corpus/khatian_synthetic/ground_truth.json").read_text(encoding="utf-8"))}
        qs = [dict(q, keys=rows[q["doc_id"]][q["row"]][:2]) for q in load(ROOT / "data/s7_track3/track3.jsonl")]
    out = {}
    for d in sorted(x for x in PARSE_DIR.iterdir() if x.is_dir()):
        files = {p["page_id"]: d / f"{p['page_id']}.md" for p in pages()}
        if not all(f.exists() for f in files.values()):
            continue
        corpus = {k: unicodedata.normalize("NFC", f.read_text(encoding="utf-8")) for k, f in files.items()}
        idx = index(corpus)
        recs = []
        for q in qs:
            a, pid = answer(corpus, idx, q["keys"], q["column"]) if REP else lookup(idx, q["keys"], q["column"])
            recs.append({"query_id": q["query_id"], "doc_id": q["doc_id"], "answer": a, "page": pid,
                         "em": compute_exact_match(norm(a), norm(q["reference"])) / 100 if a else 0.0})
        out[d.name] = {"n": len(recs), "em": round(sum(r["em"] for r in recs) / len(recs), 6), "correct": int(sum(r["em"] for r in recs)),
                       "right_page": sum(r["page"] == r["doc_id"] for r in recs), "no_row": sum(r["page"] is None for r in recs), "records": recs}
        print(d.name, {k: v for k, v in out[d.name].items() if k != "records"})
    f = OUT / "analysis" / "lookup.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
