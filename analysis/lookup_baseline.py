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
