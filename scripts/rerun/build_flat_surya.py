"""Condition SF (amendment row of 2026-12-16, H9): the text of S with the row marks removed. Same cells in the same order,
each on its own line with a blank line between, as Tesseract writes them in A11. Output: parse/SF/<page>.md
Condition SR (row of 2026-12-16 05:37): each table row on one line, cells separated by two spaces, no table marks. Output: parse/SR/<page>.md
Condition SK (replication only): each table row on one line as "column name: value; ...", no table marks. Output: parse/SK/<page>.md; CK: the same from C"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PARSE_DIR, REP, pages  # noqa: E402


def flatten(md: str, rows: bool = False) -> str:
    out = []
    for line in md.splitlines():
        if not line.startswith("|"):
            out.append(line.strip())
        elif set(line) - set("|- "):  # skip the |---| separator
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            out += ["  ".join(c for c in cells if c)] if rows else cells
    return ("\n" if rows else "\n\n").join(x for x in out if x) + "\n"


def named(md: str) -> str:
    """Every cell carries its column name: the first row of the table without an empty cell (layout_md can put the page heading into the rows above)."""
    out, head = [], None
    for line in md.splitlines():
        if not line.startswith("|"):
            out, head = out + [line.strip()], None
        elif set(line) - set("|- "):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            assert head is None or len(cells) <= len(head)
            if head is None and all(cells):
                head = cells
            elif head is None:
                out.append("  ".join(c for c in cells if c))
            else:
                out.append("; ".join(f"{h}: {c}" if h else c for h, c in zip(head, cells) if c))
    return "\n".join(x for x in out if x) + "\n"


assert named("t\n| a | b c |\n| --- | --- |\n| 1 |  |\n| 2 | 3 |\nu\n") == "t\na: 1\na: 2; b c: 3\nu\n"
assert named("| h |  |\n| --- | --- |\n| a | b |\n| 2 | 3 |\n") == "h\na: 2; b: 3\n"
assert flatten("t\n| a | b c |\n| --- | --- |\n| 1 |  |\n") == "t\n\na\n\nb c\n\n1\n"
assert flatten("t\n| a | b c |\n| --- | --- |\n| 1 |  |\n", rows=True) == "t\na  b c\n1\n"
CONDS = [("SF", "S"), ("SR", "S")] + ([("SLFd", "SLd")] if (PARSE_DIR / "SLd").exists() else [])  # SLFd: amendment row 2026-12-16
for p, cond, src in ((p, c, s) for c, s in CONDS for p in pages()):
    (PARSE_DIR / cond).mkdir(parents=True, exist_ok=True)
    s = (PARSE_DIR / src / f"{p['page_id']}.md").read_text(encoding="utf-8")
    f = flatten(s, rows=cond == "SR")
    assert [w for w in s.split() if set(w) - set("|-")] == [w for w in f.split() if set(w) - set("|-")], p["page_id"]
    (PARSE_DIR / cond / f"{p['page_id']}.md").write_text(f, encoding="utf-8")
    if p["page_id"].startswith("khatian"):
        print(cond, p["page_id"], len(s), len(f))
if REP:
    for cond, src, p in ((c, s, p) for c, s in (("SK", "S"), ("CK", "C")) for p in pages()):
        (PARSE_DIR / cond).mkdir(parents=True, exist_ok=True)
        (PARSE_DIR / cond / f"{p['page_id']}.md").write_text(named((PARSE_DIR / src / f"{p['page_id']}.md").read_text(encoding="utf-8")), encoding="utf-8")
