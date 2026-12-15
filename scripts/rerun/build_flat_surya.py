"""Condition SF (amendment row of 2026-12-16, H9): the text of S with the row marks removed. Same cells in the same order,
each on its own line with a blank line between, as Tesseract writes them in A11. Output: parse/SF/<page>.md"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PARSE_DIR, pages  # noqa: E402


def flatten(md: str) -> str:
    out = []
    for line in md.splitlines():
        if not line.startswith("|"):
            out.append(line.strip())
        elif set(line) - set("|- "):  # skip the |---| separator
            out += [c.strip() for c in line.strip().strip("|").split("|")]
    return "\n\n".join(x for x in out if x) + "\n"


assert flatten("t\n| a | b c |\n| --- | --- |\n| 1 |  |\n") == "t\n\na\n\nb c\n\n1\n"
(PARSE_DIR / "SF").mkdir(parents=True, exist_ok=True)
for p in pages():
    s = (PARSE_DIR / "S" / f"{p['page_id']}.md").read_text(encoding="utf-8")
    f = flatten(s)
    assert [w for w in s.split() if set(w) - set("|-")] == [w for w in f.split() if set(w) - set("|-")], p["page_id"]
    (PARSE_DIR / "SF" / f"{p['page_id']}.md").write_text(f, encoding="utf-8")
    if p["page_id"].startswith("khatian"):
        print(p["page_id"], len(s), len(f))
