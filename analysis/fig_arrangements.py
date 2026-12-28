"""Figure 1: part of a replication page and one of its rows as the generator receives it (S, SR, SK, SF). The strings are read from the stored
parses, not typed. Needs Pillow and xelatex with the font Nirmala UI:  python analysis/fig_arrangements.py"""
import subprocess
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG, PARSE, PAGE, OWNER = ROOT / "paper_vjai_v2/figures", ROOT / "results/replication/test/parse", "rep_01", "আনোয়ার ভূঁইয়া"


def lines(cond):
    return (PARSE / cond / f"{PAGE}.md").read_text(encoding="utf-8").splitlines()


def tex(s):
    return s.replace("|", r"\textbar{}").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("---", r"-{}-{}-")


def main():
    one = {c: next(i for i, ln in enumerate(lines(c)) if OWNER in ln) for c in ("S", "SR", "SK", "SF")}
    head = next(i for i, ln in enumerate(lines("S")) if ln.startswith("|"))
    s = [lines("S")[head], lines("S")[head + 1], lines("S")[one["S"]]]
    sr = [lines("SR")[head], lines("SR")[one["SR"]]]
    sf = lines("SF")[one["SF"]:one["SF"] + 13]
    assert len([x for x in sf if x]) == 7 and all(x in s[2] for x in sf if x)
    Image.open(ROOT / f"data/s8_replication/test/{PAGE}.png").crop((40, 180, 1256, 412)).save(FIG / "arrangements_crop.png")
    body = lambda ls: r"\\ ".join(tex(x) if x else r"\rule{0pt}{3pt}" for x in ls)  # noqa: E731
    box = lambda t, ls: rf"\textbf{{{t}}}\\[1pt]{{\bn {body(ls)}}}"  # noqa: E731
    sr_sp = [x.replace("  ", r"\ \ ") for x in sr]  # outside the f-string: Python 3.11 forbids backslashes there
    src = rf"""\documentclass[border=3pt]{{standalone}}
\usepackage{{fontspec,graphicx}}\setmainfont{{Times New Roman}}\newfontfamily\bn[Script=Bengali]{{Nirmala UI}}
\begin{{document}}\fontsize{{8}}{{10.5}}\selectfont
\begin{{minipage}}{{17cm}}\raggedright
\textbf{{Page (detail)}}\\[2pt]\includegraphics[width=17cm]{{arrangements_crop.png}}\\[5pt]
\begin{{minipage}}[t]{{12.7cm}}\raggedright
{box("S, Markdown table", s)}\\[6pt]
{box("SR, rows without marks", sr_sp)}\\[6pt]
{box("SK, name--value lines", [lines("SK")[one["SK"]]])}
\end{{minipage}}\hfill
\begin{{minipage}}[t]{{3.6cm}}\raggedright\fontsize{{8}}{{9}}\selectfont
{box("SF, one cell per line", sf)}
\end{{minipage}}
\end{{minipage}}
\end{{document}}
"""
    f = FIG / "arrangements.tex"
    f.write_text(src, encoding="utf-8")
    subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", f.name], cwd=FIG, check=True, stdout=subprocess.DEVNULL)
    for e in (".aux", ".log"):
        f.with_suffix(e).unlink()


if __name__ == "__main__":
    main()
