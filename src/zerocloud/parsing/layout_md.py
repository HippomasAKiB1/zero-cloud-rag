"""Turn OCR text boxes into Markdown (frozen by amendment A-2026-12-13, used by conditions L and B).

Rows: boxes whose vertical centres lie within 0.6 x median box height of the running row centre.
Cells: inside a row, boxes sorted by x; a gap wider than 1.5 x median character width starts a new cell.
Tables: maximal runs of >= 2 consecutive rows that each have >= 2 cells become one Markdown table
(width = max cells in the run, short rows padded). All other rows are emitted as plain text lines.
No ground-truth input is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import List, Sequence


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return self.y1 - self.y0


def _rows(boxes: Sequence[Box]) -> List[List[Box]]:
    boxes = [b for b in boxes if b.text.strip()]
    if not boxes:
        return []
    tol = 0.6 * median(b.h for b in boxes)
    rows: List[List[Box]] = []
    for b in sorted(boxes, key=lambda b: b.cy):
        if rows and abs(b.cy - median(x.cy for x in rows[-1])) <= tol:
            rows[-1].append(b)
        else:
            rows.append([b])
    return [sorted(r, key=lambda b: b.x0) for r in rows]


def _cells(row: List[Box], char_w: float) -> List[str]:
    cells: List[List[str]] = [[row[0].text.strip()]]
    for prev, b in zip(row, row[1:]):
        if b.x0 - prev.x1 > 1.5 * char_w:
            cells.append([b.text.strip()])
        else:
            cells[-1].append(b.text.strip())
    return [" ".join(c).replace("|", "/") for c in cells]


def boxes_to_markdown(boxes: Sequence[Box]) -> str:
    rows = _rows(boxes)
    if not rows:
        return ""
    widths = [(b.x1 - b.x0) / max(1, len(b.text.strip())) for r in rows for b in r]
    char_w = median(widths) if widths else 1.0
    cell_rows = [_cells(r, char_w) for r in rows]
    out: List[str] = []
    i = 0
    while i < len(cell_rows):
        j = i
        while j < len(cell_rows) and len(cell_rows[j]) >= 2:
            j += 1
        if j - i >= 2:
            run = cell_rows[i:j]
            w = max(len(r) for r in run)
            pad = [r + [""] * (w - len(r)) for r in run]
            out.append("| " + " | ".join(pad[0]) + " |")
            out.append("| " + " | ".join(["---"] * w) + " |")
            out.extend("| " + " | ".join(r) + " |" for r in pad[1:])
            out.append("")
            i = j
        else:
            out.append(" ".join(cell_rows[i]))
            i += 1
    return "\n".join(out).strip() + "\n"


def markdown_tables(md: str) -> List[str]:
    """Split a Markdown document into its table blocks."""
    blocks, cur = [], []
    for line in md.splitlines():
        if line.startswith("|"):
            cur.append(line)
        elif cur:
            blocks.append("\n".join(cur))
            cur = []
    if cur:
        blocks.append("\n".join(cur))
    return blocks
