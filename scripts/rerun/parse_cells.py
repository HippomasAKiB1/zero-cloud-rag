"""Condition C: classical ruled-table parsing on the CPU. Deskew, find long horizontal and vertical rules, cut the cells out, read each with
Tesseract (--psm 6 on a doubled crop), write a Markdown table. Text outside the grid, and pages without a grid, come from L11.
Every threshold below was set on the 15 Track-3 pages and their scan-like copies (the development set), none on replication pages."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytesseract  # noqa: E402
from PIL import Image  # noqa: E402
from zerocloud.parsing.layout_md import Box, boxes_to_markdown  # noqa: E402


def binarise(g):
    """1 = ink. The local threshold copes with the brightness ramp of the scan-like copies."""
    return (cv2.adaptiveThreshold(cv2.GaussianBlur(g, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15) > 0).astype(np.uint8)


def deskew(g):
    """Rotate by the angle in [-2, 2] degrees that gives the sharpest row profile."""
    small = cv2.resize(binarise(g).astype(np.float32), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    h, w = small.shape

    def score(a):
        p = cv2.warpAffine(small, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1), (w, h)).sum(1)
        return float(((p[1:] - p[:-1]) ** 2).sum())
    a = max(np.arange(-2, 2.01, 0.1), key=score)
    if abs(a) < 0.05:
        return g
    H, W = g.shape
    return cv2.warpAffine(g, cv2.getRotationMatrix2D((W / 2, H / 2), float(a), 1), (W, H), flags=cv2.INTER_CUBIC, borderValue=255)


def grid(g):
    """Positions of the horizontal and vertical rules of the largest ruled table, or None."""
    ink = cv2.dilate(binarise(g), np.ones((3, 3), np.uint8))  # closes small breaks in the rules
    H, W = ink.shape
    hor = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, W // 12), np.uint8))
    ver = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((H // 12, 1), np.uint8))
    n, lab, stat, _ = cv2.connectedComponentsWithStats(cv2.dilate(hor | ver, np.ones((5, 5), np.uint8)))
    best = None
    for i in range(1, n):
        x, y, w, h, _ = stat[i]
        if w < W * 0.3 or h < H * 0.08:
            continue
        m = lab[y:y + h, x:x + w] == i
        ys = runs(((hor[y:y + h, x:x + w] > 0) & m).sum(1) > 0.6 * w)
        xs = runs(((ver[y:y + h, x:x + w] > 0) & m).sum(0) > 0.6 * h)
        if len(ys) >= 3 and len(xs) >= 3 and (best is None or (len(ys) - 1) * (len(xs) - 1) > best[0]):
            best = ((len(ys) - 1) * (len(xs) - 1), [y + v for v in ys], [x + v for v in xs])
    return best and best[1:]


def runs(on):
    """Centres of the runs of True, merging runs less than 8 px apart."""
    c = []
    for i in np.flatnonzero(on):
        if c and i - c[-1][1] < 8:
            c[-1][1] = i
        else:
            c.append([i, i])
    return [(a + b) // 2 for a, b in c]


def parse_c(img):
    g = deskew(np.asarray(img.convert("L")))
    d = pytesseract.image_to_data(Image.fromarray(g), lang="ben+eng", config="--psm 11", output_type=pytesseract.Output.DICT)
    boxes = [Box(d["left"][i], d["top"][i], d["left"][i] + d["width"][i], d["top"][i] + d["height"][i], d["text"][i])
             for i in range(len(d["text"])) if str(d["text"][i]).strip() and float(d["conf"][i]) >= 0]
    t = grid(g)
    if not t:
        return boxes_to_markdown(boxes), 0
    ys, xs = t
    rows = []
    for y0, y1 in zip(ys, ys[1:]):
        row = []
        for x0, x1 in zip(xs, xs[1:]):
            c = g[y0 + 5:y1 - 4, x0 + 5:x1 - 4]
            ink = binarise(c).sum(1) if min(c.shape, default=0) >= 12 else np.zeros(1)
            r = np.flatnonzero(ink > 0)
            if len(r) < 5:
                row.append("")
                continue
            c = cv2.resize(c[max(0, r[0] - 8):r[-1] + 9], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            c = cv2.copyMakeBorder(c, 20, 20, 20, 20, cv2.BORDER_REPLICATE)
            row.append(" ".join(pytesseract.image_to_string(Image.fromarray(c), lang="ben+eng", config="--psm 6").split()).replace("|", "/"))
        rows.append(row)
    table = ["| " + " | ".join(r) + " |" for r in rows]
    table.insert(1, "| " + " | ".join(["---"] * len(rows[0])) + " |")
    part = lambda keep: boxes_to_markdown([b for b in boxes if keep(b)]).strip()  # noqa: E731
    text = [part(lambda b: b.cy < ys[0]), "\n".join(table), part(lambda b: b.cy > ys[-1])]
    return "\n\n".join(x for x in text if x) + "\n", (len(ys) - 1) * (len(xs) - 1)


if __name__ == "__main__":
    import time
    from common import OUT, PARSE_DIR, append_jsonl, done_keys, pages
    jobs = [("C", p["page_id"], p["path"]) for p in pages()]
    if (OUT / "degraded_pages").exists():
        jobs += [("Cd", p["page_id"], OUT / "degraded_pages" / f"{p['page_id']}.png" if p["label"] == "khatian_synthetic" else None) for p in pages()]
    log = OUT / "ingest_C.jsonl"
    done = done_keys(log, "key")
    for cond, pid, path in jobs:
        (PARSE_DIR / cond).mkdir(parents=True, exist_ok=True)
        if path is None:  # real forms are the same in both conditions
            (PARSE_DIR / cond / f"{pid}.md").write_text((PARSE_DIR / "C" / f"{pid}.md").read_text(encoding="utf-8"), encoding="utf-8")
        elif f"{cond}/{pid}" not in done:
            t = time.perf_counter()
            md, cells = parse_c(Image.open(path))
            (PARSE_DIR / cond / f"{pid}.md").write_text(md, encoding="utf-8")
            append_jsonl(log, {"key": f"{cond}/{pid}", "cond": cond, "page_id": pid, "cells": cells, "s": round(time.perf_counter() - t, 2)})
            print(cond, pid, cells, flush=True)
