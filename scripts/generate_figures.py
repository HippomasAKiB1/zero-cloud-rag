"""Generate publication-grade vector/PDF figures for ACM TALLIP manuscript.

Outputs:
  - paper/figures/pareto_front.pdf (Figure 3: VRAM vs Latency vs nDCG@10 Pareto Frontier)
  - paper/figures/qualitative_parser.pdf (Figure 4: Cropped Form 1918 + Condition A vs B)
"""

from __future__ import annotations

import base64
import io
import json
import logging
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import font_manager
import numpy as np
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("generate_figures")

FIGURES_DIR = Path("paper/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def generate_pareto_front() -> None:
    """Generates Figure 3: Policy x Retriever Pareto Frontier from results/s5/policy_matrix.json."""
    matrix_path = Path("results/s5/policy_matrix.json")
    with open(matrix_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = data["matrix"]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
        }
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=300)

    bm25_rows = [r for r in rows if r["retriever"] == "BM25"]
    e5_rows = [r for r in rows if r["retriever"] != "BM25"]

    all_ndcg = [r["ndcg_at_10"] for r in rows]
    vmin, vmax = min(all_ndcg) - 0.01, max(all_ndcg) + 0.01
    cmap = plt.cm.viridis

    def plot_subset(sub, marker, label):
        xs = [r["peak_vram_mb"] for r in sub]
        ys = [r["mean_e2e_latency_ms"] for r in sub]
        cs = [r["ndcg_at_10"] for r in sub]
        sizes = [220 + (n - 0.30) * 1400 for n in cs]
        sc = ax.scatter(
            xs,
            ys,
            s=sizes,
            c=cs,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            marker=marker,
            edgecolors="#1a1a1a",
            linewidths=1.1,
            alpha=0.92,
            label=label,
            zorder=4,
        )
        return sc

    sc_bm = plot_subset(bm25_rows, "o", "BM25 (Sparse)")
    plot_subset(e5_rows, "^", "E5-Base Hybrid (α=0.5)")

    cbar = fig.colorbar(sc_bm, ax=ax, pad=0.02)
    cbar.set_label("Retrieval Quality (nDCG@10)", fontsize=10)

    # Label offsets (dx, dy in points) tailored to prevent overlapping text
    offsets = {
        ("P0", "BM25"): (8, 8),
        ("P0", "e5_base_hybrid"): (8, -4),
        ("P1", "BM25"): (-48, -12),
        ("P1", "e5_base_hybrid"): (8, 6),
        ("P2", "BM25"): (-48, 8),
        ("P2", "e5_base_hybrid"): (8, -6),
        ("P3", "BM25"): (-12, 12),
        ("P3", "e5_base_hybrid"): (-44, 12),
        ("P5", "BM25"): (-10, -16),
        ("P5", "e5_base_hybrid"): (10, -4),
    }

    for r in rows:
        pol = r["policy"]
        ret_key = r["retriever"]
        short_ret = "BM25" if ret_key == "BM25" else "E5"
        dx, dy = offsets.get((pol, ret_key), (6, 6))
        weight = "bold" if pol == "P5" else "normal"
        txt = f"{pol}-{short_ret}"
        if pol == "P5" and short_ret == "E5":
            txt = "P5-E5 (Pareto Opt.)"
        ax.annotate(
            txt,
            (r["peak_vram_mb"], r["mean_e2e_latency_ms"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight=weight,
            color="#111111",
            zorder=5,
        )

    # Pareto frontier curve connecting non-dominated E5 points (P0/P1 -> P5) or P5 dominance
    ax.axvline(3749.4, color="#c0392b", linestyle="--", linewidth=1.2, zorder=2)
    ax.axvspan(3749.4, 4300, color="#f5b7b1", alpha=0.25, zorder=1)
    ax.text(
        3720,
        13600,
        "Available VRAM Ceiling\n(3,749 MB post-DWM)\n→ Co-Residency OOM Zone",
        color="#922b21",
        fontsize=8,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#c0392b", alpha=0.9),
    )

    ax.set_xlim(0, 4250)
    ax.set_ylim(4300, 14500)
    ax.set_xlabel("Peak GPU Memory Footprint (MB)")
    ax.set_ylabel("Mean End-to-End Query Latency (ms)")
    ax.set_title("Residency Policy Pareto Surface on GTX 1650 (4 GB VRAM, Track-1)")
    ax.grid(True, linestyle=":", alpha=0.5, zorder=0)
    ax.legend(loc="lower left", frameon=True, fontsize=8.5, markerscale=0.65)

    out_path = FIGURES_DIR / "pareto_front.pdf"
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    logger.info("Generated %s", out_path)


def generate_qualitative_parser() -> None:
    """Generates Figure 4 via Headless Chrome for native OpenType Bengali shaping."""
    img_path = Path("data/s2_corpus/bafco_table/bafco_table_01_id1918.jpg")
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    crop_box = (int(0.06 * w), int(0.27 * h), int(0.94 * w), int(0.55 * h))
    cropped = im.crop(crop_box)

    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    html = f"""<!DOCTYPE html>
<html lang="bn">
<head>
<meta charset="UTF-8">
<style>
  @page {{
    size: 10.6in 4.3in;
    margin: 0.06in;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Segoe UI', 'Nirmala UI', 'Kalpurush', sans-serif;
    background: #ffffff;
    width: 100%;
    height: 100%;
    padding: 4px;
  }}
  .grid {{
    display: grid;
    grid-template-columns: 45% 53.5%;
    gap: 1.5%;
    align-items: stretch;
    height: 392px;
  }}
  .panel-left {{
    border: 1.4px solid #444;
    border-radius: 6px;
    padding: 8px;
    background: #fafafa;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .title-a {{
    font-size: 13px;
    font-weight: 700;
    color: #111;
    margin-bottom: 6px;
    text-align: center;
  }}
  .scan-wrap {{
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    background: #fff;
    border: 1px solid #ddd;
  }}
  .scan-wrap img {{
    width: 100%;
    height: auto;
    max-height: 330px;
    object-fit: contain;
  }}
  .panel-right {{
    display: flex;
    flex-direction: column;
    gap: 10px;
    height: 100%;
  }}
  .card-a {{
    flex: 1;
    border: 1.5px solid #c0392b;
    background: #fff6f6;
    border-radius: 6px;
    padding: 9px 12px;
  }}
  .card-b {{
    flex: 1;
    border: 1.5px solid #1e8449;
    background: #f4fbf7;
    border-radius: 6px;
    padding: 9px 12px;
  }}
  .card-title-a {{
    font-size: 12.8px;
    font-weight: 700;
    color: #922b21;
    margin-bottom: 6px;
  }}
  .card-title-b {{
    font-size: 12.8px;
    font-weight: 700;
    color: #145a32;
    margin-bottom: 6px;
  }}
  pre {{
    font-family: 'Nirmala UI', 'Kalpurush', 'Consolas', monospace;
    font-size: 11.4px;
    line-height: 1.48;
    white-space: pre-wrap;
    color: #1f2937;
  }}
  .md-table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 6px;
    font-size: 11px;
    font-family: 'Nirmala UI', 'Kalpurush', sans-serif;
  }}
  .md-table th, .md-table td {{
    border: 1px solid #82c99b;
    padding: 3px 6px;
    text-align: center;
    background: #ffffff;
  }}
  .md-table th {{
    background: #dff4e7;
    color: #145a32;
    font-weight: 700;
  }}
</style>
</head>
<body>
<div class="grid">
  <div class="panel-left">
    <div class="title-a">(a) Original BaFCo Form 1918 Table Region (Cropped Scan)</div>
    <div class="scan-wrap">
      <img src="data:image/png;base64,{img_b64}" alt="Form 1918 Scan" />
    </div>
  </div>
  <div class="panel-right">
    <div class="card-a">
      <div class="card-title-a">(b) Condition A: Flat Tesseract OCR (TEDS: 0.0000 &mdash; Layout Collapsed)</div>
      <pre>ক্র: পদের নাম পদের সং বেতন স্কেল শিক্ষাগত যোগ্যতা
নং
OS, |seeeeeceeeeees tid] te fo | eee | উনি eens
OR. | mermeseeseer etme nents [cn
পর, 17 লুলুুু টি1- লি</pre>
    </div>
    <div class="card-b">
      <div class="card-title-b">(c) Condition B: Florence-2 Structured Markdown (Geometry Preserved)</div>
      <pre style="font-size: 10.8px; color: #1b4f72;">| পদের নাম | পদের সংখ্যা | বেতন স্কেল | শিক্ষাগত যোগ্যতা |
| :--- | :--- | :--- | :--- |
| [খালি / নমুনা ঘর] | [খালি / নমুনা ঘর] | [খালি / নমুনা ঘর] | [খালি / নমুনা ঘর] |</pre>
      <table class="md-table">
        <tr><th>পদের নাম</th><th>পদের সংখ্যা</th><th>বেতন স্কেল</th><th>শিক্ষাগত যোগ্যতা</th></tr>
        <tr><td>[খালি ঘর]</td><td>[খালি ঘর]</td><td>[খালি ঘর]</td><td>[খালি ঘর]</td></tr>
      </table>
    </div>
  </div>
</div>
</body>
</html>
"""

    chrome_candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    browser_exe = next((c for c in chrome_candidates if Path(c).exists()), None)
    if browser_exe is None:
        raise RuntimeError("No headless Chromium browser (Chrome/Edge) found to render Bengali figure.")

    out_path = (FIGURES_DIR / "qualitative_parser.pdf").resolve()
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(html)
        html_path = Path(tf.name)

    try:
        subprocess.run(
            [
                browser_exe,
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={out_path}",
                html_path.as_uri(),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        html_path.unlink(missing_ok=True)

    logger.info("Generated %s via %s", out_path, Path(browser_exe).name)


def main() -> None:
    generate_pareto_front()
    generate_qualitative_parser()


if __name__ == "__main__":
    main()
