"""Main figure of the paper (replication) and the same view of the development pages. Run after rerun_analysis.py with any Python that has matplotlib:  python analysis/fig_track3.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
AN, FIG = ROOT / "results/rerun/analysis", ROOT / "paper_vjai_v2/figures"


def fig_track3():
    """Exact match on Track-3 by recognition (groups) and row structure (bars). Values and intervals from exploratory.json."""
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "pdf.fonttype": 42})
    s = json.loads((AN / "exploratory.json").read_text(encoding="utf-8"))["track3"]["summary"]
    groups = (("Tesseract,\ndefault", "A", None, "L"), ("Tesseract,\nsparse text", "A11", None, "L11"), ("Surya", "SF", "SR", "S"))
    bars = (("Flat text", "#f47230"), ("One table row per line", "#00b894"), ("One table row per line, Markdown marks", "#257de0"))
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.65), sharey=True)
    for ax, ret, title in zip(axes, ("e5h", "gold"), ("Hybrid retrieval", "Correct page given")):
        for g, (_, *conds) in enumerate(groups):
            have = [(k, c) for k, c in enumerate(conds) if c and f"{c}_{ret}" in s]
            for n, (k, c) in enumerate(have):
                x, v = g + (n - (len(have) - 1) / 2) * 0.27, s[f"{c}_{ret}"]
                em, (lo, hi) = 100 * v["em"], (100 * z for z in v["em_ci_page"])
                ax.bar(x, em, 0.25, color=bars[k][1], label=bars[k][0] if ax is axes[0] else None)
                if hi > lo:
                    ax.plot([x, x], [lo, hi], color="#191919", lw=0.9)
                ax.text(x, hi + 1.5, f"{em:.0f}" if em == int(em) else f"{em:.1f}", ha="center", va="bottom", fontsize=8, color="#191919")
        ax.set_xticks(range(len(groups)), [g[0] for g in groups])
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylim(0, 80)
        ax.grid(axis="y", color="#e4e4e4", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for e in ("top", "right", "left"):
            ax.spines[e].set_visible(False)
    axes[0].set_ylabel("Exact match (%)")
    h = {lb: p for p, lb in zip(*axes[0].get_legend_handles_labels())}
    order = [b for b, _ in bars if b in h]
    fig.legend([h[b] for b in order], order, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "track3_factorial.pdf")
    fig.savefig(AN / "track3_factorial.png", dpi=170)
    plt.close(fig)


def fig_replication():
    """Exact match on the 48 new pages by how the words were read (groups) and arranged (bars). Values and intervals from replication.json."""
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "pdf.fonttype": 42})
    s = json.loads((ROOT / "results/replication/test/analysis/replication.json").read_text(encoding="utf-8"))["summary"]
    groups = (("Tesseract,\ndefault", None, "L", None), ("Tesseract,\nsparse text", "A11", "L11", None), ("Tesseract,\ncell crops", None, "C", "CK"), ("Surya", "SF", "S", "SK"))
    bars = (("One cell per line", "#f47230", ""), ("Markdown table", "#257de0", ""), ("\u201ccolumn name: value\u201d lines", "#00b894", "////"))  # hatch: blue and green look alike in grey
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.65), sharey=True)
    for ax, tag, title in zip(axes, ("", "_3b"), ("Qwen2.5-1.5B", "Qwen2.5-3B")):
        for g, (_, *conds) in enumerate(groups):
            have = [(k, c) for k, c in enumerate(conds) if c and c + tag in s]
            if not have:
                ax.text(g, 1.5, "not run", ha="center", va="bottom", fontsize=8, color="#666666")
            for n, (k, c) in enumerate(have):
                x, v = g + (n - (len(have) - 1) / 2) * 0.27, s[c + tag]
                ax.bar(x, v["em"], 0.25, color=bars[k][1], hatch=bars[k][2], edgecolor="white", lw=0, label=bars[k][0] if ax is axes[0] else None)
                ax.plot([x, x], v["ci"], color="#191919", lw=0.9)
                ax.text(x, v["ci"][1] + 1.5, f"{v['em']:.1f}", ha="center", va="bottom", fontsize=7.5, color="#191919")
        ax.set_xticks(range(len(groups)), [g[0] for g in groups])
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylim(0, 90)
        ax.grid(axis="y", color="#e4e4e4", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for e in ("top", "right", "left"):
            ax.spines[e].set_visible(False)
    axes[0].set_ylabel("Exact match (%)")
    h = {lb: p for p, lb in zip(*axes[0].get_legend_handles_labels())}
    fig.legend([h[b] for b, *_ in bars], [b for b, *_ in bars], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "replication.pdf")
    fig.savefig(ROOT / "results/replication/test/analysis/replication.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_track3()
    fig_replication()
