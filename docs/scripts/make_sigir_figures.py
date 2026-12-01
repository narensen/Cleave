#!/usr/bin/env python3
"""
Generate publication-ready ACM sigconf vector PDF figures for the SIGIR 2027 paper:
  - paper/figures/fig1_cold_frontier.pdf
  - paper/figures/fig2_cold_wallclock.pdf

Reads canonical data from docs/logs/reconciled_final_tables.json.
Uses relative repository paths only.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_JSON = ROOT / "docs" / "logs" / "reconciled_final_tables.json"
FIG_DIR = ROOT / "paper" / "figures"

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#555555"
C_SKY = "#56B4E9"


def set_acm_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_fig1(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), sharey=True)
    frontier = data["lazy_frontier"]
    abl = data["bm25_src_ablation_holm6"]

    specs = [
        ("CodeRank", "CodeRankEmbed (N = 857)", axes[0]),
        ("SweRank", "SweRankEmbed-Small (N = 450)", axes[1]),
    ]
    ks = ["0", "3", "5", "10", "20", "30", "full"]
    k_labels = {"0": "K=0", "3": "K=3", "5": "K=5", "10": "K=10", "20": "K=20", "30": "K=30", "full": "Full"}
    # Carefully separated (dx, dy) offsets in points so zero labels touch error bars, curves, or the 2-Tier Gate diamond
    offsets = {
        "CodeRank": {
            "0": (-6, -28), "3": (7, -14), "5": (-22, 6), "10": (-24, 18),
            "20": (-6, 20), "30": (8, -11), "full": (-24, -12),
        },
        "SweRank": {
            "0": (-6, -29), "3": (7, -13), "5": (-21, 7), "10": (-30, 20),
            "20": (-6, 24), "30": (8, -11), "full": (-24, 9),
        },
    }

    for mkey, title, ax in specs:
        m = frontier[mkey]
        xs = [m[k]["iss_wt_pct"] for k in ks]
        ys = [m[k]["mrr"] for k in ks]
        yerr_lo = [m[k]["mrr"] - m[k]["mrr_ci"][0] for k in ks]
        yerr_hi = [m[k]["mrr_ci"][1] - m[k]["mrr"] for k in ks]

        # Full-index horizontal reference band
        full_mrr = m["full"]["mrr"]
        ax.axhline(full_mrr, color=C_GRAY, linestyle="--", linewidth=0.8, alpha=0.65, zorder=1)

        # Uniform Lazy-K (+AST BM25F) frontier
        ax.errorbar(
            xs, ys, yerr=[yerr_lo, yerr_hi],
            color=C_BLUE, marker="o", markersize=4.5, linewidth=1.6,
            capsize=2.2, elinewidth=0.9, label="Uniform Lazy-K (bm25_ast)", zorder=4,
        )
        for k, x, y in zip(ks, xs, ys):
            dx, dy = offsets[mkey][k]
            ax.annotate(
                k_labels[k], (x, y), xytext=(dx, dy), textcoords="offset points",
                fontsize=7.0, color="#1a1a1a", fontweight="bold" if k in ("10", "20") else "normal",
            )

        # Overlay bm25_src candidates at K=10, 20, 30
        src_rows = [r for r in abl if r["model"] == mkey]
        s_xs = [r["src_iss_pct"] for r in src_rows]
        s_ys = [r["src_mrr"] for r in src_rows]
        ax.plot(
            s_xs, s_ys, color=C_ORANGE, marker="s", markersize=4.2,
            linestyle=":", linewidth=1.3, label="Lazy-K (bm25_src, K=10/20/30)", zorder=3,
        )

        # Overlay descriptive 2-Tier Gate point
        g = m["gate2tier"]
        ax.scatter(
            [g["iss_wt_pct"]], [g["mrr"]],
            color=C_PURPLE, marker="D", s=34, edgecolor="white", linewidth=0.5,
            label="2-Tier Gate (descriptive)", zorder=5,
        )

        ax.set_title(title, pad=6)
        ax.set_xlabel("Repository Chunks Encoded (%, issue-weighted)")
        ax.set_xlim(-7, 106)
        ax.set_ylim(0.536, 0.742)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)

    axes[0].set_ylabel("MRR@10 (95% bootstrap CI)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, -0.02), columnspacing=1.4, handletextpad=0.5,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out_pdf = FIG_DIR / "fig1_cold_frontier.pdf"
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def make_fig2() -> None:
    # 4-repo back-to-back FP16 bs=16 (T0 <= 71C) end-to-end cold timings (seconds)
    repos = ["xarray\n(973 ch)", "vuejs/core\n(1,278 ch)", "tokio\n(2,655 ch)", "django\n(3,294 ch)"]
    cr = {
        "CPU-only": [0.54, 0.79, 0.89, 3.34],
        "Lazy-10":  [4.07, 1.68, 3.55, 4.34],
        "Lazy-20":  [5.62, 2.36, 6.85, 6.43],
        "Lazy-30":  [6.53, 3.66, 7.96, 6.94],
        "Full":     [9.16, 11.78, 27.19, 32.22],
    }
    sr = {
        "CPU-only": [0.54, 0.79, 0.89, 3.34],
        "Lazy-10":  [4.69, 1.69, 3.61, 4.37],
        "Lazy-20":  [6.27, 2.37, 7.01, 6.49],
        "Lazy-30":  [7.21, 3.67, 8.02, 6.90],
        "Full":     [9.74, 11.90, 27.47, 32.36],
    }
    series = [
        ("CPU-only", C_TEAL),
        ("Lazy-10",  C_SKY),
        ("Lazy-20",  C_BLUE),
        ("Lazy-30",  C_PURPLE),
        ("Full",     C_ORANGE),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.38), sharey=True)
    x = np.arange(len(repos))
    w = 0.16

    for ax, title, d, callout_bar in [
        (axes[0], "CodeRankEmbed (FP16 bs=16)", cr, "Lazy-10"),
        (axes[1], "SweRankEmbed-Small (FP16 bs=16)", sr, "Lazy-20"),
    ]:
        for i, (name, col) in enumerate(series):
            vals = d[name]
            bars = ax.bar(x + (i - 2) * w, vals, width=w, color=col, label=name, edgecolor="white", linewidth=0.4)
            if name == callout_bar:
                for j, (b, v) in enumerate(zip(bars, vals)):
                    spd = d["Full"][j] / v
                    ax.text(
                        b.get_x() + b.get_width() / 2.0, v + 1.1, f"{spd:.1f}x",
                        ha="center", va="bottom", fontsize=6.6, color="#1a1a1a", fontweight="bold",
                    )
        ax.set_title(title, pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels(repos)
        ax.set_ylim(0, 38.5)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.5)

    axes[0].set_ylabel("Cold End-to-End Latency (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=5, frameon=False,
        bbox_to_anchor=(0.5, -0.02), columnspacing=1.1, handletextpad=0.4,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    out_pdf = FIG_DIR / "fig2_cold_wallclock.pdf"
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    set_acm_style()
    data = json.loads(DATA_JSON.read_text())
    make_fig1(data)
    make_fig2()


if __name__ == "__main__":
    main()
