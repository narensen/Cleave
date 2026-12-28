#!/usr/bin/env python3
"""Figure 1: MRR lost or gained against a full dense index, by share of chunks encoded.

    python3 analysis/reproduce_tables.py --out results.json && python3 analysis/make_figure.py results.json fig_frontier.pdf
"""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open(sys.argv[1]))["frontier"]
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "pdf.fonttype": 42})
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"
fig, ax = plt.subplots(1, 2, figsize=(3.35, 1.95), sharey=True)
for a, (m, n) in zip(ax, (("CodeRankEmbed", 857), ("SweRankEmbed-Small", 450))):
    Ks = ["0", "5", "10", "20", "30"]; x = [R[m][k]["chunk_pct"] for k in Ks]; d = [R[m][k]["delta"] for k in Ks]; c = [R[m][k]["delta_repo_ci"] for k in Ks]
    a.axhspan(-.02, 0, color="#e9e9e9", lw=0, zorder=0); a.axhline(0, color=MUTED, lw=.7, zorder=1)
    a.vlines(x, [q[0] for q in c], [q[1] for q in c], color=BLUE, lw=.8, zorder=2)
    a.vlines(x, [q[1] for q in d], [q[2] for q in d], color=BLUE, lw=3, alpha=.45, zorder=2)
    a.plot(x, [q[0] for q in d], "-o", color=BLUE, lw=1.4, ms=4, mec="white", mew=.6, zorder=3)
    for k, xi, q in zip(Ks, x, c): a.annotate(k if k != "0" else "K=0", (xi, q[0] if k != "0" else R[m]["0"]["delta_repo_ci"][0]), xytext=(0, -7.5) if k != "0" else (3, 1), textcoords="offset points", ha="center" if k != "0" else "left", color=INK, fontsize=6.5)
    a.set_title(m, fontsize=7.5, color=INK); a.set_xlabel("Chunks encoded (%)"); a.set_xlim(-1.5, 17.5); a.set_ylim(-.142, .035); a.tick_params(length=2, colors=MUTED, labelcolor=INK)
ax[0].set_ylabel("MRR minus full index")
fig.tight_layout(pad=.3, w_pad=.8); fig.savefig(sys.argv[2], metadata={"Creator": None, "Producer": None, "CreationDate": None})
