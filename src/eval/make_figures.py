# Author: William Degrer
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import core
from .selection_stats import case_metrics

PREPARED_FILE = "data/space/processed/space_prepared.json"
CANDIDATES_FILE = "data/space/processed/space_retrieved_reviews.json"
CACHE = "data/space/emb_cache/all-MiniLM-L6-v2.npz"
OUT_DIR = "docs/final_report"
K_FINAL = 5
BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#666666"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(PREPARED_FILE, encoding="utf-8") as f:
        hotels = json.load(f)
    with open(CANDIDATES_FILE, encoding="utf-8") as f:
        cases = json.load(f)
    docs = np.load(CACHE)["docs"]
    vec = {}
    n = 0
    for h in hotels:
        for r in h["reviews"]:
            vec[str(r["review_id"])] = docs[n]
            n += 1

    lams = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    rows = []
    for c in cases:
        cands = c["reviews"]
        K = len(cands)
        emb = np.array([vec[str(r["review_id"])] for r in cands])
        rel = np.array([r["relevance_score"] for r in cands])
        sim = emb @ emb.T
        for lam in lams:
            for name, pen in [["2", 2.0], ["K/k", K / K_FINAL]]:
                m = case_metrics(core.proportional(rel, sim, K_FINAL, lam=lam, penalty=pen), cands, emb)
                m["lam"] = lam
                m["penalty"] = name
                rows.append(m)
    df = pd.DataFrame(rows)
    grid = df.groupby(["penalty", "lam"])[["js", "minority_lost", "relevance"]].mean().reset_index()
    grid.to_csv("results/improve/lambda_penalty_grid.csv", index=False)

    rand = pd.read_csv("results/improve/lambda_table.csv")
    rand = rand[rand.variant == "Random"].iloc[0]

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#999999",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    panels = [["js", "Sentiment JS distance (lower is better)"],
              ["minority_lost", "Minority lost (share of cases)"]]
    for ax, (col, title) in zip(axes, panels):
        for name, color, marker, label in [["2", BLUE, "o", "penalty 2 (original)"],
                                           ["K/k", ORANGE, "s", "penalty K/k (proposed)"]]:
            g = grid[grid.penalty == name]
            ax.plot(g["lam"], g[col], color=color, marker=marker, markersize=4, linewidth=1.6,
                    markeredgecolor="white", markeredgewidth=0.6, label=label)
        ax.axhline(rand[col], color=GRAY, linewidth=1.0)
        ax.text(0.0, rand[col], "Random", color="#191919", fontsize=7, va="bottom", ha="left")
        ax.set_title(title, fontsize=8, loc="left", color="#191919")
        ax.set_xlabel("lambda (weight of the proportionality term)", color="#191919")
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR + "/fig_lambda.pdf")
    fig.savefig(OUT_DIR + "/fig_lambda.png", dpi=200)
    print(grid.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
