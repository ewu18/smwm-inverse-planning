"""Figure for experiment 9: wall-crossing edges and behind-the-wall success per training seed."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import table_exp9 as T

HERE = os.path.dirname(os.path.abspath(__file__))
WORLDS = [("Allocentric car", range(5), "car_allo_s{}", "car_allo_s{}_w", "car_allo_rn1_s{}"),
          ("Egocentric car", range(3), "car_s{}", "car_s{}_w", "car_rn1_s{}")]
ARMS = [("SMWM (control)", 0, "#8c8c8c"), ("W: whitened metric", 1, "#c9a227"), ("R: check negatives", 2, "#2a6fdb")]

fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), gridspec_kw=dict(width_ratios=[5, 3]))
for col, (name, seeds, *pat) in enumerate(WORLDS):
    S = [[T.stats(p.format(s)) for s in seeds] for p in pat]
    x = np.arange(len(seeds))
    for lab, k, c in ARMS:
        cw = [max(r["cw"], 0.5) for r in S[k]]
        axes[0, col].bar(x + (k - 1) * 0.27, cw, 0.27, color=c, label=lab)
        axes[1, col].bar(x + (k - 1) * 0.27, [100 * r["cross"] for r in S[k]], 0.27, color=c, label=lab)
    axes[0, col].set_yscale("log")
    axes[0, col].set_ylim(0.4, 5e4)
    axes[0, col].set_title(f"{name}: wall-crossing edges kept\n(label-free graph, 3 data seeds summed; 0 drawn at 0.5)", fontsize=10)
    axes[1, col].set_title(f"{name}: behind-the-wall success\n(label-free roadmap, no repair)", fontsize=10)
    axes[1, col].set_ylim(0, 100)
    axes[1, col].set_ylabel("%")
    for r in (0, 1):
        axes[r, col].set_xticks(x, [f"seed {s}" for s in seeds])
        axes[r, col].spines[["top", "right"]].set_visible(False)
axes[0, 0].legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figs", "exp9.png"), dpi=130)
print("figs/exp9.png")
