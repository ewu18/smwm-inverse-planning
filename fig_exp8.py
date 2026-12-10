"""Experiment 8 figure (figs/exp8.png): behind-the-wall success per block of 100 tasks over a sequence of
1,000 tasks, for persistent deletion (V3p) and suspicion counting (V7), one line per training seed
(each the mean of 3 roadmap-data seeds). The same-room tasks run first on the same graph."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INK2, GRID = "#52514e", "#e6e5e0"
COL = {0: "#2a78d6", 1: "#9b9a94", 2: "#52514e"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
R = {s: json.load(open(os.path.join(HERE, "results", f"roadmap_long_car_allo_s{s}.json")))["runs"] for s in range(3)}
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), dpi=220, sharey=True)
for ax, (title, v) in zip(axes, (("V3p: delete failed edges, persistent", "prune_p"),
                                 ("V7: suspicion counting, 3 steps", "suspect_p"))):
    for s in range(3):
        y = [np.mean([R[s][f"ds{d}/{v}"]["blocks"][b]["summary"]["success"] for d in range(3)]) for b in range(10)]
        ax.plot(np.arange(100, 1001, 100), y, color=COL[s], lw=2 if s == 0 else 1.6, marker="o", ms=3,
                label=f"training seed {s}")
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_xlabel("Behind-the-wall tasks so far")
    ax.set_xticks([100, 200, 400, 600, 800, 1000])
    ax.set_ylim(-0.02, 1.0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
axes[0].set_ylabel("Success in the block of 100 tasks")
axes[1].legend(frameon=False, fontsize=8, loc="upper right")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "figs", "exp8.png"), facecolor="white")
print("saved figs/exp8.png")
