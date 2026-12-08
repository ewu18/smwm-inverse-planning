"""Experiment 5 figure (figs/exp5.png).

a: allocentric car, behind-the-wall success of each robust variant per training seed
   (bar = mean over 3 roadmap-data seeds, dots = the data seeds).
b: V3p (persistent deletion of failed edges): success over the fixed sequence of the 100 behind-the-wall
   tasks (rolling mean over 20 tasks, averaged over the 3 data seeds), per training seed; the same-room
   tasks run before them on the same graph.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
SEED_COL = ("#2a78d6", "#eb6834", "#1baf7a")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
R = [json.load(open(os.path.join(HERE, "results", f"roadmap_robust_car_allo_s{s}.json")))["runs"] for s in range(3)]
VAR = (("Base", "base"), ("V1\nsoft cost", "soft"), ("V2\ntwo-way check", "twoway"), ("V3e delete,\nper task", "prune_e"),
       ("V3p delete,\npersistent", "prune_p"), ("V2 + V3p", "twoway+prune_p"))


def style(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=220, gridspec_kw=dict(width_ratios=[1.35, 1]))
w = 0.26
for s in range(3):
    for i, (lab, v) in enumerate(VAR):
        x = [R[s][f"ds{d}/{v}"]["cross@80"]["success"] for d in range(3)]
        xc = i + (s - 1) * w
        a.bar(xc, np.mean(x), w * 0.9, color=SEED_COL[s], label=f"Training seed {s}" if i == 0 else None)
        a.scatter([xc] * 3, x, s=5, color=INK, zorder=3)
a.axhline(0.30, color=INK2, lw=0.8, ls=":")
a.text(-0.45, 0.31, "30% (rule)", fontsize=7, color=INK2, ha="left", va="bottom")
a.set_xticks(range(len(VAR)))
a.set_xticklabels([l for l, _ in VAR], fontsize=7.5)
a.set_ylim(0, 1.0)
a.set_ylabel("Behind-the-wall success")
a.set_title("a  Allocentric car: label-free roadmap variants, no labels", loc="left", fontsize=9)
a.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 1.0))
style(a)

for s in range(3):
    ok = np.mean([[e["success"] for e in R[s][f"ds{d}/prune_p"]["cross_episodes"]] for d in range(3)], axis=0)
    base = np.mean([[e["success"] for e in R[s][f"ds{d}/base"]["cross_episodes"]] for d in range(3)], axis=0)
    k = 20
    roll = np.convolve(ok, np.ones(k) / k, mode="valid")
    b.plot(np.arange(k, len(ok) + 1), roll, color=SEED_COL[s], lw=1.8, label=f"V3p, training seed {s}")
    b.plot(np.arange(k, len(base) + 1), np.convolve(base, np.ones(k) / k, mode="valid"), color=SEED_COL[s], lw=1,
           ls=":", label=f"Base, training seed {s}")
b.set_xlabel("Behind-the-wall task number (fixed order)")
b.set_ylabel("Success, rolling mean over 20 tasks")
b.set_ylim(-0.02, 1.0)
b.set_title("b  V3p: deletions accumulate across tasks", loc="left", fontsize=9)
b.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
style(b)
plt.tight_layout()
plt.savefig(os.path.join(HERE, "figs", "exp5.png"), facecolor="white")
print("saved figs/exp5.png")
