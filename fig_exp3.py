"""Objective vs environment: room aliasing over training for each condition (figs/exp3_alias.png).

y: fraction of states whose other-room twin is closer in latent space than a same-room state 4 px away
(diag_twin.py). One panel per condition, one line per training seed. The dot world is at 0% for all seeds.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
SEED_COL = ("#2a78d6", "#eb6834", "#1baf7a")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
T = json.load(open(os.path.join(HERE, "results", "diag_twin.json")))
LAM = open(os.path.join(HERE, "results", "exp3_lam_ms_choice.txt")).readline().strip()
PANELS = (("Car, i.i.d. data\n(control for E)", "car_s{}"),
          ("E: allocentric car", "car_allo_s{}"),
          ("O0: trajectory data\n(control for O)", "car_o0_s{}"),
          (f"O1: + multi-step inverse\n(λ_ms = {LAM}, pre-registered)", f"car_o1l{LAM}_s{{}}"),
          ("+ multi-step inverse\n(λ_ms = 10, exploratory)", "car_o1l10_s{}"))
EPS = ((5, "_ep5"), (10, "_ep10"), (15, "_ep15"), (20, ""))

fig, axes = plt.subplots(1, len(PANELS), figsize=(10.5, 2.9), dpi=220, sharey=True)
for ax, (title, pat) in zip(axes, PANELS):
    for s in range(3):
        pts = [(ep, T[pat.format(s) + suf + ".pt"]["twin_closer_than_4px"]) for ep, suf in EPS
               if pat.format(s) + suf + ".pt" in T]
        ax.plot([e for e, _ in pts], [v for _, v in pts], color=SEED_COL[s], lw=1.8, marker="o", ms=3,
                label=f"seed {s}")
    ax.axhline(0.10, color=INK2, lw=0.8, ls=":")
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.set_xticks([5, 10, 15, 20])
    ax.set_xlabel("Epoch")
    ax.set_ylim(-0.02, 0.75)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
axes[0].set_ylabel("Twin closer than a 4 px neighbour")
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
axes[0].text(20.5, 0.11, "10% line", fontsize=7, color=INK2, ha="right", va="bottom")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=3)
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig(os.path.join(HERE, "figs", "exp3_alias.png"), facecolor="white")
print("saved figs/exp3_alias.png")
