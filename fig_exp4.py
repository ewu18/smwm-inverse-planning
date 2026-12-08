"""Experiment 4 figure (figs/exp4.png).

a: allocentric car world, behind-the-wall success of four roadmap variants for each training seed
   (bar = mean over 3 roadmap-data seeds, dots = the data seeds).
b: every model and roadmap-data seed: wall-crossing edges kept by the label-free graph (T+chk/q50)
   vs behind-the-wall success of the label-free roadmap (T+chk/q50@a).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
VCOL = ("#2a78d6", "#1baf7a", "#eb6834", "#7a4fd1")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
L = lambda f: json.load(open(os.path.join(HERE, "results", f)))
CW = L("diag_crosswall.json")


def style(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), dpi=220, gridspec_kw=dict(width_ratios=[1.15, 1]))
VAR = (("Label-free", "T+chk/q50@a"), ("Label-free + position gate", "T+chk/q50@ag"),
       ("Oracle", "T+oracle/oracle@a"), ("Oracle + position gate", "T+oracle/oracle@ag"))
w = 0.2
for s in range(3):
    R = L(f"roadmap_traj_car_allo_s{s}.json")["runs"]
    for i, (lab, v) in enumerate(VAR):
        x = [R[f"n2000/ds{d}/{v}"]["cross@80"]["success"] for d in range(3)]
        xc = s + (i - 1.5) * w
        a.bar(xc, np.mean(x), w * 0.9, color=VCOL[i], label=lab if s == 0 else None)
        a.scatter([xc] * 3, x, s=7, color=INK, zorder=3)
a.set_xticks(range(3))
a.set_xticklabels([f"Training seed {s}" for s in range(3)])
a.set_ylim(0, 1.05)
a.set_ylabel("Behind-the-wall success")
a.set_title("a  Allocentric car world: with wall-crossing links removed\n    (position gate), the label-free roadmap gets behind the wall",
            loc="left", fontsize=9)
a.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.1))
style(a)

GROUPS = (("Allocentric car", "car_allo_s{}", "#1baf7a", "o"),
          ("Egocentric car, all variants", None, "#52514e", "x"))
ego = [f"car_s{s}" for s in range(3)] + [f"{c}_s{s}" for c in ("car_o0", "car_o1l10", "car_o1l10u10", "car_o1l3") for s in range(3)]
for lab, pat, col, mk in GROUPS:
    ms = [pat.format(s) for s in range(3)] if pat else ego
    xs, ys = [], []
    for m in ms:
        R = L(f"roadmap_traj_{m}.json")["runs"]
        for d in range(3):
            xs.append(CW[m + ".pt"]["total"][d])
            ys.append(R[f"n2000/ds{d}/T+chk/q50@a"]["cross@80"]["success"])
    b.scatter(xs, ys, s=22 if mk == "o" else 18, marker=mk, color=col, label=lab, zorder=3)
b.set_xscale("log")
b.set_xlabel("Wall-crossing edges in the label-free graph\n(one model x one roadmap-data seed)")
b.set_ylabel("Label-free behind-the-wall success")
b.set_ylim(-0.02, 1.05)
b.set_title("b  Label-free success behind the wall: once,\n    with 34 wall-crossing edges among ~30,000", loc="left", fontsize=9)
b.legend(frameon=False, fontsize=7.5, loc="upper right")
style(b)
b.xaxis.grid(False)
plt.tight_layout()
plt.savefig(os.path.join(HERE, "figs", "exp4.png"), facecolor="white")
print("saved figs/exp4.png")
