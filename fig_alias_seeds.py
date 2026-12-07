"""Room aliasing over training, car world vs dot world (figs/alias_seeds.png).

a: room is linearly decodable from the latent (held-out probe accuracy).
b: but the latent twin in the other room is often closer than a state 4 px away (diag_twin.py).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK2, GRID = "#52514e", "#e6e5e0"
COL = {"car_s0": "#2a78d6", "car_s1": "#eb6834", "car_s2": "#1baf7a", "car_s1_e60": "#eb6834"}
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
T = json.load(open(os.path.join(HERE, "results", "diag_twin.json")))


def series(m):
    pts = [(ep, f"{m}{suf}.pt") for ep, suf in ((5, "_ep5"), (10, "_ep10"), (15, "_ep15"), (20, ""))]
    if m == "car_s1_e60":
        pts = [(ep, f"{m}{suf}.pt") for ep, suf in ((20, "_ep20"), (40, "_ep40"), (60, ""))]
    return [(ep, T[k]) for ep, k in pts if k in T]


fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), dpi=220)
for ax, key, ylab, ttl in ((axes[0], "room_probe_acc", "Held-out accuracy", "a  Room is decodable (linear probe)"),
                           (axes[1], "twin_closer_than_4px", "Fraction of states",
                            "b  ...but the other-room twin is closer\n     than a state 4 px away")):
    for m, lab in (("car_s0", "car, seed 0"), ("car_s1", "car, seed 1"), ("car_s2", "car, seed 2"),
                   ("car_s1_e60", "car, seed 1 (to 60 epochs)")):
        s = series(m)
        if not s:
            continue
        ls = "--" if m == "car_s1_e60" else "-"
        ax.plot([e for e, _ in s], [d[key] for _, d in s], ls, color=COL[m], lw=1.8, marker="o", ms=3.5, label=lab)
    dot = [T[f"model_s{i}.pt"][key] for i in range(3) if f"model_s{i}.pt" in T]
    ax.scatter([20] * len(dot), dot, marker="s", s=22, color="#0b0b0b", zorder=3, clip_on=False,
               label="dot world, 3 seeds (epoch 20)")
    ax.set_xlabel("Training epoch")
    ax.set_ylabel(ylab)
    ax.set_ylim(-0.02, 1.05)
    ax.set_title(ttl, loc="left", fontsize=9.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=5, handlelength=2.2, columnspacing=1.2)
plt.tight_layout(rect=(0, 0.08, 1, 1))
plt.savefig(os.path.join(HERE, "figs", "alias_seeds.png"), facecolor="white")
print("saved figs/alias_seeds.png")
