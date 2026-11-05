"""Figures for the slides (static PNG, light theme). Aggregates results_s*.json."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import env

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "results", "results_s[0-9].json")))]
print("seeds:", len(R))


def style(ax, ygrid=True):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    ax.tick_params(length=0)


def bars(ax, groups, series, values, colors, ylabel, ylim=(0, 1.08), fmt="{:.0%}"):
    """values[s][g] = list over seeds."""
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for k, (name, col) in enumerate(zip(series, colors)):
        xs = x - 0.4 + w * (k + 0.5)
        means = [np.mean(values[name][g]) for g in groups]
        ax.bar(xs, means, width=w - 0.03, color=col, label=name, zorder=2)
        for xi, g, m in zip(xs, groups, means):
            v = values[name][g]
            if len(v) > 1:
                ax.scatter([xi] * len(v), v, s=8, color=INK, zorder=3, linewidths=0)
            ax.text(xi, m + 0.02, fmt.format(m), ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    style(ax)


# ---------------------------------------------------------------- RQ2: success bars
PL = [("cem", "CEM (paper's planner)", C1), ("inv_greedy", "Inverse only, aim at goal", C2),
      ("roadmap_nochk", "Roadmap, no forward check", C4), ("roadmap", "Roadmap + forward check", C3)]
if all("rq2" in r for r in R):
    groups = {"same": "Same room", "cross": "Behind the wall"}
    vals = {lab: {groups[k]: [r["rq2"][f"{k}/{p}"]["success"] for r in R] for k in groups} for p, lab, _ in PL}
    fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=220)
    bars(ax, list(groups.values()), [l for _, l, _ in PL], vals, [c for *_, c in PL], "Goal reached")
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.2))
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "rq2_success.png"), facecolor=SURF); plt.close()

    # trajectories for one behind-the-wall task
    r0 = R[0]["rq2"]
    k = 0
    for cand in range(6):  # pick a task where the roadmap succeeds, if any
        tr = np.array(r0["cross/roadmap"]["trajs"][cand])
        g = np.array(r0["cross/roadmap"]["tasks"][cand][1])
        if np.linalg.norm(tr[-1] - g) <= 2:
            k = cand
            break
    s, g = (np.array(v) for v in r0["cross/roadmap"]["tasks"][k])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.3), dpi=220)
    for ax, (p, lab, col) in zip(axes, [PL[0], PL[3]]):
        ax.imshow(env.BG.transpose(1, 2, 0), extent=(-0.5, 63.5, 63.5, -0.5))
        tr = np.array(r0[f"cross/{p}"]["trajs"][k])
        ax.plot(tr[:, 0], tr[:, 1], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(tr[:, 0], tr[:, 1], s=10, color=col, zorder=3, linewidths=0)
        ax.scatter([s[0]], [s[1]], s=70, color=INK, zorder=4, marker="o", edgecolors="white", linewidths=1.5)
        ax.scatter([g[0]], [g[1]], s=110, color=INK, zorder=4, marker="*", edgecolors="white", linewidths=1)
        ax.set_title(lab, fontsize=10, color=INK)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
    fig.text(0.5, 0.02, "● start     ★ goal", ha="center", fontsize=9, color=INK2)
    plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.savefig(os.path.join(OUT, "rq2_traj.png"), facecolor=SURF); plt.close()

# RQ1 (efficiency) is plotted by fig_rq1_units.py in the unified unit.

# ---------------------------------------------------------------- RQ3: reliability
if all("rq3" in r for r in R):
    cats = list(R[0]["rq3"]["categories"].keys())
    labels = {"near (reachable)": "Near & reachable", "far (same room)": "Far away", "behind wall": "Behind the wall"}
    vals = {"Inverse action reaches the target": {labels[c]: [r["rq3"]["categories"][c]["reached"] for r in R] for c in cats},
            "Forward check flags the proposal": {labels[c]: [r["rq3"]["categories"][c]["flagged"] for r in R] for c in cats}}
    fig, ax = plt.subplots(figsize=(6.6, 3.4), dpi=220)
    bars(ax, [labels[c] for c in cats], list(vals), vals, [C1, C2], "Fraction of proposals")
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.16))
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "rq3_reliability.png"), facecolor=SURF); plt.close()
print("figures written to", OUT)
