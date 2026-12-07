"""RQ1 charts in the unified unit: forward-model evaluations per planning call (H=5, 300 samples)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
ITS = [1, 2, 4, 8, 30]
fwd = {"cem": {i: 1500 * i for i in ITS}, "cem_inv": {i: 1500 * i + 5 for i in ITS}}

def table(results, inv30):
    rows = {"cem": {}, "cem_inv": {}}
    for i in ITS:
        rows["cem"][i] = float(np.mean([r["rq1"][f"cem/{i}"]["success"] for r in results]))
        rows["cem_inv"][i] = float(np.mean(inv30)) if i == 30 else float(np.mean([r["rq1"][f"cem_inv/{i}"]["success"] for r in results]))
    inv_only = float(np.mean([r["rq2"]["same/inv_greedy"]["success"] for r in results]))
    return rows, inv_only

def plot(rows, inv_only, path, size, legend_loc):
    fig, ax = plt.subplots(figsize=size, dpi=220)
    for p, lab, col in (("cem", "CEM, default start (paper)", C1), ("cem_inv", "CEM started from inverse proposal", C2)):
        ax.plot([fwd[p][i] for i in ITS], [rows[p][i] for i in ITS], color=col, lw=2, marker="o", ms=5, label=lab, zorder=2)
    ax.scatter([1], [inv_only], s=60, color=C3, zorder=3, label="Inverse only (1 inverse eval, 0 forward)")
    ax.set_xscale("log"); ax.set_ylim(0, 1.05); ax.set_xlim(0.6, 1e5)
    ax.set_xticks([1, 10, 100, 1000, 10000, 100000]); ax.set_xticklabels(["0", "10", "100", "1k", "10k", "100k"])
    ax.set_xlabel("Forward-model evaluations per planning call (log scale)")
    ax.set_ylabel("Goal reached (same room)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=8.5, **legend_loc)
    plt.tight_layout(); plt.savefig(path, facecolor="white"); plt.close()

R = [json.load(open(os.path.join(HERE, "results", f"results_s{s}.json"))) for s in (0, 1, 2)]
inv30 = [json.load(open(os.path.join(HERE, "results", f"cem_inv30_s{s}.json")))["success"] for s in (0, 1, 2)]
dot_rows, dot_inv = table(R, inv30)
plot(dot_rows, dot_inv, os.path.join(HERE, "figs", "rq1_units_dot.png"), (6.2, 3.4), dict(loc="lower right"))

C = [json.load(open(os.path.join(HERE, "results", f"results_car_s{s}.json"))) for s in (0, 1, 2)]
car_rows, car_inv = table(C, [json.load(open(os.path.join(HERE, "results", f"cem_inv30_car_s{s}.json")))["success"]
                              for s in (0, 1, 2)])
plot(car_rows, car_inv, os.path.join(HERE, "figs", "rq1_units_car.png"), (5.9, 3.3), dict(loc="center left", bbox_to_anchor=(0.0, 0.62)))

for name, rows, inv in (("dot", dot_rows, dot_inv), ("car", car_rows, car_inv)):
    print(name, "inverse only:", inv)
    for p in ("cem", "cem_inv"):
        for i in ITS: print(f"  {p:8s} iters {i:2d} fwd {fwd[p][i]:6d} success {rows[p][i]*100:.1f}%")
