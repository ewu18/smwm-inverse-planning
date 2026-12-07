"""Figure for the trajectory-roadmap experiment in the car world (figs/roadmap_traj.png).

a, b: latent distance from one query state to every position (same heading), dot vs car world,
      in units of d_max (the one-step latent radius used to propose roadmap links). White line:
      the "same state" radius (95th pct. of the latent distance for shifts of at most 2 px).
c:    success rates as failure causes are removed one at a time (oracle diagnostics), and for
      label-free variants, 3 roadmap-data seeds each (car_s0 model, 2,000 nodes).
"""
import importlib
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SAME_C, CROSS_C = "#4C78A8", "#E45756"  # same room / behind the wall
QUERY = (48, 45)

LADDER = [  # (label, variant key), top to bottom; key "" = group header
    ("Oracle diagnostics (random nodes)", ""),
    ("Old roadmap: random nodes, check", "R-chk"),
    ("+ true graph edges", "R-oracle"),
    ("+ true links into and out of graph", "R-oracle/oracle"),
    ("+ anchor policy", "R-oracle/oracle@a"),
    ("+ position gate (removes aliasing)", "R-oracle/oracle@ag"),
    (None, None),
    ("Label-free (trajectory nodes)", ""),
    ("Trajectory nodes, check", "T+chk"),
    ("+ anchor policy", "T+chk@a"),
    ("+ tighter threshold (median)", "T+chk/q50@a"),
]


def latent_map(env_name, ckpt, k=0):
    os.environ["SMWM_ENV"] = env_name
    for m in ("plan_eval", "env", "env_car"):
        sys.modules.pop(m, None)
    pe = importlib.import_module("plan_eval")
    env = pe.env
    wm = pe.WM(os.path.join(HERE, "checkpoints", ckpt))
    cal = pe.calibrate(wm, np.random.default_rng(7))
    pos = env.ALL_FREE if env_name == "env" else env.ALL_FREE[env.ALL_FREE[:, 2] == k]
    q = np.array([*QUERY] if env_name == "env" else [*QUERY, k])[None]
    d = (wm.encode(pos) - wm.encode(q)).norm(dim=1).numpy() / cal["d_max"]
    img = np.full((env.S, env.S), np.nan)
    img[pos[:, 1], pos[:, 0]] = d
    # "same state" radius: 95th pct. of the latent distance for shifts of at most 2 px, same heading
    rng = np.random.default_rng(0)
    P = env.ALL_FREE[rng.integers(len(env.ALL_FREE), size=20000)]
    off = rng.integers(-2, 3, size=(20000, 2))
    Q = P.copy()
    Q[:, :2] += off
    r = np.linalg.norm(off, axis=1)
    ok = env.free(Q) & (r <= 2) & (r > 0)
    same = np.percentile((wm.encode(P[ok]) - wm.encode(Q[ok])).norm(dim=1).numpy(), 95) / cal["d_max"]
    return img, same


def make_figure():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
    maps = [latent_map("env", "model_s0.pt"), latent_map("env_car", "car_s0.pt")]
    runs = json.load(open(os.path.join(HERE, "results", "roadmap_traj_car_s0.json")))["runs"]

    fig = plt.figure(figsize=(7.2, 6.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], width_ratios=[1, 1, 0.06], hspace=0.45, wspace=0.12)
    titles = ["Dot world: other room stays distinct", "Car world: other room mimics the query"]
    for i, ((img, same), title) in enumerate(zip(maps, titles)):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(np.clip(img, 0, 3), cmap="viridis", vmin=0, vmax=3, origin="upper")
        ax.contour(np.nan_to_num(img, nan=9), levels=[same], colors="white", linewidths=0.8)
        ax.plot(*QUERY, marker="*", ms=9, mfc="white", mec="black", mew=0.6, ls="none")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title)
        ax.text(-0.04, 1.06, "ab"[i], transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right")
        if i == 0:
            ax_a = ax
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 1, 2, 3])
    cb.set_label("Latent distance to query (÷ d_max)")
    cb.ax.set_yticklabels(["0", "1", "2", "≥3"])

    ax = fig.add_subplot(gs[1, :].subgridspec(1, 2, width_ratios=[0.36, 0.64])[0, 1])
    rng = np.random.default_rng(0)
    y = 0
    yt, yl = [], []
    for label, key in LADDER:
        if key is None:
            ax.axhline(y, color="0.8", lw=0.6)
            y += 1
            continue
        if key == "":
            yt.append(y); yl.append(label)
            y += 1
            continue
        for kind, col, off in (("same@20", SAME_C, -0.15), ("cross@80", CROSS_C, 0.15)):
            vals = [runs[f"n2000/ds{d}/{key}"][kind]["success"] for d in range(3)]
            ax.scatter(vals, y + off + rng.uniform(-0.05, 0.05, 3), s=10, color=col, alpha=0.55, lw=0)
            ax.plot([np.mean(vals)] * 2, [y + off - 0.13, y + off + 0.13], color=col, lw=2)
        yt.append(y); yl.append(label)
        y += 1
    ax.set_yticks(yt, yl)
    for t, (label, key) in zip(ax.get_yticklabels(), [x for x in LADDER if x[1] is not None]):
        if key == "":
            t.set_color("0.35"); t.set_fontstyle("italic")
    ax.set_ylim(y - 0.4, -0.6)
    ax.set_xlim(-0.02, 1.0)
    ax.set_xlabel("Success rate (100 tasks per point)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=SAME_C, lw=2, label="Same room (20 steps)"),
               Line2D([], [], color=CROSS_C, lw=2, label="Behind the wall (80 steps)")]
    ax.legend(handles=handles, loc="upper right", handlelength=1.2)
    ax.set_title("Removing failure causes one at a time; label-free variants stay at 0% behind the wall")
    fig.canvas.draw()
    x_letter = ax_a.get_position().x0
    fig.text(x_letter - 0.035, ax.get_position().y1 + 0.03, "c", fontweight="bold", fontsize=10, ha="right")
    return fig


if __name__ == "__main__":
    fig = make_figure()
    fig.savefig(os.path.join(HERE, "figs", "roadmap_traj.png"))
    print("saved figs/roadmap_traj.png")
