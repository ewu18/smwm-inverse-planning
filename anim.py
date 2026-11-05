"""Animated GIFs of planner rollouts, rendered from the real environment frames."""
import io, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def frames_for(envmod, panels, task, n_steps, hold=8, ghost_goal=False, success_px=2.0, zoom=False):
    s, g = (np.array(v) for v in task)
    if zoom:
        pts = np.concatenate([np.array(tr)[:, :2] for _, _, tr in panels] + [g[None, :2]])
        lo, hi = pts.min(0) - 7, pts.max(0) + 7
        c, half = (lo + hi) / 2, max((hi - lo).max() / 2, 16)
        lim = (c[0] - half, c[0] + half, c[1] + half, c[1] - half)
    out = []
    T = n_steps
    for t in list(range(T + 1)) + [T] * hold:
        fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.75), dpi=110)
        for ax, (title, col, traj) in zip(axes, panels):
            traj = np.array(traj)
            k = min(t, len(traj) - 1)
            img = envmod.render(traj[k][None])[0].transpose(1, 2, 0)
            if ghost_goal:
                gi = envmod.render(g[None])[0].transpose(1, 2, 0)
                img = np.minimum(img, 0.65 * img + 0.35 * gi)
            ax.imshow(img, extent=(-0.5, 63.5, 63.5, -0.5), interpolation="nearest")
            ax.plot(traj[:k + 1, 0], traj[:k + 1, 1], color=col, lw=2, alpha=0.9, zorder=2)
            ax.scatter([s[0]], [s[1]], s=40, color=INK, zorder=3, edgecolors="white", linewidths=1)
            ax.scatter([g[0]], [g[1]], s=110, color=INK, marker="*", zorder=3, edgecolors="white", linewidths=1)
            done = np.linalg.norm(traj[k][:2] - g[:2]) <= success_px
            ax.set_title(title, fontsize=11, color=INK)
            ax.text(0.5, -0.06, ("reached goal" if done else f"step {k}"), transform=ax.transAxes,
                    ha="center", va="top", fontsize=10, color=(col if done else INK2), fontweight="bold" if done else None)
            if zoom:
                ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_color(GRID)
        plt.tight_layout()
        buf = io.BytesIO(); plt.savefig(buf, format="png", facecolor="white"); plt.close()
        out.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128))
    return out


def save(frames, name, ms=300):
    path = os.path.join(HERE, "figs", name)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0, disposal=2)
    print(path, len(frames))


which = sys.argv[1]
if which == "dot":
    import env
    r = json.load(open(os.path.join(HERE, "results", "results_s0.json")))["rq2"]
    k = 0
    for cand in range(6):
        tr = np.array(r["cross/roadmap"]["trajs"][cand]); g = np.array(r["cross/roadmap"]["tasks"][cand][1])
        if np.linalg.norm(tr[-1] - g) <= 2:
            k = cand; break
    panels = [("CEM (paper's planner)", "#2a78d6", r["cross/cem"]["trajs"][k]),
              ("Roadmap + forward check", "#1baf7a", r["cross/roadmap"]["trajs"][k])]
    n = max(len(r["cross/roadmap"]["trajs"][k]) + 6, 18)
    save(frames_for(env, panels, r["cross/roadmap"]["tasks"][k], n), "rq2_anim.gif")
else:
    os.environ["CAR_COLOR"] = "1"
    import env_car
    r = json.load(open(os.path.join(HERE, "results", "results_car_s0.json")))["rq2"]
    k = 0
    panels = [("Inverse only", "#eb6834", r["same/inv_greedy"]["trajs"][k]),
              ("CEM", "#2a78d6", r["same/cem"]["trajs"][k])]
    save(frames_for(env_car, panels, r["same/cem"]["tasks"][k], 20, ghost_goal=True, zoom=True), "car_anim.gif")
