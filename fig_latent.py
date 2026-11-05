"""Environment + latent map (PCA of SMWM embeddings of every free position)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import env
from plan_eval import WM

C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
wm = WM(os.path.join(HERE, "checkpoints", sys.argv[1] if len(sys.argv) > 1 else "model_s0.pt"))
Z = wm.encode(env.ALL_FREE).numpy()
Zc = Z - Z.mean(0)
U, Sv, Vt = np.linalg.svd(Zc, full_matrices=False)
pc = Zc @ Vt[:2].T
ratio = Sv ** 2 / (Sv ** 2).sum()
rooms = env.room(env.ALL_FREE)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), dpi=220, gridspec_kw=dict(width_ratios=[1, 1.15]))
img = env.render(np.array([[14, 46]]))[0]
axes[0].imshow(img.transpose(1, 2, 0), extent=(-0.5, 63.5, 63.5, -0.5))
axes[0].set_title("Two-room world (64×64 pixels)", fontsize=10, color=INK)
axes[0].set_xticks([]); axes[0].set_yticks([])
for sp in axes[0].spines.values():
    sp.set_color(GRID)
for lab, val, col in (("Left room", -1, C1), ("Right room", 1, C2), ("Doorway", 0, C3)):
    m = rooms == val
    axes[1].scatter(pc[m, 0], pc[m, 1], s=3, color=col, label=lab, linewidths=0)
axes[1].set_title("SMWM latent, top-2 principal components", fontsize=10, color=INK)
axes[1].set_xlabel(f"PC1 ({ratio[0]:.0%} of variance)", color=INK2)
axes[1].set_ylabel(f"PC2 ({ratio[1]:.0%})", color=INK2)
axes[1].set_xticks([]); axes[1].set_yticks([])
for s in ("top", "right"):
    axes[1].spines[s].set_visible(False)
for s in ("left", "bottom"):
    axes[1].spines[s].set_color(GRID)
axes[1].legend(frameon=False, fontsize=8.5, markerscale=4, loc="best")
plt.tight_layout()
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
plt.savefig(os.path.join(HERE, "figs", "latent_map.png"), facecolor="white")
print("ok", ratio[:4].round(3))
