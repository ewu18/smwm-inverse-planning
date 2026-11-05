"""Proposed architecture: the official SMWM schematic, re-used at planning time (annotated)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
im = np.array(Image.open(os.path.join(HERE, "third_party", "smwm_toy", "schematic.png")).convert("RGB"))
ORANGE, INK = "#e07b1a", "#111111"
plt.rcParams["font.family"] = "Inter"

fig = plt.figure(figsize=(16, 7.3), dpi=150)
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(im, extent=(0, 1800, 645, 0))
ax.set_xlim(-30, 1830); ax.set_ylim(895, -45); ax.axis("off")

def white(x0, y0, x1, y1, a=1.0):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="white", alpha=a, lw=0, zorder=2))

def box(x0, y0, x1, y1):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=2.6, zorder=4))

# not used at planning time: the inverse training loss (grey it out)
white(1440, 395, 1800, 615, 0.8)
white(105, 275, 200, 405, 0.8)  # dataset action between the two frames

# 1) target frame -> waypoint from a latent roadmap of dataset states
box(70, 410, 860, 625)
ax.text(70, 660, "+ next waypoint z* from a roadmap\n   of encoded dataset states", fontsize=17, color=INK, va="top", zorder=5)
ax.text(70, 760, "SMWM: latent is map-like", fontsize=16, color="#1F5FAE", va="top", zorder=5, fontweight="bold")

# 2) inverse output replaces the dataset action as the forward model's input
white(895, -10, 965, 42)
ax.plot([1398, 1445, 1445, 928], [488, 488, -25, -25], color=ORANGE, lw=3, zorder=5, solid_joinstyle="round")
ax.add_patch(FancyArrowPatch((928, -25), (928, 52), arrowstyle="-|>", mutation_scale=26, lw=3, color=ORANGE, zorder=5))
ax.text(1462, 360, "â = h(z, z*)", fontsize=16, color=ORANGE, zorder=5, fontweight="bold", va="center")
ax.text(1762, 318, "= z*", fontsize=16, color=ORANGE, zorder=5, fontweight="bold", ha="center", va="top")
box(975, 405, 1410, 560)
ax.text(975, 660, "+ inverse model proposes\n   the action", fontsize=17, color=INK, va="top", zorder=5)
ax.text(975, 760, "SMWM: actions act as latent\ndisplacements", fontsize=16, color="#1F5FAE", va="top", zorder=5, fontweight="bold")

# 3) forward model + MSE re-used as a feasibility check against the waypoint
white(1462, 232, 1690, 296)
ax.text(1576, 264, "‖g(z, â) − z*‖ < τ ?", fontsize=15, color=ORANGE, fontweight="bold", zorder=5, ha="center", va="center")
box(975, 70, 1700, 305)
ax.text(1440, 660, "+ forward model checks\n   the proposal", fontsize=17, color=INK, va="top", zorder=5)
ax.text(1440, 760, "SMWM: h and g share\none latent", fontsize=16, color="#1F5FAE", va="top", zorder=5, fontweight="bold")

plt.savefig(os.path.join(HERE, "figs", "arch.png"), facecolor="white")
print("ok")
