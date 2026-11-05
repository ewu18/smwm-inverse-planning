"""Environment picture for the setup slide: the two rooms, the doorway, and one rendered agent."""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import env
img = env.render(np.array([[16, 40]]))[0].transpose(1, 2, 0)
fig, ax = plt.subplots(figsize=(3.6, 3.6), dpi=220)
ax.imshow(img, extent=(-0.5, 63.5, 63.5, -0.5), interpolation="nearest")
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_color("#e6e5e0")
ax.text(15.5, 60, "left room", ha="center", fontsize=9, color="#52514e")
ax.text(47.5, 60, "right room", ha="center", fontsize=9, color="#52514e")
ax.annotate("doorway", xy=(32, 13.5), xytext=(44, 6), fontsize=9, color="#52514e",
            arrowprops=dict(arrowstyle="-", color="#52514e", lw=0.8))
plt.tight_layout(); plt.savefig(os.path.join(HERE, "figs", "env.png"), facecolor="white"); plt.close()
print("ok")
