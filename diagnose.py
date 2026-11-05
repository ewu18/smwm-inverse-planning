"""Diagnostics for the latent roadmap: latent map quality, edge check quality, connectivity."""
import os
import sys

import numpy as np
import torch
from scipy.sparse.csgraph import connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import env
from plan_eval import WM, Roadmap, calibrate

model = sys.argv[1] if len(sys.argv) > 1 else "model_s0.pt"
wm = WM(os.path.join(HERE, "checkpoints", model))
cal = calibrate(wm, np.random.default_rng(7))
print("cal", cal)

# 1) how map-like is the latent? linear probe of (x, y) and PCA spectrum
Z = wm.encode(env.ALL_FREE).numpy()
X = np.c_[Z, np.ones(len(Z))]
w, *_ = np.linalg.lstsq(X, env.ALL_FREE.astype(float), rcond=None)
pred = X @ w
r2 = 1 - ((env.ALL_FREE - pred) ** 2).sum(0) / ((env.ALL_FREE - env.ALL_FREE.mean(0)) ** 2).sum(0)
ev = np.linalg.svd(Z - Z.mean(0), compute_uv=False) ** 2
print("linear probe R2 (x, y):", r2.round(3), " PCA ratio top5:", (ev / ev.sum())[:5].round(3))

# latent distance vs pixel distance for one-step neighbours, same room vs across wall
rng = np.random.default_rng(0)
i = rng.integers(len(Z), size=20000); j = rng.integers(len(Z), size=20000)
dp = np.linalg.norm(env.ALL_FREE[i] - env.ALL_FREE[j], axis=1)
dz = np.linalg.norm(Z[i] - Z[j], axis=1)
cross = env.room(env.ALL_FREE[i]) * env.room(env.ALL_FREE[j]) == -1
for lo, hi in ((5, 9), (9, 13)):
    m = (dp >= lo) & (dp < hi)
    print(f"pixel dist {lo}-{hi}: latent dist same-room {dz[m & ~cross].mean():.2f}  across-wall {dz[m & cross].mean():.2f}")

# 2) roadmap connectivity with / without the check
for chk in (False, True):
    rm = Roadmap(wm, np.random.default_rng(3), cal, check=chk)
    n, lab = connected_components(rm.G, directed=True, connection="strong")
    rooms = env.room(rm.pos)
    big = np.bincount(lab).argmax()
    print(f"check={chk}: edges {len(rm.I)}, strong components {n}, largest has "
          f"{(lab == big).sum()} nodes (left {(rooms[lab == big] == -1).sum()}, right {(rooms[lab == big] == 1).sum()}, door {(rooms[lab == big] == 0).sum()})")
    door_nodes = np.where(rooms == 0)[0]
    deg_out = np.bincount(rm.I, minlength=len(rm.pos)); deg_in = np.bincount(rm.J, minlength=len(rm.pos))
    print(f"   door nodes {len(door_nodes)}, mean out/in degree there {deg_out[door_nodes].mean():.1f}/{deg_in[door_nodes].mean():.1f}, overall {deg_out.mean():.1f}")
    print(f"   cross-wall edges kept {(env.room(rm.pos[rm.I]) * env.room(rm.pos[rm.J]) == -1).sum()}")
