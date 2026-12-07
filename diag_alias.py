"""
Latent aliasing diagnostic: does the encoder confuse states that are far apart in the world?

For 400 random query states, find the latent-nearest state that is more than 4 px away, and
report how often it lies in the other room and how far it is horizontally. Also reports how many
states within d_max of a query lie in the other room, and a linear probe of (x, y) from the latent.

Usage:  python diag_alias.py model_s0.pt            (dot world)
        SMWM_ENV=env_car python diag_alias.py car_s0.pt
Results are merged into results/diag_alias.json under the model name.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan_eval as pe

env = pe.env


def main(model, nq=400):
    torch.set_num_threads(1)
    wm = pe.WM(os.path.join(HERE, "checkpoints", model))
    cal = pe.calibrate(wm, np.random.default_rng(7))
    F = env.ALL_FREE
    Z = wm.encode(F)
    rooms = env.room(F)
    q = np.random.default_rng(0).choice(len(F), nq, replace=False)
    dmin, jmin, n_in, n_other = [], [], [], []
    for i in q:  # one query at a time keeps memory small (the car world has 52k states)
        d = (Z - Z[i]).norm(dim=1).numpy()
        pd = pe._pos_dist(F, F[i])
        dd = np.where(pd > 4, d, np.inf)
        j = int(dd.argmin())
        dmin.append(dd[j]); jmin.append(j)
        within = d < cal["d_max"]
        n_in.append(int(within.sum())); n_other.append(int((within & (rooms * rooms[i] == -1)).sum()))
    dmin, jmin = np.array(dmin), np.array(jmin)
    dx = np.abs(F[jmin, 0] - F[q, 0])
    other = rooms[jmin] * rooms[q] == -1
    X = np.c_[Z.numpy(), np.ones(len(Z))]
    w, *_ = np.linalg.lstsq(X, F[:, :2].astype(float), rcond=None)
    pred = X @ w
    r2 = 1 - ((F[:, :2] - pred) ** 2).sum(0) / ((F[:, :2] - F[:, :2].mean(0)) ** 2).sum(0)
    out = dict(cal=cal, nearest_far_median_dist=float(np.median(dmin)),
               nearest_far_below_tau=float((dmin < cal["tau"]).mean()),
               nearest_far_other_room=float(other.mean()),
               nearest_far_dx_hist=dict(zip(["0-5", "5-10", "10-20", "20-28", "28-38", "38-64"],
                                            np.histogram(dx, bins=[0, 5, 10, 20, 28, 38, 64])[0].tolist())),
               within_dmax_mean=float(np.mean(n_in)), within_dmax_other_room_frac=float(np.sum(n_other) / np.sum(n_in)),
               probe_r2_x=float(r2[0]), probe_r2_y=float(r2[1]))
    if F.shape[1] == 3:  # car world: is a one-step heading change separable from a <= 2 px shift?
        rng = np.random.default_rng(0)
        P = F[rng.integers(len(F), size=20000)]
        off = rng.integers(-2, 3, size=(20000, 2))
        Q = P.copy(); Q[:, :2] += off
        r = np.linalg.norm(off, axis=1)
        ok = env.free(Q) & (r <= 2) & (r > 0)
        same = np.percentile((wm.encode(P[ok]) - wm.encode(Q[ok])).norm(dim=1).numpy(), 95)
        Hh = P.copy(); Hh[:, 2] = (Hh[:, 2] + rng.choice([-1, 1], len(P))) % env.NH
        dh = (wm.encode(P) - wm.encode(Hh)).norm(dim=1).numpy()
        out.update(same_state_radius=float(same), heading_step_within_same_radius=float((dh < same).mean()))
    path = os.path.join(HERE, "results", "diag_alias.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    res[model] = out
    json.dump(res, open(path, "w"), indent=1)
    print(model, json.dumps(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
