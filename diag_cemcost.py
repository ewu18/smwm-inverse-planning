"""Experiment 9, exploratory (added after seeing that R lowers CEM success): why does CEM get worse?

CEM plans H = 5 actions by rolling out the forward model and scoring the terminal latent distance to
the goal. Two things could get worse when the latent changes:
  (a) the terminal cost: is latent distance to the goal still ordered like true distance?
      rho = Spearman correlation between |z(s) - z(g)| and the true position distance, over
      same-room pairs with the same heading at 0-30 px (the RQ1 tasks are 12-30 px apart).
      near_far = fraction of triples (g, s_near, s_far), same room, s_near 4-8 px and s_far 20-30 px
      from g, in which s_near is closer to g in latent space (higher = more useful cost).
  (b) the multi-step model: rel_err_H = |g^H(z_0, a_1..H) - z_H| / |z_H - z_0| for random 5-step action
      sequences from random states (the rollouts CEM scores), H = 1 and 5.
Usage:  SMWM_ENV=env_car_allo python diag_cemcost.py car_allo_s0.pt
Results are merged into results/diag_cemcost.json under the model name.
"""
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan_eval as pe

env = pe.env


def main(model):
    torch.set_num_threads(2)
    wm = pe.WM(os.path.join(HERE, "checkpoints", model))
    rng = np.random.default_rng(31)
    F = env.ALL_FREE
    rooms = env.room(F)
    # (a) terminal cost
    G = F[rng.integers(len(F), size=600)]
    G = G[env.room(G) != 0]
    S_all, G_all, D_all, NF = [], [], [], []
    for g in G:
        pool = F[(rooms == env.room(g[None])[0]) & (F[:, 2] == g[2])]
        d = env.pos_dist(pool, g[None])
        cand = pool[d <= 30]
        s = cand[rng.integers(len(cand), size=min(20, len(cand)))]
        S_all.append(s); G_all.append(np.repeat(g[None], len(s), 0)); D_all.append(env.pos_dist(s, g[None]))
        near, far = pool[(d >= 4) & (d <= 8)], pool[(d >= 20) & (d <= 30)]
        if len(near) and len(far):
            NF.append((near[rng.integers(len(near))], far[rng.integers(len(far))], g))
    S, Gg, D = np.concatenate(S_all), np.concatenate(G_all), np.concatenate(D_all)
    dl = (wm.encode(S) - wm.encode(Gg)).norm(dim=1).numpy()
    rho = float(spearmanr(dl, D).correlation)
    n, f, g = (np.array(x) for x in zip(*NF))
    zg = wm.encode(g)
    near_far = float(((wm.encode(n) - zg).norm(dim=1) < (wm.encode(f) - zg).norm(dim=1)).float().mean())
    # (b) multi-step rollouts
    p = F[rng.integers(len(F), size=2000)]
    z0 = wm.encode(p)
    z, q, out = z0, p, {}
    for t in range(1, 6):
        a = env.sample_actions(len(p), rng)
        q = env.step(q, a)
        z = wm.g(z, torch.from_numpy(a.astype(np.float32)) / env.MAXD)
        if t in (1, 5):
            zt = wm.encode(q)
            out[f"rel_err_{t}"] = float(((z - zt).norm(dim=1) / ((zt - z0).norm(dim=1) + 1e-9)).median())
    res_ = dict(rho=rho, near_far=near_far, **out)
    path = os.path.join(HERE, "results", "diag_cemcost.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    res[model] = res_
    json.dump(res, open(path, "w"), indent=1)
    print(model, res_, flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        main(m)
