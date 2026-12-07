"""Room-aliasing diagnostic that separates two questions:

1. Is the room *decodable* from the latent?  Logistic-regression probe of the room
   (left / right, doorway states excluded), trained on a random 80% of states, accuracy on the rest.
2. Is the room *salient* in latent distance?  For each query state p, its "twin" is the state
   shifted by the room width (33 px) into the other room, with the same y and heading.
   rho = |z(p) - z(twin)| / mean |z(p) - z(q)| over same-room states q shifted by 4 px (same heading).
   rho < 1 means the twin in the other room is closer in latent space than a state 4 px away,
   i.e. latent-distance planners (roadmap links, waypoint checks) will confuse the two rooms.

Usage:  python diag_twin.py model_s0.pt            (dot world)
        SMWM_ENV=env_car python diag_twin.py car_s0.pt
Results are merged into results/diag_twin.json under the model name.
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
SHIFT = 33  # horizontal offset between the two rooms (wall at x = 31-32)


def probe_room(Z, y, rng):
    """Held-out accuracy of a logistic-regression probe (standardised features, L-BFGS)."""
    idx = rng.permutation(len(Z))
    ntr = int(0.8 * len(Z))
    tr, te = idx[:ntr], idx[ntr:]
    mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-6
    X = (Z - mu) / sd
    X = torch.cat([X, torch.ones(len(X), 1)], 1)
    t = torch.from_numpy((y > 0).astype(np.float32))
    w = torch.zeros(X.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X[tr] @ w, t[tr]) + 1e-4 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return float(((X[te] @ w > 0).float() == t[te]).float().mean())


def main(model, nq=2000):
    torch.set_num_threads(2)
    wm = pe.WM(os.path.join(HERE, "checkpoints", model))
    F = env.ALL_FREE
    rooms = env.room(F)
    with torch.no_grad():
        Z = torch.cat([wm.encode(F[i:i + 4096]) for i in range(0, len(F), 4096)])
    keep = rooms != 0
    acc = probe_room(Z[keep], rooms[keep], np.random.default_rng(0))

    index = {tuple(p): i for i, p in enumerate(F.tolist())}
    rng = np.random.default_rng(1)
    rho, dtw, dnb = [], [], []
    for i in rng.permutation(np.where(keep)[0]):
        p = F[i]
        tw = p.copy()
        tw[0] += SHIFT if rooms[i] < 0 else -SHIFT
        j = index.get(tuple(tw.tolist()))
        if j is None or rooms[j] != -rooms[i]:
            continue
        nb = []
        for dx, dy in ((4, 0), (-4, 0), (0, 4), (0, -4)):
            q = p.copy()
            q[0] += dx
            q[1] += dy
            k = index.get(tuple(q.tolist()))
            if k is not None and rooms[k] == rooms[i]:
                nb.append(k)
        if not nb:
            continue
        d_t = float((Z[i] - Z[j]).norm())
        d_n = float((Z[nb] - Z[i]).norm(dim=1).mean())
        dtw.append(d_t); dnb.append(d_n); rho.append(d_t / d_n)
        if len(rho) == nq:
            break
    rho = np.array(rho)
    out = dict(room_probe_acc=acc, n_queries=len(rho), rho_median=float(np.median(rho)),
               twin_closer_than_4px=float((rho < 1).mean()), d_twin_median=float(np.median(dtw)),
               d_4px_median=float(np.median(dnb)))
    path = os.path.join(HERE, "results", "diag_twin.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    res[model] = out
    json.dump(res, open(path, "w"), indent=1)
    print(model, json.dumps(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
