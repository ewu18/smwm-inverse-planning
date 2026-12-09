"""Can a multi-step latent check expose a false edge? (design diagnostic for experiment 7)

On a held-out roadmap-data seed (9), build the label-free graph (T+chk/q50). Two kinds of starts:
  false : a wall-crossing edge i->j; the agent is placed at node i and executes h(z_i, z_j) once
          (it is blocked in its own room, but its latent usually "arrives" at j);
  valid : a non-crossing edge i->j whose single step truly lands on node j.
Then the agent follows the graph's shortest path from j towards a node in j's room at least L hops away,
one step per edge, with a = h(z, z_next), for up to L steps. At every step the label-free arrival check
|z - z_next| < r_reach is applied. Recorded: the first step at which the check fails (or "never"), and the
mean pixel change per step. If false starts fail within a few steps while valid starts rarely do, a
multi-step check could expose false edges.

Usage:  SMWM_ENV=env_car_allo python diag_multistep.py car_allo_s0.pt
"""
import json
import os
import sys

import numpy as np
import torch
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import roadmap_traj as rt

pe, env = rt.pe, rt.env
L = 10


def follow(wm, rm, p, j, goal, pred):
    """From real state p (believed to be at node j), follow the shortest path j -> goal. Returns the first
    failing step (1-based) or 0 if all L steps (or the whole path) pass, and the mean pixel change."""
    # path from j to goal via the predecessor array of a Dijkstra search rooted at j
    path = []
    k = goal
    while k != j and k >= 0:
        path.append(k)
        k = pred[k]
    path = path[::-1][:L]
    pix = []
    for t, nxt in enumerate(path, 1):
        z = wm.encode(p[None])
        a = wm.h(z, rm.Z[nxt][None])
        p2 = env.step(p[None], a.numpy() * env.MAXD)[0]
        pix.append(float(np.abs(env.render(p2[None]) - env.render(p[None])).mean()))
        p = p2
        if float((wm.encode(p[None])[0] - rm.Z[nxt]).norm()) >= rm.r_reach:
            return t, float(np.mean(pix)), len(path)
    return 0, float(np.mean(pix)) if pix else 0.0, len(path)


def main(model, ds=9, n=150):
    torch.set_num_threads(2)
    wm = rt.WM2(os.path.join(HERE, "checkpoints", model))
    cal = pe.calibrate(wm, np.random.default_rng(7))
    tau, r_reach = rt.calib_taus(wm)["q50"], rt.calib_reach(wm)
    pos, tedges = rt.trajectory_nodes(2000, 100 + ds)
    rm = rt.GRoadmap(wm, pos, tedges, cal, "check", link_mode="chk", tau=tau, policy="anchor", r_reach=r_reach)
    rooms = env.room(pos)
    rng = np.random.default_rng(0)
    cross = np.where(rooms[rm.I] * rooms[rm.J] == -1)[0]
    rest = np.where(rooms[rm.I] * rooms[rm.J] == 1)[0]
    out = {}
    with torch.no_grad():
        for kind, pool in (("false", cross), ("valid", rest)):
            res = []
            for e in rng.permutation(pool):
                if len(res) >= n:
                    break
                i, j = int(rm.I[e]), int(rm.J[e])
                p0 = pos[i].copy()
                a = wm.h(rm.Z[i][None], rm.Z[j][None])
                p1 = env.step(p0[None], a.numpy() * env.MAXD)[0]
                landed = pe._state_err(p1[None], pos[j][None])[0] <= rt.SUCCESS_PX
                if (kind == "valid") != bool(landed):
                    continue
                if float((wm.encode(p1[None])[0] - rm.Z[j]).norm()) >= r_reach:
                    continue  # only starts where the one-step check was fooled / passed
                dist, pred = dijkstra(rm.G, directed=True, indices=j, return_predecessors=True)
                hops = np.full(len(pos), -1)
                cand = np.where(np.isfinite(dist) & (rooms == rooms[j]))[0]
                # hop counts along the predecessor tree
                for c in rng.permutation(cand)[:200]:
                    h, k = 0, c
                    while k != j and k >= 0:
                        k, h = pred[k], h + 1
                    hops[c] = h
                far = np.where(hops >= L)[0]
                if not len(far):
                    continue
                goal = int(rng.choice(far))
                t, pix, plen = follow(wm, rm, p1.copy(), j, goal, pred)
                res.append(dict(first_fail=t, pix=pix, path_len=plen))
            ff = np.array([r["first_fail"] for r in res])
            out[kind] = dict(n=len(res), never_fails=float((ff == 0).mean()),
                             fails_by={str(k): float(((ff > 0) & (ff <= k)).mean()) for k in (1, 2, 3, 5, 10)},
                             mean_pix=float(np.mean([r["pix"] for r in res])))
    path = os.path.join(HERE, "results", "diag_multistep.json")
    allres = json.load(open(path)) if os.path.exists(path) else {}
    allres[model] = out
    json.dump(allres, open(path, "w"), indent=1)
    print(model, json.dumps(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
