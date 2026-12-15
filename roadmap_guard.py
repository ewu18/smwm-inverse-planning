"""Error-weighted edge costs for the label-free roadmap (experiment 16).

The label-free roadmap T+chk/q50@a of roadmap_traj.py keeps an edge when its forward-check error
e = ||g(z_i, h(z_i, z_j)) - z_j|| is below tau (q50), and gives every kept edge the cost d_ij + hop. Here the cost
becomes d_ij + hop * (1 + beta * min(e / tau, 2)), so shortest paths prefer edges the check is more confident about.
beta = 0 is exactly roadmap_traj's planner. Nothing else changes (nodes, kept edges, links, policy, tasks).

Usage:
  SMWM_ENV=env_car_allo python roadmap_guard.py --model car_allo_m003_s0.pt --dseeds 9 --betas 0,0.5,1,2,4
  SMWM_ENV=env_car_allo python roadmap_guard.py --model car_allo_m003_s0.pt --auroc 9   (design diagnostic)
Results are merged into results/roadmap_guard_<model>.json under "ds<seed>/beta<beta>".
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.sparse import csr_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import roadmap_traj as rt

pe, env = rt.pe, rt.env


def edge_errors(wm, Z, I, J):
    c = wm.counters()
    out = []
    for k in range(0, len(I), 4096):
        zi, zj = Z[I[k:k + 4096]], Z[J[k:k + 4096]]
        out.append((wm.g(zi, wm.h(zi, zj)) - zj).norm(dim=1).numpy())
    wm.restore(c)
    return np.concatenate(out) if out else np.zeros(0)


class GuardRoadmap(rt.GRoadmap):
    def __init__(self, *a, beta=0.0, **k):
        super().__init__(*a, **k)
        self.beta = beta
        self.edge_err = edge_errors(self.wm, self.Z, self.I, self.J)
        D = (self.Z[self.I] - self.Z[self.J]).norm(dim=1).numpy()
        w0 = self.G[self.I, self.J].A1  # the parent's weights, d_ij + hop
        w = w0 + beta * self.hop * np.minimum(self.edge_err / self.tau, 2.0) if beta else w0
        n = len(self.Z)
        self.G = csr_matrix((w, (self.I, self.J)), shape=(n, n))
        self.stats["guard_beta"] = beta
        self.stats["edge_err_over_tau_median"] = float(np.median(self.edge_err / self.tau)) if len(self.I) else None
        self.stats["weights_max_abs_diff_vs_d_plus_hop"] = float(np.abs(w0 - (D + self.hop)).max()) if len(D) else 0.0


def build(wm, cal, tau, r_reach, ds, beta):
    pos, tedges = rt.trajectory_nodes(2000, 100 + ds)
    return GuardRoadmap(wm, pos, tedges, cal, "check", link_mode="chk", tau=tau, policy="anchor", r_reach=r_reach, beta=beta)


def auroc(wm, cal, tau, r_reach, ds):
    """Design diagnostic (held-out data seed only): among kept in-room edges, how well does e / tau separate edges
    whose inverse action reaches the next node's position from those it misses although the node is one step away."""
    rm = build(wm, cal, tau, r_reach, ds, 0.0)
    pos, rooms = rm.pos, env.room(rm.pos)
    inroom = rooms[rm.I] * rooms[rm.J] != -1
    _, hpos = rt.exec_valid(wm, pos[rm.I], rm.Z[rm.I], rm.Z[rm.J], pos[rm.J])
    land = env.step(pos[rm.I], (pos[rm.J][:, :2] - pos[rm.I][:, :2]).astype(np.float64))
    oracle = pe._pos_dist(land, pos[rm.J]) <= rt.SUCCESS_PX
    good, miss = inroom & hpos, inroom & ~hpos & oracle
    e = rm.edge_err / rm.tau
    x, y = e[good], e[miss]
    if not len(x) or not len(y):
        return None
    r = np.argsort(np.argsort(np.r_[x, y])) + 1  # ranks, ties are negligible for continuous errors
    a = (r[len(x):].sum() - len(y) * (len(y) + 1) / 2) / (len(x) * len(y))
    return dict(ds=ds, n_good=int(len(x)), n_miss=int(len(y)), auroc_miss_has_higher_error=float(a),
                median_e_over_tau_good=float(np.median(x)), median_e_over_tau_miss=float(np.median(y)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dseeds", default="9")
    ap.add_argument("--betas", default="0")
    ap.add_argument("--auroc", type=int, default=None)
    args = ap.parse_args()
    torch.set_num_threads(2)
    wm = rt.WM2(os.path.join(HERE, "checkpoints", args.model))
    cal = pe.calibrate(wm, np.random.default_rng(7))
    tau = rt.calib_taus(wm)["q50"]
    r_reach = rt.calib_reach(wm)
    if args.auroc is not None:
        print(args.model, json.dumps(auroc(wm, cal, tau, r_reach, args.auroc)), flush=True)
        sys.exit(0)
    out = os.path.join(HERE, "results", f"roadmap_guard_{args.model.replace('.pt', '')}.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    tasks = {k: pe.make_tasks(np.random.default_rng(11), k, 100) for k in ("same", "cross")}
    budgets = {"same": 20, "cross": 80}
    for ds in [int(x) for x in args.dseeds.split(",")]:
        for beta in [float(b) for b in args.betas.split(",")]:
            key = f"ds{ds}/beta{beta:g}"
            if key in res:
                continue
            t0 = time.time()
            rm = build(wm, cal, tau, r_reach, ds, beta)
            entry = dict(graph=rm.stats)
            for tk in ("same", "cross"):
                eps = [rt.run_episode(wm, rm, s, g, budgets[tk])[0] for s, g in tasks[tk]]
                entry[f"{tk}@{budgets[tk]}"] = rt.summarize(eps, budgets[tk])
                entry[f"{tk}_success"] = [bool(e["success"]) for e in eps]
                entry[f"{tk}_steps"] = [int(e["steps"]) for e in eps]
            res[key] = entry
            tmp = out + ".tmp"
            json.dump(res, open(tmp, "w"))
            os.replace(tmp, out)
            print(f"{args.model} {key}: same {entry['same@20']['success']:.2f} cross {entry['cross@80']['success']:.2f} "
                  f"{entry['cross@80']['outcomes']} ({time.time() - t0:.0f}s)", flush=True)
