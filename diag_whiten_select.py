"""Experiment 9, arm W: choose the shrinkage eps on held-out roadmap data (data seed 9).

For each model and eps in {none, 1e-1, 1e-2, 1e-3}, builds the label-free graph T+chk/q50
(2,000 trajectory nodes, data seed 9, which no evaluation uses) in the whitened metric, with d_max and
tau recalibrated in that metric exactly as roadmap_traj does, and records
  near_kept_valid_frac : fraction of truly executable candidate pairs the graph keeps
  edges_cross_wall     : wall-crossing edges kept
Selection rule (fixed in results/exp9_prereg.md): per world, among eps values for which every model's
near_kept_valid_frac drops by at most 5 points against eps = none, the one with the fewest
wall-crossing edges summed over the models.

Usage:  SMWM_ENV=env_car_allo python diag_whiten_select.py car_allo_s0.pt car_allo_s1.pt car_allo_s2.pt
Results are merged into results/diag_whiten_select.json.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_whiten as mw
import roadmap_traj as rt

pe, env = rt.pe, rt.env
EPS = (None, 1e-1, 1e-2, 1e-3)
DS = 9


def graph_stats(model, eps):
    wm = rt.WM2(os.path.join(HERE, "checkpoints", model))
    if eps is not None:
        _, w = mw.whitening(model, eps)
        wm.wh = (w["mu"], w["W"], w["Winv"])
    cal = pe.calibrate(wm, np.random.default_rng(7))
    tau = rt.calib_taus(wm)["q50"]
    pos, tedges = rt.trajectory_nodes(2000, 100 + DS)
    rm = rt.GRoadmap(wm, pos, tedges, cal, "check", link_mode="chk", tau=tau)
    s = rm.stats
    return dict(near_kept_valid_frac=s["near_kept_valid_frac"], edges_cross_wall=s["edges_cross_wall"],
                edges=s["edges"], edge_valid_frac=s["edge_valid_frac"], near_candidates=s["near_candidates"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    path = os.path.join(HERE, "results", "diag_whiten_select.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for m in sys.argv[1:]:
        for eps in EPS:
            key = f"{m}/{eps}"
            if key in res:
                continue
            res[key] = graph_stats(m, eps)
            json.dump(res, open(path, "w"), indent=1)
            print(key, res[key], flush=True)
    print("done", flush=True)
