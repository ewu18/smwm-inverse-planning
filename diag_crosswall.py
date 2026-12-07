"""What kind of wall-crossing edges does the label-free roadmap keep?

Rebuilds the label-free trajectory graph (variant T+chk/q50, 2,000 nodes, roadmap-data seeds 0-2,
exactly as roadmap_traj.py builds it) and classifies the kept near edges whose endpoints lie in
different rooms by their horizontal distance |dx|:
  near-wall : |dx| <= 16 px  (the two states face each other across the 2-px wall)
  twin-like : 25 <= |dx| <= 41 px (about one room width, 33 px, apart: the aliasing pattern)
  other     : everything else
No planning episodes are run.

Usage:  SMWM_ENV=env_car python diag_crosswall.py car_s0.pt
Results are merged into results/diag_crosswall.json under the model name.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import roadmap_traj as rt

pe, env = rt.pe, rt.env


def main(model):
    torch.set_num_threads(2)
    wm = rt.WM2(os.path.join(HERE, "checkpoints", model))
    cal = pe.calibrate(wm, np.random.default_rng(7))
    tau = rt.calib_taus(wm)["q50"]
    out = dict(near_wall=[], twin_like=[], other=[], total=[])
    for ds in range(3):
        pos, tedges = rt.trajectory_nodes(2000, 100 + ds)
        rm = rt.GRoadmap(wm, pos, tedges, cal, "check", link_mode="chk", tau=tau)
        rooms = env.room(pos)
        cross = rooms[rm.I] * rooms[rm.J] == -1
        dx = np.abs(pos[rm.I, 0] - pos[rm.J, 0])[cross]
        nw, tw = int((dx <= 16).sum()), int(((dx >= 25) & (dx <= 41)).sum())
        out["near_wall"].append(nw)
        out["twin_like"].append(tw)
        out["other"].append(int(len(dx) - nw - tw))
        out["total"].append(int(len(dx)))
        assert len(dx) == rm.stats["edges_cross_wall"]
    path = os.path.join(HERE, "results", "diag_crosswall.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    res[model] = out
    json.dump(res, open(path, "w"), indent=1)
    print(model, json.dumps(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
