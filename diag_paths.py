"""Where are the false edges on the label-free roadmap's behind-the-wall paths?

Re-runs the label-free variant T+chk/q50@a of roadmap_traj.py (2,000 trajectory nodes, roadmap-data
seeds 0-2, the 100 behind-the-wall tasks, budget 80) and, for every episode that planned a path,
records whether that path contains an invalid wall-crossing graph edge, an invalid edge inside a
room, an invalid first hop (agent -> first node) or an invalid last hop (last node -> goal).
Same model, graph, tasks and policy as roadmap_traj.py; the success rates must match its results.

Usage:  SMWM_ENV=env_car python diag_paths.py car_s0.pt
Results are merged into results/diag_paths.json under the model name.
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
    r_reach = rt.calib_reach(wm)
    tasks = pe.make_tasks(np.random.default_rng(11), "cross", 100)
    tot = dict(episodes=0, success=0, planned=0, wall_crossing_edge=0, inside_room_invalid_only=0,
               first_hop_invalid=0, last_hop_invalid=0, all_valid=0, no_path=0, direct=0)
    for ds in range(3):
        pos, tedges = rt.trajectory_nodes(2000, 100 + ds)
        rm = rt.GRoadmap(wm, pos, tedges, cal, "check", link_mode="chk", tau=tau, policy="anchor", r_reach=r_reach)
        for s, g in tasks:
            e, _ = rt.run_episode(wm, rm, s, g, 80)
            tot["episodes"] += 1
            tot["success"] += int(e["success"])
            if e["direct"]:
                tot["direct"] += 1
                continue
            if not e["has_path"]:
                tot["no_path"] += 1
                continue
            tot["planned"] += 1
            wc = e["path_cross_invalid"] > 0
            tot["wall_crossing_edge"] += int(wc)
            tot["inside_room_invalid_only"] += int(not wc and e["n_invalid_edges"] > 0)
            tot["first_hop_invalid"] += int(not e["first_hop_valid"])
            tot["last_hop_invalid"] += int(not e["last_hop_valid"])
            tot["all_valid"] += int(e["path_edges_valid"] and e["first_hop_valid"] and e["last_hop_valid"])
    path = os.path.join(HERE, "results", "diag_paths.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    res[model] = tot
    json.dump(res, open(path, "w"), indent=1)
    print(model, json.dumps(tot), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
