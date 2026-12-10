"""Experiment 8: is seed 0 only short of tasks? Persistent graph repair over a long task sequence.

Same graph, policy and deletion rules as roadmap_robust.py (prune_p = V3p, suspect_p = V7). Per model and
roadmap-data seed: the 100 same-room tasks first (budget 20), then 1,000 behind-the-wall tasks in a fixed
order (budget 80). The first 100 behind-the-wall tasks are those of experiments 5-7, so the first block must
reproduce their stored episodes exactly. After every block of 100 behind-the-wall tasks: success and
outcomes of the block, wall-crossing edges left in the graph, deletions so far and their true validity
(validity and room information are diagnostics only).

Usage:  SMWM_ENV=env_car_allo python roadmap_long.py --model car_allo_s0.pt
Results: results/roadmap_long_<model>.json (resumable per roadmap-data seed and variant).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import roadmap_robust as rr

rt, pe, env = rr.rt, rr.pe, rr.env
VARIANTS = {"prune_p": dict(prune="persist"), "suspect_p": dict(prune="persist", suspect=True)}
N_CROSS, BLOCK = 1000, 100

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dseeds", default="0,1,2")
    args = ap.parse_args()
    torch.set_num_threads(2)
    wm = rt.WM2(os.path.join(HERE, "checkpoints", args.model))
    cal = pe.calibrate(wm, np.random.default_rng(7))
    tau, r_reach = rt.calib_taus(wm)["q50"], rt.calib_reach(wm)
    out = os.path.join(HERE, "results", f"roadmap_long_{args.model.replace('.pt', '')}.json")
    res = json.load(open(out)) if os.path.exists(out) else {"runs": {}}
    same = pe.make_tasks(np.random.default_rng(11), "same", 100)
    cross = pe.make_tasks(np.random.default_rng(11), "cross", N_CROSS)
    for ds in [int(x) for x in args.dseeds.split(",")]:
        pos, tedges = rt.trajectory_nodes(2000, 100 + ds)
        for v, kw in VARIANTS.items():
            key = f"ds{ds}/{v}"
            if key in res["runs"]:
                print("skip", key, flush=True)
                continue
            t0 = time.time()
            rm = rr.RobustRoadmap(wm, pos, tedges, cal, tau, r_reach, **kw)
            same_eps = [rr.run_episode(wm, rm, s, g, 20) for s, g in same]
            cross_eps, blocks = [], []
            for b in range(N_CROSS // BLOCK):
                eps = [rr.run_episode(wm, rm, s, g, 80) for s, g in cross[b * BLOCK:(b + 1) * BLOCK]]
                cross_eps += eps
                G = rm.G.tocoo()
                pr = rm.pruned
                blocks.append(dict(
                    tasks=f"{b * BLOCK + 1}-{(b + 1) * BLOCK}", summary=rt.summarize(eps, 80),
                    edges_left=int(G.nnz), cross_wall_left=int((rm.rooms[G.row] * rm.rooms[G.col] == -1).sum()),
                    deleted=len(pr), deleted_valid=int(sum(x["valid"] for x in pr)),
                    deleted_cross_wall=int(sum(x["cross"] for x in pr))))
                bl = blocks[-1]
                print(f"{key:14s} tasks {bl['tasks']:9s} success {bl['summary']['success']:.2f} | wall-crossing left "
                      f"{bl['cross_wall_left']} | deleted {bl['deleted']} (valid {bl['deleted_valid']}) | "
                      f"{bl['summary']['outcomes']}", flush=True)
            res["runs"][key] = dict(graph=dict(rm.stats), same=rt.summarize(same_eps, 20), blocks=blocks,
                                    same_episodes=same_eps, cross_episodes=cross_eps)
            tmp = out + ".tmp"
            json.dump(res, open(tmp, "w"))
            os.replace(tmp, out)
            print(f"{key} done ({time.time() - t0:.0f}s)", flush=True)
    print("done", flush=True)
