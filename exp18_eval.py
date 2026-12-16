"""Experiment 18: CEM and the inverse model on 500 fresh same-room tasks (pre-registration: results/exp18_prereg.md).

For each model: 5 task sets of 100 same-room tasks (make_tasks(default_rng(t), "same", 100), t = 21..25), budget 20,
planners cem (30 iterations), cem_inv (30 iterations) and inv_greedy; CEM noise from torch.Generator().manual_seed(t).
Per-task successes are saved to results/exp18_<model>.json; finished (planner, task set) pairs are skipped.

Usage:  SMWM_ENV=env_car_allo python exp18_eval.py car_allo_b11_s0.pt [more.pt ...]
"""
import json
import os
import sys
import time

import numpy as np
import torch

import plan_eval as pe

TASK_SEEDS = (21, 22, 23, 24, 25)
PLANNERS = (("cem", dict(iters=30)), ("cem_inv", dict(iters=30)), ("inv_greedy", None))


def main(model):
    torch.set_num_threads(2)
    wm = pe.WM(os.path.join(pe.HERE, "checkpoints", model))
    out = os.path.join(pe.HERE, "results", f"exp18_{model.replace('.pt', '')}.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    for t in TASK_SEEDS:
        tasks = pe.make_tasks(np.random.default_rng(t), "same", 100)
        for name, kw in PLANNERS:
            key = f"{name}/t{t}"
            if key in res:
                continue
            gen = torch.Generator().manual_seed(t)
            t0 = time.time()
            res[key] = [bool(pe.run_episode(wm, name, s, g, 20, gen, cem_kw=kw)["success"]) for s, g in tasks]
            tmp = out + ".tmp"
            json.dump(res, open(tmp, "w"))
            os.replace(tmp, out)
            print(f"{model} {key}: {np.mean(res[key]):.2f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        main(m)
