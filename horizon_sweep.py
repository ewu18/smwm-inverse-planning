"""Does CEM reach goals behind the wall if its horizon covers the detour? (dot world)"""
import json, os, sys, time
import numpy as np, torch
from plan_eval import HERE, WM, make_tasks, run_episode
seed = sys.argv[1]
wm = WM(os.path.join(HERE, "checkpoints", f"model_s{seed}.pt"))
tasks = make_tasks(np.random.default_rng(11), "cross", 100)
out = {}
for H in (5, 10, 15, 20):
    gen = torch.Generator().manual_seed(0); t0 = time.time()
    eps = [run_episode(wm, "cem", s, g, 40, gen, cem_kw=dict(H=H)) for s, g in tasks]
    sr = float(np.mean([e["success"] for e in eps])); calls = float(np.mean([e["calls"] / max(e["steps"], 1) for e in eps]))
    out[H] = dict(success=sr, calls_per_step=calls, trajs=[e["traj"] for e in eps[:6]])
    print(f"seed {seed} H {H:2d} success {sr:.2f} calls/step {calls:.0f} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(HERE, "results", f"horizon_s{seed}.json"), "w"))
