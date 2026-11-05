"""CEM with a long horizon, replanning after EVERY executed action (closed-loop MPC), behind-the-wall tasks."""
import json, os, sys, time
import numpy as np, torch
import env
from plan_eval import HERE, WM, make_tasks, cem_plan
seed = sys.argv[1]
wm = WM(os.path.join(HERE, "checkpoints", f"model_s{seed}.pt"))
tasks = make_tasks(np.random.default_rng(11), "cross", 100)
out = {}
for H in (10, 15):
    gen = torch.Generator().manual_seed(0); t0 = time.time(); succ = []
    for s, g in tasks:
        zg = wm.encode(g[None]); p = s[None].copy(); ok = False
        for t in range(40):
            acts = cem_plan(wm, wm.encode(p), zg, gen, H=H)
            p = env.step(p, (acts[0].numpy() * env.MAXD)[None])
            if np.linalg.norm(p[0] - g) <= 2: ok = True; break
        succ.append(ok)
    out[H] = float(np.mean(succ))
    print(f"seed {seed} closed-loop H {H:2d} success {out[H]:.2f} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(HERE, "results", f"horizon_cl_s{seed}.json"), "w"))
