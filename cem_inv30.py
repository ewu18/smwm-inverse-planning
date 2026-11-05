"""Fill the missing point: CEM from inverse proposal at 30 iterations, same-room tasks (fresh RNG stream)."""
import json, os, sys
import numpy as np, torch
import plan_eval
from plan_eval import HERE, WM, make_tasks, run_episode
model, out = sys.argv[1], sys.argv[2]
wm = WM(os.path.join(HERE, "checkpoints", model)); gen = torch.Generator().manual_seed(0)
tasks = make_tasks(np.random.default_rng(11), "same", 100)
eps = [run_episode(wm, "cem_inv", s, g, 20, gen, cem_kw=dict(iters=30)) for s, g in tasks]
sr = float(np.mean([e["success"] for e in eps]))
json.dump(dict(success=sr), open(os.path.join(HERE, "results", out), "w")); print(model, "cem_inv/30", sr, flush=True)
