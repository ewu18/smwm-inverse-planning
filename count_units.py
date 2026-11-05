"""Model-call accounting in ONE unit: single-step evaluations (a batch of N latents through g for
one step counts N; an N x H rollout counts N*H). Forward (g) and inverse (h) counted separately,
per planning call and per executed environment step."""
import json, os, sys
import numpy as np, torch
from plan_eval import HERE, WM, Roadmap, make_tasks, cem_plan, inv_rollout, calibrate
import plan_eval
env = plan_eval.env

class CWM(WM):
    def __init__(self, p):
        super().__init__(p); self.ng = 0; self.nh = 0
    def g(self, z, a):
        self.ng += len(z); return super().g(z, a)
    def h(self, z, z2):
        self.nh += len(z); return super().h(z, z2)

model = sys.argv[1]; out = {}
wm = CWM(os.path.join(HERE, "checkpoints", model))
cal = calibrate(wm, np.random.default_rng(7))
gen = torch.Generator().manual_seed(0)
z0 = wm.encode(env.ALL_FREE[:1]); zg = wm.encode(env.ALL_FREE[100:101])
# CEM: one planning call (H=5, pop=300), several iteration counts
for it in (1, 2, 4, 8, 30):
    wm.ng = wm.nh = 0; cem_plan(wm, z0, zg, gen, iters=it)
    out[f"cem/{it}"] = dict(fwd_per_plan=wm.ng, inv_per_plan=wm.nh, env_steps_per_plan=5)
    wm.ng = wm.nh = 0; m = inv_rollout(wm, z0, zg, 5); cem_plan(wm, z0, zg, gen, iters=it, mean=m, std=0.5)
    out[f"cem_inv/{it}"] = dict(fwd_per_plan=wm.ng, inv_per_plan=wm.nh, env_steps_per_plan=5)
# Roadmap: build cost (once) and per-step cost on the real tasks (deterministic planner)
wm.ng = wm.nh = 0
rm = Roadmap(wm, np.random.default_rng(3), cal, check=True)
build_fwd, build_inv = wm.ng, wm.nh  # includes the ground-truth diagnostic h(Z[I],Z[J]) for ALL candidates
out["roadmap_build"] = dict(fwd=build_fwd, inv_check_only=build_fwd, inv_total_incl_diagnostic=build_inv,
                            nodes=len(rm.Z))
for kind, budget in (("same", 20), ("cross", 40)):
    tasks = make_tasks(np.random.default_rng(11), kind, 100)
    F = Gp = Hp = Ft = Ht = steps = 0
    for s, g in tasks:
        zgo = wm.encode(g[None])
        wm.ng = wm.nh = 0; rm.start_task(zgo[0]); Ft += wm.ng; Ht += wm.nh
        p = s[None].copy()
        for t in range(budget):
            wm.ng = wm.nh = 0
            a = rm.act(wm.encode(p), zgo[0])
            Gp += wm.ng; Hp += wm.nh; steps += 1
            p = env.step(p, (a.numpy() * env.MAXD)[None])
            if np.linalg.norm(p[0][:2] - g[:2]) <= 2: break
    out[f"roadmap/{kind}"] = dict(fwd_per_step=Gp / steps, inv_per_step=Hp / steps,
                                  per_task_goal_link_fwd=Ft / len(tasks), per_task_goal_link_inv=Ht / len(tasks),
                                  env_steps_per_plan=1)
    print(kind, out[f"roadmap/{kind}"], flush=True)
print(json.dumps({k: v for k, v in out.items() if not k.startswith("roadmap/")}, indent=0))
json.dump(out, open(os.path.join(HERE, "results", os.path.basename(model).replace(".pt", "_units.json")), "w"))
