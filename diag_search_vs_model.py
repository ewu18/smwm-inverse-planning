"""Search failure or model error? Compare the forward-model terminal cost of the TRUE shortest
detour with that of the sequence CEM chose, for every behind-the-wall task (dot world)."""
import json, os, sys
import numpy as np, torch
import env
from plan_eval import HERE, WM, make_tasks, cem_plan

seed = sys.argv[1] if len(sys.argv) > 1 else "0"
wm = WM(os.path.join(HERE, "checkpoints", f"model_s{seed}.pt"))
F = env.ALL_FREE; idx = {tuple(p): i for i, p in enumerate(F)}
A = np.array([(dx, dy) for dx in range(-8, 9) for dy in range(-8, 9)])
nxt = np.stack([[idx[tuple(x)] for x in env.step(F, np.repeat(a[None], len(F), 0))] for a in A], 1)

def shortest(s, g):
    """Vectorised BFS to the exact goal position; returns the action list (integer pixels)."""
    src, dst = idx[tuple(s)], idx[tuple(g)]
    par = np.full(len(F), -1); pact = np.full(len(F), -1); seen = np.zeros(len(F), bool)
    seen[src] = True; cur = np.array([src])
    while len(cur) and not seen[dst]:
        nb = nxt[cur]                                   # (frontier, actions)
        u = np.repeat(cur, nb.shape[1]); j = np.tile(np.arange(nb.shape[1]), len(cur)); v = nb.ravel()
        new = ~seen[v]; u, j, v = u[new], j[new], v[new]
        v, first = np.unique(v, return_index=True)
        par[v] = u[first]; pact[v] = j[first]; seen[v] = True; cur = v
    acts, v = [], dst
    while v != src:
        acts.append(A[pact[v]]); v = par[v]
    return acts[::-1]

@torch.no_grad()
def rollout(z0, acts):  # acts: (H, 2) in [-1, 1]
    z = z0
    for a in acts:
        z = wm.fwd(z, a[None])
    return z

tasks = make_tasks(np.random.default_rng(11), "cross", 100)
res = {}
for H in (15, 20):
    gen = torch.Generator().manual_seed(0)
    rows = []
    for ti, (s, g) in enumerate(tasks):
        if ti % 20 == 0: print('H', H, 'task', ti, flush=True)
        acts = shortest(s, g); L = len(acts)
        true = np.zeros((H, 2), np.float32); true[:L] = np.array(acts) / env.MAXD
        z0, zg = wm.encode(s[None]), wm.encode(g[None])
        c_true = float(((rollout(z0, torch.from_numpy(true)) - zg) ** 2).sum())
        mu = cem_plan(wm, z0, zg, gen, H=H)
        c_cem = float(((rollout(z0, mu) - zg) ** 2).sum())
        # where does CEM's chosen sequence really end?
        p = s[None].copy()
        for a in mu.numpy():
            p = env.step(p, (a * env.MAXD)[None])
        # model error along the true path: predicted vs encoded true final latent
        pos = s[None].copy()
        for a in acts:
            pos = env.step(pos, a[None])
        z_pred_L = rollout(z0, torch.from_numpy(true[:L]))
        err_L = float((z_pred_L - wm.encode(pos)).norm())
        rows.append(dict(L=L, c_true=c_true, c_cem=c_cem, err_L=err_L,
                         cem_end_dist=float(np.linalg.norm(p[0] - g)), cem_end_room=int(env.room(p[0])),
                         start_goal_latent=float((z0 - zg).norm())))
    c_t = np.array([r["c_true"] for r in rows]); c_c = np.array([r["c_cem"] for r in rows])
    e = np.array([r["err_L"] for r in rows]); sg = np.array([r["start_goal_latent"] for r in rows])
    print(f"H={H}: true path cheaper in {int((c_t < c_c).sum())}/100 tasks | "
          f"median cost true {np.median(c_t):.2f} vs CEM {np.median(c_c):.2f} | "
          f"rollout error at path end: median {np.median(e):.2f} (max {e.max():.2f}); "
          f"start-goal latent distance median {np.median(sg):.2f} | "
          f"CEM's plan really ends within 2 px of goal: {np.mean([r['cem_end_dist'] <= 2 for r in rows]):.2f}", flush=True)
    res[H] = rows
json.dump(res, open(os.path.join(HERE, "results", f"diag_sm_s{seed}.json"), "w"))
