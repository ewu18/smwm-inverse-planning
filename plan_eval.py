"""
Planning with a frozen, officially-implemented SMWM in the two-room world.

Planners (the trained model is the same for all of them):
  cem          : the paper's planner (CEM over action sequences, terminal latent goal cost, MPC)
  cem_inv      : CEM whose initial mean is proposed by the inverse model (RQ1)
  inv_greedy   : no search, a = h(z_now, z_goal) every step
  roadmap      : latent roadmap over dataset states + inverse steering, edges checked
                 by forward-inverse consistency (RQ2)
  roadmap_nochk: same roadmap without the forward check (ablation for RQ3)
Plus a proposal-reliability analysis (RQ3).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "third_party", "smwm_toy"))
sys.path.insert(0, HERE)
from models import CNNEncoder, ForwardModel, InverseModel  # official code
import importlib
env = importlib.import_module(os.environ.get("SMWM_ENV", "env"))

torch.set_num_threads(2)
SUCCESS_PX = 2.0
_pos_dist = getattr(env, "pos_dist", lambda p, q: np.linalg.norm(np.asarray(p) - np.asarray(q), axis=-1))
_state_err = getattr(env, "state_err", _pos_dist)


# ------------------------------------------------------------------ model
class WM:
    def __init__(self, path):
        ck = torch.load(path, map_location="cpu")
        self.enc = CNNEncoder(latent_dim=64, image_size=env.S); self.enc.load_state_dict(ck["encoder"])
        self.fwd = ForwardModel(64, 2, 256); self.fwd.load_state_dict(ck["forward"])
        self.inv = InverseModel(64, 2, 256); self.inv.load_state_dict(ck["inverse"])
        for m in (self.enc, self.fwd, self.inv):
            m.eval()
        self.calls = 0  # forward + inverse evaluations (per sample)
        # Optional fixed affine change of latent coordinates (experiment 9, arm W): every planner then
        # works with zw = (z - mu) W^T; g and h map back to the model's own coordinates internally.
        # Checkpoints without the "whiten" entry are unaffected.
        self.wh = None
        if "whiten" in ck:
            w = ck["whiten"]
            self.wh = (w["mu"].float(), w["W"].float(), w["Winv"].float())

    def _to_w(self, z):
        return z if self.wh is None else (z - self.wh[0]) @ self.wh[1].T

    def _from_w(self, zw):
        return zw if self.wh is None else zw @ self.wh[2].T + self.wh[0]

    @torch.no_grad()
    def encode(self, pos, bs=512):
        out = []
        for i in range(0, len(pos), bs):
            out.append(self.enc(torch.from_numpy(env.render(pos[i:i + bs]))))
        return self._to_w(torch.cat(out))

    @torch.no_grad()
    def g(self, z, a):
        self.calls += len(z)
        return self._to_w(self.fwd(self._from_w(z), a))

    @torch.no_grad()
    def h(self, z, z2):
        self.calls += len(z)
        return self.inv(self._from_w(z), self._from_w(z2)).clamp(-1, 1)


# ------------------------------------------------------------------ calibration
def calibrate(wm, rng, n=5000):
    P, A, Q = env.sample_transitions(n, rng)
    z1, z2 = wm.encode(P), wm.encode(Q)
    step_len = (z2 - z1).norm(dim=1).numpy()
    a_hat = wm.h(z1, z2)
    cons = (wm.g(z1, a_hat) - z2).norm(dim=1).numpy()
    return dict(d_max=float(np.percentile(step_len, 95)), tau=float(np.percentile(cons, 95)))


# ------------------------------------------------------------------ tasks
def make_tasks(rng, kind, n):
    F = env.ALL_FREE
    rooms = env.room(F)
    tasks = []
    while len(tasks) < n:
        if kind == "cross":
            side = 1 if len(tasks) % 2 else -1
            s_pool = F[(rooms == side) & (F[:, 1] >= 34)]
            g_pool = F[(rooms == -side) & (F[:, 1] >= 34)]
            s, g = s_pool[rng.integers(len(s_pool))], g_pool[rng.integers(len(g_pool))]
        else:  # same room, beyond one step but not trivially far
            side = 1 if len(tasks) % 2 else -1
            pool = F[rooms == side]
            s, g = pool[rng.integers(len(pool))], pool[rng.integers(len(pool))]
            if not (12 <= np.linalg.norm(s[:2] - g[:2]) <= 30):
                continue
        tasks.append((s, g))
    return tasks


# ------------------------------------------------------------------ planners
def cem_plan(wm, z0, zg, gen, H=5, pop=300, iters=30, elites=30, mean=None, std=1.0):
    mu = torch.zeros(H, 2) if mean is None else mean.clone()
    sig = torch.full((H, 2), std)
    for _ in range(iters):
        a = (mu + sig * torch.randn(pop, H, 2, generator=gen)).clamp(-1, 1)
        z = z0.expand(pop, -1)
        for t in range(H):
            z = wm.g(z, a[:, t])
        cost = ((z - zg) ** 2).sum(1)
        el = a[cost.topk(elites, largest=False).indices]
        mu, sig = el.mean(0), el.std(0) + 1e-3
    return mu


def inv_rollout(wm, z0, zg, H):
    z, acts = z0, []
    for _ in range(H):
        a = wm.h(z, zg)
        acts.append(a[0])
        z = wm.g(z, a)
    return torch.stack(acts)


class Roadmap:
    def __init__(self, wm, rng, cal, n_nodes=getattr(env, "ROADMAP_NODES", 800), check=True):
        self.wm, self.cal, self.check = wm, cal, check
        self.pos = env.ALL_FREE[rng.choice(len(env.ALL_FREE), n_nodes, replace=False)]
        self.Z = wm.encode(self.pos)
        D = torch.cdist(self.Z, self.Z).numpy()
        I, J = np.where((D < cal["d_max"]) & ~np.eye(n_nodes, dtype=bool))
        keep = np.ones(len(I), bool)
        calls0 = wm.calls
        if check:
            errs = []
            for k in range(0, len(I), 4096):
                zi, zj = self.Z[I[k:k + 4096]], self.Z[J[k:k + 4096]]
                errs.append((wm.g(zi, wm.h(zi, zj)) - zj).norm(dim=1).numpy())
            keep = np.concatenate(errs) < cal["tau"]
        self.build_calls = wm.calls - calls0
        self.I, self.J = I[keep], J[keep]
        self.hop = 0.3 * cal["d_max"]
        w = D[self.I, self.J] + self.hop
        self.G = csr_matrix((w, (self.I, self.J)), shape=(n_nodes, n_nodes))
        # ground-truth validity of every candidate edge (diagnostics for RQ3)
        a = wm.h(self.Z[I], self.Z[J]).numpy() * env.MAXD
        land = env.step(self.pos[I], a)
        self.cand_valid = _state_err(land, self.pos[J]) <= SUCCESS_PX
        self.cand_keep = keep
        self.cand_cross = env.room(self.pos[I]) * env.room(self.pos[J]) == -1

    def links(self, z_from, Z_to):
        """Indices of Z_to reachable in one step from z_from (with the optional check)."""
        d = (Z_to - z_from).norm(dim=1)
        idx = torch.where(d < self.cal["d_max"])[0]
        if len(idx) and self.check:
            zf = z_from.expand(len(idx), -1)
            err = (self.wm.g(zf, self.wm.h(zf, Z_to[idx])) - Z_to[idx]).norm(dim=1)
            idx = idx[err < self.cal["tau"]]
        return idx, d

    def start_task(self, zg):
        # nodes that can step into the goal
        d = (self.Z - zg).norm(dim=1)
        idx = torch.where(d < self.cal["d_max"])[0]
        if len(idx) and self.check:
            err = (self.wm.g(self.Z[idx], self.wm.h(self.Z[idx], zg.expand(len(idx), -1))) - zg).norm(dim=1)
            idx = idx[err < self.cal["tau"]]
        to_goal = np.full(len(self.Z), np.inf)
        to_goal[idx.numpy()] = d[idx].numpy() + self.hop
        # cost-to-go for every node: shortest path to any goal-linked node, plus its last hop
        dist = dijkstra(self.G.T, directed=True, indices=idx.numpy()) if len(idx) else np.full((1, len(self.Z)), np.inf)
        if len(idx):
            self.ctg = np.min(dist + to_goal[idx.numpy()][:, None], axis=0)
        else:
            self.ctg = np.full(len(self.Z), np.inf)

    def act(self, z, zg):
        # direct step to the goal if it is one-step reachable
        zg = zg[None] if zg.dim() == 1 else zg
        gi, _ = self.links(z, zg)
        if len(gi):
            return self.wm.h(z, zg)[0]
        nb, d = self.links(z, self.Z)
        if len(nb):
            score = d[nb].numpy() + self.hop + self.ctg[nb.numpy()]
            best = nb[int(np.argmin(score))]
            if np.isfinite(score.min()):
                return self.wm.h(z, self.Z[best][None])[0]
        return self.wm.h(z, zg)[0]  # fallback: greedy


def run_episode(wm, planner, s, g, budget, gen, rm=None, cem_kw=None):
    zg = wm.encode(g[None])
    p = s[None].copy()
    traj = [p[0].copy()]
    calls0 = wm.calls
    if rm is not None:
        rm.start_task(zg[0])
    t = 0
    success = _pos_dist(p[0], g) <= SUCCESS_PX
    while t < budget and not success:
        z = wm.encode(p)
        if planner in ("cem", "cem_inv"):
            kw = dict(cem_kw or {})
            if planner == "cem_inv":
                kw["mean"] = inv_rollout(wm, z, zg, kw.get("H", 5))
                kw.setdefault("std", 0.5)
            acts = cem_plan(wm, z, zg, gen, **kw)
        elif planner == "inv_greedy":
            acts = wm.h(z, zg)
        else:
            acts = rm.act(z, zg[0])[None]
        for a in acts:
            p = env.step(p, (a.numpy() * env.MAXD)[None])
            traj.append(p[0].copy())
            t += 1
            if _pos_dist(p[0], g) <= SUCCESS_PX:
                success = True
                break
            if t >= budget:
                break
    return dict(success=bool(success), steps=t, calls=wm.calls - calls0, traj=np.array(traj).tolist())


# ------------------------------------------------------------------ RQ3: proposal reliability
def proposal_reliability(wm, rng, cal, n=400):
    F = env.ALL_FREE
    rooms = env.room(F)
    pairs = {"near (reachable)": [], "far (same room)": [], "behind wall": []}
    while hasattr(env, "near_pair") and len(pairs["near (reachable)"]) < n:
        pairs["near (reachable)"].append(env.near_pair(rng))
    while len(pairs["near (reachable)"]) < n:
        p = F[rng.integers(len(F))]
        a = rng.integers(-env.MAXD, env.MAXD + 1, 2)
        q = env.step(p[None], a[None])[0]
        if np.all(q == p + a) and np.abs(a).max() >= 2:
            pairs["near (reachable)"].append((p, q))
    while len(pairs["far (same room)"]) < n:
        side = rng.choice([-1, 1])
        pool = F[rooms == side]
        p, q = pool[rng.integers(len(pool))], pool[rng.integers(len(pool))]
        if 20 <= np.linalg.norm(p[:2] - q[:2]) <= 40:
            pairs["far (same room)"].append((p, q))
    while len(pairs["behind wall"]) < n:
        y = rng.integers(24, env.S - env.R)
        dy = rng.integers(-3, 4)
        pl = np.array([rng.integers(25, 29), y]); pr = np.array([rng.integers(35, 39), np.clip(y + dy, 24, env.S - 1 - env.R)])
        if not (env.free(pl) and env.free(pr)) or np.abs(pr - pl).max() > env.MAXD:
            continue
        if hasattr(env, "random_heading_state"):
            pl, pr = env.random_heading_state(pl, rng), env.random_heading_state(pr, rng)
        pairs["behind wall"].append((pl, pr) if rng.random() < 0.5 else (pr, pl))
    out = {}
    for name, pq in pairs.items():
        P = np.array([x[0] for x in pq]); Q = np.array([x[1] for x in pq])
        zp, zq = wm.encode(P), wm.encode(Q)
        a = wm.h(zp, zq)
        err = (wm.g(zp, a) - zq).norm(dim=1).numpy()
        act = a.numpy() * env.MAXD
        land = env.step(P, act)
        exec_err = _state_err(land, Q)
        want = (Q[:, :2] - P[:, :2]).astype(float)  # position part only (states may carry a heading)
        cos = (act * want).sum(1) / (np.linalg.norm(act, axis=1) * np.linalg.norm(want, axis=1) + 1e-9) if getattr(env, "ACTION_IS_DISPLACEMENT", True) else np.full(len(P), np.nan)
        out[name] = dict(exec_err_mean=float(exec_err.mean()), reached=float((exec_err <= SUCCESS_PX).mean()),
                         flagged=float((err > cal["tau"]).mean()), cos_mean=float(cos.mean()),
                         fwd_err=err.tolist(), exec_err=exec_err.tolist())
    # AUC of forward-check error for predicting failure (pooled)
    e = np.concatenate([np.array(v["fwd_err"]) for v in out.values()])
    fail = np.concatenate([np.array(v["exec_err"]) > SUCCESS_PX for v in out.values()])
    pos, neg = e[fail], e[~fail]
    auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()) if len(pos) and len(neg) else float("nan")
    return out, auc


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model_s0.pt")
    ap.add_argument("--ntasks", type=int, default=100)
    ap.add_argument("--parts", default="rq3,rq2,rq1")
    ap.add_argument("--out", default="results_s0.json")
    args = ap.parse_args()
    wm = WM(os.path.join(HERE, "checkpoints", args.model))
    rng = np.random.default_rng(7)
    gen = torch.Generator().manual_seed(0)
    cal = calibrate(wm, rng)
    print("calibration", cal, flush=True)
    res = dict(cal=cal)
    path = os.path.join(HERE, "results", args.out)
    if os.path.exists(path):
        res.update(json.load(open(path)))
        res["cal"] = cal

    def save():
        json.dump(res, open(path, "w"))

    tasks = {k: make_tasks(np.random.default_rng(11), k, args.ntasks) for k in ("same", "cross")}
    budget = {"same": 20, "cross": 40}

    if "rq3" in args.parts:
        t0 = time.time()
        rel, auc = proposal_reliability(wm, np.random.default_rng(5), cal)
        rm = Roadmap(wm, np.random.default_rng(3), cal, check=True)
        res["rq3"] = dict(categories=rel, auc=auc,
                          edges=dict(candidates=int(len(rm.cand_keep)),
                                     cross_wall_candidates=int(rm.cand_cross.sum()),
                                     cross_wall_kept=int((rm.cand_cross & rm.cand_keep).sum()),
                                     valid_kept_frac=float(rm.cand_keep[rm.cand_valid].mean()),
                                     invalid_kept_frac=float(rm.cand_keep[~rm.cand_valid].mean()),
                                     n_invalid=int((~rm.cand_valid).sum())))
        save()
        print("rq3", {k: {kk: round(vv, 3) for kk, vv in v.items() if not isinstance(vv, list)} for k, v in rel.items()},
              "auc", round(auc, 3), res["rq3"]["edges"], f"({time.time()-t0:.0f}s)", flush=True)

    if "rq2" in args.parts:
        rms = {"roadmap": Roadmap(wm, np.random.default_rng(3), cal, check=True),
               "roadmap_nochk": Roadmap(wm, np.random.default_rng(3), cal, check=False)}
        res.setdefault("rq2", {})
        for kind in ("same", "cross"):
            for planner in ("cem", "inv_greedy", "roadmap_nochk", "roadmap"):
                t0 = time.time()
                eps = [run_episode(wm, planner, s, g, budget[kind], gen, rm=rms.get(planner)) for s, g in tasks[kind]]
                sr = float(np.mean([e["success"] for e in eps]))
                calls = float(np.mean([e["calls"] / max(e["steps"], 1) for e in eps]))
                res["rq2"][f"{kind}/{planner}"] = dict(success=sr, calls_per_step=calls,
                                                     steps=float(np.mean([e["steps"] for e in eps])),
                                                     trajs=[e["traj"] for e in eps[:6]],
                                                     tasks=[[s.tolist(), g.tolist()] for s, g in tasks[kind][:6]])
                save()
                print(f"rq2 {kind:5s} {planner:13s} success {sr:.2f} calls/step {calls:.0f} ({time.time()-t0:.0f}s)", flush=True)

    if "rq1" in args.parts:
        res.setdefault("rq1", {})
        for planner in ("cem", "cem_inv"):
            for iters in ((1, 2, 4, 8, 30) if planner == "cem" else (1, 2, 4, 8)):
                t0 = time.time()
                eps = [run_episode(wm, planner, s, g, budget["same"], gen, cem_kw=dict(iters=iters))
                       for s, g in tasks["same"]]
                sr = float(np.mean([e["success"] for e in eps]))
                calls = float(np.mean([e["calls"] / max(e["steps"], 1) for e in eps]))
                res["rq1"][f"{planner}/{iters}"] = dict(success=sr, calls_per_step=calls, iters=iters)
                save()
                print(f"rq1 {planner:8s} iters {iters:2d} success {sr:.2f} calls/step {calls:.0f} ({time.time()-t0:.0f}s)", flush=True)
    print("done", flush=True)
