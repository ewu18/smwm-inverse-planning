"""Experiment 5: making the label-free roadmap robust to a few false edges (no labels, no retraining).

All variants start from the label-free roadmap of roadmap_traj.py (variant T+chk/q50@a: 2,000 trajectory
nodes, forward check with the median threshold for edges and links, anchor policy).
  base  : unchanged (must reproduce roadmap_traj.py exactly)
  soft  : V1, edge cost = latent distance + hop * (1 + min(err / tau, 1)), err = forward-check error
  twoway: V2, keep a near edge i->j only if j->i also passes the check (trajectory edges always kept)
  prune_e / prune_p : V3, when the agent is on node i and steps along graph edge i->j, the edge is deleted
          (and the cost-to-go recomputed) if the agent's latent is not within r_reach of node j afterwards.
          prune_e restores the graph at the start of every task; prune_p keeps deletions across tasks
          (same-room tasks first, then behind-the-wall tasks, in a fixed order).
  twoway+prune_p : V2 and V3p together.
Experiment 6 (all persistent, like prune_p):
  prune_p_rerun  : prune_p again, with the extra deletion logging (must reproduce prune_p)
  blame_p        : V4, when edge j->k fails right after edge i->j was confirmed, delete i->j as well
  blame_belief_p : V5, V4 + localisation continuity: the agent looks for "its" node first among the node
                   it was on and that node's graph successors; only if none is within r_reach does it fall
                   back to the nearest node anywhere
Experiment 7 (all persistent, on top of prune_p):
  chain_p        : V6, when an edge fails, also delete the graph edges confirmed in the last K_WINDOW
                   consecutive edge steps (a step that does not follow a graph edge breaks the chain)
  suspect_p      : V7, every traversed edge is scored: "bad" if a failure follows within K_WINDOW edge steps,
                   "good" if the next K_WINDOW edge steps all pass; delete it when bad >= 2 and bad > good
The check that decides a deletion uses only the agent's own observation. True edge validity is recorded
for diagnostics only.

Usage:  SMWM_ENV=env_car_allo python roadmap_robust.py --model car_allo_s0.pt
Results: results/roadmap_robust_<model>.json (resumable per data seed and variant).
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
sys.path.insert(0, HERE)
import roadmap_traj as rt

pe, env = rt.pe, rt.env
VARIANTS = ("base", "soft", "twoway", "prune_e", "prune_p", "twoway+prune_p")
VARIANTS_EXP6 = ("prune_p_rerun", "blame_p", "blame_belief_p")
VARIANTS_EXP7 = ("chain_p", "suspect_p")
K_WINDOW = 3  # chosen on the held-out design diagnostic (diag_multistep.py, roadmap-data seed 9)


class RobustRoadmap(rt.GRoadmap):
    def __init__(self, wm, pos, tedges, cal, tau, r_reach, soft=False, twoway=False, prune=None, blame=False,
                 belief=False, chain=False, suspect=False):
        super().__init__(wm, pos, tedges, cal, "check", link_mode="chk", tau=tau, policy="anchor", r_reach=r_reach)
        n = len(pos)
        self.prune, self.n_resolve, self.pruned = prune, 0, []
        self.blame, self.use_belief, self.last_ok, self.belief = blame, belief, None, None
        self.chain_mode, self.suspect_mode, self.chain, self.watch, self.score = chain, suspect, [], [], {}
        tkeys = set((tedges[:, 0] * n + tedges[:, 1]).tolist()) if len(tedges) else set()
        keep = np.ones(len(self.I), bool)
        if twoway:
            keyset = set(self.edge_keys.tolist())
            rev = self.J * n + self.I
            istraj = np.array([k in tkeys for k in self.edge_keys.tolist()], bool)
            keep = istraj | np.array([k in keyset for k in rev.tolist()], bool)
        w = np.asarray(self.G[self.I, self.J]).ravel()  # exactly the base costs: latent distance + hop
        if soft:  # extra forward and inverse evaluations, counted as build cost
            c0 = wm.counters()
            err = np.concatenate([(wm.g(self.Z[self.I[k:k + 4096]], wm.h(self.Z[self.I[k:k + 4096]], self.Z[self.J[k:k + 4096]]))
                                   - self.Z[self.J[k:k + 4096]]).norm(dim=1).numpy() for k in range(0, len(self.I), 4096)])
            c1 = wm.counters()
            self.stats["build_fwd"] += c1[0] - c0[0]
            self.stats["build_inv"] += c1[1] - c0[1]
            w = w + self.hop * np.minimum(err / self.tau, 1.0)
        self.I, self.J, w = self.I[keep], self.J[keep], w[keep]
        self.edge_keys, self.edge_valid = self.edge_keys[keep], self.edge_valid[keep]
        self.G = csr_matrix((w, (self.I, self.J)), shape=(n, n))
        self.G0 = self.G.copy()
        rooms = env.room(pos)
        self.stats.update(edges=int(len(self.I)), edge_valid_frac=float(self.edge_valid.mean()),
                          edges_invalid=int((~self.edge_valid).sum()),
                          edges_cross_wall=int((rooms[self.I] * rooms[self.J] == -1).sum()),
                          rooms_connected=bool(self._rooms_connected(self.G, rooms)))
        self.rooms = rooms

    # --- cost-to-go, recomputable after a deletion without new model calls
    def start_task(self, zg):
        if self.prune == "episode":
            self.G = self.G0.copy()
        super().start_task(zg)
        n = len(self.Z)
        d = (self.Z - zg).norm(dim=1).numpy()
        self._goal = (self.goal_links, d[self.goal_links] + self.hop)
        self.pending, self.last_ok, self.belief = None, None, None
        self.chain, self.watch = [], []

    def _resolve(self):
        n = len(self.Z)
        G = self.G.tocoo()
        idx, gv = self._goal
        Ga = csr_matrix((np.r_[G.data, gv], (np.r_[G.row, idx], np.r_[G.col, np.full(len(idx), n)])), shape=(n + 1, n + 1))
        dist, pred = dijkstra(Ga.T, directed=True, indices=n, return_predecessors=True)
        self.ctg, self.succ = dist[:n], pred[:n]
        self.n_resolve += 1

    def _delete(self, i, j, blamed=False):
        if self.G[i, j] == 0:
            return False
        G = self.G.tolil()
        G[i, j] = 0
        self.G = G.tocsr()
        self.G.eliminate_zeros()
        k = np.searchsorted(self.edge_keys, i * len(self.Z) + j)
        ra = int(env.room(np.asarray(self.step_from)[None])[0])  # diagnostic: room the agent actually stepped from
        self.pruned.append(dict(valid=bool(self.edge_valid[k]), cross=bool(self.rooms[i] * self.rooms[j] == -1),
                                other_room=bool(ra * self.rooms[i] == -1), blamed=blamed))
        return True

    def verify(self, z):
        """V3: called with the agent's new latent after a step taken along graph edge i->j."""
        if self.pending is None:
            self.last_ok = None
            self.chain, self.watch = [], []  # a step off the graph breaks the chain; unscored edges are dropped
            return
        i, j = self.pending
        self.pending = None
        if float((z[0] - self.Z[j]).norm()) < self.r_reach:
            self.last_ok = (i, j)
            self.belief = j
            if self.chain_mode:
                self.chain = (self.chain + [(i, j)])[-K_WINDOW:]
            if self.suspect_mode:
                keep = []
                for e, n in self.watch:
                    if n + 1 >= K_WINDOW:
                        self.score.setdefault(e, [0, 0])[1] += 1  # good
                    else:
                        keep.append((e, n + 1))
                self.watch = keep + [((i, j), 0)]
            return
        changed = self._delete(i, j)
        if self.blame and self.last_ok is not None and self.last_ok[1] == i:
            changed = self._delete(*self.last_ok, blamed=True) or changed
        if self.chain_mode:
            for e in self.chain:
                changed = self._delete(*e, blamed=True) or changed
        if self.suspect_mode:
            for e, _ in self.watch:
                sc = self.score.setdefault(e, [0, 0])
                sc[0] += 1  # bad
                if sc[0] >= 2 and sc[0] > sc[1]:
                    changed = self._delete(*e, blamed=True) or changed
        self.chain, self.watch = [], []
        self.last_ok = None
        self.belief = i
        if changed:
            self._resolve()

    def act(self, z, zg):
        """The anchor policy of GRoadmap, recording the graph edge it follows (for V3)."""
        zg2 = zg[None] if zg.dim() == 1 else zg
        gi, _ = self.links(z, zg2)
        if len(gi):
            return self.wm.h(z, zg2)[0]
        d = (self.Z - z).norm(dim=1).numpy()
        near = np.where((d < self.r_reach) & np.isfinite(self.ctg))[0]
        if self.use_belief and self.belief is not None:
            cand = np.r_[self.belief, self.G[self.belief].indices]
            local = cand[(d[cand] < self.r_reach) & np.isfinite(self.ctg[cand])]
            if len(local):
                near = local
        self.step_from = self.cur_pos.copy()
        if len(near):
            i = near[np.argmin(self.ctg[near] + d[near])]
            j = self.succ[i]
            if j == len(self.Z):
                return self.wm.h(z, zg2)[0]
            if self.prune and i != j:
                self.pending = (int(i), int(j))
            return self.wm.h(z, self.Z[j][None])[0]
        self.belief = None
        return pe.Roadmap.act(self, z, zg)


def run_episode(wm, rm, s, g, budget):
    """roadmap_traj.run_episode with the V3 check after every step (no extra model calls: the new latent
    is the one the next step encodes anyway)."""
    zg = wm.encode(g[None])
    p = s[None].copy()
    rm.goal_pos, rm.cur_pos = g, p[0]
    c0 = wm.counters()
    rm.start_task(zg[0])
    c1 = wm.counters()
    z0 = wm.encode(p)
    gl = rm.links(z0, zg)[0]
    info = dict(direct=bool(len(gl)))
    if not len(gl):
        path = rm.plan_path(z0)
        info["has_path"] = path is not None
        if path is not None:
            n = len(rm.Z)
            ks = np.array([a * n + b for a, b in zip(path[:-1], path[1:])], dtype=np.int64)
            ev = rm.edge_valid[np.searchsorted(rm.edge_keys, ks)].tolist() if len(ks) else []
            fs, _ = rt.exec_valid(wm, p, z0, rm.Z[path[0]][None], rm.pos[path[0]][None])
            _, lp = rt.exec_valid(wm, rm.pos[path[-1]][None], rm.Z[path[-1]][None], zg, g[None])
            info.update(path_nodes=len(path), path_edges_valid=bool(all(ev)), n_invalid_edges=int(len(ev) - sum(ev)),
                        first_hop_valid=bool(fs[0]), last_hop_valid=bool(lp[0]),
                        path_cross_invalid=int(sum((rm.rooms[a] * rm.rooms[b] == -1) and not v
                                                   for (a, b), v in zip(zip(path[:-1], path[1:]), ev))))
    t, success = 0, pe._pos_dist(p[0], g) <= rt.SUCCESS_PX
    c2, r0, n0 = wm.counters(), rm.n_resolve, len(rm.pruned)
    while t < budget and not success:
        z = wm.encode(p)
        rm.verify(z)
        rm.cur_pos = p[0]
        a = rm.act(z, zg[0])
        p = env.step(p, (a.numpy() * env.MAXD)[None])
        t += 1
        success = pe._pos_dist(p[0], g) <= rt.SUCCESS_PX
    rm.pending = None
    c3 = wm.counters()
    info.update(success=bool(success), steps=t, task_fwd=c1[0] - c0[0], task_inv=c1[1] - c0[1],
                plan_fwd=(c3[0] - c2[0]) / max(t, 1), plan_inv=(c3[1] - c2[1]) / max(t, 1),
                resolves=rm.n_resolve - r0, pruned=len(rm.pruned) - n0)
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--exp6", action="store_true", help="run the experiment-6 variants instead")
    ap.add_argument("--exp7", action="store_true", help="run the experiment-7 variants instead")
    ap.add_argument("--dseeds", default="0,1,2")
    args = ap.parse_args()
    torch.set_num_threads(2)
    wm = rt.WM2(os.path.join(HERE, "checkpoints", args.model))
    cal = pe.calibrate(wm, np.random.default_rng(7))
    tau, r_reach = rt.calib_taus(wm)["q50"], rt.calib_reach(wm)
    out = os.path.join(HERE, "results", f"roadmap_robust_{args.model.replace('.pt', '')}.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    tasks = {k: pe.make_tasks(np.random.default_rng(11), k, 100) for k in ("same", "cross")}
    budgets = {"same": [20], "cross": [40, 80]}
    vlist = VARIANTS_EXP7 if args.exp7 else VARIANTS_EXP6 if args.exp6 else args.variants.split(",")
    for ds in [int(x) for x in args.dseeds.split(",")]:
        pos, tedges = rt.trajectory_nodes(2000, 100 + ds)
        for v in vlist:
            key = f"ds{ds}/{v}"
            if key in res.get("runs", {}):
                print("skip", key, flush=True)
                continue
            t0 = time.time()
            rm = RobustRoadmap(wm, pos, tedges, cal, tau, r_reach, soft=v == "soft", twoway=v.startswith("twoway"),
                               prune={"prune_e": "episode", "prune_p": "persist", "twoway+prune_p": "persist",
                                      "prune_p_rerun": "persist", "blame_p": "persist",
                                      "blame_belief_p": "persist", "chain_p": "persist",
                                      "suspect_p": "persist"}.get(v),
                               blame=v.startswith("blame"), belief=v == "blame_belief_p",
                               chain=v == "chain_p", suspect=v == "suspect_p")
            entry = dict(graph=dict(rm.stats))
            for tk in ("same", "cross"):
                eps = [run_episode(wm, rm, s, g, max(budgets[tk])) for s, g in tasks[tk]]
                for b in budgets[tk]:
                    entry[f"{tk}@{b}"] = rt.summarize(eps, b)
                entry[f"{tk}@{max(budgets[tk])}"].update(
                    resolves=float(np.mean([e["resolves"] for e in eps])), pruned=int(sum(e["pruned"] for e in eps)))
                entry[f"{tk}_episodes"] = eps
            pr = rm.pruned
            entry["pruned"] = dict(total=len(pr), truly_invalid=int(sum(not x["valid"] for x in pr)),
                                   cross_wall=int(sum(x["cross"] for x in pr)),
                                   agent_in_other_room=int(sum(x["other_room"] for x in pr)),
                                   blamed=int(sum(x["blamed"] for x in pr)))
            G = rm.G.tocoo()
            entry["graph_after"] = dict(edges=int(G.nnz), edges_cross_wall=int((rm.rooms[G.row] * rm.rooms[G.col] == -1).sum()))
            res.setdefault("runs", {})[key] = entry
            tmp = out + ".tmp"
            json.dump(res, open(tmp, "w"))
            os.replace(tmp, out)
            print(f"{key:22s} same {entry['same@20']['success']:.2f} cross@80 {entry['cross@80']['success']:.2f} | "
                  f"edges {rm.stats['edges']} crosswall {rm.stats['edges_cross_wall']} -> {entry['graph_after']['edges_cross_wall']} | "
                  f"pruned {entry['pruned']} | cross {entry['cross@80']['outcomes']} ({time.time() - t0:.0f}s)", flush=True)
    print("done", flush=True)
