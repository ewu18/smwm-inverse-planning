"""
Experiment: roadmaps built from trajectory data in the car world.

Question. In the car world the roadmap over randomly sampled states fails (30% same room,
0% behind the wall). Two explanations compete:
  H1 (sparsity): randomly sampled states are rarely one step apart, so the graph has few
                 true edges and does not connect.
  H2 (false edges): only ~6% of candidate edges are truly one-step reachable, so even a
                 small false-accept rate of the forward check leaves many false edges
                 (including wall-crossing ones) that the shortest path then uses.

Variants (same frozen model, same tasks, same waypoint-following policy `Roadmap.act`;
the agent always steers with the inverse model, never replays logged actions):
  R-chk    : random nodes, near edges kept by the forward check        (old baseline)
  R-oracle : random nodes, near edges kept only if truly executable    (diagnostic)
  T-only   : trajectory nodes, consecutive-frame edges only
  T+chk    : trajectory nodes, consecutive-frame edges + checked near edges
  T+nochk  : trajectory nodes, consecutive-frame edges + unchecked near edges
  T+oracle : trajectory nodes, consecutive-frame edges + truly executable near edges

"Near edge" = latent distance < d_max. "Truly executable" (strict) = executing
h(z_i, z_j) from node i's true state lands within 2 px of node j with the same heading.
Oracle variants use ground truth only to filter graph edges; links from the agent's
current (off-graph) state and into the goal still use the forward check, as in R-chk.

Follow-up variants (added after the first run showed that the false links are at the two
ends of the path, not inside the graph):
  <variant>/oracle : links from the agent's state and into the goal are judged by ground
                     truth (diagnostic upper bound; strict for nodes, position-only for the goal)
  <variant>@a     : anchor waypoint-following policy (see GRoadmap.act), added after traces
                     showed agents deadlocking next to a node they had already reached
  <variant>@ag    : anchor policy + coarse position gate (diagnostic for latent aliasing):
                     latent neighbour queries only consider candidates within MAXD + 2 px of
                     the query's true position
  <variant>/q50, /q25 : one tighter, label-free threshold for graph edges and links: the
                     50th / 25th percentile of the forward-check error on real one-step
                     transitions (the default tau is the 95th percentile)

Usage:
  SMWM_ENV=env_car python roadmap_traj.py --model car_s0.pt --nodes 2000 --dseeds 0,1,2
Results are merged into results/roadmap_traj_<model>.json (resumable).
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("SMWM_ENV", "env_car")
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan_eval as pe

env = pe.env
SUCCESS_PX = pe.SUCCESS_PX
VARIANTS = ("R-chk", "R-oracle", "T-only", "T+chk", "T+nochk", "T+oracle")
# links from the agent / into the goal judged by ground truth (diagnostic)
ORACLE_LINK = ("R-chk/oracle", "R-oracle/oracle", "T-only/oracle", "T+chk/oracle", "T+oracle/oracle")
# a tighter, label-free threshold for both graph edges and links
TIGHT = ("R-chk/q50", "T+chk/q50", "T-only/q50", "R-chk/q25", "T+chk/q25", "T-only/q25")
BASE = VARIANTS + ORACLE_LINK + TIGHT
# '@a' = the anchor waypoint-following policy (GRoadmap.act)
ANCHOR = tuple(v + "@a" for v in BASE)
# '@ag' = anchor policy + coarse position gate (diagnostic for latent aliasing between the rooms):
# every latent neighbour query only considers candidates within MAXD + 2 px of the query's true
# position. It removes long-range aliasing; it gives no wall, heading or reachability information.
GATED = ("R-chk@ag", "R-oracle@ag", "T-only@ag", "T+chk@ag", "T+nochk@ag", "T+oracle@ag",
         "T+chk/q50@ag", "T-only/q50@ag", "R-chk/q50@ag", "T+oracle/oracle@ag", "R-oracle/oracle@ag")
TRAJ_LEN = 50


class WM2(pe.WM):
    """Same model, with forward and inverse evaluations counted separately."""

    def __init__(self, path):
        super().__init__(path)
        self.fc = 0
        self.ic = 0

    def g(self, z, a):
        self.fc += len(z)
        return super().g(z, a)

    def h(self, z, z2):
        self.ic += len(z)
        return super().h(z, z2)

    def counters(self):
        return self.fc, self.ic

    def restore(self, c):
        self.fc, self.ic = c


# ------------------------------------------------------------------ data
def random_nodes(n, seed):
    rng = np.random.default_rng(seed)
    return env.ALL_FREE[rng.choice(len(env.ALL_FREE), n, replace=False)], np.zeros((0, 2), int)


def trajectory_nodes(n, seed, L=TRAJ_LEN):
    """n // L random-walk trajectories of L states each; actions drawn like the training data."""
    rng = np.random.default_rng(seed)
    pos, edges = [], []
    for t in range(n // L):
        p = env.ALL_FREE[rng.integers(len(env.ALL_FREE))][None]
        for k in range(L):
            pos.append(p[0].copy())
            if k:
                edges.append((len(pos) - 2, len(pos) - 1))
            p = env.step(p, env.sample_actions(1, rng))
    return np.array(pos), np.array(edges)


def traj_stats(pos, L=TRAJ_LEN):
    rooms = env.room(pos).reshape(-1, L)
    both = ((rooms == -1).any(1) & (rooms == 1).any(1))
    return dict(n_traj=int(len(rooms)), visit_both_rooms=int(both.sum()),
                door_states=int((rooms == 0).sum()), unique_states=int(len(np.unique(pos, axis=0))))


# ------------------------------------------------------------------ roadmap
def exec_valid(wm, pos_from, z_from, z_to, pos_to, bs=200000):
    """Ground truth: does executing h(z_from, z_to) from pos_from land on pos_to?
    Returns (strict: position and heading, pos: position only). Not counted as planner cost."""
    c = wm.counters()
    strict, posv = [], []
    for k in range(0, len(pos_from), bs):
        a = wm.h(z_from[k:k + bs], z_to[k:k + bs]).numpy() * env.MAXD
        land = env.step(pos_from[k:k + bs], a)
        strict.append(pe._state_err(land, pos_to[k:k + bs]) <= SUCCESS_PX)
        posv.append(pe._pos_dist(land, pos_to[k:k + bs]) <= SUCCESS_PX)
    wm.restore(c)
    return np.concatenate(strict) if strict else np.zeros(0, bool), np.concatenate(posv) if posv else np.zeros(0, bool)


class GRoadmap(pe.Roadmap):
    """Roadmap over given nodes. near_mode in {check, nochk, oracle, none}; traj_edges are always kept."""

    def __init__(self, wm, pos, traj_edges, cal, near_mode, link_mode="chk", tau=None, policy="act", r_reach=None, gate_px=None):
        """link_mode: how links from the agent's state and into the goal are accepted:
        chk = forward check with tau (as plan_eval), nochk = none, oracle = ground truth (diagnostic)."""
        self.wm, self.cal, self.pos = wm, cal, pos
        self.tau = cal["tau"] if tau is None else tau
        self.link_mode = "nochk" if near_mode == "nochk" else link_mode
        self.check = self.link_mode == "chk"
        self.cur_pos, self.goal_pos = None, None
        self.policy, self.r_reach, self.gate_px = policy, r_reach, gate_px
        n = len(pos)
        self.Z = wm.encode(pos)
        D = torch.cdist(self.Z, self.Z).numpy()
        I, J = np.where((D < cal["d_max"]) & ~np.eye(n, dtype=bool))
        if gate_px is not None:
            g = pe._pos_dist(pos[I], pos[J]) <= gate_px
            I, J = I[g], J[g]
        st = dict(n_nodes=n, near_candidates=int(len(I)), traj_edges=int(len(traj_edges)))
        c0 = wm.counters()
        if near_mode == "check":
            errs = []
            for k in range(0, len(I), 4096):
                zi, zj = self.Z[I[k:k + 4096]], self.Z[J[k:k + 4096]]
                errs.append((wm.g(zi, wm.h(zi, zj)) - zj).norm(dim=1).numpy())
            keep = np.concatenate(errs) < self.tau if errs else np.zeros(0, bool)
        elif near_mode == "nochk":
            keep = np.ones(len(I), bool)
        elif near_mode == "none":
            keep = np.zeros(len(I), bool)
        c1 = wm.counters()
        st["build_fwd"], st["build_inv"] = c1[0] - c0[0], c1[1] - c0[1]
        v_strict, v_pos = exec_valid(wm, pos[I], self.Z[I], self.Z[J], pos[J])
        if near_mode == "oracle":
            keep = v_strict.copy()
        cross = env.room(pos[I]) * env.room(pos[J]) == -1
        nv = v_strict.sum()
        st.update(near_valid_frac=float(v_strict.mean()) if len(I) else float("nan"),
                  near_kept=int(keep.sum()),
                  near_kept_valid_frac=float(keep[v_strict].mean()) if nv else float("nan"),
                  near_invalid_kept_frac=float(keep[~v_strict].mean()) if (~v_strict).sum() else float("nan"),
                  near_cross_candidates=int(cross.sum()), near_cross_kept=int((keep & cross).sum()))
        # union with trajectory edges
        TI, TJ = (traj_edges[:, 0], traj_edges[:, 1]) if len(traj_edges) else (np.zeros(0, int), np.zeros(0, int))
        EI, EJ = np.r_[I[keep], TI], np.r_[J[keep], TJ]
        key = np.unique(EI * n + EJ)
        self.I, self.J = key // n, key % n
        self.hop = 0.3 * cal["d_max"]
        w = D[self.I, self.J] + self.hop
        self.G = csr_matrix((w, (self.I, self.J)), shape=(n, n))
        es, ep = exec_valid(wm, pos[self.I], self.Z[self.I], self.Z[self.J], pos[self.J])
        self.edge_keys, self.edge_valid = key, es  # key is sorted (np.unique)
        tv, _ = exec_valid(wm, pos[TI], self.Z[TI], self.Z[TJ], pos[TJ]) if len(TI) else (np.zeros(0, bool), None)
        rooms = env.room(pos)
        ecross = rooms[self.I] * rooms[self.J] == -1
        ncomp, lab = connected_components(self.G, directed=True, connection="strong")
        big = np.bincount(lab).argmax()
        # connectivity of the graph restricted to truly valid edges
        Gv = csr_matrix((w[es], (self.I[es], self.J[es])), shape=(n, n))
        st.update(edges=int(len(self.I)), edge_valid_frac=float(es.mean()) if len(es) else float("nan"),
                  edge_valid_pos_frac=float(ep.mean()) if len(ep) else float("nan"),
                  edges_invalid=int((~es).sum()), edges_cross_wall=int(ecross.sum()),
                  traj_edge_exec_frac=float(tv.mean()) if len(tv) else float("nan"),
                  scc_count=int(ncomp), largest_scc=int((lab == big).sum()),
                  largest_scc_left=int((rooms[lab == big] == -1).sum()),
                  largest_scc_right=int((rooms[lab == big] == 1).sum()),
                  rooms_connected=bool(self._rooms_connected(self.G, rooms)),
                  rooms_connected_valid_only=bool(self._rooms_connected(Gv, rooms)))
        self.stats = st

    @staticmethod
    def _rooms_connected(G, rooms):
        L, Rr = np.where(rooms == -1)[0], np.where(rooms == 1)[0]
        if not len(L) or not len(Rr):
            return False
        d = dijkstra(G, directed=True, indices=L[:50], unweighted=True)
        d2 = dijkstra(G, directed=True, indices=Rr[:50], unweighted=True)
        return bool(np.isfinite(d[:, Rr]).any() and np.isfinite(d2[:, L]).any())

    def links(self, z_from, Z_to):
        """Indices of Z_to reachable in one step from z_from. Z_to is either the node set or the goal."""
        d = (Z_to - z_from).norm(dim=1)
        idx = torch.where(d < self.cal["d_max"])[0]
        to_goal = len(Z_to) == 1 and len(self.Z) != 1
        if len(idx) and self.gate_px is not None:
            tgt = self.goal_pos[None] if to_goal else self.pos[idx.numpy()]
            idx = idx[torch.from_numpy(np.atleast_1d(pe._pos_dist(self.cur_pos, tgt) <= self.gate_px))]
        if not len(idx):
            return idx, d
        if self.link_mode == "chk":
            zf = z_from.expand(len(idx), -1)
            err = (self.wm.g(zf, self.wm.h(zf, Z_to[idx])) - Z_to[idx]).norm(dim=1)
            idx = idx[err < self.tau]
        elif self.link_mode == "oracle":
            tgt = np.repeat(self.goal_pos[None], len(idx), 0) if to_goal else self.pos[idx.numpy()]
            st, ps = exec_valid(self.wm, np.repeat(self.cur_pos[None], len(idx), 0),
                                z_from.expand(len(idx), -1), Z_to[idx], tgt)
            idx = idx[torch.from_numpy(ps if to_goal else st)]
        return idx, d

    def start_task(self, zg):
        """Same cost-to-go as plan_eval.Roadmap, via a virtual goal node, keeping successors."""
        n = len(self.Z)
        d = (self.Z - zg).norm(dim=1)
        idx = torch.where(d < self.cal["d_max"])[0]
        if len(idx) and self.gate_px is not None:
            idx = idx[torch.from_numpy(pe._pos_dist(self.pos[idx.numpy()], self.goal_pos) <= self.gate_px)]
        if len(idx) and self.link_mode == "chk":
            err = (self.wm.g(self.Z[idx], self.wm.h(self.Z[idx], zg.expand(len(idx), -1))) - zg).norm(dim=1)
            idx = idx[err < self.tau]
        elif len(idx) and self.link_mode == "oracle":
            _, ps = exec_valid(self.wm, self.pos[idx.numpy()], self.Z[idx], zg.expand(len(idx), -1),
                               np.repeat(self.goal_pos[None], len(idx), 0))
            idx = idx[torch.from_numpy(ps)]
        idx = idx.numpy()
        self.goal_links = idx
        G = self.G.tocoo()
        rows = np.r_[G.row, idx]
        cols = np.r_[G.col, np.full(len(idx), n)]
        vals = np.r_[G.data, d.numpy()[idx] + self.hop]
        Ga = csr_matrix((vals, (rows, cols)), shape=(n + 1, n + 1))
        dist, pred = dijkstra(Ga.T, directed=True, indices=n, return_predecessors=True)
        self.ctg = dist[:n]
        self.succ = pred[:n]  # next node toward the goal (n = goal)

    def act(self, z, zg):
        """policy 'act': plan_eval.Roadmap.act (pick the best one-step-linked node every step).
        policy 'anchor': if the agent is within r_reach of a node with a path, it counts as being
        on that node and steers to the node's successor along the graph edge, without re-linking.
        This avoids a deadlock in which the agent sits within tolerance of a node, the graph edge
        is not executable from its slightly-off state, and the best link is the node it is on."""
        if self.policy == "act":
            return super().act(z, zg)
        zg2 = zg[None] if zg.dim() == 1 else zg
        gi, _ = self.links(z, zg2)
        if len(gi):
            return self.wm.h(z, zg2)[0]
        d = (self.Z - z).norm(dim=1).numpy()
        ok = (d < self.r_reach) & np.isfinite(self.ctg)
        if self.gate_px is not None:
            ok &= pe._pos_dist(self.cur_pos, self.pos) <= self.gate_px
        near = np.where(ok)[0]
        if len(near):
            i = near[np.argmin(self.ctg[near] + d[near])]
            j = self.succ[i]
            return self.wm.h(z, zg2 if j == len(self.Z) else self.Z[j][None])[0]
        return super().act(z, zg)

    def plan_path(self, z):
        """The node sequence the policy would follow from state z at this moment (None if no path)."""
        nb, d = self.links(z, self.Z)
        if not len(nb):
            return None
        score = d[nb].numpy() + self.hop + self.ctg[nb.numpy()]
        if not np.isfinite(score.min()):
            return None
        path = [int(nb[int(np.argmin(score))])]
        while self.succ[path[-1]] != len(self.Z) and len(path) < 10000:
            path.append(int(self.succ[path[-1]]))
        return path


# ------------------------------------------------------------------ episodes
def run_episode(wm, rm, s, g, budget):
    zg = wm.encode(g[None])
    p = s[None].copy()
    rm.goal_pos, rm.cur_pos = g, p[0]
    c0 = wm.counters()
    rm.start_task(zg[0])
    c1 = wm.counters()
    z0 = wm.encode(p)
    gl = rm.links(z0, zg)[0]
    info = dict(direct=bool(len(gl)))
    path = None if len(gl) else rm.plan_path(z0)
    if not len(gl):
        info["has_path"] = path is not None
        if path is not None:
            n = len(rm.Z)
            ks = np.array([a * n + b for a, b in zip(path[:-1], path[1:])], dtype=np.int64)
            ev = rm.edge_valid[np.searchsorted(rm.edge_keys, ks)].tolist() if len(ks) else []
            # first hop (agent -> first node) and last hop (last node -> goal)
            fs, fsp = exec_valid(wm, p, z0, rm.Z[path[0]][None], rm.pos[path[0]][None])
            _, lp = exec_valid(wm, rm.pos[path[-1]][None], rm.Z[path[-1]][None], zg, g[None])
            info.update(path_nodes=len(path), path_edges_valid=bool(all(ev)), n_invalid_edges=int(len(ev) - sum(ev)),
                        first_hop_valid=bool(fs[0]), first_hop_valid_pos=bool(fsp[0]), last_hop_valid=bool(lp[0]),
                        path_cross_invalid=int(sum((env.room(rm.pos[a]) * env.room(rm.pos[b]) == -1) and not v
                                                   for (a, b), v in zip(zip(path[:-1], path[1:]), ev))))
    traj = [p[0].copy()]
    t, success = 0, pe._pos_dist(p[0], g) <= SUCCESS_PX
    c2 = wm.counters()
    while t < budget and not success:
        z = wm.encode(p)
        rm.cur_pos = p[0]
        a = rm.act(z, zg[0])
        p = env.step(p, (a.numpy() * env.MAXD)[None])
        traj.append(p[0].copy())
        t += 1
        success = pe._pos_dist(p[0], g) <= SUCCESS_PX
    c3 = wm.counters()
    info.update(success=bool(success), steps=t, task_fwd=c1[0] - c0[0], task_inv=c1[1] - c0[1],
                plan_fwd=(c3[0] - c2[0]) / max(t, 1), plan_inv=(c3[1] - c2[1]) / max(t, 1))
    return info, np.array(traj)


def failure_kind(e):
    if e["success"]:
        return "success"
    if e["direct"]:
        return "direct_link_failed"
    if not e["has_path"]:
        return "no_path"
    if not (e["path_edges_valid"] and e["first_hop_valid"] and e["last_hop_valid"]):
        return "invalid_edge_on_path"
    return "valid_path_but_failed"


def summarize(eps, budget):
    ok = [e["success"] and e["steps"] <= budget for e in eps]
    kinds = {}
    for e in eps:
        if e["success"]:
            k = "success" if e["steps"] <= budget else "over_budget"
        else:
            k = failure_kind(e)
        kinds[k] = kinds.get(k, 0) + 1
    planned = [e for e in eps if not e["direct"] and e.get("has_path")]
    return dict(success=float(np.mean(ok)), outcomes=kinds,
                plan_fwd=float(np.mean([e["plan_fwd"] for e in eps])),
                plan_inv=float(np.mean([e["plan_inv"] for e in eps])),
                task_fwd=float(np.mean([e["task_fwd"] for e in eps])),
                task_inv=float(np.mean([e["task_inv"] for e in eps])),
                steps=float(np.mean([e["steps"] for e in eps])),
                has_path=float(np.mean([bool(e.get("has_path")) or e["direct"] for e in eps])),
                median_path_nodes=float(np.median([e["path_nodes"] for e in planned])) if planned else float("nan"))


def calib_taus(wm, n=5000):
    """Lower percentiles of the forward-check error on real one-step transitions (same draw as calibrate)."""
    c = wm.counters()
    P, A, Q = env.sample_transitions(n, np.random.default_rng(7))
    z1, z2 = wm.encode(P), wm.encode(Q)
    cons = (wm.g(z1, wm.h(z1, z2)) - z2).norm(dim=1).numpy()
    wm.restore(c)
    return {f"q{q}": float(np.percentile(cons, q)) for q in (25, 50, 75, 95)}


def calib_reach(wm, n=20000):
    """Waypoint-reached radius: 95th percentile of the latent distance between a state and the same
    state shifted by at most 2 px (the success tolerance), same heading. No reachability labels."""
    rng = np.random.default_rng(0)
    P = env.ALL_FREE[rng.integers(len(env.ALL_FREE), size=n)]
    off = rng.integers(-2, 3, size=(n, 2))
    Q = P.copy()
    Q[:, :2] += off
    r = np.linalg.norm(off, axis=1)
    ok = env.free(Q) & (r <= SUCCESS_PX) & (r > 0)
    return float(np.percentile((wm.encode(P[ok]) - wm.encode(Q[ok])).norm(dim=1).numpy(), 95))


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="car_s0.pt")
    ap.add_argument("--nodes", type=int, default=2000)
    ap.add_argument("--dseeds", default="0,1,2")
    ap.add_argument("--variants", default="all", help="comma list, or 'all'")
    ap.add_argument("--ntasks", type=int, default=100)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(2)
    wm = WM2(os.path.join(HERE, "checkpoints", args.model))
    cal = pe.calibrate(wm, np.random.default_rng(7))
    taus = calib_taus(wm)
    r_reach = calib_reach(wm)
    print("calibration", cal, taus, "r_reach", r_reach, flush=True)
    out = os.path.join(HERE, "results", args.out or f"roadmap_traj_{args.model.replace('.pt', '')}.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    res["cal"] = cal
    res["taus"] = taus
    res["r_reach"] = r_reach
    tasks = {k: pe.make_tasks(np.random.default_rng(11), k, args.ntasks) for k in ("same", "cross")}
    budgets = {"same": [20], "cross": [40, 80]}
    for ds in [int(x) for x in args.dseeds.split(",")]:
        data = {"R": random_nodes(args.nodes, 3 + ds), "T": trajectory_nodes(args.nodes, 100 + ds)}
        res.setdefault("data", {})[f"n{args.nodes}/ds{ds}"] = traj_stats(data["T"][0])
        groups = dict(all=BASE + ANCHOR + GATED, gated=GATED)
        vlist = groups[args.variants] if args.variants in groups else args.variants.split(",")
        for v in vlist:
            key = f"n{args.nodes}/ds{ds}/{v}"
            if key in res.get("runs", {}):
                print("skip", key, flush=True)
                continue
            t0 = time.time()
            v0, _, pol = v.partition("@")
            base, _, lm = v0.partition("/")
            kind, mode = base.split("-") if "-" in base else base.split("+")
            mode = {"chk": "check", "nochk": "nochk", "oracle": "oracle", "only": "none"}[mode]
            lm = lm or "chk"
            tau = taus[lm] if lm.startswith("q") else None  # one threshold for graph edges and links
            pos, tedges = data[kind]
            rm = GRoadmap(wm, pos, tedges, cal, mode, link_mode="oracle" if lm == "oracle" else "chk", tau=tau,
                          policy="anchor" if pol.startswith("a") else "act", r_reach=r_reach,
                          gate_px=env.MAXD + SUCCESS_PX if pol.endswith("g") else None)
            entry = dict(graph=rm.stats)
            trajs = {}
            for tk in ("same", "cross"):
                eps = []
                for i, (s, g) in enumerate(tasks[tk]):
                    e, tr = run_episode(wm, rm, s, g, max(budgets[tk]))
                    eps.append(e)
                    if i < 6:
                        trajs.setdefault(tk, []).append(tr.tolist())
                for b in budgets[tk]:
                    entry[f"{tk}@{b}"] = summarize(eps, b)
                entry[f"{tk}_episodes"] = eps
            entry["trajs"] = trajs
            res.setdefault("runs", {})[key] = entry
            tmp = out + ".tmp"
            json.dump(res, open(tmp, "w"))
            os.replace(tmp, out)
            g = rm.stats
            print(f"{key:22s} same {entry['same@20']['success']:.2f}  cross@40 {entry['cross@40']['success']:.2f}"
                  f"  cross@80 {entry['cross@80']['success']:.2f} | edges {g['edges']} valid {g['edge_valid_frac']:.2f}"
                  f" crosswall {g['edges_cross_wall']} rooms_conn {g['rooms_connected']}/{g['rooms_connected_valid_only']}"
                  f" | cross outcomes {entry['cross@80']['outcomes']} ({time.time()-t0:.0f}s)", flush=True)
    print("done", flush=True)
