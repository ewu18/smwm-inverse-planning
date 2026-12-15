"""Why are there invalid edges inside a room? (exploratory; plan in results/diag_inroom_plan.md)

For the label-free roadmap T+chk/q50@a of roadmap_traj.py (2,000 trajectory nodes, roadmap-data seeds 0-2) every
kept edge that is invalid (executing h(z_i, z_j) from node i misses node j) and does not cross the wall is classified
with the oracle action a* = pos_j - pos_i of the allocentric car:
  R: a* reaches j (position within 2 px and the same heading)  -> one step apart, the inverse model missed
  H: a* reaches j's position but not its heading               -> not one step apart (heading)
  F: a* does not reach j's position                            -> not one step apart (position)
At path level, the path planned at the start of each of the 100 behind-the-wall tasks (as run_episode records it)
is checked the same way. Ground truth is used only for this diagnosis.

Usage:  SMWM_ENV=env_car_allo python diag_inroom.py car_allo_b11_s0.pt [more.pt ...]
Results are merged into results/diag_inroom.json under the model name.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import roadmap_traj as rt

pe, env = rt.pe, rt.env
assert hasattr(env, "heading_of"), "diag_inroom.py is for the allocentric car (SMWM_ENV=env_car_allo)"


def classify(pos_i, pos_j):
    """Oracle class of pairs that the inverse model fails on: 'R', 'H' or 'F' per pair."""
    land = env.step(pos_i, (pos_j[:, :2] - pos_i[:, :2]).astype(np.float64))
    pos_ok = pe._pos_dist(land, pos_j) <= rt.SUCCESS_PX
    strict_ok = pe._state_err(land, pos_j) <= rt.SUCCESS_PX
    return np.where(strict_ok, "R", np.where(pos_ok, "H", "F")), strict_ok


def poscls(wm, rm, pos, I, J):
    """Position classes of strictly invalid edges: Hd (inverse reaches the position), Rp (inverse misses a position
    the oracle action reaches), Fp (the oracle action does not reach it)."""
    if not len(I):
        return np.zeros(0, "<U2")
    _, hpos = rt.exec_valid(wm, pos[I], rm.Z[I], rm.Z[J], pos[J])
    land = env.step(pos[I], (pos[J][:, :2] - pos[I][:, :2]).astype(np.float64))
    opos = pe._pos_dist(land, pos[J]) <= rt.SUCCESS_PX
    return np.where(hpos, "Hd", np.where(opos, "Rp", "Fp"))


def summary(tasks):
    """Outcome attribution over the stored episodes (see the plan's addendum)."""
    planned = [t for t in tasks if not t["direct"] and t["has_path"]]
    pos_bad = [t for t in planned if t["Rp"] + t["Fp"] > 0]
    pos_ok = [t for t in planned if t["Rp"] + t["Fp"] == 0]
    fail = [t for t in planned if not t["success"]]
    rate = lambda xs: round(float(np.mean([t["success"] for t in xs])), 3) if xs else None
    return dict(planned=len(planned), success_with_Rp_or_Fp=rate(pos_bad), n_with_Rp_or_Fp=len(pos_bad),
                success_without=rate(pos_ok), n_without=len(pos_ok), failed_planned=len(fail),
                fail_a_cross=sum(t["cross_invalid"] > 0 for t in fail),
                fail_b_inroom_pos=sum(t["cross_invalid"] == 0 and t["Rp"] + t["Fp"] > 0 for t in fail),
                fail_b_Rp=sum(t["cross_invalid"] == 0 and t["Rp"] > 0 for t in fail),
                fail_b_Fp=sum(t["cross_invalid"] == 0 and t["Fp"] > 0 for t in fail),
                fail_c_heading_only=sum(t["cross_invalid"] == 0 and t["Rp"] + t["Fp"] == 0 and not t["strict_valid"] for t in fail),
                fail_d_strict_valid=sum(t["strict_valid"] for t in fail),
                no_path=sum((not t["direct"]) and (not t["has_path"]) for t in tasks), direct=sum(t["direct"] for t in tasks))


def main(model):
    torch.set_num_threads(2)
    wm = rt.WM2(os.path.join(HERE, "checkpoints", model))
    cal = pe.calibrate(wm, np.random.default_rng(7))
    tau = rt.calib_taus(wm)["q50"]
    r_reach = rt.calib_reach(wm)
    tasks = pe.make_tasks(np.random.default_rng(11), "cross", 100)
    out = dict(graphs=[], paths=dict(planned=0, any_invalid_inroom=0, only_inroom_invalid=0, R=0, H=0, F=0,
                                     edges_R=0, edges_H=0, edges_F=0), tasks=[])
    for ds in range(3):
        pos, tedges = rt.trajectory_nodes(2000, 100 + ds)
        rm = rt.GRoadmap(wm, pos, tedges, cal, "check", link_mode="chk", tau=tau, policy="anchor", r_reach=r_reach)
        rooms = env.room(pos)
        cross = rooms[rm.I] * rooms[rm.J] == -1
        bad = ~rm.edge_valid & ~cross
        cls, _ = classify(pos[rm.I[bad]], pos[rm.J[bad]])
        _, reach = classify(pos[rm.I], pos[rm.J])
        door = (rooms[rm.I[bad]] == 0) | (rooms[rm.J[bad]] == 0)
        pcls = poscls(wm, rm, pos, rm.I[bad], rm.J[bad])
        dist = pe._pos_dist(pos[rm.I[bad]], pos[rm.J[bad]])
        g = dict(ds=ds, edges=int(len(rm.I)), edges_invalid=int((~rm.edge_valid).sum()), edges_cross_wall=int(cross.sum()),
                 inroom_invalid=int(bad.sum()), R=int((cls == "R").sum()), H=int((cls == "H").sum()), F=int((cls == "F").sum()),
                 inroom_invalid_touching_door=int(door.sum()),
                 Hd=int((pcls == "Hd").sum()), Rp=int((pcls == "Rp").sum()), Fp=int((pcls == "Fp").sum()),
                 inroom_invalid_true_dist_median=float(np.median(dist)) if len(dist) else None,
                 reachable_edges=int(reach.sum()),
                 inverse_fail_on_reachable=float((~rm.edge_valid[reach]).mean()) if reach.sum() else None)
        # cross-check against the stored roadmap_traj statistics
        st = json.load(open(os.path.join(HERE, "results", f"roadmap_traj_{model[:-3]}.json")))["runs"]
        ref = st[f"n2000/ds{ds}/T+chk/q50@a"]["graph"]
        g["matches_roadmap_traj"] = bool(ref["edges"] == g["edges"] and ref["edges_invalid"] == g["edges_invalid"]
                                         and ref["edges_cross_wall"] == g["edges_cross_wall"])
        out["graphs"].append(g)
        n = len(rm.Z)
        eps = st[f"n2000/ds{ds}/T+chk/q50@a"]["cross_episodes"]
        for ti, (s, gpos) in enumerate(tasks):
            rec = dict(ds=ds, task=ti, success=bool(eps[ti]["success"]), direct=bool(eps[ti]["direct"]),
                       has_path=bool(eps[ti].get("has_path", False)), strict_valid=bool(eps[ti].get("path_edges_valid", False)
                       and eps[ti].get("first_hop_valid", False) and eps[ti].get("last_hop_valid", False)),
                       cross_invalid=int(eps[ti].get("path_cross_invalid", 0)), Hd=0, Rp=0, Fp=0)
            out["tasks"].append(rec)
            zg = wm.encode(gpos[None])
            rm.goal_pos, rm.cur_pos = gpos, s
            rm.start_task(zg[0])
            z0 = wm.encode(s[None])
            if len(rm.links(z0, zg)[0]):
                continue
            path = rm.plan_path(z0)
            if path is None:
                continue
            out["paths"]["planned"] += 1
            a, b = np.array(path[:-1], int), np.array(path[1:], int)
            if not len(a):
                continue
            ev = rm.edge_valid[np.searchsorted(rm.edge_keys, a * n + b)]
            cr = rooms[a] * rooms[b] == -1
            ir = ~ev & ~cr
            if ir.any():
                pc = poscls(wm, rm, pos, a[ir], b[ir])
                for k in ("Hd", "Rp", "Fp"):
                    rec[k] = int((pc == k).sum())
                out["paths"]["any_invalid_inroom"] += 1
                out["paths"]["only_inroom_invalid"] += int(not (~ev & cr).any())
                c, _ = classify(pos[a[ir]], pos[b[ir]])
                for k in "RHF":
                    out["paths"][k] += int((c == k).any())
                    out["paths"]["edges_" + k] += int((c == k).sum())
    out["summary"] = summary(out["tasks"])
    path = os.path.join(HERE, "results", "diag_inroom.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    res[model] = out
    json.dump(res, open(path, "w"), indent=1)
    gs = out["graphs"]
    print(model, "graphs match roadmap_traj:", all(x["matches_roadmap_traj"] for x in gs),
          "| in-room invalid R/H/F:", [(x["R"], x["H"], x["F"]) for x in gs],
          "| inverse fails on reachable:", [round(x["inverse_fail_on_reachable"], 3) for x in gs],
          "| Hd/Rp/Fp:", [(x["Hd"], x["Rp"], x["Fp"]) for x in gs],
          "| summary:", json.dumps(out["summary"]), flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        main(m)


def bottleneck(model, ds, beta=0.0):
    """Post hoc (exploratory): which position-invalid in-room edges lie on the failed planned paths of one graph,
    how many distinct ones, where they are, and how far the inverse model's action misses."""
    torch.set_num_threads(2)
    wm = rt.WM2(os.path.join(HERE, "checkpoints", model))
    cal = pe.calibrate(wm, np.random.default_rng(7))
    tau = rt.calib_taus(wm)["q50"]
    r_reach = rt.calib_reach(wm)
    tasks = pe.make_tasks(np.random.default_rng(11), "cross", 100)
    pos, tedges = rt.trajectory_nodes(2000, 100 + ds)
    if beta:  # experiment 16: the same graph with error-weighted edge costs; outcomes from roadmap_guard.py
        import roadmap_guard
        rm = roadmap_guard.GuardRoadmap(wm, pos, tedges, cal, "check", link_mode="chk", tau=tau, policy="anchor",
                                        r_reach=r_reach, beta=beta)
        ok = json.load(open(os.path.join(HERE, "results", f"roadmap_guard_{model[:-3]}.json")))[f"ds{ds}/beta{beta:g}"]["cross_success"]
        eps = [dict(success=x) for x in ok]
    else:
        rm = rt.GRoadmap(wm, pos, tedges, cal, "check", link_mode="chk", tau=tau, policy="anchor", r_reach=r_reach)
        eps = json.load(open(os.path.join(HERE, "results", f"roadmap_traj_{model[:-3]}.json")))["runs"][f"n2000/ds{ds}/T+chk/q50@a"]["cross_episodes"]
    rooms, n, count = env.room(pos), len(rm.Z), {}
    for ti, (s, gpos) in enumerate(tasks):
        if eps[ti]["success"]:
            continue
        zg = wm.encode(gpos[None])
        rm.goal_pos, rm.cur_pos = gpos, s
        rm.start_task(zg[0])
        z0 = wm.encode(s[None])
        if len(rm.links(z0, zg)[0]):
            continue
        path = rm.plan_path(z0)
        if path is None or len(path) < 2:
            continue
        a, b = np.array(path[:-1], int), np.array(path[1:], int)
        ev = rm.edge_valid[np.searchsorted(rm.edge_keys, a * n + b)]
        ir = ~ev & (rooms[a] * rooms[b] != -1)
        if ir.any():
            pc = poscls(wm, rm, pos, a[ir], b[ir])
            for i, j, c in zip(a[ir], b[ir], pc):
                if c != "Hd":
                    count[(int(i), int(j))] = count.get((int(i), int(j)), 0) + 1
    rows = []
    for (i, j), k in sorted(count.items(), key=lambda x: -x[1])[:5]:
        land = env.step(pos[[i]], (wm.h(rm.Z[[i]], rm.Z[[j]]).numpy() * env.MAXD))
        rows.append(dict(edge=[i, j], failed_paths=k, pos_i=pos[i].tolist(), pos_j=pos[j].tolist(),
                         true_dist=round(float(pe._pos_dist(pos[[i]], pos[[j]])[0]), 1),
                         inverse_miss_px=round(float(pe._pos_dist(land, pos[[j]])[0]), 1),
                         rooms=[int(rooms[i]), int(rooms[j])]))
    print(model, "ds", ds, f"beta {beta:g}", "distinct position-invalid in-room edges on failed paths:", len(count), flush=True)
    for r in rows:
        print("  ", json.dumps(r), flush=True)
