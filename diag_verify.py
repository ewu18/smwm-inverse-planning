"""Which label-free signal tells a traversed graph edge from a false one? (design diagnostic)

Builds the label-free graph (T+chk/q50, 2,000 trajectory nodes) on a held-out roadmap-data seed (9; the
planning evaluations use seeds 0-2), executes every wall-crossing edge and a random sample of the other
edges once from the source node's state (action a = h(z_i, z_j)), and records candidate checks:
  arrive    : |z' - z_j| < r_reach                    (the check used by V3 in experiment 5)
  near_src  : |z_i - z_j| < r_reach                   (the edge is too short in latent space to verify at all)
  inv_err   : |h(z_i, z') - a| / |a|_scale            (did the step do what was commanded? inverse model)
  fwd_err   : |g(z_i, a) - z'|                        (did the outcome match the forward prediction?)
  pix       : mean |o' - o|                           (did the observation change at all?)
Truth (diagnostic only): the step lands on node j (position and heading within 2 px / same heading).
Per check: how many truly invalid edges it accepts, and how many truly valid ones it rejects, at
thresholds calibrated without labels on 5,000 random real transitions (95th and 50th percentiles).

Usage:  SMWM_ENV=env_car_allo python diag_verify.py car_allo_s0.pt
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


def main(model, ds=9, nsample=6000):
    torch.set_num_threads(2)
    wm = rt.WM2(os.path.join(HERE, "checkpoints", model))
    cal = pe.calibrate(wm, np.random.default_rng(7))
    tau, r_reach = rt.calib_taus(wm)["q50"], rt.calib_reach(wm)
    pos, tedges = rt.trajectory_nodes(2000, 100 + ds)
    rm = rt.GRoadmap(wm, pos, tedges, cal, "check", link_mode="chk", tau=tau, policy="anchor", r_reach=r_reach)
    rooms = env.room(pos)
    cross = np.where(rooms[rm.I] * rooms[rm.J] == -1)[0]
    rng = np.random.default_rng(0)
    other = rng.choice(np.setdiff1d(np.arange(len(rm.I)), cross), min(nsample, len(rm.I) - len(cross)), replace=False)
    sel = np.r_[cross, other]
    I, J = rm.I[sel], rm.J[sel]
    with torch.no_grad():
        zi, zj = rm.Z[I], rm.Z[J]
        a = wm.h(zi, zj)
        p2 = env.step(pos[I], a.numpy() * env.MAXD)
        z2 = wm.encode(p2)
        o1, o2 = torch.from_numpy(env.render(pos[I])), torch.from_numpy(env.render(p2))
        feats = dict(arrive=(z2 - zj).norm(dim=1), near_src=(zi - zj).norm(dim=1), inv_err=(wm.h(zi, z2) - a).norm(dim=1),
                     fwd_err=(wm.g(zi, a) - z2).norm(dim=1), pix=(o2 - o1).abs().flatten(1).mean(1))
        # label-free calibration on real random transitions
        P, A, Q = env.sample_transitions(5000, np.random.default_rng(13))
        zp, zq = wm.encode(P), wm.encode(Q)
        At = torch.from_numpy(A.astype(np.float32)) / env.MAXD
        ref = dict(inv_err=(wm.h(zp, zq) - At).norm(dim=1), fwd_err=(wm.g(zp, At) - zq).norm(dim=1),
                   pix=(torch.from_numpy(env.render(Q)) - torch.from_numpy(env.render(P))).abs().flatten(1).mean(1))
    valid = pe._state_err(p2, pos[J]) <= rt.SUCCESS_PX
    iscross = np.r_[np.ones(len(cross), bool), np.zeros(len(other), bool)]
    out = dict(model=model, n_cross=int(len(cross)), n_other=int(len(other)), r_reach=r_reach,
               cross_valid=float(valid[iscross].mean()) if len(cross) else None,
               other_valid=float(valid[~iscross].mean()))
    # accept rule per check: arrive / near_src accept when small; inv_err / fwd_err accept when <= threshold;
    # pix accepts (the step "happened") when the observation changed at least as much as the threshold.
    rules = {"arrive (V3)": feats["arrive"].numpy() < r_reach,
             "edge shorter than r_reach": feats["near_src"].numpy() < r_reach}
    for q in (95, 50):
        for k in ("inv_err", "fwd_err"):
            rules[f"{k} <= q{q}"] = feats[k].numpy() <= float(np.percentile(ref[k].numpy(), q))
        rules[f"pix >= q{100 - q}"] = feats["pix"].numpy() >= float(np.percentile(ref["pix"].numpy(), 100 - q))
    for name, acc in rules.items():
        out[name] = dict(
            accepts_invalid_cross=float(acc[iscross & ~valid].mean()) if (iscross & ~valid).any() else None,
            accepts_invalid_other=float(acc[~iscross & ~valid].mean()) if (~iscross & ~valid).any() else None,
            rejects_valid=float((~acc[valid]).mean()) if valid.any() else None)
    path = os.path.join(HERE, "results", "diag_verify.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    res[model] = out
    json.dump(res, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
