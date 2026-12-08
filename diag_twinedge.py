"""Would the label-free roadmap link a state to its other-room twin?

For every state p whose twin (same y and heading, 33 px to the side, in the other room) is free:
  inside   : |z(p) - z(twin)| < d_max                (the pair is a roadmap candidate)
  accepted : inside AND |g(z, h(z, z_twin)) - z_twin| < tau_q50
             (the pair passes the forward check with the median threshold, as in T+chk/q50)
twin_accept = fraction of all twin pairs that are accepted, i.e. would become a false wall-crossing
edge if both states were roadmap nodes. For reference, true_accept = the same test on 5,000 fresh real
one-step transitions (how many true edges the same graph rule keeps). d_max and tau_q50 are calibrated
exactly as in plan_eval.calibrate / roadmap_traj.calib_taus (no labels).

Usage:  SMWM_ENV=env python diag_twinedge.py model_s0.pt
        SMWM_ENV=env_car python diag_twinedge.py car_s0.pt
Results are merged into results/diag_twinedge.json under the model name.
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
SHIFT = 33


def accept(wm, z1, z2, d_max, tau):
    d = (z1 - z2).norm(dim=1)
    err = torch.cat([(wm.g(z1[k:k + 8192], wm.h(z1[k:k + 8192], z2[k:k + 8192])) - z2[k:k + 8192]).norm(dim=1)
                     for k in range(0, len(z1), 8192)])
    inside = d < d_max
    return inside, inside & (err < tau)


def main(model):
    torch.set_num_threads(2)
    wm = rt.WM2(os.path.join(HERE, "checkpoints", model))
    cal = pe.calibrate(wm, np.random.default_rng(7))
    tau = rt.calib_taus(wm)["q50"]
    F = env.ALL_FREE
    rooms = env.room(F)
    index = {tuple(p): i for i, p in enumerate(F.tolist())}
    I, J = [], []
    for i in np.where(rooms != 0)[0]:
        tw = F[i].copy()
        tw[0] += SHIFT if rooms[i] < 0 else -SHIFT
        j = index.get(tuple(tw.tolist()))
        if j is not None and rooms[j] == -rooms[i]:
            I.append(i); J.append(j)
    I, J = np.array(I), np.array(J)
    with torch.no_grad():
        Z = torch.cat([wm.encode(F[k:k + 4096]) for k in range(0, len(F), 4096)])
        ins, acc = accept(wm, Z[I], Z[J], cal["d_max"], tau)
        P, A, Q = env.sample_transitions(5000, np.random.default_rng(13))
        tins, tacc = accept(wm, wm.encode(P), wm.encode(Q), cal["d_max"], tau)
    out = dict(n_twin_pairs=int(len(I)), twin_inside=float(ins.float().mean()), twin_accept=float(acc.float().mean()),
               true_inside=float(tins.float().mean()), true_accept=float(tacc.float().mean()),
               d_max=float(cal["d_max"]), tau_q50=float(tau))
    path = os.path.join(HERE, "results", "diag_twinedge.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    res[model] = out
    json.dump(res, open(path, "w"), indent=1)
    print(model, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
