"""Experiment 9, arm W: write a copy of a checkpoint whose latent metric is whitened.

No retraining. The latent covariance is estimated from 20,000 states drawn exactly like the
training data (env.sample_transitions, fixed seed 5; no labels). With eigen-decomposition
Sigma = U diag(lam) U^T, the eigenvalues are floored at eps * max(lam) (shrinkage, so that
near-empty directions are not blown up) and

    W = U diag(lam')^(-1/2) U^T,      zw = (z - mu) W^T.

plan_eval.WM applies W to every encoding and maps back to the model's own coordinates inside g
and h, so all planners, calibrations (d_max, tau, r_reach) and diagnostics run unchanged in the
whitened space.

Usage:  SMWM_ENV=env_car_allo python make_whiten.py car_allo_s0.pt 1e-2 car_allo_s0_w.pt
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan_eval as pe

env = pe.env
N_COV, SEED_COV = 20000, 5


def whitening(model, eps):
    ck = torch.load(os.path.join(HERE, "checkpoints", model), map_location="cpu")
    assert "whiten" not in ck
    wm = pe.WM(os.path.join(HERE, "checkpoints", model))
    P, _, _ = env.sample_transitions(N_COV, np.random.default_rng(SEED_COV))
    Z = wm.encode(P).double()
    mu = Z.mean(0)
    C = torch.cov((Z - mu).T)
    lam, U = torch.linalg.eigh(C)
    lam_f = torch.clamp(lam, min=eps * lam.max())
    W = U @ torch.diag(lam_f.rsqrt()) @ U.T
    Winv = U @ torch.diag(lam_f.sqrt()) @ U.T
    info = dict(eps=float(eps), n_floored=int((lam < eps * lam.max()).sum()),
                lam_max=float(lam.max()), lam_min=float(lam.min()))
    return ck, dict(mu=mu.float(), W=W.float(), Winv=Winv.float(), **info)


if __name__ == "__main__":
    model, eps, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    ck, w = whitening(model, eps)
    ck["whiten"] = w
    ck["whiten_source"] = model
    torch.save(ck, os.path.join(HERE, "checkpoints", out))
    print(out, {k: v for k, v in w.items() if not torch.is_tensor(v)}, flush=True)
