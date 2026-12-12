"""Latent spread and forward-check statistics of a checkpoint (experiment 11 smoke tests; collapse check).

For 2,000 states drawn like the training data (data seed 9, held out) prints: total latent variance, mean
pairwise latent distance, fraction of latent entries with |z| > 0.99 (tanh saturation), and for 2,000 fresh
one-step transitions the mean check error e_pos = ||g(z, clamp(h(z, z'))) - z'||^2, and on random pairs
(cyclic shift) the median of e_neg / mean e_pos and the fraction of random pairs with e_neg < kappa * mean e_pos.
Usage: SMWM_ENV=env_car_allo python diag_spread.py car_allo_s0.pt [more.pt ...]
"""
import importlib
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "third_party", "smwm_toy"))
sys.path.insert(0, HERE)
from models import CNNEncoder, ForwardModel, InverseModel  # official code
env = importlib.import_module(os.environ.get("SMWM_ENV", "env"))
torch.set_num_threads(2)
KAPPA = 10.0


def load(name):
    ck = torch.load(os.path.join(HERE, "checkpoints", name), map_location="cpu")
    enc = CNNEncoder(latent_dim=64, image_size=env.S); enc.load_state_dict(ck["encoder"]); enc.eval()
    fwd = ForwardModel(latent_dim=64, action_dim=2, hidden_dim=256); fwd.load_state_dict(ck["forward"]); fwd.eval()
    inv = InverseModel(latent_dim=64, action_dim=2, hidden_dim=256); inv.load_state_dict(ck["inverse"]); inv.eval()
    return enc, fwd, inv


@torch.no_grad()
def encode(enc, X):
    return torch.cat([enc(torch.from_numpy(env.render(X[i:i + 500]))) for i in range(0, len(X), 500)])


if __name__ == "__main__":
    rng = np.random.default_rng(9)
    P, A, Q = env.sample_transitions(2000, rng)
    print("model | total var | mean pair dist | sat>0.99 | mean e_pos | median e_neg/mean e_pos | frac e_neg < kappa*mean e_pos")
    for name in sys.argv[1:]:
        enc, fwd, inv = load(name)
        z1, z2 = encode(enc, P), encode(enc, Q)
        var = z1.var(0).sum().item()
        d = torch.cdist(z1[:1000], z1[1000:]).mean().item()
        sat = (z1.abs() > 0.99).float().mean().item()
        with torch.no_grad():
            ep = (fwd(z1, inv(z1, z2).clamp(-1, 1)) - z2).pow(2).sum(1)
            zn = torch.roll(z2, 1, 0)
            en = (fwd(z1, inv(z1, zn).clamp(-1, 1)) - zn).pow(2).sum(1)
        r = en / ep.mean()
        print(f"{name} | {var:.3g} | {d:.3g} | {sat:.2f} | {ep.mean().item():.3g} | {r.median().item():.3g} | {(r < KAPPA).float().mean().item():.3f}")
