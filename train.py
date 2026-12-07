"""
Train the official SMWM toy models (CNNEncoder, ForwardModel, InverseModel from
petr-ivashkov/sensorimotor-world-model, toy/models.py) on the two-room world.
Loss, optimizer and hyperparameters follow the official toy/train.py:
  L = MSE(g(z_t, a/scale), z_{t+1}) + lambda * MSE(h(z_t, z_{t+1}), a/scale)
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "third_party", "smwm_toy"))
sys.path.insert(0, HERE)
from models import CNNEncoder, ForwardModel, InverseModel  # official code
import importlib
env = importlib.import_module(os.environ.get("SMWM_ENV", "env"))

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ntrain", type=int, default=50000)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--lam", type=float, default=10.0)      # official dot-world value
ap.add_argument("--out", default="model_s0.pt")
ap.add_argument("--warmup", type=int, default=0)  # epochs with inverse loss only (NOT in the official recipe)
ap.add_argument("--snap", default="", help="comma list of epochs at which to also keep a copy, e.g. 5,10,15")
args = ap.parse_args()
snaps = {int(e) for e in args.snap.split(",") if e}

torch.set_num_threads(2)
torch.manual_seed(args.seed)
rng = np.random.default_rng(1000 + args.seed)
P, A, Q = env.sample_transitions(args.ntrain, rng)
blocked = env.blocked_fraction(P, A, Q) if hasattr(env, "blocked_fraction") else (np.abs(Q - P - A).sum(1) > 0).mean()
print(f"train transitions {args.ntrain}, blocked fraction {blocked:.3f}", flush=True)

enc = CNNEncoder(latent_dim=64, image_size=env.S)
fwd = ForwardModel(latent_dim=64, action_dim=2, hidden_dim=256)
inv = InverseModel(latent_dim=64, action_dim=2, hidden_dim=256)
opt = torch.optim.Adam([p for m in (enc, fwd, inv) for p in m.parameters()], lr=5e-4)
scale = float(env.MAXD)
bs = 256
t0 = time.time()
for ep in range(1, args.epochs + 1):
    perm = rng.permutation(args.ntrain)
    tf = ti = 0.0
    nb = 0
    for i in range(0, args.ntrain - bs + 1, bs):
        idx = perm[i:i + bs]
        o1 = torch.from_numpy(env.render(P[idx]))
        o2 = torch.from_numpy(env.render(Q[idx]))
        a = torch.from_numpy(A[idx]) / scale
        z = enc(torch.cat([o1, o2]))
        z1, z2 = z.chunk(2)
        lf = F.mse_loss(fwd(z1, a), z2)
        li = F.mse_loss(inv(z1, z2), a)
        loss = li if ep <= args.warmup else lf + args.lam * li
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tf += lf.item(); ti += li.item(); nb += 1
    print(f"epoch {ep}/{args.epochs} fwd {tf/nb:.6f} inv {ti/nb:.5f} ({time.time()-t0:.0f}s)", flush=True)
    ckpt = {"encoder": enc.state_dict(), "forward": fwd.state_dict(), "inverse": inv.state_dict(),
            "epoch": ep, "seed": args.seed}
    torch.save(ckpt, os.path.join(HERE, "checkpoints", args.out))
    if ep in snaps:  # intermediate copy, e.g. car_s1.pt -> car_s1_ep5.pt
        torch.save(ckpt, os.path.join(HERE, "checkpoints", args.out.replace(".pt", f"_ep{ep}.pt")))
print("done", flush=True)
