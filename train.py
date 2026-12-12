"""
Train the official SMWM toy models (CNNEncoder, ForwardModel, InverseModel from
petr-ivashkov/sensorimotor-world-model, toy/models.py) on the two-room world.
Loss, optimizer and hyperparameters follow the official toy/train.py:
  L = MSE(g(z_t, a/scale), z_{t+1}) + lambda * MSE(h(z_t, z_{t+1}), a/scale)

Optional (not in the official recipe):
  --traj K    train on random-action trajectories of K steps (ntrain // K of them, so the
              number of one-step transitions is unchanged); a batch holds whole trajectories.
  --ms_until E  apply the multi-step loss only in epochs 1..E (the head keeps being evaluated, not trained)
  --lam_ms L  add a multi-step inverse loss (as in AC-State, Lamb et al. 2022):
              L * MSE(h_ms(z_t, z_{t+k}, k/K), a_t/scale), k ~ U{2..K}, t ~ U{0..K-k},
              K pairs per trajectory. h_ms is a separate head; planners keep using h.
  --lam_neg L  add a check-negative loss (experiment 9, arm R; i.i.d. data only):
              L * mean relu(log kappa + log sg(mean e_pos) - log e_neg), where
              e = ||g(z, clamp(h(z, z'))) - z'||^2 is the planner's forward check (squared), e_pos on the
              batch's real transitions and e_neg on random pairs (z_i, z'_j), j != i (cyclic shift of z').
  --lam_pos L  add L * mean e_pos with the same e as above, as a plain (not logarithmic) term
              (experiment 11: a non-collapsing form of the real-transition half; i.i.d. data only).
  --lam_fwd_sum L  add L * mean ||g(z, a) - z'||^2 with the TRUE action a, summed over latent dimensions
              (experiment 12: same units as --lam_pos, but without the inverse model; i.i.d. data only).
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
ap.add_argument("--traj", type=int, default=0, help="trajectory length K (0 = i.i.d. one-step transitions)")
ap.add_argument("--lam_ms", type=float, default=0.0, help="weight of the multi-step inverse loss (needs --traj)")
ap.add_argument("--ms_until", type=int, default=0, help="apply the multi-step loss only up to this epoch (0 = always)")
ap.add_argument("--lam_neg", type=float, default=0.0, help="weight of the check-negative loss (i.i.d. data only)")
ap.add_argument("--kappa", type=float, default=10.0, help="required ratio e_neg / mean e_pos for the check-negative loss")
ap.add_argument("--neg_detach_pos", type=int, default=0,
                help="1 = stop the gradient through mean e_pos (the pre-registered form; it collapses, see README)")
ap.add_argument("--lam_pos", type=float, default=0.0,
                help="weight of the plain real-transition check error mean e_pos (experiment 11)")
ap.add_argument("--lam_fwd_sum", type=float, default=0.0,
                help="weight of the summed forward error with true actions (experiment 12)")
ap.add_argument("--neg_detach_neg", type=int, default=0,
                help="1 = stop the gradient through e_neg (experiment 10, arm P: only the real-transition half acts)")
args = ap.parse_args()
snaps = {int(e) for e in args.snap.split(",") if e}

torch.set_num_threads(2)
torch.manual_seed(args.seed)
rng = np.random.default_rng(1000 + args.seed)
K = args.traj
assert args.lam_ms == 0 or K >= 2, "--lam_ms needs --traj >= 2"
assert args.lam_neg == 0 or K == 0, "--lam_neg is implemented for i.i.d. data only"
assert args.lam_pos == 0 or K == 0, "--lam_pos is implemented for i.i.d. data only"
assert args.lam_fwd_sum == 0 or K == 0, "--lam_fwd_sum is implemented for i.i.d. data only"
rng_neg = np.random.default_rng(3000 + args.seed)  # separate stream: batch order matches --lam_neg 0
if K == 0:
    P, A, Q = env.sample_transitions(args.ntrain, rng)
else:  # trajectories: X[i, t] state, U[i, t] action taken at X[i, t]
    ntraj = args.ntrain // K
    X = np.zeros((ntraj, K + 1, env.ALL_FREE.shape[1]), int)
    U = np.zeros((ntraj, K, 2), np.float32)
    X[:, 0] = env.ALL_FREE[rng.integers(0, len(env.ALL_FREE), ntraj)]
    for t in range(K):
        U[:, t] = env.sample_actions(ntraj, rng)
        X[:, t + 1] = env.step(X[:, t], U[:, t])
    P, A, Q = X[:, :-1].reshape(-1, X.shape[2]), U.reshape(-1, 2), X[:, 1:].reshape(-1, X.shape[2])
    rng_ms = np.random.default_rng(2000 + args.seed)  # separate stream: batch order matches --lam_ms 0
blocked = env.blocked_fraction(P, A, Q) if hasattr(env, "blocked_fraction") else (np.abs(Q - P - A).sum(1) > 0).mean()
print(f"train transitions {len(P)} (traj K={K}), blocked fraction {blocked:.3f}", flush=True)

enc = CNNEncoder(latent_dim=64, image_size=env.S)
fwd = ForwardModel(latent_dim=64, action_dim=2, hidden_dim=256)
inv = InverseModel(latent_dim=64, action_dim=2, hidden_dim=256)
mods = [enc, fwd, inv]
if args.lam_ms > 0:  # same MLP as InverseModel, plus k/K as an extra input
    inv_ms = torch.nn.Sequential(torch.nn.Linear(2 * 64 + 1, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256),
                                 torch.nn.ReLU(), torch.nn.Linear(256, 2))
    mods.append(inv_ms)
opt = torch.optim.Adam([p for m in mods for p in m.parameters()], lr=5e-4)
scale = float(env.MAXD)
bs = 256
t0 = time.time()
for ep in range(1, args.epochs + 1):
    if K:
        tf = ti = tm = 0.0
        nb = 0
        tb = bs // K  # trajectories per batch (256 one-step transitions when K = 8)
        tperm = rng.permutation(len(X))
        for i in range(0, len(X) - tb + 1, tb):
            idx = tperm[i:i + tb]
            z = enc(torch.from_numpy(env.render(X[idx].reshape(-1, X.shape[2])))).view(tb, K + 1, -1)
            a = torch.from_numpy(U[idx]) / scale
            lf = F.mse_loss(fwd(z[:, :-1].reshape(-1, 64), a.reshape(-1, 2)), z[:, 1:].reshape(-1, 64))
            li = F.mse_loss(inv(z[:, :-1].reshape(-1, 64), z[:, 1:].reshape(-1, 64)), a.reshape(-1, 2))
            loss = lf + args.lam * li
            if args.lam_ms > 0:
                # draw (k, t) every step even after --ms_until, so the random stream does not depend on it
                kk = rng_ms.integers(2, K + 1, (tb, K))
                tt = (rng_ms.random((tb, K)) * (K - kk + 1)).astype(int)
                row = np.repeat(np.arange(tb), K)
                z0, zk = z[row, tt.ravel()], z[row, (tt + kk).ravel()]
                kin = torch.from_numpy((kk.ravel() / K).astype(np.float32))[:, None]
                lm = F.mse_loss(inv_ms(torch.cat([z0, zk, kin], 1)), a[row, tt.ravel()])
                if not args.ms_until or ep <= args.ms_until:
                    loss = loss + args.lam_ms * lm
                tm += lm.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tf += lf.item(); ti += li.item(); nb += 1
        print(f"epoch {ep}/{args.epochs} fwd {tf/nb:.6f} inv {ti/nb:.5f} ms {tm/nb:.5f} ({time.time()-t0:.0f}s)", flush=True)
        ckpt = {"encoder": enc.state_dict(), "forward": fwd.state_dict(), "inverse": inv.state_dict(),
                "epoch": ep, "seed": args.seed, "traj": K, "lam_ms": args.lam_ms, "ms_until": args.ms_until}
        if args.lam_ms > 0:
            ckpt["inverse_ms"] = inv_ms.state_dict()
        torch.save(ckpt, os.path.join(HERE, "checkpoints", args.out))
        if ep in snaps:
            torch.save(ckpt, os.path.join(HERE, "checkpoints", args.out.replace(".pt", f"_ep{ep}.pt")))
        continue
    perm = rng.permutation(args.ntrain)
    tf = ti = tn = tp = tw = 0.0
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
        if args.lam_neg > 0:
            # Check-negative loss (experiment 9, arm R): the planner's forward check
            # e = ||g(z, clamp(h(z, z'))) - z'||^2 should be at least kappa times larger on a random
            # pair (z_i, z'_j), j != i, than on average over the real transitions of the batch.
            zn = torch.roll(z2, shifts=int(rng_neg.integers(1, len(z2))), dims=0)
            e_pos = (fwd(z1, inv(z1, z2).clamp(-1, 1)) - z2).pow(2).sum(1)
            e_neg = (fwd(z1, inv(z1, zn).clamp(-1, 1)) - zn).pow(2).sum(1)
            ep_mean = e_pos.mean().detach() if args.neg_detach_pos else e_pos.mean()
            en = e_neg.detach() if args.neg_detach_neg else e_neg
            ln = F.relu(np.log(args.kappa) + torch.log(ep_mean + 1e-12) - torch.log(en + 1e-12)).mean()
            loss = loss + args.lam_neg * ln
            tn += ln.item()
        if args.lam_pos > 0:
            # Plain real-transition check error (experiment 11); no log, so its gradient does not grow as it shrinks.
            e_pos2 = (fwd(z1, inv(z1, z2).clamp(-1, 1)) - z2).pow(2).sum(1)
            lp = e_pos2.mean()
            loss = loss + args.lam_pos * lp
            tp += lp.item()
        if args.lam_fwd_sum > 0:
            # Summed forward error with the true action (experiment 12): the --lam_pos term without the inverse model.
            lw = (fwd(z1, a) - z2).pow(2).sum(1).mean()
            loss = loss + args.lam_fwd_sum * lw
            tw += lw.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tf += lf.item(); ti += li.item(); nb += 1
    neg = f" neg {tn/nb:.5f}" if args.lam_neg > 0 else ""
    neg += f" pos {tp/nb:.6f}" if args.lam_pos > 0 else ""
    neg += f" fsum {tw/nb:.6f}" if args.lam_fwd_sum > 0 else ""
    print(f"epoch {ep}/{args.epochs} fwd {tf/nb:.6f} inv {ti/nb:.5f}{neg} ({time.time()-t0:.0f}s)", flush=True)
    ckpt = {"encoder": enc.state_dict(), "forward": fwd.state_dict(), "inverse": inv.state_dict(),
            "epoch": ep, "seed": args.seed}
    if args.lam_pos > 0:
        ckpt["lam_pos"] = args.lam_pos
    if args.lam_fwd_sum > 0:
        ckpt["lam_fwd_sum"] = args.lam_fwd_sum
    if args.lam_neg > 0:
        ckpt.update(lam_neg=args.lam_neg, kappa=args.kappa, neg_detach_pos=args.neg_detach_pos,
                    neg_detach_neg=args.neg_detach_neg)
    torch.save(ckpt, os.path.join(HERE, "checkpoints", args.out))
    if ep in snaps:  # intermediate copy, e.g. car_s1.pt -> car_s1_ep5.pt
        torch.save(ckpt, os.path.join(HERE, "checkpoints", args.out.replace(".pt", f"_ep{ep}.pt")))
print("done", flush=True)
