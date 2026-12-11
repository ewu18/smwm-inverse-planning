"""Experiment 9, arm R: how often is a random negative pair actually one-step reachable?

The R loss treats (s_i, s'_j), j != i, from one training batch as a pair that the forward check
should reject. Here s_i and s'_j are drawn like one training batch (state s_i, and the next state
s'_j of an independent transition). A pair counts as truly reachable if some action on a fine grid
(egocentric: turn in {-4..4} x drive in [-8, 8] step 0.25; allocentric: (dx, dy) in [-8, 8]^2 step
0.25) lands within 2 px of s'_j with the same heading (the strict validity used by the roadmap).
Pairs farther than 8*sqrt(2) + 2 px apart are unreachable and skipped.

Usage:  SMWM_ENV=env_car_allo python diag_negpairs.py
Results are merged into results/diag_negpairs.json under the world name.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib

WORLD = os.environ.get("SMWM_ENV", "env")
env = importlib.import_module(WORLD)
N = 20000

if __name__ == "__main__":
    rng = np.random.default_rng(21)
    P, A, Q = env.sample_transitions(N, rng)
    Qn = np.roll(Q, 1 + rng.integers(N - 1), axis=0)
    g = np.arange(-8, 8.001, 0.25)
    if WORLD == "env_car":
        acts = np.array([(t * env.MAXD / 4.0, d) for t in range(-4, 5) for d in g])
    else:
        acts = np.array([(dx, dy) for dx in g for dy in g])
    near = np.where(env.pos_dist(P, Qn) <= 8 * np.sqrt(2) + 2)[0]
    reach = np.zeros(N, bool)
    for i in near:
        land = env.step(np.repeat(P[i][None], len(acts), 0), acts)
        reach[i] = (env.state_err(land, np.repeat(Qn[i][None], len(acts), 0)) <= 2.0).any()
    out = dict(n_pairs=N, within_reach_distance=float(len(near) / N), truly_reachable=float(reach.mean()),
               truly_reachable_cross_room=float((reach & (env.room(P) * env.room(Qn) == -1)).mean()))
    path = os.path.join(HERE, "results", "diag_negpairs.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    res[WORLD] = out
    json.dump(res, open(path, "w"), indent=1)
    print(WORLD, out, flush=True)
