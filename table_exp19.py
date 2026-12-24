"""Tables and pre-registered verdicts for experiment 19 (results/exp19_prereg.md): four training seeds.

Per training seed (0, 1, 2, 3): behind-the-wall success of T+chk/q50@a over roadmap-data seeds 10-19
(results/roadmap_guard_<model>.json, beta = 0) and CEM 30 / inverse only over the 500 same-room tasks of task seeds
21-25 (results/exp18_<model>.json). Seeds 0 and 3 were measured in experiments 17 and 18; seeds 1 and 2 here.
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (0, 1, 2, 3)
MODELS = [("Control", "s"), ("R, λ 1", "rn1_s"), ("R, λ 0.1", "rn01_s"), ("B", "b11_s"), ("N-", "n11_s"), ("M003", "m003_s")]
METRICS = [("roadmap", "Behind the wall (10 graphs)"), ("cem", "CEM 30 (500 tasks)"), ("inv", "Inverse only (500 tasks)")]


def spread():
    out = {}
    for n in (11, 12, 13, 14, 19):
        f = os.path.join(HERE, "results", f"exp{n}_latent_spread.txt")
        if os.path.exists(f):
            for line in open(f).readlines()[1:]:
                c = [x.strip() for x in line.split("|")]
                out[c[0].replace(".pt", "")] = dict(var=float(c[1]), sat=float(c[3]))
    return out


def inv20(m):
    f = os.path.join(HERE, "results", f"train_{m}.log")
    ls = [x for x in open(f) if x.startswith("epoch 20/")] if os.path.exists(f) else []
    return float(re.search(r"inv ([\d.]+)", ls[-1]).group(1)) if ls else None


def load(m):
    try:
        g = json.load(open(os.path.join(HERE, "results", f"roadmap_guard_{m}.json")))
        e = json.load(open(os.path.join(HERE, "results", f"exp18_{m}.json")))
    except FileNotFoundError:
        return None
    if not all(f"ds{d}/beta0" in g for d in range(10, 20)):
        return None
    mean = lambda k: float(np.mean(sum((e[f"{k}/t{t}"] for t in range(21, 26)), [])))
    return dict(roadmap=float(np.mean([g[f"ds{d}/beta0"]["cross@80"]["success"] for d in range(10, 20)])),
                cem=mean("cem"), inv=mean("inv_greedy"))


if __name__ == "__main__":
    SP = spread()
    V = {}
    print("| Model | Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Mean of 4 |")
    print("|---|---|---|---|---|---|---|")
    for lab, p in MODELS:
        for s in SEEDS:
            m = f"car_allo_{p}{s}"
            i, sp = inv20(m), SP.get(m, {})
            V[lab, s] = None if ((i or 0) >= 0.25 or sp.get("sat", 0) > 0.5) else load(m)
        for k, name in METRICS:
            vals = [V[lab, s][k] if V[lab, s] else None for s in SEEDS]
            cells = " | ".join(f"{100 * v:.1f}%" if v is not None else "–" for v in vals)
            ok = [v for v in vals if v is not None]
            print(f"| {lab} | {name} | {cells} | {100 * np.mean(ok):.1f}% |" if ok else f"| {lab} | {name} | {cells} | – |")

    def verdict(a, b, k):
        d = [V[a, s][k] - V[b, s][k] for s in SEEDS if V[a, s] and V[b, s]]
        need = 3 if len(d) == 4 else len(d)
        mu = float(np.mean(d)) if d else float("nan")
        if d and mu >= 0.05 and sum(x > 0 for x in d) >= need:
            v = f"{a} better"
        elif d and mu <= -0.05 and sum(x < 0 for x in d) >= need:
            v = f"{b} better"
        else:
            v = "tie"
        return v, mu, d

    print("\n**Verdicts (pre-registered rule; paired by training seed, differences in points).**\n")
    out = {}
    for q, a, b in [("Q1", "R, λ 0.1", "B"), ("Q2", "N-", "B"), ("Q3", "M003", "B"), ("Q4", "R, λ 0.1", "R, λ 1")]:
        for k, name in METRICS:
            v, mu, d = verdict(a, b, k)
            out[q, k] = v
            print(f"- {q}, {a} vs {b}, {name}: **{v}** (mean {100 * mu:+.1f}; per seed {', '.join(f'{100 * x:+.1f}' for x in d)})")
    sep = {lab: [V[lab, s]["roadmap"] - V["Control", s]["roadmap"] for s in (1, 2) if V[lab, s] and V["Control", s]]
           for lab, _ in MODELS[1:]}
    print("\n- Separation against the control in seeds 1 and 2 (points): "
          + "; ".join(f"{lab} {', '.join(f'{100 * x:+.0f}' for x in v)}" for lab, v in sep.items()))
    print("\n**Predictions.**\n")
    print(f"- P1 (Q1 ties on all three): {all(out['Q1', k] == 'tie' for k, _ in METRICS)}")
    print(f"- P2 (Q2: tie on roadmap and inverse, N- better on CEM): "
          f"{out['Q2', 'roadmap'] == 'tie' and out['Q2', 'inv'] == 'tie' and out['Q2', 'cem'] == 'N- better'}")
    print(f"- P3 (Q3: B better on roadmap, M003 better on CEM, inverse tie): "
          f"{out['Q3', 'roadmap'] == 'B better' and out['Q3', 'cem'] == 'M003 better' and out['Q3', 'inv'] == 'tie'}")
    print(f"- P4 (Q4: R λ 0.1 better on CEM and roadmap, inverse tie): "
          f"{out['Q4', 'cem'] == 'R, λ 0.1 better' and out['Q4', 'roadmap'] == 'R, λ 0.1 better' and out['Q4', 'inv'] == 'tie'}")
