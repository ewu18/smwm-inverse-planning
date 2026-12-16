"""Tables and pre-registered verdicts for experiment 17 (results/exp17_prereg.md): 10 fresh roadmap graphs per model.

Behind-the-wall success of the label-free roadmap T+chk/q50@a (no repair) on roadmap-data seeds 10-19, from
results/roadmap_guard_<model>.json (beta = 0); seeds 0-2 from the stored roadmap_traj results.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = list(range(10, 20))
MODELS = [("Control", "s"), ("R, λ 1", "rn1_s"), ("R, λ 0.1", "rn01_s"), ("B", "b11_s"), ("N-", "n11_s"), ("P+", "p11_s"),
          ("w = 16", "w16_s"), ("w = 65", "f12_s"), ("M003", "m003_s"), ("M001", "m001_s")]
SEEDS = (0, 3)


def load(p, s):
    m = f"car_allo_{p}{s}"
    g = json.load(open(os.path.join(HERE, "results", f"roadmap_guard_{m}.json")))
    old = json.load(open(os.path.join(HERE, "results", f"roadmap_traj_{m}.json")))["runs"]
    new = np.array([g[f"ds{d}/beta0"]["cross@80"]["success"] for d in NEW])
    same = np.array([g[f"ds{d}/beta0"]["same@20"]["success"] for d in NEW])
    cw = np.array([g[f"ds{d}/beta0"]["graph"]["edges_cross_wall"] for d in NEW])
    o = np.array([old[f"n2000/ds{d}/T+chk/q50@a"]["cross@80"]["success"] for d in range(3)])
    return dict(new=new, same=same, cw=cw, old=o)


def boot(x, n=10000):
    r = np.random.default_rng(0)
    b = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


if __name__ == "__main__":
    D = {(lab, s): load(p, s) for lab, p in MODELS for s in SEEDS}
    print("| Model | Seed | Behind wall, 10 new graphs: mean | SD | 95% interval | Min–max | 3 earlier graphs | All 13 | "
          "Same room (new) | Wall-crossing edges per new graph (median) |")
    print("|" + "---|" * 10)
    for lab, _ in MODELS:
        for s in SEEDS:
            x = D[lab, s]
            lo, hi = boot(x["new"])
            print(f"| {lab} | {s} | {100 * x['new'].mean():.1f}% | {100 * x['new'].std(ddof=1):.1f} | {100 * lo:.0f}–{100 * hi:.0f}% | "
                  f"{100 * x['new'].min():.0f}–{100 * x['new'].max():.0f}% | {100 * x['old'].mean():.0f}% | "
                  f"{100 * np.r_[x['old'], x['new']].mean():.0f}% | {100 * x['same'].mean():.0f}% | {int(np.median(x['cw'])):,} |")
    mean = lambda lab, s: D[lab, s]["new"].mean()

    def better(a, b):
        d = [mean(a, s) - mean(b, s) for s in SEEDS]
        v = "holds" if all(x >= 0.05 for x in d) else ("reversed" if all(x <= -0.05 for x in d) else "unclear")
        return v, d

    def equal(a, b):
        d = [mean(a, s) - mean(b, s) for s in SEEDS]
        return ("holds" if all(abs(x) < 0.10 for x in d) else "fails"), d

    def sep(a):
        d = [mean(a, s) - mean("Control", s) for s in SEEDS]
        return ("holds" if all(x >= 0.30 for x in d) else "fails"), d

    fmt = lambda d: ", ".join(f"s{s} {100 * x:+.1f}" for s, x in zip(SEEDS, d))
    V = {}
    print("\n**Verdicts (pre-registered rule; differences in points, seed 0 and seed 3).**\n")
    for key, lab, (v, d) in [("C1", "B better than R (λ 1)", better("B", "R, λ 1")),
                             ("C2", "N- about equal to B", equal("N-", "B")),
                             ("C3", "B better than P+", better("B", "P+")),
                             ("C4", "w = 65 separates (vs control)", sep("w = 65")),
                             ("C5", "B better than w = 65", better("B", "w = 65")),
                             ("C7", "B better than M003", better("B", "M003")),
                             ("C9", "R (λ 0.1) separates (vs control)", sep("R, λ 0.1"))]:
        V[key] = v
        print(f"- {key}, {lab}: **{v}** ({fmt(d)})")
    c6 = all(mean("w = 16", s) <= 0.10 for s in SEEDS)
    V["C6"] = "holds" if c6 else "fails"
    print(f"- C6, w = 16 stays near 0% (<= 10%): **{V['C6']}** ({', '.join(f's{s} {100 * mean('w = 16', s):.1f}%' for s in SEEDS)})")
    d8 = [mean("M003", s) - (mean("N-", s) - 0.15) for s in SEEDS]
    V["C8"] = "holds" if all(x >= 0 for x in d8) else "fails"
    print(f"- C8, M003 >= N- minus 15 points: **{V['C8']}** (margin {fmt(d8)})")
    diffs = {(lab, s): abs(D[lab, s]["old"].mean() - D[lab, s]["new"].mean()) for lab, _ in MODELS for s in SEEDS}
    big = max(diffs, key=diffs.get)
    print(f"- Stability: |3-graph mean - 10-graph mean| over 20 models: median {100 * np.median(list(diffs.values())):.1f} points, "
          f"max {100 * diffs[big]:.1f} ({big[0]} seed {big[1]}); >= 10 points in {sum(v >= 0.10 for v in diffs.values())} models")
    sd = {k: D[k]["new"].std(ddof=1) for k in D if mean(*k) >= 0.30}
    print(f"\n**Predictions.**\n\n- P1 (SD >= 10 points for most separating models, mean >= 30%): {sum(v >= 0.10 for v in sd.values())} of {len(sd)}")
    print(f"- P2 (C1, C3, C4, C5, C6 and C2 hold): {all(V[k] == 'holds' for k in ('C1', 'C2', 'C3', 'C4', 'C5', 'C6'))}")
    print(f"- P3 (C7 holds, C8 fails): {V['C7'] == 'holds' and V['C8'] == 'fails'}")
    print(f"- P4 (some model's 3-graph mean off by >= 10 points): {any(v >= 0.10 for v in diffs.values())}")
