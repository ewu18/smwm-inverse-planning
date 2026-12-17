"""Tables and pre-registered verdicts for experiment 18 (results/exp18_prereg.md).

Same-room success of CEM (30 iterations, default start), CEM from the inverse proposal (30 iterations) and the inverse
model alone, over 500 fresh tasks per model (results/exp18_<model>.json), with the earlier 100-task numbers.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [("Control", "s"), ("R, λ 1", "rn1_s"), ("R, λ 0.1", "rn01_s"), ("B", "b11_s"), ("N-", "n11_s"), ("P+", "p11_s"),
          ("w = 16", "w16_s"), ("w = 65", "f12_s"), ("M003", "m003_s"), ("M001", "m001_s")]
SEEDS = (0, 3)
PL = ("cem", "cem_inv", "inv_greedy")
TS = (21, 22, 23, 24, 25)


def load(p, s):
    m = f"car_allo_{p}{s}"
    r = json.load(open(os.path.join(HERE, "results", f"exp18_{m}.json")))
    new = {k: np.array(sum((r[f"{k}/t{t}"] for t in TS), []), float) for k in PL}
    old_p = json.load(open(os.path.join(HERE, "results", f"results_{m}.json")))
    old = dict(cem=old_p["rq1"]["cem/30"]["success"],
               cem_inv=json.load(open(os.path.join(HERE, "results", f"cem_inv30_{m}.json")))["success"],
               inv_greedy=old_p["rq2"]["same/inv_greedy"]["success"])
    return new, old


def ci(x, n=10000):
    r = np.random.default_rng(0)
    return np.percentile(x[r.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])


if __name__ == "__main__":
    D = {(lab, s): load(p, s) for lab, p in MODELS for s in SEEDS}
    print("| Model | Seed | CEM 30 (500 tasks) | 95% interval | Earlier (100) | CEM from inverse, 30 | Earlier (100) | "
          "Inverse only | 95% interval | Earlier (100) |")
    print("|" + "---|" * 10)
    for lab, _ in MODELS:
        for s in SEEDS:
            new, old = D[lab, s]
            c, i = ci(new["cem"]), ci(new["inv_greedy"])
            print(f"| {lab} | {s} | {100 * new['cem'].mean():.1f}% | {100 * c[0]:.0f}–{100 * c[1]:.0f}% | {100 * old['cem']:.0f}% | "
                  f"{100 * new['cem_inv'].mean():.1f}% | {100 * old['cem_inv']:.0f}% | {100 * new['inv_greedy'].mean():.1f}% | "
                  f"{100 * i[0]:.0f}–{100 * i[1]:.0f}% | {100 * old['inv_greedy']:.0f}% |")
    m = lambda lab, s, k: D[lab, s][0][k].mean()
    fmt = lambda d: ", ".join(f"s{s} {100 * x:+.1f}" for s, x in zip(SEEDS, d))

    def better(a, b, k):
        d = [m(a, s, k) - m(b, s, k) for s in SEEDS]
        return ("holds" if all(x >= 0.05 for x in d) else "reversed" if all(x <= -0.05 for x in d) else "tie"), d

    print("\n**Verdicts (pre-registered rule; differences in points over 500 tasks, seed 0 and seed 3).**\n")
    q1, d1 = better("R, λ 0.1", "B", "cem")
    q2, d2 = better("R, λ 0.1", "B", "inv_greedy")
    q3 = ("R (λ 0.1) is the better trade-off" if q1 == "holds" and q2 != "reversed" else
          "B is the better trade-off" if q1 == "reversed" and q2 != "holds" else "neither is shown to be better")
    print(f"- Q1, CEM, R (λ 0.1) better than B: **{q1}** ({fmt(d1)})")
    print(f"- Q2, inverse only, R (λ 0.1) better than B: **{q2}** ({fmt(d2)})")
    print(f"- Q3: **{q3}**")
    dc1 = [m("R, λ 1", s, "cem") - m("Control", s, "cem") for s in SEEDS]
    c1 = all(x <= -0.10 for x in dc1)
    c2, dc2 = better("B", "R, λ 1", "cem")
    dc3 = [m("w = 65", s, "cem") - m("Control", s, "cem") for s in SEEDS]
    c3 = all(abs(x) <= 0.05 for x in dc3)
    dc4c = [m("M003", s, "cem") - m("Control", s, "cem") for s in SEEDS]
    dc4i = [m("M003", s, "inv_greedy") - m("Control", s, "inv_greedy") for s in SEEDS]
    c4 = all(abs(x) <= 0.05 for x in dc4c) and all(abs(x) <= 0.10 for x in dc4i)
    dc5 = [m("w = 65", s, "inv_greedy") - m("Control", s, "inv_greedy") for s in SEEDS]
    c5 = all(x <= -0.10 for x in dc5)
    hl = lambda b: "holds" if b else "fails"
    print(f"- C1, R (λ 1) costs CEM >= 10 points: **{hl(c1)}** ({fmt(dc1)} vs control)")
    print(f"- C2, B better than R (λ 1) on CEM: **{c2}** ({fmt(dc2)})")
    print(f"- C3, w = 65 keeps CEM within 5 points: **{hl(c3)}** ({fmt(dc3)} vs control)")
    print(f"- C4, M003 keeps CEM (5) and the inverse model (10): **{hl(c4)}** (CEM {fmt(dc4c)}; inverse only {fmt(dc4i)} vs control)")
    print(f"- C5, w = 65 weakens the inverse model by >= 10 points: **{hl(c5)}** ({fmt(dc5)} vs control)")
    old_new = {(lab, s, k): abs(D[lab, s][0][k].mean() - D[lab, s][1][k]) for lab, _ in MODELS for s in SEEDS for k in PL}
    print(f"- Earlier 100-task numbers vs 500 fresh tasks: median |difference| {100 * np.median(list(old_new.values())):.1f} points, "
          f"max {100 * max(old_new.values()):.1f}")
    print(f"\n**Predictions.**\n\n- P1 (Q1 tie, Q2 tie, Q3 neither): {q1 == 'tie' and q2 == 'tie'}")
    print(f"- P2 (C1-C5 hold): {c1 and c2 == 'holds' and c3 and c4 and c5}")
