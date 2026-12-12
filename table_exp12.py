"""Table and pre-registered verdict for experiment 12 (results/exp12_prereg.md).

F: the experiment-11 P+ term with the true action in place of the inverse model's proposal
(SMWM + 1 * mean ||g(z, a) - z'||^2, summed over latent dimensions), allocentric car, training seeds 0 and 3,
against the unchanged SMWM models and P+ (experiment 11).
"""
import os
import re

import numpy as np

from table_exp9 import R_, pct, stats

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (0, 3)
ROWS = [("Control (SMWM)", "car_allo_s{}"), ("P+: plain check term (experiment 11)", "car_allo_p11_s{}"),
        ("F: same term, true action", "car_allo_f12_s{}")]


def spread():
    out = {}
    for name in ("exp11_latent_spread.txt", "exp12_latent_spread.txt"):
        f = os.path.join(HERE, "results", name)
        if not os.path.exists(f):
            continue
        for line in open(f).readlines()[1:]:
            c = [x.strip() for x in line.split("|")]
            out[c[0].replace(".pt", "")] = dict(var=float(c[1]), sat=float(c[3]), frac=float(c[6]))
    return out


def epoch20(m):
    f = os.path.join(HERE, "results", f"train_{m}.log")
    ls = [x for x in open(f) if x.startswith("epoch 20/")] if os.path.exists(f) else []
    if not ls:
        return None
    return {k: float(re.search(rf"{k} ([\d.]+)", ls[-1]).group(1)) for k in ("fwd", "inv")}


if __name__ == "__main__":
    SP = spread()
    S = {pat: {s: stats(pat.format(s)) for s in SEEDS} for _, pat in ROWS}
    C, P, F = (S[p] for _, p in ROWS)
    E = {pat: {s: epoch20(pat.format(s)) for s in SEEDS} for _, pat in ROWS}
    print("| Condition | Seed | Wall-crossing edges (ds 0 / 1 / 2) | Total | Behind wall | Same room | Inverse only (same room) | "
          "Twin closer than 4 px | Exact-twin acceptance | Fwd / inv loss vs control | CEM 30 iterations | Latent variance | "
          "Random pairs passing κ |")
    print("|" + "---|" * 13)
    for lab, pat in ROWS:
        for s in SEEDS:
            m, x = pat.format(s), S[pat][s]
            if x is None:
                print(f"| {lab} | {s} | (not evaluated) |" + " |" * 10)
                continue
            io = R_(f"results_{m}.json")["rq2"]["same/inv_greedy"]["success"]
            lo = "–" if pat == ROWS[0][1] else f"{x['losses'][0] / C[s]['losses'][0]:.2f} / {x['losses'][1] / C[s]['losses'][1]:.2f}"
            sp = SP.get(m)
            print(f"| {lab} | {s} | {' / '.join(f'{n:,}' for n in x['cw_ds'])} | {x['cw']:,} | {pct(x['cross'])} | "
                  f"{pct(x['same'])} | {pct(io)} | {pct(x['twin'])} | {100 * x['twin_accept']:.2f}% | {lo} | {pct(x['cem30'])} | "
                  f"{sp['var']:.3g} | {pct(sp['frac'])} |" if sp else " – | – |")

    print("\n**Verdict (pre-registered rule).**\n")
    fe, pe = E["car_allo_f12_s{}"], E["car_allo_p11_s{}"]
    coll = [s for s in SEEDS if fe[s] is None or fe[s]["inv"] >= 0.25 or SP.get(f"car_allo_f12_s{s}", {}).get("sat", 0) > 0.5]
    manip = all(fe[s] and fe[s]["fwd"] <= 2 * pe[s]["fwd"] for s in SEEDS)
    print(f"- Collapsed seeds: {coll or 'none'}")
    print(f"- Manipulation check (F forward loss <= 2x P+'s, both seeds): {manip} "
          f"({', '.join(f's{s} {fe[s]["fwd"]:.6f} vs {pe[s]["fwd"]:.6f}' for s in SEEDS if fe[s])})")
    if not coll and all(F[s] for s in SEEDS):
        suff = all(F[s]["cw"] <= 0.5 * C[s]["cw"] and F[s]["cross"] >= P[s]["cross"] - 0.15
                   and F[s]["twin"] < C[s]["twin"] and F[s]["twin_accept"] < C[s]["twin_accept"] for s in SEEDS)
        none_ = all(F[s]["cw"] > 0.5 * C[s]["cw"] for s in SEEDS)
        v = "forward accuracy suffices" if suff else ("no effect" if none_ else "partial")
        if v == "no effect" and not manip:
            v = "inconclusive (no effect, but the manipulation check failed)"
        print(f"- F: **{v}** (" + "; ".join(
            f"s{s}: edges {F[s]['cw']:,} ({100 * F[s]['cw'] / C[s]['cw']:.0f}% of control), behind wall {pct(F[s]['cross'])} "
            f"(P+ {pct(P[s]['cross'])})" for s in SEEDS) + ")")
        io = lambda pat, s: R_(f"results_{pat.format(s)}.json")["rq2"]["same/inv_greedy"]["success"]
        f2 = all(abs(io("car_allo_f12_s{}", s) - io("car_allo_p11_s{}", s)) <= 0.10 for s in SEEDS)
        print(f"\n**Predictions.**\n\n- F1 (forward accuracy suffices): {v == 'forward accuracy suffices'}")
        print(f"- F2 (exploratory; F's inverse-only success within 10 points of P+'s in both seeds): {f2} ("
              + ", ".join(f"s{s} {pct(io('car_allo_f12_s{}', s))} vs {pct(io('car_allo_p11_s{}', s))}" for s in SEEDS) + ")")
