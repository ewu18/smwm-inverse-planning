"""Tables and pre-registered verdicts for experiment 11 (results/exp11_prereg.md).

A non-collapsing ablation of the check-negative idea, allocentric car, training seeds 0 and 3:
B (plain real-transition term + log random-pair term), P+ (real-transition term only), N- (random-pair term
only), and R01 (the experiment-9 term at lam = 0.1, reference), against the unchanged SMWM models and R
(lam = 1, experiment 9). All numbers come from results/*.json, training logs and results/exp11_latent_spread.txt.
"""
import os
import re

import numpy as np

from table_exp9 import R_, pct, stats

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (0, 3)
CTRL, R1 = "car_allo_s{}", "car_allo_rn1_s{}"
ARMS = [("B: both terms", "car_allo_b11_s{}"), ("P+: real-transition term only", "car_allo_p11_s{}"),
        ("N-: random-pair term only", "car_allo_n11_s{}"), ("R01: R at λ = 0.1 (reference)", "car_allo_rn01_s{}")]


def spread():
    f = os.path.join(HERE, "results", "exp11_latent_spread.txt")
    out = {}
    if os.path.exists(f):
        for line in open(f).readlines()[1:]:
            c = [x.strip() for x in line.split("|")]
            out[c[0].replace(".pt", "")] = dict(var=float(c[1]), sat=float(c[3]), e_pos=float(c[4]), frac=float(c[6]))
    return out


def inv20(m):
    f = os.path.join(HERE, "results", f"train_{m}.log")
    ls = [x for x in open(f) if x.startswith("epoch 20/")] if os.path.exists(f) else []
    return float(re.search(r"inv ([\d.]+)", ls[-1]).group(1)) if ls else None


def collapsed(m, SP):
    i = inv20(m)
    return (i is not None and i >= 0.25) or (m in SP and SP[m]["sat"] > 0.5)


def separates(x, c):
    return x["cw"] <= 0.5 * c["cw"] and x["cross"] >= c["cross"] + 0.30


if __name__ == "__main__":
    SP = spread()
    C = {s: stats(CTRL.format(s)) for s in SEEDS}
    R = {s: stats(R1.format(s)) for s in SEEDS}
    S = {lab: {s: (None if collapsed(p.format(s), SP) else stats(p.format(s))) for s in SEEDS} for lab, p in ARMS}

    print("| Condition | Seed | Wall-crossing edges (ds 0 / 1 / 2) | Total | Change | Behind wall | Same room | "
          "Valid candidates kept | Kept edges truly valid | Behind wall + V3p | Twin closer than 4 px | Exact-twin acceptance | "
          "Fwd / inv loss vs control | CEM 30 iterations | Latent variance | Random pairs passing κ |")
    print("|" + "---|" * 16)
    for lab, pat in [("Control (SMWM)", CTRL), ("R: λ = 1 (experiment 9)", R1)] + ARMS:
        for s in SEEDS:
            m = pat.format(s)
            x = stats(m)
            sp = SP.get(m)
            spc = (f"{sp['var']:.3g} | {pct(sp['frac'])}") if sp else "– | –"
            if collapsed(m, SP) or x is None:
                print(f"| {lab} | {s} | ({'collapsed' if collapsed(m, SP) else 'not evaluated'}) |" + " |" * 11 + f" {spc} |")
                continue
            c = C[s]
            ch = "–" if pat == CTRL else f"{100 * (x['cw'] - c['cw']) / max(c['cw'], 1):+.0f}%"
            lo = "–" if pat == CTRL else f"{x['losses'][0] / c['losses'][0]:.2f} / {x['losses'][1] / c['losses'][1]:.2f}"
            print(f"| {lab} | {s} | {' / '.join(f'{n:,}' for n in x['cw_ds'])} | {x['cw']:,} | {ch} | {pct(x['cross'])} | "
                  f"{pct(x['same'])} | {pct(x['valid_kept'])} | {pct(x['edge_valid'])} | {pct(x['v3p'])} | {pct(x['twin'])} | "
                  f"{100 * x['twin_accept']:.2f}% | {lo} | {pct(x['cem30'])} | {spc} |")

    print("\n**Verdicts (pre-registered rule).**\n")
    B = S["B: both terms"]
    gate = all(B[s] is not None and separates(B[s], C[s]) for s in SEEDS)
    print(f"- Gate: B separates in both seeds: {gate} "
          f"({'; '.join(f's{s}: edges {B[s]['cw']:,} vs {C[s]['cw']:,}, behind wall {pct(B[s]['cross'])} vs {pct(C[s]['cross'])}' for s in SEEDS if B[s])})")
    if all(B[s] for s in SEEDS) and all(R[s] for s in SEEDS):
        print(f"- Secondary: B within 15 points of R (λ = 1) behind the wall: "
              f"{all(B[s]['cross'] >= R[s]['cross'] - 0.15 for s in SEEDS)} "
              f"({', '.join(f's{s} {pct(B[s]['cross'])} vs {pct(R[s]['cross'])}' for s in SEEDS)})")
    verdict = {}
    for lab in ("P+: real-transition term only", "N-: random-pair term only"):
        X = S[lab]
        if not gate:
            v = "not judged (gate failed)"
        else:
            ok = [X[s] is not None for s in SEEDS]
            carries = all(ok) and all(X[s]["cw"] <= 0.5 * C[s]["cw"] and X[s]["cross"] >= B[s]["cross"] - 0.15 for s in SEEDS)
            none_ = all(ok) and all(X[s]["cw"] > 0.5 * C[s]["cw"] for s in SEEDS)
            v = "carries the effect" if carries else ("no effect" if none_ else "partial")
            if carries:
                mech = all(X[s]["twin"] <= C[s]["twin"] and X[s]["twin_accept"] <= C[s]["twin_accept"] for s in SEEDS)
                v += f" (mechanism evidence, twin metrics down in both seeds: {mech})"
        verdict[lab] = v
        det = "; ".join(f"s{s}: edges {X[s]['cw']:,} ({100 * X[s]['cw'] / max(C[s]['cw'], 1):.0f}% of control), behind wall "
                        f"{pct(X[s]['cross'])} (B {pct(B[s]['cross']) if B[s] else '–'})" if X[s] else f"s{s}: collapsed"
                        for s in SEEDS)
        print(f"- {lab}: **{v}** ({det})")
    R01 = S["R01: R at λ = 0.1 (reference)"]
    if all(R01[s] for s in SEEDS):
        print(f"- R01 (reference, not in the verdict): separates per seed: "
              f"{', '.join(f's{s} {separates(R01[s], C[s])}' for s in SEEDS)}; B within 15 points of R01 behind the wall: "
              f"{all(B[s]['cross'] >= R01[s]['cross'] - 0.15 for s in SEEDS) if all(B[s] for s in SEEDS) else '–'}; "
              f"B edges <= 2x R01's: {all(B[s]['cw'] <= 2 * max(R01[s]['cw'], 1) for s in SEEDS) if all(B[s] for s in SEEDS) else '–'}")

    print("\n**Predictions.**\n")
    print(f"- E1 (P+ no effect): {verdict['P+: real-transition term only'] == 'no effect'}")
    Nn, Pp = S["N-: random-pair term only"], S["P+: real-transition term only"]
    e2a = verdict["N-: random-pair term only"].split(" (")[0] in ("partial", "carries the effect")
    e2b = all(Nn[s] and Pp[s] and Nn[s]["cem30"] < Pp[s]["cem30"] for s in SEEDS)
    print(f"- E2 (N- partial or carries, and a larger CEM cost than P+ in both seeds): {e2a and e2b} "
          f"(verdict part: {e2a}; CEM part: {e2b}; CEM 30: "
          + ", ".join(f"s{s} N- {pct(Nn[s]['cem30'])} vs P+ {pct(Pp[s]['cem30'])}" for s in SEEDS if Nn[s] and Pp[s]) + ")")
    print(f"- E3 (B passes the gate): {gate}")
    if all(R01[s] for s in SEEDS):
        print(f"- E4 (R01 separates in >= 1 seed, CEM 30 >= R's + 5 points in both): "
              f"{any(separates(R01[s], C[s]) for s in SEEDS) and all(R01[s]['cem30'] >= R[s]['cem30'] + 0.05 for s in SEEDS)} "
              f"(CEM 30: {', '.join(f's{s} {pct(R01[s]['cem30'])} vs R {pct(R[s]['cem30'])}' for s in SEEDS)})")

    # RQ1 and the exploratory CEM diagnostic, mean over the two seeds
    CC = R_("diag_cemcost.json")
    print("\n| Model | CEM default start, 1 / 2 / 4 / 8 / 30 iterations | CEM inverse start, 1 / 2 / 4 / 8 / 30 | "
          "Inverse only (same room) | Spearman: latent vs true distance | Relative 1-step / 5-step rollout error |")
    print("|---|---|---|---|---|---|")
    for lab, pat in [("Control (SMWM)", CTRL), ("R: λ = 1", R1)] + ARMS:
        ms = [pat.format(s) for s in SEEDS]
        P = [R_(f"results_{m}.json") for m in ms]
        C30 = [R_(f"cem_inv30_{m}.json") for m in ms]
        if not all(P) or not all(C30):
            continue
        d = lambda k: np.mean([p["rq1"][k]["success"] for p in P])
        cd = " / ".join(f"{100 * d(f'cem/{i}'):.0f}" for i in (1, 2, 4, 8, 30))
        ci = " / ".join([f"{100 * d(f'cem_inv/{i}'):.0f}" for i in (1, 2, 4, 8)] + [f"{100 * np.mean([c['success'] for c in C30]):.0f}"])
        io = np.mean([p["rq2"]["same/inv_greedy"]["success"] for p in P])
        cc = [CC.get(m + ".pt") for m in ms]
        diag = (f"{np.mean([c['rho'] for c in cc]):.2f}", f"{np.mean([c['rel_err_1'] for c in cc]):.2f} / "
                f"{np.mean([c['rel_err_5'] for c in cc]):.2f}") if all(cc) else ("–", "–")
        print(f"| {lab} | {cd} | {ci} | {100 * io:.0f}% | {diag[0]} | {diag[1]} |")
