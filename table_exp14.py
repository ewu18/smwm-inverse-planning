"""Table and pre-registered verdicts for experiment 14 (results/exp14_prereg.md).

w = 16 (effective forward weight, experiment 13) plus a light random-pair term (lam_N = 0.03: M003; 0.01: M001),
allocentric car, training seeds 0 and 3, against the control, w = 16, N- and B (experiment 11) and w = 65 (experiment 12).
"""
import os
import re

from table_exp9 import R_, pct, stats

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (0, 3)
ROWS = [("Control (SMWM)", "car_allo_s{}"), ("w = 16 (experiment 13)", "car_allo_w16_s{}"),
        ("w = 65 (experiment 12)", "car_allo_f12_s{}"), ("N-: random-pair term, λ_N 0.1 (experiment 11)", "car_allo_n11_s{}"),
        ("B: both terms (experiment 11)", "car_allo_b11_s{}"),
        ("M003: w = 16 + λ_N 0.03", "car_allo_m003_s{}"), ("M001: w = 16 + λ_N 0.01", "car_allo_m001_s{}")]
ARMS = ["car_allo_m003_s{}", "car_allo_m001_s{}"]


def spread():
    out = {}
    for n in range(11, 15):
        f = os.path.join(HERE, "results", f"exp{n}_latent_spread.txt")
        if os.path.exists(f):
            for line in open(f).readlines()[1:]:
                c = [x.strip() for x in line.split("|")]
                out[c[0].replace(".pt", "")] = dict(var=float(c[1]), sat=float(c[3]), frac=float(c[6]))
    return out


def inv20(m):
    f = os.path.join(HERE, "results", f"train_{m}.log")
    ls = [x for x in open(f) if x.startswith("epoch 20/")] if os.path.exists(f) else []
    return float(re.search(r"inv ([\d.]+)", ls[-1]).group(1)) if ls else None


def inv_only(m):
    return R_(f"results_{m}.json")["rq2"]["same/inv_greedy"]["success"]


if __name__ == "__main__":
    SP = spread()
    S = {p: {s: stats(p.format(s)) for s in SEEDS} for _, p in ROWS}
    C, N = S["car_allo_s{}"], S["car_allo_n11_s{}"]
    bad = {}
    for p in ARMS:
        for s in SEEDS:
            m = p.format(s)
            i, sp = inv20(m), SP.get(m, {})
            bad[m] = ("collapsed" if (i or 0) >= 0.25 or sp.get("sat", 0) > 0.5 else
                      "degenerate check" if sp.get("frac", 0) >= 0.9 else None)
    print("| Condition | Seed | Wall-crossing edges | Share of control | Behind wall | Same room | Inverse only (same room) | "
          "CEM 30 iterations | Twin closer than 4 px | Fwd / inv loss vs control | Latent variance | Random pairs passing κ |")
    print("|" + "---|" * 12)
    for lab, p in ROWS:
        for s in SEEDS:
            m, x = p.format(s), S[p][s]
            if bad.get(m) or x is None:
                sp = SP.get(m)
                print(f"| {lab} | {s} | ({bad.get(m) or 'not evaluated'}) |" + " |" * 7
                      + (f" {sp['var']:.3g} | {pct(sp['frac'])} |" if sp else " – | – |"))
                continue
            lo = "–" if p == "car_allo_s{}" else f"{x['losses'][0] / C[s]['losses'][0]:.2f} / {x['losses'][1] / C[s]['losses'][1]:.2f}"
            sp = SP.get(m)
            print(f"| {lab} | {s} | {x['cw']:,} | {100 * x['cw'] / C[s]['cw']:.1f}% | {pct(x['cross'])} | {pct(x['same'])} | "
                  f"{pct(inv_only(m))} | {pct(x['cem30'])} | {pct(x['twin'])} | {lo} | "
                  + (f"{sp['var']:.3g} | {pct(sp['frac'])} |" if sp else "– | – |"))

    print("\n**Verdicts (pre-registered rule).**\n")
    any_both = False
    for lab, p in ROWS:
        if p not in ARMS:
            continue
        cond = {}
        for s in SEEDS:
            m, x = p.format(s), S[p][s]
            if bad[m] or x is None:
                cond[s] = None
                continue
            cond[s] = (x["cw"] <= 0.5 * C[s]["cw"] and x["cross"] >= C[s]["cross"] + 0.30,
                       x["cross"] >= N[s]["cross"] - 0.15,
                       inv_only(m) >= inv_only(f"car_allo_s{s}") - 0.10,
                       x["cem30"] >= C[s]["cem30"] - 0.05)
        ok = [cond[s] for s in SEEDS if cond[s] is not None]
        if len(ok) == 2 and all(all(c) for c in ok):
            v = "keeps both"
        elif len(ok) == 2 and all(c[0] for c in ok):
            v = "separates with a cost"
        elif all((c is None) or (not c[0]) for c in cond.values()) and len(ok) == 2:
            v = "no added effect"
        else:
            v = "partial" + (" (a seed collapsed or degenerate)" if len(ok) < 2 else "")
        any_both |= v == "keeps both"
        det = "; ".join(f"s{s}: " + ("excluded" if cond[s] is None else
                        ", ".join(f"({k}) {'yes' if c else 'no'}" for k, c in zip((1, 2, 3, 4), cond[s]))) for s in SEEDS)
        print(f"- {lab}: **{v}** ({det})")
        if p == ARMS[0]:
            q1 = v == "keeps both"
        else:
            q2 = any(cond[s] and cond[s][0] for s in SEEDS)
    print(f"- Answer (at least one arm keeps both): {'yes' if any_both else 'no'}")
    print(f"\n**Predictions.**\n\n- Q1 (M003 keeps both): {q1}\n- Q2 (M001 separates in at least one seed): {q2}\n- Q3 (at least one arm keeps both): {any_both}")
