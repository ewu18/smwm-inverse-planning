"""Table and pre-registered verdicts for experiment 13 (results/exp13_prereg.md): forward-weight sweep.

Effective forward weight w = 1 + 64 * lam_fwd_sum (inverse weight 10), allocentric car, training seeds 0 and 3:
w = 1 is the unchanged SMWM model, w = 65 is experiment 12's F, w = 4 and 16 are new.
"""
import os
import re

from table_exp9 import R_, pct, stats

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (0, 3)
W = [(1, "car_allo_s{}"), (4, "car_allo_w4_s{}"), (16, "car_allo_w16_s{}"), (65, "car_allo_f12_s{}")]


def spread():
    out = {}
    for name in ("exp11_latent_spread.txt", "exp12_latent_spread.txt", "exp13_latent_spread.txt"):
        f = os.path.join(HERE, "results", name)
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
    S = {w: {s: stats(p.format(s)) for s in SEEDS} for w, p in W}
    C = S[1]
    coll = {w: [s for s in SEEDS if (inv20(p.format(s)) or 0) >= 0.25 or SP.get(p.format(s), {}).get("sat", 0) > 0.5]
            for w, p in W}
    print("| w | Seed | Wall-crossing edges | Share of control | Behind wall | Separates | Same room | Inverse only (same room) | "
          "Twin closer than 4 px | Exact-twin acceptance | Fwd / inv loss vs control | CEM 30 iterations | Latent variance |")
    print("|" + "---|" * 13)
    sep = {}
    for w, p in W:
        for s in SEEDS:
            m, x = p.format(s), S[w][s]
            if x is None or s in coll[w]:
                print(f"| {w} | {s} | ({'collapsed' if s in coll[w] else 'not evaluated'}) |" + " |" * 10)
                continue
            sep[w, s] = x["cw"] <= 0.5 * C[s]["cw"] and x["cross"] >= C[s]["cross"] + 0.30
            lo = "–" if w == 1 else f"{x['losses'][0] / C[s]['losses'][0]:.2f} / {x['losses'][1] / C[s]['losses'][1]:.2f}"
            sp = SP.get(m)
            print(f"| {w} | {s} | {x['cw']:,} | {100 * x['cw'] / C[s]['cw']:.1f}% | {pct(x['cross'])} | {'yes' if sep[w, s] else 'no'} | "
                  f"{pct(x['same'])} | {pct(inv_only(m))} | {pct(x['twin'])} | {100 * x['twin_accept']:.2f}% | {lo} | "
                  f"{pct(x['cem30'])} | {sp['var']:.3g} |" if sp else " – |")

    print("\n**Verdicts (pre-registered rule).**\n")
    ok = all(S[w][s] is not None and s not in coll[w] for w, _ in W for s in SEEDS)
    print(f"- Collapsed: {', '.join(f'w={w} s{s}' for w in coll for s in coll[w]) or 'none'}")
    if not ok:
        print("- Some models collapsed or are missing; verdicts below use the remaining ones only.")
    onset = next((w for w, _ in W[1:] if all(sep.get((w, s)) for s in SEEDS)), None)
    print(f"- Q1, onset (smallest w separating in both seeds): {onset if onset else 'none of 4, 16, 65'}")
    share = {(w, s): S[w][s]["cw"] / C[s]["cw"] for w, _ in W[1:] for s in SEEDS if S[w][s]}
    graded = all(any(0.10 <= share.get((w, s), -1) <= 0.50 for w in (4, 16)) for s in SEEDS)
    thresh = all(all(share[w, s] > 0.90 or share[w, s] < 0.10 for w in (4, 16, 65) if (w, s) in share) for s in SEEDS)
    shape = "graded" if graded else ("threshold-like" if thresh else "mixed")
    print(f"- Q2, shape: {shape} (edge share of control, w = 4 / 16 / 65: "
          + "; ".join(f"s{s} " + " / ".join(f"{100 * share[w, s]:.1f}%" for w in (4, 16, 65) if (w, s) in share) for s in SEEDS) + ")")
    ws = [w for w, _ in W]
    nonmono = [(a, b, s) for s in SEEDS for i, a in enumerate(ws) for b in ws[i + 1:]
               if S[a][s] and S[b][s] and S[b][s]["cw"] - S[a][s]["cw"] > 0.20 * C[s]["cw"]]
    print(f"- Non-monotone edge counts (> 20% of control): {nonmono or 'none'}")
    io = {(w, s): inv_only(p.format(s)) for w, p in W for s in SEEDS if S[w][s]}
    q3 = next((w for w in (4, 16, 65) if all(io.get((w, s), 1) <= io[1, s] - 0.10 for s in SEEDS)), None)
    print(f"- Q3, inverse cost (smallest w with inverse only >= 10 points below control in both seeds): {q3 or 'none'} ("
          + "; ".join(f"s{s} " + " / ".join(pct(io[w, s]) for w in ws if (w, s) in io) for s in SEEDS) + ", w = 1 / 4 / 16 / 65)")
    print("\n**Predictions.**\n")
    print(f"- P1 (w = 4 separates in neither seed): {not any(sep.get((4, s)) for s in SEEDS)}")
    print(f"- P2 (onset at w = 16): {onset == 16}")
    print(f"- P3 (graded): {shape == 'graded'}")
    print(f"- P4 (inverse cost starts at w = 16): {q3 == 16}")
