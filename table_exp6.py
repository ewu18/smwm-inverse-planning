"""Tables and pre-registered verdicts for experiment 6 (deletion rules aimed at mislocalisation).

Variants (persistent deletion, as V3p): prune_p_rerun (= V3p, must reproduce experiment 5), blame_p (V4),
blame_belief_p (V5). Rule fixed in advance, per world over 3 training seeds (each the mean of 3 roadmap-data
seeds): "works" if the behind-the-wall mean >= 30%, every training seed >= 10%, and same-room success within
5 points of the base variant of experiment 5; "better than V3p" if the behind-the-wall mean is at least
10 points above V3p's; otherwise "no clear effect".
Predictions: P1 V4/V5 delete more wall-crossing edges and a smaller share of truly valid edges than V3p;
P2 V4/V5 beat V3p in allocentric seed 0; P3 V5 has a lower share of deletions made while the agent was
actually in the other room than V3p.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VAR = (("V3p (rerun of experiment 5)", "prune_p_rerun"), ("V4: V3p + blame the previous edge", "blame_p"),
       ("V5: V4 + localisation continuity", "blame_belief_p"))
WORLDS = (("Allocentric car", "car_allo_s{}"), ("Egocentric car (i.i.d. models)", "car_s{}"))


def cell(v):
    return f"{100 * np.mean(v):.0f}% ({' / '.join(f'{100 * x:.0f}' for x in v)})"


D5 = json.load(open(os.path.join(HERE, "results", "diag_verify.json")))
print("## Design diagnostic (diag_verify.py, held-out roadmap-data seed 9; allocentric car)\n")
print("| Check | Accepts false wall-crossing edges (s0 / s1 / s2) | Accepts other invalid edges | Rejects valid edges |")
print("|---|---|---|---|")
for k in ("arrive (V3)", "inv_err <= q50", "inv_err <= q95", "fwd_err <= q50", "fwd_err <= q95", "pix >= q50", "pix >= q5"):
    r = [D5[f"car_allo_s{s}.pt"][k] for s in range(3)]
    f = lambda key: " / ".join(f"{100 * x[key]:.0f}%" for x in r)
    print(f"| {k} | {f('accepts_invalid_cross')} | {f('accepts_invalid_other')} | {f('rejects_valid')} |")

for wname, pat in WORLDS:
    R = []
    for s in range(3):
        f = os.path.join(HERE, "results", f"roadmap_robust_{pat.format(s)}.json")
        R.append(json.load(open(f))["runs"] if os.path.exists(f) else {})
    if any(f"ds{d}/{v}" not in R[s] for s in range(3) for d in range(3) for _, v in VAR):
        print(f"\n## {wname}: not complete yet")
        continue
    m = lambda s, v, k: np.mean([R[s][f"ds{d}/{v}"][k]["success"] for d in range(3)])
    # reproduction check against experiment 5
    rep = all(R[s][f"ds{d}/prune_p_rerun"]["cross_episodes"] == R[s][f"ds{d}/prune_p"]["cross_episodes"]
              and R[s][f"ds{d}/prune_p_rerun"]["same_episodes"] == R[s][f"ds{d}/prune_p"]["same_episodes"]
              for s in range(3) for d in range(3))
    base_same = np.mean([m(s, "base", "same@20") for s in range(3)])
    v3p = np.mean([m(s, "prune_p", "cross@80") for s in range(3)])
    print(f"\n## {wname}\n\nV3p rerun reproduces experiment 5 episode by episode: {rep}\n")
    print("| Variant | Same room | Behind the wall | Deletions | ... truly valid | ... wall-crossing | "
          "... made while the agent was in the other room | ... blamed previous edges |")
    print("|---|---|---|---|---|---|---|---|")
    verdicts = []
    for lab, v in VAR:
        same = [m(s, v, "same@20") for s in range(3)]
        cross = [m(s, v, "cross@80") for s in range(3)]
        P = [R[s][f"ds{d}/{v}"]["pruned"] for s in range(3) for d in range(3)]
        tot = sum(p["total"] for p in P)
        val = tot - sum(p["truly_invalid"] for p in P)
        cw = sum(p["cross_wall"] for p in P)
        oth = sum(p["agent_in_other_room"] for p in P)
        bl = sum(p["blamed"] for p in P)
        print(f"| {lab} | {cell(same)} | {cell(cross)} | {tot:,} | {100 * val / tot:.0f}% | {cw} | "
              f"{100 * oth / tot:.0f}% | {bl:,} |")
        if v != "prune_p_rerun":
            if np.mean(cross) >= 0.30 and min(cross) >= 0.10 and np.mean(same) >= base_same - 0.05:
                vd = "works"
            elif np.mean(cross) >= v3p + 0.10:
                vd = "better than V3p"
            else:
                vd = "no clear effect"
            verdicts.append(f"- {lab}: {vd} (behind wall {cell(cross)} vs V3p {100 * v3p:.0f}%; "
                            f"same room {100 * np.mean(same):.0f}% vs base {100 * base_same:.0f}%)")
    print("\nVerdicts (pre-registered rule):")
    print("\n".join(verdicts))
    print("\nPer roadmap-data seed, behind the wall (training seed: ds0 / ds1 / ds2):")
    for lab, v in VAR:
        print(f"  {v:15s} " + " | ".join(
            f"s{s} " + "/".join(f"{100 * R[s][f'ds{d}/{v}']['cross@80']['success']:.0f}" for d in range(3)) for s in range(3)))
    print("\nBehind-the-wall outcomes (300 tasks per training seed):")
    for lab, v in VAR:
        row = []
        for s in range(3):
            tot = {}
            for d in range(3):
                for k, n in R[s][f"ds{d}/{v}"]["cross@80"]["outcomes"].items():
                    tot[k] = tot.get(k, 0) + n
            row.append(f"s{s} {dict(sorted(tot.items()))}")
        print(f"  {v:15s} " + " | ".join(row))
