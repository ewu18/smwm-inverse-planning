"""Tables and pre-registered verdicts for experiment 7 (multi-step blame windows).

Variants (persistent deletion, on top of V3p): chain_p (V6, delete the edges confirmed in the last 3 edge
steps as well) and suspect_p (V7, delete an edge once it was followed by a failure within 3 edge steps at
least twice and more often than by 3 passing steps). References: V3p (prune_p_rerun) and V5 (blame_belief_p)
from experiment 6. Window K = 3 chosen on the held-out design diagnostic (diag_multistep.py). Rule fixed in advance, per world over 3 training seeds (each the mean of 3 roadmap-data
seeds): "works" if the behind-the-wall mean >= 30%, every training seed >= 10%, and same-room success within
5 points of the base variant of experiment 5; "better than V3p" if the behind-the-wall mean is at least
10 points above V3p's; otherwise "no clear effect".
Predictions: P1 V6/V7 delete more wall-crossing edges than V3p and V4; P2 at least one of V6/V7 reaches
>= 10% in allocentric seed 0; P3 V6 deletes a larger share of valid edges than V3p, V7 a smaller one;
P4 V6 may do worse than V3p in seed 1 (its valid edges fail within 3 steps 34% of the time).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VAR = (("V3p (reference)", "prune_p_rerun"), ("V5 (reference, experiment 6)", "blame_belief_p"),
       ("V6: chain blame, last 3 edge steps", "chain_p"), ("V7: suspicion counting, 3 edge steps", "suspect_p"))
WORLDS = (("Allocentric car", "car_allo_s{}"), ("Egocentric car (i.i.d. models)", "car_s{}"))


def cell(v):
    return f"{100 * np.mean(v):.0f}% ({' / '.join(f'{100 * x:.0f}' for x in v)})"


DM = json.load(open(os.path.join(HERE, "results", "diag_multistep.json")))
print("## Design diagnostic (diag_multistep.py, held-out roadmap-data seed 9; allocentric car)\n")
print("| Start | Arrival check fails within 1 / 2 / 3 / 5 / 10 steps (s0; s1; s2) | Never fails in 10 steps |")
print("|---|---|---|")
for kind, lab in (("false", "After a false wall-crossing edge"), ("valid", "After a valid edge")):
    r = [DM[f"car_allo_s{s}.pt"][kind] for s in range(3)]
    print(f"| {lab} | " + "; ".join(" / ".join(f"{100 * x['fails_by'][k]:.0f}%" for k in ("1", "2", "3", "5", "10")) for x in r)
          + " | " + " / ".join(f"{100 * x['never_fails']:.0f}%" for x in r) + " |")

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
    base_same = np.mean([m(s, "base", "same@20") for s in range(3)])
    v3p = np.mean([m(s, "prune_p", "cross@80") for s in range(3)])
    print(f"\n## {wname}\n")
    print("| Variant | Same room | Behind the wall | Deletions | ... truly valid | ... wall-crossing | "
          "... made while the agent was in the other room | ... blamed (deleted because of a later failure) |")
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
        if v in ("chain_p", "suspect_p"):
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
