"""Tables and pre-registered verdicts for experiment 5 (robust label-free roadmaps).

Per variant and world, over 3 training seeds (each the mean of 3 roadmap-data seeds):
  works        - behind-the-wall mean >= 30%, every training seed > 0%, same-room mean within 5 points of base
  partial      - behind-the-wall mean at least 10 points above base
  no clear effect - otherwise
Predictions fixed in advance: P1 V2 (twoway) keeps fewer wall-crossing edges; P2 V3 (prune) helps more in the
less aliased allocentric seeds 1 and 2 than in seed 0; P3 V1 (soft) alone has a small effect.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VAR = (("Base (label-free, T+chk/q50@a)", "base"), ("V1: soft edge cost", "soft"), ("V2: two-way check", "twoway"),
       ("V3e: delete failed edges, per task", "prune_e"), ("V3p: delete failed edges, persistent", "prune_p"),
       ("V2 + V3p", "twoway+prune_p"))
WORLDS = (("Allocentric car", "car_allo_s{}"), ("Egocentric car (i.i.d. models)", "car_s{}"))


def load(m):
    f = os.path.join(HERE, "results", f"roadmap_robust_{m}.json")
    return json.load(open(f))["runs"] if os.path.exists(f) else None


def cell(v):
    return f"{100 * np.mean(v):.0f}% ({' / '.join(f'{100 * x:.0f}' for x in v)})"


for wname, pat in WORLDS:
    R = [load(pat.format(s)) for s in range(3)]
    if any(r is None or len(r) < 18 for r in R):
        print(f"\n## {wname}: not complete yet")
        continue
    m = lambda s, v, k: np.mean([R[s][f"ds{d}/{v}"][k]["success"] for d in range(3)])
    print(f"\n## {wname}\n")
    print("| Variant | Same room | Behind the wall | Wall-crossing edges (start → end of run) | Edges | "
          "Edges deleted (truly invalid) | Graph re-solves per behind-wall task |")
    print("|---|---|---|---|---|---|---|")
    base_same = np.mean([m(s, "base", "same@20") for s in range(3)])
    base_cross = np.mean([m(s, "base", "cross@80") for s in range(3)])
    verdicts = []
    for lab, v in VAR:
        same = [m(s, v, "same@20") for s in range(3)]
        cross = [m(s, v, "cross@80") for s in range(3)]
        cw0 = sum(R[s][f"ds{d}/{v}"]["graph"]["edges_cross_wall"] for s in range(3) for d in range(3))
        cw1 = sum(R[s][f"ds{d}/{v}"]["graph_after"]["edges_cross_wall"] for s in range(3) for d in range(3))
        ne = np.mean([R[s][f"ds{d}/{v}"]["graph"]["edges"] for s in range(3) for d in range(3)])
        pt = sum(R[s][f"ds{d}/{v}"]["pruned"]["total"] for s in range(3) for d in range(3))
        pi = sum(R[s][f"ds{d}/{v}"]["pruned"]["truly_invalid"] for s in range(3) for d in range(3))
        rs = np.mean([R[s][f"ds{d}/{v}"]["cross@80"]["resolves"] for s in range(3) for d in range(3)])
        print(f"| {lab} | {cell(same)} | {cell(cross)} | {cw0:,} → {cw1:,} | {ne:,.0f} | "
              f"{f'{pt:,} ({100 * pi / pt:.0f}%)' if pt else '–'} | {rs:.1f} |")
        if v != "base":
            if np.mean(cross) >= 0.30 and min(cross) > 0 and np.mean(same) >= base_same - 0.05:
                vd = "works"
            elif np.mean(cross) >= base_cross + 0.10:
                vd = "partial"
            else:
                vd = "no clear effect"
            verdicts.append(f"- {lab}: {vd} (behind wall {cell(cross)}, same room {100 * np.mean(same):.0f}% vs base {100 * base_same:.0f}%)")
    print("\nVerdicts (pre-registered rule):")
    print("\n".join(verdicts))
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
    print("\nPer roadmap-data seed, behind the wall (training seed: ds0 / ds1 / ds2):")
    for lab, v in VAR:
        print(f"  {v:15s} " + " | ".join(
            f"s{s} " + "/".join(f"{100 * R[s][f'ds{d}/{v}']['cross@80']['success']:.0f}" for d in range(3)) for s in range(3)))
