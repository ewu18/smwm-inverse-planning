"""Tables and pre-registered verdicts for experiment 8 (persistent repair over 1,000 behind-the-wall tasks).

Per training seed and variant (each block = mean over 3 roadmap-data seeds of 100 tasks):
  "slow but works" : success over the last 200 tasks >= 30% and at least 20 points above the first 100
  "plateau"        : last 200 within 10 points of the first 100
  "gets worse"     : last 200 at least 10 points below the first 100, or the "no path" share up by >= 20 points
  otherwise        : "between" (none of the above)
Predictions: P1 seed 0 stays below 10% over the last 200 tasks under both rules; P2 seeds 1 and 2 plateau
or get worse (deleted valid edges disconnect the graph).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VAR = (("V3p: delete failed edges, persistent", "prune_p"), ("V7: suspicion counting, 3 steps", "suspect_p"))
R = {s: json.load(open(os.path.join(HERE, "results", f"roadmap_long_car_allo_s{s}.json")))["runs"] for s in range(3)}
E5 = {s: json.load(open(os.path.join(HERE, "results", f"roadmap_robust_car_allo_s{s}.json")))["runs"] for s in range(3)}


def block(s, v, b, key="success"):
    """Mean over the 3 roadmap-data seeds of a block's success, or of its no-path share."""
    vals = []
    for d in range(3):
        sm = R[s][f"ds{d}/{v}"]["blocks"][b]["summary"]
        vals.append(sm["success"] if key == "success" else sm["outcomes"].get("no_path", 0) / 100)
    return float(np.mean(vals))


rep = all(R[s][f"ds{d}/{v}"]["cross_episodes"][:100] == E5[s][f"ds{d}/{v}"]["cross_episodes"]
          and R[s][f"ds{d}/{v}"]["same_episodes"] == E5[s][f"ds{d}/{v}"]["same_episodes"]
          for s in range(3) for d in range(3) for v in ("prune_p", "suspect_p"))
print(f"First 100 behind-the-wall tasks reproduce experiments 5 and 7 episode by episode: {rep}\n")
print("| Rule | Training seed | Tasks 1-100 | 101-200 | 201-400 | 401-800 | 801-1,000 | No path, first 100 → last 200 | "
      "Wall-crossing edges left (of start) | Deletions, truly valid | Verdict |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
verdicts = []
for lab, v in VAR:
    for s in range(3):
        b = [block(s, v, k) for k in range(10)]
        npth = [block(s, v, k, "no_path") for k in range(10)]
        first, last = b[0], np.mean(b[8:])
        dnp = np.mean(npth[8:]) - npth[0]
        if last >= 0.30 and last - first >= 0.20:
            vd = "slow but works"
        elif last - first <= -0.10 or dnp >= 0.20:
            vd = "gets worse"
        elif abs(last - first) <= 0.10:
            vd = "plateau"
        else:
            vd = "between"
        cw0 = sum(R[s][f"ds{d}/{v}"]["graph"]["edges_cross_wall"] for d in range(3))
        cw1 = sum(R[s][f"ds{d}/{v}"]["blocks"][-1]["cross_wall_left"] for d in range(3))
        dl = sum(R[s][f"ds{d}/{v}"]["blocks"][-1]["deleted"] for d in range(3))
        dv = sum(R[s][f"ds{d}/{v}"]["blocks"][-1]["deleted_valid"] for d in range(3))
        f = lambda x: f"{100 * x:.0f}%"
        print(f"| {lab} | {s} | {f(b[0])} | {f(b[1])} | {f(np.mean(b[2:4]))} | {f(np.mean(b[4:8]))} | {f(np.mean(b[8:]))} | "
              f"{f(npth[0])} → {f(np.mean(npth[8:]))} | {cw1:,} of {cw0:,} | {dl:,}, {100 * dv / dl:.0f}% | {vd} |")
        verdicts.append((lab, s, vd, last))
print("\nPredictions:")
p1 = all(last < 0.10 for lab, s, vd, last in verdicts if s == 0)
print(f"- P1 (seed 0 below 10% over the last 200 tasks, both rules): {'holds' if p1 else 'fails'}")
p2 = all(vd in ("plateau", "gets worse") for lab, s, vd, last in verdicts if s in (1, 2))
print(f"- P2 (seeds 1 and 2 plateau or get worse): {'holds' if p2 else 'fails'} "
      f"({', '.join(f'{lab.split(':')[0]} s{s}: {vd}' for lab, s, vd, last in verdicts if s in (1, 2))})")
print("\nPer-block success (mean over 3 data seeds), for the figure:")
for lab, v in VAR:
    for s in range(3):
        print(f"  {v} s{s}: " + " ".join(f"{100 * block(s, v, k):.0f}" for k in range(10)))
