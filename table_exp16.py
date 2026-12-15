"""Table and pre-registered verdicts for experiment 16 (results/exp16_prereg.md): error-weighted edge costs.

beta = 0 numbers are the stored roadmap_traj results (T+chk/q50@a); beta = 4 numbers come from
results/roadmap_guard_<model>.json (roadmap-data seeds 0-2, 100 behind-the-wall and 100 same-room tasks each).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [("B", "b11"), ("N-", "n11"), ("P+", "p11"), ("w = 65", "f12"), ("M003", "m003"), ("M001", "m001")]
BETA = "4"


def load(m):
    rt = json.load(open(os.path.join(HERE, "results", f"roadmap_traj_{m}.json")))["runs"]
    gd = json.load(open(os.path.join(HERE, "results", f"roadmap_guard_{m}.json")))
    out = {}
    for tk, b in (("cross", 80), ("same", 20)):
        k = f"{tk}@{b}"
        out[tk] = ([rt[f"n2000/ds{ds}/T+chk/q50@a"][k]["success"] for ds in range(3)],
                   [gd[f"ds{ds}/beta{BETA}"][k]["success"] for ds in range(3)])
    out["outcomes4"] = [gd[f"ds{ds}/beta{BETA}"]["cross@80"]["outcomes"] for ds in range(3)]
    return out


if __name__ == "__main__":
    print(f"| Model | Seed | Behind wall, β = 0 (ds 0 / 1 / 2) | Mean | Behind wall, β = {BETA} (ds 0 / 1 / 2) | Mean | Change | "
          f"Same room, β = 0 → {BETA} |")
    print("|" + "---|" * 8)
    R = {}
    for lab, p in MODELS:
        for s in (0, 3):
            m = f"car_allo_{p}_s{s}"
            x = R[lab, s] = load(m)
            c0, c4 = x["cross"]
            s0, s4 = x["same"]
            print(f"| {lab} | {s} | {' / '.join(f'{100 * v:.0f}' for v in c0)} | {100 * np.mean(c0):.0f}% | "
                  f"{' / '.join(f'{100 * v:.0f}' for v in c4)} | {100 * np.mean(c4):.0f}% | {100 * (np.mean(c4) - np.mean(c0)):+.1f} | "
                  f"{100 * np.mean(s0):.0f}% → {100 * np.mean(s4):.0f}% |")
    print("\n**Verdicts (pre-registered rule).**\n")
    m0, m3 = (np.mean(R["M003", s]["cross"][1]) for s in (0, 3))
    g1 = m0 >= 0.70 and m3 >= 0.69
    print(f"- G1, M003 keeps both with the guard: {g1} (seed 0 {100 * m0:.0f}% vs 70%, seed 3 {100 * m3:.0f}% vs 69%)")
    d = [np.mean(x["cross"][1]) - np.mean(x["cross"][0]) for x in R.values()]
    mean_d = float(np.mean(d))
    drop = [k for k, x in R.items() if np.mean(x["cross"][1]) - np.mean(x["cross"][0]) <= -0.05]
    g2 = "helps" if mean_d >= 0.03 and not drop else ("no clear effect" if abs(mean_d) < 0.03 else "mixed")
    print(f"- G2, general effect: **{g2}** (mean change {100 * mean_d:+.1f} points over 12 models; "
          f"models dropping by >= 5 points: {drop or 'none'}; better by >= 3: {sum(v >= 0.03 for v in d)}, worse by >= 3: {sum(v <= -0.03 for v in d)})")
    sd = [k for k, x in R.items() if np.mean(x["same"][1]) - np.mean(x["same"][0]) <= -0.05]
    print(f"- Same-room drops of >= 5 points: {sd or 'none'}")
    print(f"\n**Predictions.**\n\n- P1 (G1 holds): {g1}\n- P2 (G2 = helps): {g2 == 'helps'}\n- P3: see results/exp16_bottleneck.txt")
