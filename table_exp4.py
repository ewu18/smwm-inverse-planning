"""Tables and pre-registered verdicts for experiment 4.

Part A: planning in the allocentric car world (existing models car_allo_s0/1/2). Predictions fixed in advance:
  A1  the label-free graph (T+chk/q50) keeps fewer than 100 wall-crossing edges per roadmap-data seed;
  A2  if aliasing is the main obstacle: label-free behind-the-wall success > 0 and the position gate adds little;
  A3  if coverage is the main obstacle: failures are dominated by "no path".
Part B: in the egocentric car, vs the trajectory-data control O0 (paired by training seed):
  B1  lam_ms = 10 for epochs 1-10, then 0 (car_o1l10u10_s*);   B2  lam_ms = 3 (car_o1l3_s*).
  Primary metric: wall-crossing edges kept by the label-free graph (T+chk/q50, 3 data seeds summed).
  Verdict "fixes": every seed >= 50% fewer edges than O0 AND all cost conditions:
     one-step forward and inverse loss <= 1.5x O0 (per seed);
     RQ1 CEM 30 iterations (default start) and same-room label-free roadmap (T+chk/q50@a) within 5 points
     of O0 (3-seed means; per-seed values reported).
  "reduces, with a cost": edge condition met, a cost condition not.  Otherwise "no clear effect".
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R_ = lambda f: json.load(open(os.path.join(HERE, "results", f)))
CW, TE, PA = R_("diag_crosswall.json"), R_("diag_twinedge.json"), R_("diag_paths.json")
VAR = (("Trajectory nodes + check (median threshold) + anchor", "T+chk/q50@a"),
       ("Random nodes + check (median threshold) + anchor", "R-chk/q50@a"),
       ("Oracle: true edges and links + anchor", "T+oracle/oracle@a"),
       ("Label-free + position gate (diagnostic)", "T+chk/q50@ag"),
       ("Oracle + position gate (diagnostic)", "T+oracle/oracle@ag"))


def rt(m):
    return R_(f"roadmap_traj_{m}.json")["runs"]


def cell(v):
    return f"{100 * np.mean(v):.0f}% ({' / '.join(f'{100 * x:.0f}' for x in v)})"


def losses(m):
    l = [x for x in open(os.path.join(HERE, "results", f"train_{m}.log")) if x.startswith("epoch 20/")][-1]
    return float(re.search(r"fwd ([\d.]+)", l).group(1)), float(re.search(r"inv ([\d.]+)", l).group(1))


# ------------------------------------------------------------------ Part A
print("## Part A: allocentric car world\n")
print("| | " + " | ".join(f"Seed {s} same room | Seed {s} behind wall" for s in range(3)) + " |")
print("|---|" + "---|---|" * 3)
P = {s: R_(f"results_car_allo_s{s}.json")["rq2"] for s in range(3)}
for lab, k in (("CEM (30 iterations)", "cem"), ("Inverse only", "inv_greedy"), ("Roadmap, no forward check", "roadmap_nochk"),
               ("Roadmap + forward check (random nodes, default threshold)", "roadmap")):
    print(f"| {lab} | " + " | ".join(f"{100 * P[s][f'same/{k}']['success']:.0f}% | {100 * P[s][f'cross/{k}']['success']:.0f}%"
                                    for s in range(3)) + " |")
print("\nRoadmap variants, 2,000 nodes; per roadmap-data seed (0 / 1 / 2):\n")
print("| Variant | " + " | ".join(f"Seed {s} same room | Seed {s} behind wall" for s in range(3)) + " |")
print("|---|" + "---|---|" * 3)
for lab, v in VAR:
    cells = []
    for s in range(3):
        R = rt(f"car_allo_s{s}")
        for met in ("same@20", "cross@80"):
            x = [R[f"n2000/ds{d}/{v}"][met]["success"] for d in range(3)]
            cells.append(" / ".join(f"{100 * y:.0f}" for y in x) + "%")
    print(f"| {lab} | " + " | ".join(cells) + " |")
print("\n| | Seed 0 | Seed 1 | Seed 2 |\n|---|---|---|---|")
print("| Wall-crossing edges kept, label-free graph (per data seed) | " +
      " | ".join(" / ".join(f"{x:,}" for x in CW[f"car_allo_s{s}.pt"]["total"]) for s in range(3)) + " |")
print("| ... of which twin-like (25–41 px) | " +
      " | ".join(" / ".join(f"{x:,}" for x in CW[f"car_allo_s{s}.pt"]["twin_like"]) for s in range(3)) + " |")
print("| Exact-twin acceptance by the forward check (diag_twinedge.py) | " +
      " | ".join(f"{100 * TE[f'car_allo_s{s}.pt']['twin_accept']:.2f}%" for s in range(3)) + " |")
print("| Twin closer than a 4 px neighbour (diag_twin.py) | " +
      " | ".join(f"{100 * R_('diag_twin.json')[f'car_allo_s{s}.pt']['twin_closer_than_4px']:.0f}%" for s in range(3)) + " |")
print("\nLabel-free behind-the-wall outcomes (T+chk/q50@a, 300 tasks) without / with the position gate:")
for s in range(3):
    R = rt(f"car_allo_s{s}")
    for v in ("T+chk/q50@a", "T+chk/q50@ag"):
        tot = {}
        for d in range(3):
            for k, n in R[f"n2000/ds{d}/{v}"]["cross@80"]["outcomes"].items():
                tot[k] = tot.get(k, 0) + n
        print(f"  seed {s} {v:14s} {dict(sorted(tot.items()))}")
print("\nPredictions:")
for s in range(3):
    R = rt(f"car_allo_s{s}")
    cw = CW[f"car_allo_s{s}.pt"]["total"]
    lf = [R[f"n2000/ds{d}/T+chk/q50@a"]["cross@80"]["success"] for d in range(3)]
    gt = [R[f"n2000/ds{d}/T+chk/q50@ag"]["cross@80"]["success"] for d in range(3)]
    print(f"  seed {s}: A1 (<100 edges) holds in {sum(x < 100 for x in cw)}/3 data seeds; "
          f"label-free behind wall {cell(lf)}; with gate {cell(gt)}")

# ------------------------------------------------------------------ Part B
print("\n## Part B: egocentric car\n")
COND = {"O0 (control)": "car_o0_s{}", "B1: λ_ms = 10 for epochs 1–10, then 0": "car_o1l10u10_s{}",
        "B2: λ_ms = 3": "car_o1l3_s{}", "Reference: λ_ms = 10 throughout (exploratory, exp. 3)": "car_o1l10_s{}"}
ready = all(os.path.exists(os.path.join(HERE, "results", f"roadmap_traj_{m.format(s)}.json"))
            and f"{m.format(s)}.pt" in CW for m in COND.values() for s in range(3))
if not ready:
    print("(Part B not complete yet)")
    raise SystemExit
D = {}
for c, m in COND.items():
    rows = []
    for s in range(3):
        k = m.format(s)
        R, P_, = rt(k), R_(f"results_{k}.json")
        rows.append(dict(
            cw=sum(CW[k + ".pt"]["total"]), loss=losses(k), te=TE[k + ".pt"]["twin_accept"],
            cem30=P_["rq1"]["cem/30"]["success"],
            same_lf=np.mean([R[f"n2000/ds{d}/T+chk/q50@a"]["same@20"]["success"] for d in range(3)]),
            cross={v: np.mean([R[f"n2000/ds{d}/{v}"]["cross@80"]["success"] for d in range(3)]) for _, v in VAR},
            same={v: np.mean([R[f"n2000/ds{d}/{v}"]["same@20"]["success"] for d in range(3)]) for _, v in VAR}))
    D[c] = rows
O = D["O0 (control)"]
print("| Condition | Wall-crossing edges (s0 / s1 / s2) | Change vs O0 | Fwd loss / O0 | Inv loss / O0 | "
      "RQ1 CEM 30 iterations | Same-room label-free roadmap | Exact-twin acceptance |")
print("|---|---|---|---|---|---|---|---|")
for c, r in D.items():
    ch = " / ".join(f"{100 * (x['cw'] / o['cw'] - 1):+.0f}%" for x, o in zip(r, O)) if c != "O0 (control)" else "–"
    fl = " / ".join(f"{x['loss'][0] / o['loss'][0]:.2f}" for x, o in zip(r, O))
    il = " / ".join(f"{x['loss'][1] / o['loss'][1]:.2f}" for x, o in zip(r, O))
    print(f"| {c} | {' / '.join(f'{x['cw']:,}' for x in r)} | {ch} | {fl} | {il} | {cell([x['cem30'] for x in r])} | "
          f"{cell([x['same_lf'] for x in r])} | {' / '.join(f'{100 * x['te']:.1f}%' for x in r)} |")
print("\n| Roadmap variant (mean over 3 data seeds; per training seed) | " +
      " | ".join(f"{c.split(':')[0]} same room | {c.split(':')[0]} behind wall" for c in D) + " |")
print("|---|" + "---|---|" * len(D))
for lab, v in VAR:
    print(f"| {lab} | " + " | ".join(f"{cell([x['same'][v] for x in r])} | {cell([x['cross'][v] for x in r])}"
                                    for r in D.values()) + " |")
print("\nVerdicts (pre-registered rule):")
for c, r in D.items():
    if c.startswith("O0") or c.startswith("Reference"):
        continue
    edges = all(x["cw"] <= 0.5 * o["cw"] for x, o in zip(r, O))
    loss_ok = all(x["loss"][0] <= 1.5 * o["loss"][0] and x["loss"][1] <= 1.5 * o["loss"][1] for x, o in zip(r, O))
    cem_ok = np.mean([x["cem30"] for x in r]) >= np.mean([o["cem30"] for o in O]) - 0.05
    lf_ok = np.mean([x["same_lf"] for x in r]) >= np.mean([o["same_lf"] for o in O]) - 0.05
    v = ("fixes" if loss_ok and cem_ok and lf_ok else "reduces, with a cost") if edges else "no clear effect"
    print(f"- {c}: edges halved in every seed: {edges}; losses <= 1.5x: {loss_ok}; CEM within 5 points: {cem_ok}; "
          f"same-room label-free within 5 points: {lf_ok} -> {v}")

# ------------------------------------------------------------------ paths
print("\n## Where the false edges are (diag_paths.py; label-free T+chk/q50@a, 300 behind-the-wall tasks)\n")
print("| Model | Successes | No path | Planned paths | ... with a false wall-crossing edge | ... false edge only inside a room | "
      "... false first hop |")
print("|---|---|---|---|---|---|---|")
for m, d in PA.items():
    pl = max(d["planned"], 1)
    print(f"| {m.replace('.pt', '')} | {d['success']} | {d['no_path']} | {d['planned']} | {d['wall_crossing_edge']} "
          f"({100 * d['wall_crossing_edge'] / pl:.0f}%) | {d['inside_room_invalid_only']} | {d['first_hop_invalid']} |")
