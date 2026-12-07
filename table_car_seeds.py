"""Print the README tables for the car world across training seeds (car_s0, car_s1, car_s2).

Reads results/results_car_s{0,1,2}.json, results/cem_inv30_car_s{0,1,2}.json, results/diag_alias.json,
results/roadmap_traj_car_s{0,1,2}.json and the training logs. Success rates are means over the
3 training seeds with the per-seed values in brackets, unless stated otherwise.
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (0, 1, 2)


def load(name):
    return json.load(open(os.path.join(HERE, "results", name)))


def fmt(v):
    """Mean with per-seed values, as percentages."""
    return f"{100 * np.mean(v):.0f}% ({' / '.join(f'{100 * x:.0f}' for x in v)})"


def final_inv_loss(log):
    lines = [l for l in open(os.path.join(HERE, "results", log)) if l.startswith("epoch")]
    return {int(re.search(r"epoch (\d+)/", l).group(1)): float(re.search(r"inv ([\d.]+)", l).group(1)) for l in lines}


R = {s: load(f"results_car_s{s}.json") for s in SEEDS}
INV30 = {s: load(f"cem_inv30_car_s{s}.json")["success"] for s in SEEDS}

print("### RQ2 (per seed: s0 / s1 / s2)\n")
print("| | Same room | Behind the wall |")
print("|---|---|---|")
for lab, p in (("CEM (30 iterations)", "cem"), ("Inverse only", "inv_greedy"),
               ("Roadmap, no forward check", "roadmap_nochk"), ("Roadmap + forward check", "roadmap")):
    print(f"| {lab} | {fmt([R[s]['rq2'][f'same/{p}']['success'] for s in SEEDS])} | "
          f"{fmt([R[s]['rq2'][f'cross/{p}']['success'] for s in SEEDS])} |")

print("\n### RQ1\n")
print("| Iterations | Forward / plan | CEM, default start | CEM from inverse proposal |")
print("|---|---|---|---|")
for i in (1, 2, 4, 8, 30):
    a = [R[s]["rq1"][f"cem/{i}"]["success"] for s in SEEDS]
    b = [INV30[s] if i == 30 else R[s]["rq1"][f"cem_inv/{i}"]["success"] for s in SEEDS]
    print(f"| {i} | {1500 * i:,} | {fmt(a)} | {fmt(b)} |")

print("\n### RQ3\n")
cats = ("near (reachable)", "far (same room)", "behind wall")
for s in SEEDS:
    c = R[s]["rq3"]["categories"]
    e = R[s]["rq3"]["edges"]
    print(f"s{s}: " + ", ".join(f"{k}: reached {c[k]['reached']:.2f} flagged {c[k]['flagged']:.3f}" for k in cats)
          + f" | auc {R[s]['rq3']['auc']:.3f} | cross-wall candidate edges kept {e['cross_wall_kept']:,}/{e['cross_wall_candidates']:,}"
          + f", valid kept {e['valid_kept_frac']:.2f}, invalid kept {e['invalid_kept_frac']:.3f}")

print("\n### Aliasing (diag_alias.py)\n")
D = load("diag_alias.json")
print("| Model | Epoch | Inverse loss | Nearest far state in other room | Probe R² (x) | "
      "Within d_max: other room | Heading step within 'same state' radius | Aliased? |")
print("|---|---|---|---|---|---|---|---|")
for m, log in (("car_s0", "train_car_s0.log"),
               ("car_s1", "train_car_s1.log"), ("car_s2", "train_car_s2.log"), ("car_s1_e60", "train_car_s1_e60.log")):
    if not os.path.exists(os.path.join(HERE, "results", log)):
        continue
    L = final_inv_loss(log)
    eps = ((20, "_ep20"), (40, "_ep40"), (60, "")) if m.endswith("e60") else ((5, "_ep5"), (10, "_ep10"), (15, "_ep15"), (20, ""))
    for ep, suf in eps:
        k = f"{m}{suf}.pt"
        if k not in D:
            continue
        d = D[k]
        al = d["nearest_far_other_room"] > 0.10 or d["probe_r2_x"] < 0.9  # pre-registered rule
        print(f"| {m} | {ep} | {L.get(ep, float('nan')):.4f} | {100 * d['nearest_far_other_room']:.1f}% | {d['probe_r2_x']:.3f} | "
              f"{100 * d['within_dmax_other_room_frac']:.0f}% | {100 * d['heading_step_within_same_radius']:.0f}% | "
              f"{'yes' if al else 'no'} |")
for s in SEEDS:
    d = D[f"model_s{s}.pt"]
    print(f"| dot model_s{s} | 20 | – | {100 * d['nearest_far_other_room']:.1f}% | {d['probe_r2_x']:.2f} | "
          f"{100 * d['within_dmax_other_room_frac']:.0f}% | – | {'yes' if d['nearest_far_other_room'] > 0.1 or d['probe_r2_x'] < 0.9 else 'no'} |")

print("\n### Roadmap subset per training seed (mean over 3 roadmap-data seeds, range in brackets)\n")
VAR = (("Trajectory nodes + check (median threshold) + anchor", "T+chk/q50@a"),
       ("Random nodes + check (median threshold) + anchor", "R-chk/q50@a"),
       ("Oracle: true edges and links + anchor", "T+oracle/oracle@a"),
       ("Label-free + position gate (diagnostic)", "T+chk/q50@ag"),
       ("Oracle + position gate (diagnostic)", "T+oracle/oracle@ag"))
RT = {s: load(f"roadmap_traj_car_s{s}.json")["runs"] for s in SEEDS}
print("| Variant | " + " | ".join(f"s{s} same room | s{s} behind wall" for s in SEEDS) + " |")
print("|---|" + "---|---|" * len(SEEDS))
for lab, v in VAR:
    cells = []
    for s in SEEDS:
        for m in ("same@20", "cross@80"):
            x = [RT[s][f"n2000/ds{d}/{v}"][m]["success"] for d in range(3)]
            cells.append(f"{100 * np.mean(x):.0f}% ({100 * min(x):.0f}–{100 * max(x):.0f})")
    print(f"| {lab} | " + " | ".join(cells) + " |")
for s in SEEDS:
    g = RT[s]["n2000/ds0/T+chk/q50@a"]["graph"]
    print(f"s{s} T+chk/q50@a ds0 graph: edges valid {g['edge_valid_frac']:.2f}, wall-crossing edges {g['edges_cross_wall']}")

print("\n### Room decodability vs. salience (diag_twin.py)\n")
T = load("diag_twin.json")
print("| Model | Epoch | Room probe accuracy | Twin closer than a 4 px neighbour | Median twin / 4 px distance ratio |")
print("|---|---|---|---|---|")
ROWS = [(f"dot model_s{s}", f"model_s{s}.pt", 20) for s in SEEDS]
for m in ("car_s0", "car_s1", "car_s2"):
    ROWS += [(m, f"{m}{suf}.pt", ep) for ep, suf in ((5, "_ep5"), (10, "_ep10"), (15, "_ep15"), (20, ""))]
ROWS += [("car_s1_e60", f"car_s1_e60{suf}.pt", ep) for ep, suf in ((20, "_ep20"), (40, "_ep40"), (60, ""))]
for lab, k, ep in ROWS:
    if k in T:
        d = T[k]
        print(f"| {lab} | {ep} | {100 * d['room_probe_acc']:.1f}% | {100 * d['twin_closer_than_4px']:.0f}% | {d['rho_median']:.2f} |")

print("\n### Behind-the-wall outcomes, summed over 3 roadmap-data seeds (300 tasks)\n")
for s in SEEDS:
    for v in ("T+chk/q50@a", "T+chk/q50@ag", "T+oracle/oracle@a", "T+oracle/oracle@ag"):
        tot = {}
        for d in range(3):
            for k, c in RT[s][f"n2000/ds{d}/{v}"]["cross@80"]["outcomes"].items():
                tot[k] = tot.get(k, 0) + c
        print(f"s{s} {v:20s} {dict(sorted(tot.items()))}")
