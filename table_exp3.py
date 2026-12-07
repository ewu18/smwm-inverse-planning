"""Tables and pre-registered verdicts for the objective-vs-environment experiment (arms E and O).

Primary metric: fraction of states whose other-room twin is closer in latent space than a
same-room state 4 px away (diag_twin.py), at epoch 20, for 3 training seeds per condition.
Verdict per condition, against its control:
  removes     - every seed below 10% AND no seed aliased under the diag_alias.py rule
  reduces     - mean at least 20 points below the control's mean AND every seed below the control's lowest seed
  no clear effect - otherwise
Controls: arm E (allocentric car) vs the i.i.d. car models car_s0/1/2; arm O (multi-step inverse, O1)
vs the trajectory-data control O0. O0 vs car_s* is reported too (effect of trajectory data alone).
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, "results", "diag_twin.json")))
D = json.load(open(os.path.join(HERE, "results", "diag_alias.json")))
LAM = open(os.path.join(HERE, "results", "exp3_lam_ms_choice.txt")).readline().strip()

COND = {
    "Car, i.i.d. data (existing)": ("car_s{}", "train_car_s{}.log"),
    "Arm E: allocentric car": ("car_allo_s{}", "train_car_allo_s{}.log"),
    "Arm O, O0: car, trajectory data": ("car_o0_s{}", "train_car_o0_s{}.log"),
    f"Arm O, O1: + multi-step inverse (λ_ms = {LAM})": (f"car_o1l{LAM}_s{{}}", f"train_car_o1l{LAM}_s{{}}.log"),
    "Exploratory: + multi-step inverse (λ_ms = 10)": ("car_o1l10_s{}", "train_car_o1l10_s{}.log"),
}


def aliased(d):
    return d["nearest_far_other_room"] > 0.10 or d["probe_r2_x"] < 0.9


def losses(log):
    l = [x for x in open(os.path.join(HERE, "results", log)) if x.startswith("epoch 20/")][-1]
    return float(re.search(r"fwd ([\d.]+)", l).group(1)), float(re.search(r"inv ([\d.]+)", l).group(1))


def get(cond):
    pat, logpat = COND[cond]
    out = []
    for s in range(3):
        k = pat.format(s) + ".pt"
        if k not in T or k not in D:
            return None
        out.append(dict(twin=T[k]["twin_closer_than_4px"], rho=T[k]["rho_median"], probe=T[k]["room_probe_acc"],
                        tdm=T[k]["d_twin_median"] / D[k]["cal"]["d_max"],
                        other=D[k]["nearest_far_other_room"], r2x=D[k]["probe_r2_x"], al=aliased(D[k]),
                        head=D[k].get("heading_step_within_same_radius", float("nan")), loss=losses(logpat.format(s))))
    return out


def verdict(c, ctrl):
    tw, tc = [x["twin"] for x in c], [x["twin"] for x in ctrl]
    if max(tw) < 0.10 and not any(x["al"] for x in c):
        return "removes"
    if np.mean(tc) - np.mean(tw) >= 0.20 and max(tw) < min(tc):
        return "reduces"
    return "no clear effect"


def sl(v, f):
    return " / ".join(f(x) for x in v)


R = {c: get(c) for c in COND}
print(f"λ_ms choice (pilot, seed 0): " + " | ".join(l.strip() for l in open(os.path.join(HERE, "results", "exp3_lam_ms_choice.txt")).readlines()[1:]))
print("\n| Condition | Twin closer than 4 px (s0 / s1 / s2) | Mean | Twin / 4 px ratio | Room probe | "
      "Nearest far in other room | Probe R² (x) | Aliased (old rule) | Fwd loss | Inv loss | Twin distance / d_max (post hoc) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for c, r in R.items():
    if r is None:
        print(f"| {c} | (not yet) |")
        continue
    print(f"| {c} | {sl(r, lambda x: f'{100 * x['twin']:.0f}%')} | {100 * np.mean([x['twin'] for x in r]):.0f}% | "
          f"{sl(r, lambda x: f'{x['rho']:.2f}')} | {sl(r, lambda x: f'{100 * x['probe']:.0f}%')} | "
          f"{sl(r, lambda x: f'{100 * x['other']:.0f}%')} | {sl(r, lambda x: f'{x['r2x']:.2f}')} | "
          f"{sum(x['al'] for x in r)}/3 | {sl(r, lambda x: f'{x['loss'][0]:.4f}')} | {sl(r, lambda x: f'{x['loss'][1]:.4f}')} | "
          f"{sl(r, lambda x: f'{x['tdm']:.2f}')} |")
dots = [T[f"model_s{s}.pt"]["twin_closer_than_4px"] for s in range(3)]
tdm = [T[f"model_s{s}.pt"]["d_twin_median"] / D[f"model_s{s}.pt"]["cal"]["d_max"] for s in range(3)]
print(f"| Dot world (existing) | {sl(dots, lambda x: f'{100 * x:.0f}%')} | {100 * np.mean(dots):.0f}% | | | | | 0/3 | | | "
      f"{sl(tdm, lambda x: f'{x:.2f}')} |")

print("\nVerdicts (pre-registered rule):")
names = list(COND)
for c, ctrl in ((names[1], names[0]), (names[3], names[2]), (names[2], names[0]), (names[4], names[2])):
    if R[c] and R[ctrl]:
        print(f"- {c} vs {ctrl}: {verdict(R[c], R[ctrl])}")

print("\nTwin-closer fraction over training (epochs 5 / 10 / 15 / 20):")
for c, (pat, _) in COND.items():
    for s in range(3):
        ks = [pat.format(s) + suf + ".pt" for suf in ("_ep5", "_ep10", "_ep15", "")]
        if all(k in T for k in ks):
            print(f"  {c}, seed {s}: " + " / ".join(f"{100 * T[k]['twin_closer_than_4px']:.0f}%" for k in ks))

# ------------------------------------------------------------------ exploratory planning comparison
PL = {"O0 (trajectory data)": "car_o0_s{}", "λ_ms = 10": "car_o1l10_s{}"}


def ld(name):
    f = os.path.join(HERE, "results", name)
    return json.load(open(f)) if os.path.exists(f) else None


def fmt(v):
    return f"{100 * np.mean(v):.0f}% ({' / '.join(f'{100 * x:.0f}' for x in v)})"


P = {c: [ld(f"results_{m.format(s)}.json") for s in range(3)] for c, m in PL.items()}
I30 = {c: [ld(f"cem_inv30_{m.format(s)}.json") for s in range(3)] for c, m in PL.items()}
RT = {c: [ld(f"roadmap_traj_{m.format(s)}.json") for s in range(3)] for c, m in PL.items()}
if all(x is not None for c in PL for x in P[c] + I30[c] + RT[c]):
    print("\n### Exploratory planning comparison (mean over 3 training seeds, per-seed values in brackets)\n")
    print("| | " + " | ".join(f"{c} same room | {c} behind wall" for c in PL) + " |")
    print("|---|" + "---|---|" * len(PL))
    for lab, k in (("CEM (30 iterations)", "cem"), ("Inverse only", "inv_greedy"), ("Roadmap + forward check", "roadmap")):
        print(f"| {lab} | " + " | ".join(f"{fmt([r['rq2'][f'same/{k}']['success'] for r in P[c]])} | "
                                        f"{fmt([r['rq2'][f'cross/{k}']['success'] for r in P[c]])}" for c in PL) + " |")
    print("\n| RQ1 iterations | " + " | ".join(f"{c} default start | {c} inverse start" for c in PL) + " |")
    print("|---|" + "---|---|" * len(PL))
    for i in (1, 2, 4, 8, 30):
        cells = []
        for c in PL:
            a_ = [r["rq1"][f"cem/{i}"]["success"] for r in P[c]]
            b_ = [x["success"] for x in I30[c]] if i == 30 else [r["rq1"][f"cem_inv/{i}"]["success"] for r in P[c]]
            cells += [fmt(a_), fmt(b_)]
        print(f"| {i} | " + " | ".join(cells) + " |")
    print("\nRQ3 (flagged fraction: near reachable / far / behind wall), per seed:")
    for c in PL:
        print(f"  {c}: " + " ; ".join(" / ".join(f"{r['rq3']['categories'][k]['flagged']:.3f}" for k in
              ("near (reachable)", "far (same room)", "behind wall")) for r in P[c]))
    VAR = (("Trajectory nodes + check (median threshold) + anchor", "T+chk/q50@a"),
           ("Random nodes + check (median threshold) + anchor", "R-chk/q50@a"),
           ("Oracle: true edges and links + anchor", "T+oracle/oracle@a"),
           ("Label-free + position gate (diagnostic)", "T+chk/q50@ag"),
           ("Oracle + position gate (diagnostic)", "T+oracle/oracle@ag"))
    print("\n| Roadmap variant (2,000 nodes; mean over 3 training seeds x 3 data seeds) | "
          + " | ".join(f"{c} same room | {c} behind wall" for c in PL) + " |")
    print("|---|" + "---|---|" * len(PL))
    for lab, v in VAR:
        cells = []
        for c in PL:
            for m in ("same@20", "cross@80"):
                per = [np.mean([RT[c][s]["runs"][f"n2000/ds{d}/{v}"][m]["success"] for d in range(3)]) for s in range(3)]
                cells.append(fmt(per))
        print(f"| {lab} | " + " | ".join(cells) + " |")
    print("\nP1 wall-crossing edges in the label-free graph (T+chk/q50@a), per training seed (mean over 3 data seeds):")
    for c in PL:
        print(f"  {c}: " + " / ".join(f"{np.mean([RT[c][s]['runs'][f'n2000/ds{d}/T+chk/q50@a']['graph']['edges_cross_wall'] for d in range(3)]):,.0f}"
                                     for s in range(3)))
    print("\nP2 behind-the-wall outcomes of the label-free roadmap (T+chk/q50@a), summed over 3 data seeds (300 tasks):")
    for c in PL:
        for s in range(3):
            tot = {}
            for d in range(3):
                for k, n in RT[c][s]["runs"][f"n2000/ds{d}/T+chk/q50@a"]["cross@80"]["outcomes"].items():
                    tot[k] = tot.get(k, 0) + n
            print(f"  {c}, seed {s}: {dict(sorted(tot.items()))}")

CW = json.load(open(os.path.join(HERE, "results", "diag_crosswall.json")))
print("\nWall-crossing edges kept by the label-free graph (T+chk/q50, 3 data seeds), by horizontal distance (diag_crosswall.py):")
for m, d in CW.items():
    print(f"  {m}: total {sum(d['total']):,}, twin-like (25-41 px) {sum(d['twin_like']):,}, "
          f"near-wall (<= 16 px) {sum(d['near_wall']):,}, other {sum(d['other']):,}")
