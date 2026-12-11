"""Tables and pre-registered verdicts for experiment 9 (results/exp9_prereg.md).

Arms: W (whitened latent metric, eps = 0.1, no retraining) and R (check-negative loss, lam_R from the
seed-0 pilot), against the unchanged SMWM models, in the allocentric car (main, seeds 0-4) and the
egocentric car (secondary, seeds 0-2). All numbers are read from results/*.json and training logs.
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R_ = lambda f: json.load(open(os.path.join(HERE, "results", f))) if os.path.exists(os.path.join(HERE, "results", f)) else {}
CW, TE, TW, AL = R_("diag_crosswall.json"), R_("diag_twinedge.json"), R_("diag_twin.json"), R_("diag_alias.json")
V = "T+chk/q50@a"


def lam_tag(prefix):
    f = os.path.join(HERE, "results", f"exp9_lam_{prefix}.txt")
    return open(f).readline().strip() if os.path.exists(f) else None


def last_losses(model):
    f = os.path.join(HERE, "results", f"train_{model}.log")
    if not os.path.exists(f):
        return None
    ls = [x for x in open(f) if x.startswith("epoch 20/")]
    if not ls:
        return None
    return float(re.search(r"fwd ([\d.]+)", ls[-1]).group(1)), float(re.search(r"inv ([\d.]+)", ls[-1]).group(1))


def stats(model):
    """Everything the verdict needs for one model, or None if its evaluation is incomplete."""
    rt = R_(f"roadmap_traj_{model}.json").get("runs", {})
    rb = R_(f"roadmap_robust_{model}.json").get("runs", {})
    keys = [f"n2000/ds{d}/{V}" for d in range(3)]
    if model + ".pt" not in CW or not all(k in rt for k in keys):
        return None
    out = dict(
        cw=int(sum(CW[model + ".pt"]["total"])),
        cw_ds=CW[model + ".pt"]["total"],
        valid_kept=float(np.mean([rt[k]["graph"]["near_kept_valid_frac"] for k in keys])),
        edge_valid=float(np.mean([rt[k]["graph"]["edge_valid_frac"] for k in keys])),
        edges=float(np.mean([rt[k]["graph"]["edges"] for k in keys])),
        same=float(np.mean([rt[k]["same@20"]["success"] for k in keys])),
        cross=float(np.mean([rt[k]["cross@80"]["success"] for k in keys])),
        gated=float(np.mean([rt[f"n2000/ds{d}/T+chk/q50@ag"]["cross@80"]["success"] for d in range(3)]))
        if all(f"n2000/ds{d}/T+chk/q50@ag" in rt for d in range(3)) else float("nan"),
        oracle=float(np.mean([rt[f"n2000/ds{d}/T+oracle/oracle@a"]["cross@80"]["success"] for d in range(3)]))
        if all(f"n2000/ds{d}/T+oracle/oracle@a" in rt for d in range(3)) else float("nan"),
        v3p=float(np.mean([rb[f"ds{d}/prune_p"]["cross@80"]["success"] for d in range(3)]))
        if all(f"ds{d}/prune_p" in rb for d in range(3)) else float("nan"),
        no_path=int(sum(rt[k]["cross@80"]["outcomes"].get("no_path", 0) for k in keys)),
        twin=TW.get(model + ".pt", {}).get("twin_closer_than_4px", float("nan")),
        probe=TW.get(model + ".pt", {}).get("room_probe_acc", float("nan")),
        twin_accept=TE.get(model + ".pt", {}).get("twin_accept", float("nan")),
        true_accept=TE.get(model + ".pt", {}).get("true_accept", float("nan")),
        far_other=AL.get(model + ".pt", {}).get("nearest_far_other_room", float("nan")),
    )
    P = R_(f"results_{model}.json")
    out["cem30"] = P["rq1"]["cem/30"]["success"] if P else float("nan")
    out["losses"] = last_losses(model)
    return out


def pct(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.0f}%"


def world(name, seeds, ctrl, arms):
    print(f"\n### {name}\n")
    C = {s: stats(ctrl(s)) for s in seeds}
    rows = [("Control (SMWM)", ctrl)] + arms
    print("| Condition | Seed | Wall-crossing edges (ds 0 / 1 / 2) | Total | Change | Valid candidates kept | Kept edges truly valid | "
          "Same room | Behind wall | Behind wall + V3p | Behind wall, position gate (diag.) | Twin closer than 4 px | "
          "Exact-twin acceptance | Fwd / inv loss vs control | CEM 30 iterations |")
    print("|" + "---|" * 15)
    S = {}
    for lab, fn in rows:
        S[lab] = {}
        for s in seeds:
            x = stats(fn(s))
            S[lab][s] = x
            if x is None:
                print(f"| {lab} | {s} | (not evaluated) |" + " |" * 12)
                continue
            c = C[s]
            ch = "–" if lab.startswith("Control") or c is None else f"{100 * (x['cw'] - c['cw']) / max(c['cw'], 1):+.0f}%"
            lo = "–"
            if x["losses"] and c and c["losses"] and not lab.startswith("Control"):
                lo = f"{x['losses'][0] / c['losses'][0]:.2f} / {x['losses'][1] / c['losses'][1]:.2f}"
            print(f"| {lab} | {s} | {' / '.join(f'{n:,}' for n in x['cw_ds'])} | {x['cw']:,} | {ch} | {pct(x['valid_kept'])} | "
                  f"{pct(x['edge_valid'])} | {pct(x['same'])} | {pct(x['cross'])} | {pct(x['v3p'])} | {pct(x['gated'])} | "
                  f"{pct(x['twin'])} | {100 * x['twin_accept']:.2f}% | {lo} | {pct(x['cem30'])} |")
    print()
    for lab, fn in arms:
        r = S[lab]
        if any(r[s] is None or C[s] is None for s in seeds):
            print(f"- {lab}: incomplete")
            continue
        aliased = [s for s in seeds if C[s]["cw"] >= 1000]
        halved = all(r[s]["cw"] <= 0.5 * C[s]["cw"] for s in aliased)
        no_rise = all(not (r[s]["cw"] > 1.5 * C[s]["cw"] and r[s]["cw"] - C[s]["cw"] > 100) for s in seeds)
        c1 = np.mean([r[s]["valid_kept"] for s in seeds]) >= np.mean([C[s]["valid_kept"] for s in seeds]) - 0.05
        c2 = np.mean([r[s]["same"] for s in seeds]) >= np.mean([C[s]["same"] for s in seeds]) - 0.05
        cost = [("C1 valid candidates kept", c1), ("C2 same room", c2)]
        if lab.startswith("R"):
            c3 = all(r[s]["losses"][0] <= 1.5 * C[s]["losses"][0] and r[s]["losses"][1] <= 1.5 * C[s]["losses"][1] for s in seeds)
            c4 = np.mean([r[s]["cem30"] for s in seeds]) >= np.mean([C[s]["cem30"] for s in seeds]) - 0.05
            cost += [("C3 losses <= 1.5x", c3), ("C4 CEM 30", c4)]
        edges = halved and no_rise
        v = ("fixes" if all(c for _, c in cost) else "reduces, with a cost") if edges else "no clear effect"
        print(f"- {lab}: aliased seeds {aliased}; aliased seeds halved: {halved}; no seed up >50% and >100: {no_rise}; "
              + "; ".join(f"{n}: {c}" for n, c in cost) + f" -> **{v}**")
        print(f"  means over seeds: edges {np.mean([C[s]['cw'] for s in seeds]):,.0f} -> {np.mean([r[s]['cw'] for s in seeds]):,.0f}; "
              f"same room {pct(np.mean([C[s]['same'] for s in seeds]))} -> {pct(np.mean([r[s]['same'] for s in seeds]))}; "
              f"behind wall {pct(np.mean([C[s]['cross'] for s in seeds]))} -> {pct(np.mean([r[s]['cross'] for s in seeds]))}; "
              f"behind wall + V3p {pct(np.mean([C[s]['v3p'] for s in seeds]))} -> {pct(np.mean([r[s]['v3p'] for s in seeds]))}")
    return C, S


if __name__ == "__main__":
    ta, te = lam_tag("car_allo_rn"), lam_tag("car_rn")
    for p in ("car_allo_rn", "car_rn"):
        f = os.path.join(HERE, "results", f"exp9_lam_{p}.txt")
        if os.path.exists(f):
            print(f"Pilot {p}: " + " | ".join(x.strip() for x in open(f)))
    lam = {"1": "1", "01": "0.1", "001": "0.01"}
    arms_a = [("W: whitened metric", lambda s: f"car_allo_s{s}_w")]
    if ta and ta != "none":
        arms_a.append((f"R: check negatives (λ_R = {lam[ta]})", lambda s: f"car_allo_rn{ta}_s{s}"))
    world("Allocentric car (main)", range(5), lambda s: f"car_allo_s{s}", arms_a)
    arms_e = [("W: whitened metric", lambda s: f"car_s{s}_w")]
    if te and te != "none":
        arms_e.append((f"R: check negatives (λ_R = {lam[te]})", lambda s: f"car_rn{te}_s{s}"))
    world("Egocentric car (secondary)", range(3), lambda s: f"car_s{s}", arms_e)

    # RQ1 (CEM, default vs inverse start) and the exploratory CEM diagnostic, mean over seeds
    CC = R_("diag_cemcost.json")
    print("\n### RQ1 and the exploratory CEM diagnostic (mean over training seeds)\n")
    print("| World | Model | CEM default start, 1 / 2 / 4 / 8 / 30 iterations | CEM inverse start, 1 / 2 / 4 / 8 / 30 | "
          "Inverse only (same room) | Spearman: latent vs true distance | Relative 1-step / 5-step rollout error |")
    print("|---|---|---|---|---|---|---|")
    for wname, seeds, groups in (("Allocentric", range(5), (("SMWM", "car_allo_s{}"), ("R", "car_allo_rn1_s{}"))),
                                 ("Egocentric", range(3), (("SMWM", "car_s{}"), ("R", "car_rn1_s{}")))):
        for lab, pat in groups:
            ms = [pat.format(s) for s in seeds]
            P = [R_(f"results_{m}.json") for m in ms]
            C30 = [R_(f"cem_inv30_{m}.json") for m in ms]
            if not all(P) or not all(C30):
                continue
            d = lambda k: np.mean([p["rq1"][k]["success"] for p in P])
            cd = " / ".join(f"{100 * d(f'cem/{i}'):.0f}" for i in (1, 2, 4, 8, 30))
            ci = " / ".join([f"{100 * d(f'cem_inv/{i}'):.0f}" for i in (1, 2, 4, 8)] + [f"{100 * np.mean([c['success'] for c in C30]):.0f}"])
            io = np.mean([p["rq2"]["same/inv_greedy"]["success"] for p in P])
            cc = [CC.get(m + ".pt") for m in ms]
            diag = (f"{np.mean([c['rho'] for c in cc]):.2f}", f"{np.mean([c['rel_err_1'] for c in cc]):.2f} / "
                    f"{np.mean([c['rel_err_5'] for c in cc]):.2f}") if all(cc) else ("–", "–")
            print(f"| {wname} | {lab} | {cd} | {ci} | {100 * io:.0f}% | {diag[0]} | {diag[1]} |")
