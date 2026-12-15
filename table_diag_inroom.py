"""Tables for the in-room failure diagnostic (experiment 15; plan in results/diag_inroom_plan.md).

Reads results/diag_inroom.json (written by diag_inroom.py). Per model, over the three roadmap-data seeds:
the position classes of kept in-room edges that are strictly invalid (Hd: heading only; Rp: position missed but
one step away; Fp: position more than one step away), and the attribution of failed behind-the-wall episodes.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = [("Control (SMWM)", "s"), ("w = 16 (exp. 13)", "w16_s"), ("B (exp. 11)", "b11_s"), ("N- (exp. 11)", "n11_s"),
        ("P+ (exp. 11)", "p11_s"), ("w = 65 (exp. 12)", "f12_s"), ("M003 (exp. 14)", "m003_s"), ("M001 (exp. 14)", "m001_s")]


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "–"


if __name__ == "__main__":
    d = json.load(open(os.path.join(HERE, "results", "diag_inroom.json")))
    print("| Model | Seed | Strictly invalid in-room edges per graph: Hd / Rp / Fp (mean of 3) | "
          "Planned paths | Strictly valid paths | Paths with only Hd edges: success | Failed | (a) wall-crossing edge | "
          "(b) in-room position miss | (c) heading only | Graphs match roadmap_traj |")
    print("|" + "---|" * 11)
    for lab, p in ROWS:
        for s in (0, 3):
            x = d.get(f"car_allo_{p}{s}.pt")
            if x is None:
                continue
            g, sm = x["graphs"], x["summary"]
            T = [t for t in x["tasks"] if not t["direct"] and t["has_path"]]
            hd = [t for t in T if t["Hd"] > 0 and t["Rp"] + t["Fp"] == 0 and t["cross_invalid"] == 0]
            sv = sum(t["strict_valid"] for t in T)
            m = lambda k: f"{sum(y[k] for y in g) / len(g):,.0f}"
            print(f"| {lab} | {s} | {m('Hd')} / {m('Rp')} / {m('Fp')} | {len(T)} | {sv} | "
                  f"{pct(sum(t['success'] for t in hd), len(hd))} of {len(hd)} | {sm['failed_planned']} | {sm['fail_a_cross']} | "
                  f"{sm['fail_b_inroom_pos']} | {sm['fail_c_heading_only']} | {all(y['matches_roadmap_traj'] for y in g)} |")
    print("\nPer roadmap-data seed, failed planned paths by attribution (a / b / c):\n")
    for lab, p in ROWS[2:]:
        for s in (0, 3):
            x = d.get(f"car_allo_{p}{s}.pt")
            if x is None:
                continue
            parts = []
            for ds in range(3):
                f = [t for t in x["tasks"] if t["ds"] == ds and not t["direct"] and t["has_path"] and not t["success"]]
                a = sum(t["cross_invalid"] > 0 for t in f)
                b = sum(t["cross_invalid"] == 0 and t["Rp"] + t["Fp"] > 0 for t in f)
                c = sum(t["cross_invalid"] == 0 and t["Rp"] + t["Fp"] == 0 and not t["strict_valid"] for t in f)
                parts.append(f"ds{ds} {a}/{b}/{c}")
            print(f"- {lab} seed {s}: " + ", ".join(parts))
