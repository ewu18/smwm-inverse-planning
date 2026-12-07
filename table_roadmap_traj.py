"""Print the README tables for the trajectory-roadmap experiment from results/roadmap_traj_car_s0.json.

Every number is a mean over the 3 roadmap-data seeds (range in brackets) for the car_s0 model.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results", "roadmap_traj_car_s0.json")))
runs = R["runs"]

ROWS = [
    ("**As designed (original waypoint policy)**", None, None),
    ("Random nodes + check (old roadmap)", "R-chk", 2000),
    ("Random nodes, true edges only", "R-oracle", 2000),
    ("Trajectory nodes, consecutive-frame edges only", "T-only", 2000),
    ("Trajectory nodes + checked near edges", "T+chk", 2000),
    ("Trajectory nodes + unchecked near edges", "T+nochk", 2000),
    ("Trajectory nodes + true near edges", "T+oracle", 2000),
    ("Random nodes + check, 5,000 nodes", "R-chk", 5000),
    ("**Oracle diagnostics**", None, None),
    ("True edges + true links in/out of the graph", "R-oracle/oracle", 2000),
    ("... + anchor policy", "R-oracle/oracle@a", 2000),
    ("... + position gate", "R-oracle/oracle@ag", 2000),
    ("Trajectory nodes, all of the above", "T+oracle/oracle@ag", 2000),
    ("Trajectory nodes + check + anchor + position gate", "T+chk@ag", 2000),
    ("... with the median threshold, 5,000 nodes", "T+chk/q50@ag", 5000),
    ("**Label-free fixes**", None, None),
    ("Trajectory nodes + check + anchor policy", "T+chk@a", 2000),
    ("Trajectory nodes, consecutive-frame edges only + anchor", "T-only@a", 2000),
    ("Trajectory nodes + check (median threshold) + anchor", "T+chk/q50@a", 2000),
    ("Random nodes + check (median threshold) + anchor", "R-chk/q50@a", 2000),
    ("Trajectory nodes + check (median threshold) + anchor, 5,000 nodes", "T+chk/q50@a", 5000),
]


def agg(key, n, f):
    v = [f(runs[f"n{n}/ds{d}/{key}"]) for d in range(3)]
    return np.mean(v), min(v), max(v)


def pct(key, n, m):
    mu, lo, hi = agg(key, n, lambda r: r[m]["success"])
    return f"{100 * mu:.0f}% ({100 * lo:.0f}–{100 * hi:.0f})"


print("| Variant | Same room | Behind the wall | Graph edges truly executable | Wall-crossing graph edges | Forward / inverse per step |")
print("|---|---|---|---|---|---|")
for label, key, n in ROWS:
    if key is None:
        print(f"| {label} | | | | | |")
        continue
    prec = agg(key, n, lambda r: r["graph"]["edge_valid_frac"])[0]
    cw = agg(key, n, lambda r: r["graph"]["edges_cross_wall"])[0]
    if "/oracle" in key:
        cost = "–"
    else:
        f = agg(key, n, lambda r: r["same@20"]["plan_fwd"])[0]
        i = agg(key, n, lambda r: r["same@20"]["plan_inv"])[0]
        cost = f"{f:.0f} / {i:.0f}"
    print(f"| {label} | {pct(key, n, 'same@20')} | {pct(key, n, 'cross@80')} | {100 * prec:.0f}% | {cw:,.0f} | {cost} |")

# budget check: does 80 steps change anything vs 40?
diff = max(abs(r["cross@80"]["success"] - r["cross@40"]["success"]) for r in runs.values())
print(f"\nmax |success@80 - success@40| over all runs: {diff:.2f}")
print("trajectory data:", {k: (v["visit_both_rooms"], v["door_states"]) for k, v in R["data"].items()},
      "(trajectories visiting both rooms, door states)")
print("thresholds:", R["cal"], R["taus"], "r_reach", R["r_reach"])
# outcome breakdown of the old roadmap's behind-the-wall failures
for key in ("R-chk", "R-oracle", "T+chk"):
    tot = {}
    for d in range(3):
        for k, c in runs[f"n2000/ds{d}/{key}"]["cross@80"]["outcomes"].items():
            tot[k] = tot.get(k, 0) + c
    eps = [e for d in range(3) for e in runs[f"n2000/ds{d}/{key}"]["cross_episodes"] if not e["direct"] and e.get("has_path")]
    print(key, "cross outcomes (300 tasks):", tot, "| median planned path nodes", np.median([e["path_nodes"] for e in eps]),
          "| first hop invalid %.2f, last hop invalid %.2f, graph edge invalid %.2f" % (
              np.mean([not e["first_hop_valid"] for e in eps]), np.mean([not e["last_hop_valid"] for e in eps]),
              np.mean([not e["path_edges_valid"] for e in eps])))
