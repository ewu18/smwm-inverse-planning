# Experiment 4: Can the label-free roadmap get behind the wall once wall-crossing links are rare?

[← Experiment 3](exp03-objective-vs-environment.md) · [Index](../README.md#experiments) · [Experiment 5 →](exp05-robust-roadmaps.md)


**Correction to the previous experiment.** Finding 2 there said that, for planning, what matters is whether the twin lies outside the one-step radius `d_max`. That is wrong. `diag_twinedge.py` asks, for every state and its twin, whether the pair is inside `d_max` and whether the forward check (median threshold, as in the label-free roadmap) accepts it. In the dot world, 4–48% of twins are inside `d_max`, but the check accepts **none** of them. So a twin inside `d_max` is harmless as long as the forward check rejects it. The quantity that matters is how many wall-crossing links the label-free graph actually keeps. This experiment uses that count as its primary metric: the graph is built from the same roadmap data for every model, so the counts are comparable within a world, and paired by training seed.

| Model | Twin inside `d_max` | Forward check accepts the twin | True one-step edges accepted |
|---|---|---|---|
| Dot, seeds 0 / 1 / 2 | 48% / 4% / 5% | 0% / 0% / 0% | 47–49% |
| Car, i.i.d. data | 99–100% | 25% / 12% / 3% | 50–51% |
| Car, O0 (trajectory data) | 87–99% | 11% / 14% / 2% | 49–51% |
| Car, λ_ms = 10 | 93–99% | 1.5% / 6.3% / 2.3% | 50% |
| Allocentric car | 81–100% | 0.84% / 0.05% / 0.01% | 46–49% |

The exact-twin acceptance does not predict the graph's wall-crossing edge count well (it halves for λ_ms = 10 seed 1, but its graph keeps as many wall-crossing edges as O0), because roadmap nodes are rarely exact twins; most wall-crossing edges join near-twins (25–41 px apart, other headings).

## Part A: planning in the allocentric car world

The three allocentric models of the previous experiment, evaluated with RQ1–RQ3 and the five roadmap variants; no new training. Predictions fixed in advance: (A1) the label-free graph keeps fewer than 100 wall-crossing edges per roadmap-data seed; (A2) if aliasing is the main obstacle, label-free success behind the wall is above 0 and the position gate adds little; (A3) if data coverage is the main obstacle, failures are dominated by "no path". Action semantics differ from the egocentric car, so only comparisons inside this world are meaningful.

| | Seed 0 same room | Seed 0 behind wall | Seed 1 same room | Seed 1 behind wall | Seed 2 same room | Seed 2 behind wall |
|---|---|---|---|---|---|---|
| CEM (30 iterations) | 93% | 0% | 97% | 0% | 94% | 0% |
| Inverse only | 92% | 0% | 90% | 0% | 92% | 0% |
| Roadmap, no forward check | 92% | 0% | 87% | 0% | 89% | 0% |
| Roadmap + forward check (random nodes, default threshold) | 95% | 0% | 94% | 0% | 91% | 0% |

Roadmap variants (2,000 nodes), per roadmap-data seed 0 / 1 / 2:

| Variant | Seed 0 same room | Seed 0 behind wall | Seed 1 same room | Seed 1 behind wall | Seed 2 same room | Seed 2 behind wall |
|---|---|---|---|---|---|---|
| Trajectory nodes + check (median threshold) + anchor | 95 / 92 / 97% | 0 / 0 / 0% | 96 / 94 / 95% | 0 / 0 / 0% | 97 / 97 / 96% | 42 / 0 / 0% |
| Random nodes + check (median threshold) + anchor | 95 / 96 / 95% | 0 / 0 / 0% | 96 / 95 / 95% | 4 / 1 / 2% | 96 / 96 / 96% | 0 / 0 / 37% |
| Oracle: true edges and links + anchor | 98 / 99 / 97% | 39 / 34 / 37% | 98 / 96 / 94% | 56 / 74 / 69% | 98 / 96 / 96% | 81 / 95 / 35% |
| Label-free + position gate (diagnostic) | 95 / 91 / 97% | 73 / 48 / 75% | 95 / 95 / 95% | 55 / 64 / 23% | 97 / 97 / 96% | 63 / 63 / 75% |
| Oracle + position gate (diagnostic) | 98 / 98 / 97% | 95 / 99 / 82% | 98 / 96 / 95% | 55 / 55 / 83% | 98 / 97 / 96% | 72 / 99 / 67% |

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Wall-crossing edges kept, label-free graph (per data seed) | 1,148 / 1,189 / 3,457 | 70 / 50 / 234 | 34 / 52 / 143 |
| ... of which twin-like (25–41 px) | 1,145 / 1,184 / 3,454 | 65 / 48 / 218 | 34 / 52 / 142 |
| Exact-twin acceptance by the forward check (diag_twinedge.py) | 0.84% | 0.05% | 0.01% |
| Twin closer than a 4 px neighbour (diag_twin.py) | 55% | 2% | 18% |

![Experiment 4](../figs/exp4.png)

**Findings (Part A).**
1. **With the wall-crossing links removed, the label-free roadmap gets behind the wall.** With the position gate it reaches 65% / 47% / 67% (seed means; 23–75% per data seed). In the egocentric car, the same diagnostic reaches only 0–22%. This answers what the seed experiment could not: in this world, data coverage is not what stops the label-free roadmap.
2. **Without the gate it still fails** (0% / 0% / 14%), even in seeds 1 and 2 where the graph keeps only 34–234 wall-crossing edges among about 30,000 (A1 holds in 4 of 9 graphs). The only clear label-free successes (42% with trajectory nodes, 37% with random nodes, both in seed 2) come from that seed; the 42% is the graph with the fewest wall-crossing edges (34).
3. **Shortest-path planning amplifies rare false edges** (`diag_paths.py`, table below): in seed 1, 211 of the 223 behind-the-wall paths (95%) contain a false wall-crossing edge, although such edges are fewer than 1% of the graph. A wall-crossing edge is a shortcut, so the shortest path selects it. This is the same mechanism as the false links at the two ends of each path in the trajectory-roadmap experiment.
4. A2 and A3 both fail: the label-free roadmap is not above 0 in two of three seeds, the gate adds 47–65 points, and "no path" stays at 19–26% of tasks with or without the gate. Coverage is a real but secondary obstacle here.
5. The position gate no longer helps the oracle roadmap in seed 1 (66% without, 64% with), the least aliased seed, but helps a lot in seed 0 (37% → 92%), the most aliased one.

## Part B: reducing wall-crossing edges in the egocentric car without the one-step cost

Two new conditions, 3 seeds each, paired against O0 (trajectory data, no multi-step term):
- **B1**: λ_ms = 10 for epochs 1–10, then 0 (`train.py --ms_until 10`). Its first 10 epochs are identical to the λ_ms = 10 run.
- **B2**: λ_ms = 3, between the two values tested before.

Rule fixed in advance: "fixes" if every seed keeps at least 50% fewer wall-crossing edges than O0 **and** all cost conditions hold: one-step forward and inverse loss at most 1.5× O0's (per seed), and RQ1 CEM with 30 iterations (default start) and the same-room label-free roadmap within 5 points of O0. The design did not say whether the two planning conditions apply per seed or to the mean; before seeing the planning results we applied them to the 3-seed mean. "Reduces, with a cost" if only the edge condition holds; otherwise "no clear effect". All 6 models get RQ1–RQ3, the five roadmap variants and all diagnostics.

| Condition | Wall-crossing edges (s0 / s1 / s2) | Change vs O0 | Fwd loss / O0 | Inv loss / O0 | RQ1 CEM 30 iterations | Same-room label-free roadmap | Exact-twin acceptance |
|---|---|---|---|---|---|---|---|
| O0 (control) | 7,086 / 15,683 / 2,649 | – | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 89% (86 / 90 / 90) | 53% (59 / 38 / 63) | 11.4% / 13.7% / 1.8% |
| B1: λ_ms = 10 for epochs 1–10, then 0 | 2,096 / 17,271 / 4,354 | -70% / +10% / +64% | 0.95 / 1.07 / 1.20 | 1.06 / 1.01 / 1.09 | 87% (88 / 91 / 82) | 45% (55 / 38 / 41) | 3.4% / 11.6% / 5.4% |
| B2: λ_ms = 3 | 11,465 / 15,770 / 4,181 | +62% / +1% / +58% | 1.38 / 1.62 / 1.35 | 1.16 / 1.15 / 1.15 | 89% (86 / 89 / 93) | 36% (41 / 22 / 46) | 7.2% / 10.3% / 2.3% |
| Reference: λ_ms = 10 throughout (exploratory, exp. 3) | 2,657 / 15,638 / 3,164 | -63% / -0% / +19% | 2.25 / 2.85 / 2.91 | 1.56 / 1.44 / 1.58 | 78% (77 / 75 / 82) | 28% (34 / 21 / 30) | 1.5% / 6.3% / 2.3% |

| Roadmap variant (mean over 3 data seeds; per training seed) | O0 (control) same room | O0 (control) behind wall | B1 same room | B1 behind wall | B2 same room | B2 behind wall | Reference same room | Reference behind wall |
|---|---|---|---|---|---|---|---|---|
| Trajectory nodes + check (median threshold) + anchor | 53% (59 / 38 / 63) | 0% (0 / 0 / 0) | 45% (55 / 38 / 41) | 0% (0 / 0 / 0) | 36% (41 / 22 / 46) | 0% (0 / 0 / 0) | 28% (34 / 21 / 30) | 0% (0 / 0 / 0) |
| Random nodes + check (median threshold) + anchor | 51% (58 / 36 / 58) | 0% (0 / 0 / 0) | 39% (50 / 29 / 39) | 0% (0 / 0 / 0) | 34% (41 / 20 / 43) | 0% (0 / 0 / 0) | 22% (30 / 15 / 20) | 0% (0 / 0 / 0) |
| Oracle: true edges and links + anchor | 77% (78 / 73 / 81) | 33% (32 / 21 / 47) | 77% (79 / 78 / 75) | 31% (40 / 24 / 31) | 77% (76 / 74 / 81) | 38% (39 / 31 / 42) | 76% (78 / 74 / 75) | 34% (43 / 26 / 32) |
| Label-free + position gate (diagnostic) | 53% (58 / 40 / 61) | 14% (20 / 0 / 22) | 45% (55 / 38 / 42) | 7% (19 / 0 / 3) | 36% (40 / 23 / 46) | 5% (4 / 1 / 9) | 28% (36 / 19 / 30) | 1% (3 / 0 / 0) |
| Oracle + position gate (diagnostic) | 78% (78 / 73 / 81) | 41% (41 / 32 / 50) | 77% (79 / 77 / 75) | 40% (42 / 39 / 38) | 77% (76 / 74 / 81) | 40% (45 / 32 / 42) | 76% (78 / 73 / 75) | 34% (44 / 24 / 33) |

**Verdicts (pre-registered rule).** Both **no clear effect**.
- B1 keeps the one-step losses (0.95–1.20× O0) and CEM (87% vs 89%), but halves the wall-crossing edges only in seed 0 (−70%, +10%, +64%), and the same-room label-free roadmap drops 8 points (53% → 45%). Switching the multi-step term off restores one-step accuracy; the room separation does not reliably survive.
- B2 increases the wall-crossing edges in two seeds (+62%, +1%, +58%), its forward loss in seed 1 is 1.62× O0, and the same-room label-free roadmap drops 17 points.
- Across all conditions, the wall-crossing edge count is dominated by the training seed (seed 1 keeps 15,000–17,000 in every condition), and no egocentric model keeps fewer than 2,096 (sum over the 3 data seeds), against 354 and 229 for allocentric seeds 1 and 2 (seed 0: 5,794).

## Where the false edges are

`diag_paths.py` re-runs the label-free roadmap (T+chk/q50@a) on the 300 behind-the-wall tasks of every model and checks each planned path; its success counts match the stored results.

| Model | Successes | No path | Planned paths | ... with a false wall-crossing edge | ... false edge only inside a room | ... false first hop |
|---|---|---|---|---|---|---|
| car_allo_s1 | 0 | 77 | 223 | 211 (95%) | 12 | 110 |
| car_allo_s0 | 0 | 59 | 241 | 159 (66%) | 59 | 167 |
| car_allo_s2 | 42 | 58 | 242 | 197 (81%) | 45 | 133 |
| car_s0 | 0 | 22 | 272 | 155 (57%) | 24 | 157 |
| car_s1 | 0 | 73 | 221 | 132 (60%) | 51 | 121 |
| car_s2 | 0 | 30 | 270 | 206 (76%) | 25 | 111 |
| car_o0_s0 | 0 | 23 | 271 | 160 (59%) | 37 | 141 |
| car_o0_s1 | 0 | 75 | 225 | 115 (51%) | 58 | 132 |
| car_o0_s2 | 0 | 27 | 273 | 174 (64%) | 33 | 115 |
| car_o1l10_s0 | 0 | 50 | 247 | 180 (73%) | 45 | 164 |
| car_o1l10_s1 | 0 | 74 | 226 | 143 (63%) | 49 | 168 |
| car_o1l10_s2 | 0 | 77 | 223 | 170 (76%) | 42 | 160 |
| car_o1l10u10_s0 | 0 | 30 | 270 | 197 (73%) | 31 | 109 |
| car_o1l3_s0 | 0 | 79 | 221 | 132 (60%) | 45 | 137 |
| car_o1l10u10_s1 | 0 | 66 | 234 | 144 (62%) | 46 | 141 |
| car_o1l3_s1 | 0 | 95 | 205 | 130 (63%) | 49 | 138 |
| car_o1l10u10_s2 | 0 | 88 | 212 | 146 (69%) | 38 | 109 |
| car_o1l3_s2 | 0 | 38 | 262 | 208 (79%) | 34 | 126 |

In the egocentric car, 51–79% of the planned paths contain a false wall-crossing edge, and most of the rest fail on a false edge inside a room or a false first hop (agent → first node). So in the egocentric car, removing the wall-crossing edges would not be enough: the gated label-free roadmap reaches only 1–14% there (condition means), against 47–67% in the allocentric car, where the inverse model alone already solves 90–92% of same-room tasks (egocentric car: 7–15%).

**Caveats.**
- The allocentric world changes the action semantics as a package (world-frame moves, heading follows motion), so Part A says what happens *when* wall-crossing links are rare, not how to make them rare in the egocentric car.
- 3 training seeds per condition; the allocentric seeds differ a lot from each other.
- The B1 switch point (10 + 10 epochs) was not tuned; other schedules might behave differently.
- `plan_eval.py` needed a one-line fix to run in the allocentric world (a cosine diagnostic subtracted whole states, which there include a heading); results in the other worlds are unaffected.

**Next.** (a) Make the label-free graph robust to a few false edges rather than trying to remove them all: for example, penalise edges by their check error instead of a hard threshold, or require two independent checks (forward check and a reverse inverse-model check) on long-range edges. (b) In the egocentric car, the weak inverse model (7–15% alone) is a second, separate bottleneck. The next experiment takes up (a).

---

[← Experiment 3](exp03-objective-vs-environment.md) · [Index](../README.md#experiments) · [Experiment 5 →](exp05-robust-roadmaps.md)
