# Inverse-Dynamics-Assisted Planning in Sensorimotor World Models

A small follow-up study on **Sensorimotor World Models (SMWM)** ([Ivashkov, Balestriero & Schölkopf, 2026](https://arxiv.org/abs/2606.20104)), prepared for an "Academic Researcher" presentation in a computer vision seminar.

SMWM trains an encoder, a forward model `g(z, a)` and an inverse model `h(z, z')` jointly; the inverse loss is what prevents latent collapse. At planning time, however, the paper only uses the forward model inside CEM (Cross-Entropy Method). The authors note that *"inverse models themselves could be integrated into latent or hierarchical planners to reduce reliance on long autoregressive forward rollouts."* This repository tests that idea on toy environments.

> **Scope.** Everything here is a toy prototype: 64×64 pixel worlds, CPU-scale training, 1–3 training seeds. It is not an evaluation on the paper's environments (Reacher, Push-T, OGBench-Cube).

![Proposed architecture](figs/arch.png)

## Idea

Training is unchanged. At planning time, the three trained modules are recombined:

| Planning-time change | SMWM property it relies on |
|---|---|
| The second frame becomes the next waypoint `z*` on a roadmap of encoded dataset states | the latent is map-like |
| The inverse model proposes the action `â = h(z, z*)` | actions act as displacements in the latent |
| The forward model checks the proposal: `‖g(z, â) − z*‖ < τ` | `h` and `g` share one latent |

## Research questions

The inverse model is trained only as a regularizer. Without extra training, can it make planning cheaper, reach farther goals, and recognize when it fails?

- **RQ1 Efficiency.** Can inverse proposals reduce the search cost of CEM?
- **RQ2 Far goals.** Can subgoals on a latent roadmap of dataset states reach goals behind obstacles?
- **RQ3 Reliability.** When do inverse proposals fail, and can the forward model detect it?

## Setup

- **Model:** the official SMWM toy code and loss (`third_party/smwm_toy/models.py`; CNN encoder, MLP forward and inverse models, λ = 10), trained on 50k random transitions for 20 epochs.
- **Dot world** (`env.py`): two rooms joined by a doorway; an action moves the agent by up to 8 px per axis and the wall blocks motion. Here an action *is* a displacement, the easiest case for an inverse model.
- **Car world** (`env_car.py`): same rooms, but the agent has one of 16 headings; an action is (turn up to ±90°, drive forward or backward up to 8 px). The same action moves the agent differently depending on its heading.
- **Planners** (`plan_eval.py`), 100 tasks per setting:
  - `cem`: CEM with a terminal latent goal cost, horizon H = 5, 300 samples, 30 elites. It executes all H planned actions, then replans.
  - `cem_inv`: the same CEM, initialised from an inverse-model rollout (initial std 0.5).
  - `inv_greedy`: no search; execute `h(z, z_goal)` every step.
  - `roadmap`: 800 dataset states (2,000 in the car world). Candidate edges link states whose latents are closer than `d_max`, and are kept only if the forward check passes. Plan on the shortest path, and let `h` steer to the next waypoint.
  - `roadmap_nochk`: the same roadmap without the forward check.
- **Thresholds:** `d_max` and `τ` are the 95th percentiles of the one-step latent displacement and of the forward-check error, measured on 5,000 freshly sampled real one-step transitions. No reachability labels or wall information are used.
- **Success:** the agent ends within 2 px of the goal. Budgets are 20 steps (same room) and 40 steps (behind the wall).

## Unit of compute

"Forward evaluations" count **single-step forward-model evaluations**: one batch of N latents through `g` for one step counts N, so an N × H rollout counts N × H. Inverse-model evaluations are counted separately. Numbers are **per planning call**, together with the number of environment steps executed per call.

| Planner | Forward / plan | Inverse / plan | Env steps / plan |
|---|---|---|---|
| CEM, 1 / 2 / 4 / 8 / 30 iterations | 1,500 / 3,000 / 6,000 / 12,000 / 45,000 | 0 | 5 |
| CEM from inverse proposal | the above + 5 | 5 | 5 |
| Inverse only | 0 | 1 | 1 |
| Roadmap + forward check (dot world, 3 seeds) | 61–94 | 62–95 | 1 |

The roadmap additionally costs 85–128 forward and inverse evaluations per task (finding nodes that can step into the goal), plus a one-time build cost of 70k–85k each (one check per candidate edge).

## Results: dot world (mean of 3 training seeds)

**RQ2: far goals.**

| Planner | Same room | Behind the wall |
|---|---|---|
| CEM | 97% | 0% |
| Inverse only | 100% | 0% |
| Roadmap, no forward check | 100% | 0% |
| Roadmap + forward check | 99% | **100%** |

In every seed, the forward check removes all roadmap edges that cross the wall (5k–16k per seed) and keeps 91–92% of the valid ones.

![RQ2 success](figs/rq2_success.png)
![RQ2 example](figs/rq2_anim.gif)

**RQ1: efficiency** (same-room tasks).

| Iterations | Forward / plan | CEM, default start | CEM from inverse proposal |
|---|---|---|---|
| 1 | 1,500 | 71.0% | 100.0% |
| 2 | 3,000 | 81.3% | 99.3% |
| 4 | 6,000 | 93.3% | 99.0% |
| 8 | 12,000 | 97.7% | 100.0% |
| 30 | 45,000 | 98.3% | 99.7% |

Inverse only (0 forward evaluations, 1 inverse evaluation) reaches 100%. The inverse start reaches 100% with about 8× fewer forward evaluations than the default start needs for 98%. In this world, though, the inverse model alone already solves the task, so RQ1 needs a harder environment (see the car world).

![RQ1 dot](figs/rq1_units_dot.png)

**RQ3: reliability.** Inverse proposals reach near, reachable targets 100% of the time, and far or behind-the-wall targets 0% of the time. The forward check flags 100% of the failing proposals and about 3% of the good ones.

![RQ3](figs/rq3_reliability.png)

## Why CEM fails behind the wall (dot world, seed 0)

The shortest detour through the doorway takes 6–12 steps (median 9), longer than H = 5. Longer horizons do not help:

| Variant | H = 5 | H = 10 | H = 15 | H = 20 |
|---|---|---|---|---|
| Executes H steps, then replans | 0% | 1% | 0% | 0% |
| Replans after every action | – | 0% | 0% | – |

Diagnostic (`diag_search_vs_model.py`): for each task, the true shortest detour (padded with zero actions to length H) is rolled through the forward model and compared with the sequence CEM chose.

- The true detour has the lower predicted terminal cost in only 3/100 tasks (H = 15) and 1/100 tasks (H = 20). The median predicted cost is 9.33 for the true detour and 0.10 for CEM's sequence (H = 15).
- None of CEM's sequences (0/100) actually end within 2 px of the goal.
- At the end of the true detour, the rolled-out latent is a median 3.23 away from the encoding of the true final state. For comparison, the median latent distance from start to goal is 4.09.

So the failure is **model rollout error, not search**: long autoregressive rollouts predict that wall-crossing plans reach the goal, and CEM exploits that. The roadmap only trusts one-step predictions.

## Results: car world (3 training seeds)

Mean over the 3 training seeds, with the per-seed values (seed 0 / 1 / 2) in brackets. Generated by `table_car_seeds.py`.

| | Same room | Behind the wall |
|---|---|---|
| CEM (30 iterations) | 92% (94 / 90 / 91) | 0% (0 / 0 / 0) |
| Inverse only | 12% (11 / 10 / 15) | 0% (0 / 0 / 0) |
| Roadmap, no forward check | 8% (5 / 10 / 8) | 0% (0 / 0 / 0) |
| Roadmap + forward check | 27% (30 / 23 / 29) | 0% (0 / 0 / 0) |

| Iterations | Forward / plan | CEM, default start | CEM from inverse proposal |
|---|---|---|---|
| 1 | 1,500 | 3% (1 / 6 / 2) | 26% (26 / 25 / 26) |
| 2 | 3,000 | 16% (19 / 18 / 12) | 44% (45 / 42 / 44) |
| 4 | 6,000 | 52% (54 / 49 / 53) | 70% (75 / 62 / 73) |
| 8 | 12,000 | 88% (87 / 86 / 90) | 87% (89 / 82 / 90) |
| 30 | 45,000 | 92% (95 / 91 / 89) | 91% (95 / 90 / 89) |

![RQ1 car](figs/rq1_units_car.png)
![Car example](figs/car_anim.gif)

- The inverse model alone is no longer enough (10–15%). As CEM's starting point, it still helps at small budgets in every seed (1 iteration: 25–26% vs 1–6%). The gap closes by 8 iterations.
- In every seed, the forward check flags all far and behind-the-wall proposals, and wrongly flags about 6% of good ones (6.0–6.5%).
- The roadmap breaks in every seed (23–30% same room, 0% behind the wall). We first guessed that randomly sampled states are rarely one step apart; the trajectory-roadmap experiment below rules this out. The main causes are false links at the two ends of each plan, and a latent that confuses the two rooms (in all 3 seeds; see the seed experiment below).
- Training notes: when the heading is drawn only as a 3-pixel nose, the inverse model does not learn at all, even when trained alone; the small encoder cannot see the heading. With a body colour per heading (the default, `CAR_COLOR=1`), joint training learns, but the inverse loss leaves chance level much later than in the dot world.

## Experiment: trajectory roadmaps in the car world

**Question.** Is the car-world roadmap failure caused by sparsity (random dataset states are rarely one step apart)? If so, nodes taken from trajectories, where consecutive frames are one-step edges by construction, should fix it.

**Setup** (`roadmap_traj.py`).
- Model: `car_s0.pt`, frozen; the same 100 same-room and 100 behind-the-wall tasks as above. Behind-the-wall tasks get 80 steps; with 40 steps, every success rate is within 1 point of the 80-step one.
- Nodes: 2,000, either sampled uniformly (as before) or from 40 random-walk trajectories of 50 states, with actions drawn like the training data. Some runs use 5,000 nodes. Each setting uses 3 seeds for the roadmap data.
- Graph edges: consecutive frames, near edges (latent distance < `d_max`) kept by the forward check, or both.
- An edge is *truly executable* if executing `h(z_i, z_j)` from node i's true state lands within 2 px of node j with the same heading.
- *Oracle diagnostics* use this ground truth to filter edges, or to filter the links from the agent's state into the graph and from the graph into the goal. They are not methods. They show what would happen if one failure cause were removed.
- *Label-free* variants use no ground truth. One of them uses a tighter forward-check threshold: the median of the check error on real one-step transitions, instead of the 95th percentile.

| Variant | Same room | Behind the wall | Graph edges truly executable | Wall-crossing graph edges | Forward / inverse per step |
|---|---|---|---|---|---|
| **As designed (original waypoint policy)** | | | | | |
| Random nodes + check (old roadmap) | 25% (22–30) | 0% (0–0) | 31% | 37,330 | 265 / 266 |
| Random nodes, true edges only | 29% (28–29) | 0% (0–0) | 100% | 1 | 250 / 251 |
| Trajectory nodes, consecutive-frame edges only | 25% (23–27) | 0% (0–0) | 99% | 0 | 238 / 239 |
| Trajectory nodes + checked near edges | 23% (20–27) | 0% (0–0) | 35% | 31,589 | 261 / 262 |
| Trajectory nodes + unchecked near edges | 8% (6–11) | 0% (0–0) | 7% | 299,783 | 0 / 1 |
| Trajectory nodes + true near edges | 24% (19–30) | 0% (0–0) | 100% | 0 | 241 / 242 |
| Random nodes + check, 5,000 nodes | 24% (15–29) | 0% (0–0) | 31% | 239,921 | 670 / 671 |
| **Oracle diagnostics** | | | | | |
| True edges + true links in/out of the graph | 58% (53–62) | 14% (11–19) | 100% | 1 | – |
| ... + anchor policy | 77% (74–82) | 10% (8–12) | 100% | 1 | – |
| ... + position gate | 77% (71–83) | 43% (27–55) | 100% | 1 | – |
| Trajectory nodes, all of the above | 77% (74–81) | 53% (35–65) | 100% | 0 | – |
| Trajectory nodes + check + anchor + position gate | 26% (19–30) | 7% (1–11) | 52% | 0 | 6 / 7 |
| ... with the median threshold, 5,000 nodes | 55% (51–58) | 30% (22–42) | 80% | 0 | 19 / 20 |
| **Label-free fixes** | | | | | |
| Trajectory nodes + check + anchor policy | 24% (15–32) | 0% (0–0) | 35% | 31,589 | 17 / 18 |
| Trajectory nodes, consecutive-frame edges only + anchor | 44% (44–45) | 0% (0–0) | 99% | 0 | 51 / 52 |
| Trajectory nodes + check (median threshold) + anchor | 55% (48–61) | 0% (0–0) | 65% | 4,910 | 51 / 52 |
| Random nodes + check (median threshold) + anchor | 53% (52–56) | 0% (0–0) | 59% | 6,210 | 56 / 57 |
| Trajectory nodes + check (median threshold) + anchor, 5,000 nodes | 54% (52–56) | 0% (0–0) | 62% | 31,735 | 67 / 68 |

Success rates are the mean over the 3 roadmap-data seeds, with the range in brackets (100 tasks each, 2,000 nodes unless stated). Costs are per environment step (one planning call per step). Oracle checks are not counted, so cost is omitted for oracle-link rows. Generated by `table_roadmap_traj.py`.

![Trajectory roadmap](figs/roadmap_traj.png)

**Findings.**

1. **Sparsity is not the cause.** Keeping only truly executable graph edges does not help (29% same room, 0% behind the wall). Neither do trajectory edges or 5,000 nodes.
2. **The failing hops are at the two ends of each plan.**
   - Plans behind the wall have a median of only 2 nodes. In 76% of them, the first hop (agent → graph) is not executable; in 76%, the last hop (graph → goal) is not executable. Both hops are judged at run time by the forward check.
   - The planner picks the cheapest link out of hundreds of candidates, so it systematically selects the check's false positives. This is the same mechanism as CEM exploiting rollout error.
   - The base rate makes this worse. In the car world, only 6% of near candidates are truly one step apart (64–77% in the dot world). Check precision therefore falls to 31% (97–98% in the dot world).
3. **The original waypoint policy deadlocks.** Even with every edge and link true, agents get stuck next to a node they have already reached (within 2 px), because the graph edge from that node is not executable from their slightly-off state. The *anchor* policy fixes this: within the "same state" radius of a node, it follows that node's graph edge instead of re-linking. Same-room success rises from 58% to 77% with oracle links, and from 32% to 55% with the median-threshold check (the latter row without the anchor policy is in `results/roadmap_traj_car_s0.json`).
4. **The car model's latent confuses the two rooms** (`diag_alias.py`).
   - For 47% of query states, the latent-nearest state more than 4 px away lies in the other room, about 28–38 px to the side. In the dot world this happens for under 1% of queries (all 3 seeds).
   - A linear probe predicts x from the car latent with R² = 0.73; in the dot world, R² = 0.99.
   - The forward check cannot see this aliasing, because `g` and `h` share the latent. A self-consistency check detects disagreement between the models, not a representation that confuses two places.
   - Restricting every latent-neighbour query to candidates within 10 px of the true position (a *position gate*, a coarse-position oracle with no wall, heading or reachability information) raises behind-the-wall success from 10% to 43% with true edges, and from 0% to 30% with the label-free check at 5,000 nodes.
5. **Even with every oracle, only about half of the behind-the-wall tasks succeed** (43–53%). A plausible remaining cause is heading resolution: 86% of one-step heading changes (22.5°) fall inside the latent "same state" radius, which is the 95th percentile of the latent distance for position shifts of at most 2 px.
6. **Label-free result.** The best label-free roadmap reaches 53–55% in the same room, at about 51 forward and 52 inverse evaluations per step. For comparison, inverse only reaches 11%, and CEM with 30 iterations reaches 94% at about 10k forward evaluations per step. But label-free roadmaps never reach goals behind the wall.
7. **Coverage.** Random walks of 50 steps rarely pass the doorway: only 0–3 of 40 trajectories visit both rooms. Consecutive-frame edges alone therefore never connect the rooms. This is a data-coverage problem (the next experiment).

**Caveats.** This experiment uses only the `car_s0` model. The next experiment repeats the key variants on two more training seeds and finds room aliasing in all three. The oracle and position-gate rows are diagnostics, not planners. Goals are encoded with a heading, but success only checks position (unchanged from the earlier runs, for comparability).

## Experiment: is the room aliasing specific to one seed?

**Question.** The `car_s0` latent confuses the two rooms. Three explanations are possible:
1. *Seed accident:* other seeds do not alias.
2. *Under-training:* the inverse loss leaves chance level late (epoch 4), so 20 epochs may not be enough to separate the rooms.
3. *Objective:* in the car world, the inverse loss mainly needs heading and local motion. Absolute position matters only for transitions blocked by the wall (11%), and the two rooms look like shifted copies of each other, so nothing pushes the encoder to separate them.

More seeds separate (1) from (2) and (3). Snapshots during training separate (2) from (3).

**Setup.**
- Two more car models, `car_s1` and `car_s2`, with the same recipe as `car_s0` (λ = 10, 20 epochs, 50k transitions, no warmup). The seed changes both the initialisation and the training data. Checkpoints are also kept at epochs 5, 10 and 15 (`train.py --snap`).
- `car_s0` was retrained with snapshots. The rerun is bit-identical to the original (same loss log, maximum weight difference 0.0), so its snapshots (`car_s0_ep5/10/15.pt`) trace the original training.
- One extra run continues seed 1 to 60 epochs (`car_s1_e60`). Its first 20 epochs are identical to `car_s1`, since the learning rate is constant.
- Every model is re-evaluated on RQ1–RQ3 with the same tasks (results above), and on five roadmap variants from the previous experiment with 3 roadmap-data seeds.
- **Rules fixed before running.**
  - A seed counts as failed training if its inverse loss is still above 0.05 at epoch 20. No seed failed (final inverse loss 0.0060–0.0071).
  - A model counts as *aliased* if, for more than 10% of query states, the latent-nearest state more than 4 px away lies in the other room, or if a linear probe predicts x with R² < 0.9.
- A second diagnostic (`diag_twin.py`) asks two questions separately.
  - Is the room *decodable* from the latent? A logistic-regression probe is trained on 80% of states and tested on the rest.
  - Is the room *salient* in latent distance? Each state's *twin* is the same y and heading in the other room, 33 px to the side. The diagnostic checks how often the twin is closer in latent space than a same-room state 4 px away.

**Aliasing at the end of training** (`diag_alias.py`):

| Model | Nearest far state in other room | Probe R² (x) | Aliased? |
|---|---|---|---|
| car, seed 0 | 46.8% | 0.73 | yes |
| car, seed 1 | 25.8% | 0.87 | yes |
| car, seed 2 | 26.8% | 0.87 | yes |
| car, seed 1, trained to 60 epochs | 24.0% | 0.897 | yes |
| dot, seeds 0 / 1 / 2 | 0.8% / 0.2% / 0.5% | 0.99 / 1.00 / 1.00 | no |

**Decodable but not salient** (`diag_twin.py`):

| Model | Epoch | Room probe accuracy | Twin closer than a 4 px neighbour | Median twin / 4 px distance ratio |
|---|---|---|---|---|
| dot, seeds 0 / 1 / 2 | 20 | 100% / 100% / 100% | 0% / 0% / 0% | 2.65 / 4.02 / 3.92 |
| car, seed 0 | 5 / 10 / 20 | 99.0% / 94.1% / 96.0% | 54% / 61% / 63% | 0.96 / 0.84 / 0.83 |
| car, seed 1 | 5 / 10 / 20 | 99.8% / 99.9% / 99.9% | 34% / 46% / 45% | 1.12 / 1.04 / 1.06 |
| car, seed 2 | 5 / 10 / 20 | 98.8% / 99.4% / 99.6% | 35% / 48% / 49% | 1.12 / 1.02 / 1.01 |
| car, seed 1, trained to 60 epochs | 20 / 40 / 60 | 99.9% / 100.0% / 100.0% | 45% / 44% / 43% | 1.06 / 1.07 / 1.07 |

![Aliasing over training](figs/alias_seeds.png)

**Roadmap variants per training seed** (mean over 3 roadmap-data seeds, range in brackets; 2,000 nodes):

| Variant | Seed 0 same room | Seed 0 behind wall | Seed 1 same room | Seed 1 behind wall | Seed 2 same room | Seed 2 behind wall |
|---|---|---|---|---|---|---|
| Trajectory nodes + check (median threshold) + anchor | 55% (48–61) | 0% (0–0) | 41% (37–45) | 0% (0–0) | 68% (62–74) | 0% (0–0) |
| Random nodes + check (median threshold) + anchor | 53% (52–56) | 0% (0–0) | 33% (27–37) | 0% (0–0) | 63% (57–69) | 0% (0–0) |
| Oracle: true edges and links + anchor | 77% (71–82) | 25% (6–39) | 76% (75–77) | 26% (14–37) | 83% (78–90) | 36% (18–56) |
| Label-free + position gate (diagnostic) | 58% (54–60) | 3% (0–7) | 38% (34–41) | 0% (0–0) | 70% (67–74) | 13% (0–36) |
| Oracle + position gate (diagnostic) | 77% (74–81) | 53% (35–65) | 76% (74–78) | 36% (13–59) | 83% (80–89) | 41% (22–65) |

**Findings.**

1. **Not a seed accident.** All three car models are aliased under the rule fixed in advance; none of the three dot models is. Seed 0 is the most aliased (47% vs 26–27%).
2. **Not under-training (within the range tested).** The twin is already closer than a 4 px neighbour for 34–54% of states at epoch 5. The fraction rises until epoch 10 and then changes by at most 2 points until epoch 20, while the inverse loss keeps falling (0.012 → 0.007 for seed 1). Training seed 1 for 3 times as long (60 epochs) halves the inverse loss again (0.0071 → 0.0034) but leaves the aliasing in place: the twin is still closer than a 4 px neighbour for 43% of states, and 24% of nearest far states lie in the other room. Much longer training cannot be ruled out, but there is no sign of a trend. Longer training does not sharpen heading in latent distance either: the share of one-step heading changes that fall inside the "same state" radius rises from 83% (epoch 20) to 98% (epoch 60).
3. **The room is encoded, but it is tiny in latent distance.** A linear probe reads the room with 94–100% accuracy at every checkpoint. But the twin in the other room is about as close as a state 4 px away (median ratio 0.83–1.12), while in the dot world it is 2.6–4.0 times farther. The one-step radius `d_max` is about 3 times the 4 px distance, so about 48% of the states within `d_max` of a query lie in the other room in every car model. Planners that rely on latent distance (roadmap links, waypoint checks, CEM's terminal cost) therefore cannot tell the rooms apart, even though the information is there.
4. **The planned causal test is inconclusive.** The test needed some seeds with aliasing and some without; all three are aliased. In every seed, the label-free roadmap reaches 0% behind the wall.
5. **Removing aliasing exposes the coverage problem.** The position gate raises the oracle roadmap behind the wall in every seed (25 → 53%, 26 → 36%, 36 → 41%; ranges are wide), but barely helps the label-free roadmap (0 → 3%, 0 → 0%, 0 → 13%). Without the gate, 74–91% of the label-free behind-the-wall tasks (all of which fail) plan through a false edge. With the gate, most false wall-crossing links disappear, and 55–63% of the tasks then have no path at all: random-walk data rarely crosses the doorway (previous experiment, finding 7).
6. **Same-room roadmap success varies across seeds (41–68%) and does not follow the aliasing level.** Seeds 1 and 2 are equally aliased but reach 41% and 68%.
7. **RQ1–RQ3 conclusions hold in all seeds** (tables in the car-world section above).

**Caveats.**
- Three seeds of one toy environment. "Recurring in this setup" is the strongest claim the data supports. It cannot separate the SMWM objective from the environment: the rooms are shifted copies of each other, and heading is drawn as colour. The dot world, with the same objective, does not alias.
- The twin diagnostic uses the known room offset; like the oracle rows, it is a diagnostic, not part of any planner.
- The nearest-neighbour metric in `diag_alias.py` under-reports aliasing early in training (2–5% at epoch 5 for seeds 1 and 2), when the twin metric already shows 34–35%. At epoch 5, the latent is coarse overall, so the nearest state more than 4 px away usually lies within 5 px horizontally, in the same room (364–392 of 400 queries). The aliasing rule was applied to the final models.

**Next.** The two open questions are now (a) whether aliasing comes from the objective or the environment (for example, rooms that are not copies of each other, or a multi-step inverse / temporal term in the loss), and (b) data coverage at the doorway.

## Limitations

- Toy environments, 64×64 pixels; 3 training seeds per world.
- Roadmap nodes are sampled uniformly over free states, including the doorway. Real offline data may not cover such bottlenecks.
- The CEM setup (H = 5, 300 samples, 30 iterations) is the one used here, not necessarily the paper's.
- The car world draws the heading as colour as well as a nose, to make it visible to the small official encoder.
- All three car-world models confuse the two rooms in their latents (see the seed experiment). The trajectory-roadmap experiment uses only seed 0.

## Reproduce

```bash
pip install -r requirements.txt

# dot world: train three seeds, then evaluate (results -> results/, checkpoints -> checkpoints/)
for s in 0 1 2; do
  python train.py --seed $s --out model_s$s.pt
  python plan_eval.py --model model_s$s.pt --out results_s$s.json
done
for s in 0 1 2; do python cem_inv30.py model_s$s.pt cem_inv30_s$s.json; done

# car world: train three seeds (snapshots at epochs 5, 10, 15), then evaluate
for s in 0 1 2; do
  SMWM_ENV=env_car python train.py --seed $s --out car_s$s.pt --snap 5,10,15
  SMWM_ENV=env_car python plan_eval.py --model car_s$s.pt --out results_car_s$s.json
  SMWM_ENV=env_car python cem_inv30.py car_s$s.pt cem_inv30_car_s$s.json
done

# figures (after the car runs, since fig_rq1_units.py plots both worlds)
python figs.py && python fig_rq1_units.py && python fig_arch.py && python fig_env.py

# CEM diagnostics and compute accounting (dot world)
python horizon_sweep.py 0; python horizon_sweep2.py 0; python diag_search_vs_model.py 0
for s in 0 1 2; do python count_units.py model_s$s.pt; done

# trajectory roadmaps in the car world (CPU, about 2-3 hours for everything)
SMWM_ENV=env_car python roadmap_traj.py --nodes 2000 --dseeds 0,1,2 --variants all
SMWM_ENV=env_car python roadmap_traj.py --nodes 5000 --dseeds 0,1,2 --variants R-chk,R-chk@a,T-only@a,T+chk@a,T+chk/q50@a,T+oracle/oracle@a,R-chk@ag,T-only@ag,T+chk@ag,T+chk/q50@ag,T-only/q50@ag,T+oracle/oracle@ag
python table_roadmap_traj.py && python fig_roadmap_traj.py
for s in 0 1 2; do python diag_alias.py model_s$s.pt; done; SMWM_ENV=env_car python diag_alias.py car_s0.pt

# seed experiment: aliasing diagnostics, 60-epoch run, roadmap variants on seeds 1 and 2
# (car_s0_ep*.pt come from a bit-identical rerun of seed 0 with --snap; see results/train_car_s0_rerun.log)
SMWM_ENV=env_car python train.py --seed 1 --epochs 60 --out car_s1_e60.pt --snap 20,40
for s in 0 1 2; do python diag_twin.py model_s$s.pt; done
for m in car_s0 car_s1 car_s2; do for suf in _ep5 _ep10 _ep15 ""; do
  SMWM_ENV=env_car python diag_alias.py $m$suf.pt; SMWM_ENV=env_car python diag_twin.py $m$suf.pt; done; done
for m in car_s1_e60_ep20 car_s1_e60_ep40 car_s1_e60; do
  SMWM_ENV=env_car python diag_alias.py $m.pt; SMWM_ENV=env_car python diag_twin.py $m.pt; done
for s in 1 2; do SMWM_ENV=env_car python roadmap_traj.py --model car_s$s.pt --nodes 2000 --dseeds 0,1,2 \
  --variants T+chk/q50@a,R-chk/q50@a,T+oracle/oracle@a,T+chk/q50@ag,T+oracle/oracle@ag; done
python table_car_seeds.py && python fig_alias_seeds.py

# animations
python anim.py dot; python anim.py car
```

Trained checkpoints are included in `checkpoints/` (about 1.7 MB each), and all evaluation outputs and logs are in `results/`. Everything runs on CPU. Training takes about 20–60 minutes per model, and a full evaluation about 10–60 minutes, depending on contention.

## Files

| File | Purpose |
|---|---|
| `env.py`, `env_car.py` | Two-room dot world and car world (rendering, dynamics, task helpers) |
| `train.py` | Official SMWM loss on these worlds |
| `plan_eval.py` | Planners and RQ1–RQ3 evaluation |
| `count_units.py` | Compute accounting in the unit above |
| `horizon_sweep.py`, `horizon_sweep2.py`, `diag_search_vs_model.py` | CEM horizon sweeps and the search-vs-model diagnostic |
| `cem_inv30.py` | The 30-iteration inverse-start CEM point |
| `roadmap_traj.py`, `table_roadmap_traj.py`, `fig_roadmap_traj.py` | Trajectory-roadmap experiment in the car world: variants, tables, figure |
| `diag_alias.py` | Latent aliasing between the rooms, and heading resolution |
| `diag_twin.py` | Is the room decodable from the latent, and is it salient in latent distance? |
| `table_car_seeds.py`, `fig_alias_seeds.py` | Car-world tables across training seeds, and the aliasing-over-training figure |
| `diagnose.py` | Latent probe, PCA and roadmap connectivity |
| `figs.py`, `fig_rq1_units.py`, `fig_arch.py`, `fig_env.py`, `fig_latent.py`, `anim.py` | Figures and animations |
| `third_party/smwm_toy/` | Model definitions and schematic from the official SMWM repository (MIT) |

## Acknowledgements

The model definitions (`third_party/smwm_toy/models.py`) and the base schematic in `figs/arch.png` come from the official SMWM repository, [petr-ivashkov/sensorimotor-world-model](https://github.com/petr-ivashkov/sensorimotor-world-model), under the MIT license (see `third_party/smwm_toy/LICENSE`).

```bibtex
@misc{ivashkov2026sensorimotor,
  title         = {Sensorimotor World Models: Perception for Action via Inverse Dynamics},
  author        = {Ivashkov, Petr and Balestriero, Randall and Sch{\"o}lkopf, Bernhard},
  year          = {2026},
  eprint        = {2606.20104},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2606.20104}
}
```

## License

MIT; see `LICENSE`. Files in `third_party/` keep their original MIT license and copyright.
