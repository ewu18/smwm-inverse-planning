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

**Next.** The two open questions are now (a) whether aliasing comes from the objective or the environment, and (b) data coverage at the doorway. The next experiment takes up (a).

## Experiment: does the aliasing come from the objective or the environment?

**Question.** All three car models alias the rooms; no dot model does, although both use the same objective. What makes the difference? Two arms, 3 training seeds per condition, all on CPU.

**Why not "rooms that are not copies of each other".** The previous experiment suggested this, but it is a weak test. The observation is the whole 64×64 image, so a landmark is static background that appears in every frame whichever room the car is in. Two twin states differ only in where the car is drawn. And the dot world has the same copied rooms but does not alias. The relevant differences between the two worlds are (i) heading as a state drawn as body colour, and (ii) the action semantics.

**Arm E (environment): allocentric car** (`env_car_allo.py`). Same images, states and rendering as the car world. The action is a world-frame displacement (dx, dy) ∈ [−8, 8]², as in the dot world, and the heading turns to face the direction of motion (unchanged for moves under 1 px). Control: the existing i.i.d. car models `car_s0/1/2`. This arm changes a package, not one variable: the car is no longer driven along its heading, and the heading is no longer independently controlled.

**Arm O (objective): multi-step inverse.** The SMWM inverse loss is one-step. AC-State ([Lamb et al., 2022](https://arxiv.org/abs/2207.08229)) generalises it to a multi-step inverse model that predicts the first action from the observations at t and t + k, and [*Multistep Inverse Is Not All You Need*](https://arxiv.org/abs/2403.11940) combines that with a latent forward model, i.e. roughly SMWM with a multi-step inverse term.
- Data: 6,250 random-action trajectories of 8 steps (50,000 one-step transitions, as before), start states uniform (`train.py --traj 8`).
- **O0** (control): the official SMWM loss on the one-step transitions of these trajectories.
- **O1**: O0 + λ_ms · MSE(h_ms(z_t, z_{t+k}, k/8), a_t), k ~ U{2..8} (`--lam_ms`). h_ms is a separate head; planners still use the one-step h. MSE gives the conditional mean of an ambiguous first action; AC-State uses a classification loss.
- λ_ms was chosen on seed 0 from {1, 10} by a rule fixed in advance that uses no aliasing metric: the largest value whose epoch-20 one-step forward and inverse losses are both within 1.5× of O0 seed 0. λ_ms = 10 failed (forward loss 2.25×), λ_ms = 1 passed (1.25×, 1.08×), so O1 uses λ_ms = 1.
- λ_ms = 10 was then also trained on seeds 1 and 2 as an **exploratory** condition, added after seeing the seed-0 pilot. It is not part of the pre-registered comparison.

**Rules fixed in advance.** Primary metric: the fraction of states whose other-room twin is closer in latent space than a same-room state 4 px away, at epoch 20. A condition *removes* aliasing if every seed is below 10% and no seed is aliased under the old rule (`diag_alias.py`); it *reduces* it if its mean is at least 20 points below the control's and every seed is below the control's lowest seed; otherwise *no clear effect*. Downstream planning was to be run only if O1 removed or reduced aliasing.

**Results** (generated by `table_exp3.py`; per-seed values s0 / s1 / s2):

| Condition | Twin closer than 4 px (s0 / s1 / s2) | Mean | Twin / 4 px ratio | Room probe | Nearest far in other room | Probe R² (x) | Aliased (old rule) | Fwd loss | Inv loss | Twin distance / d_max (post hoc) |
|---|---|---|---|---|---|---|---|---|---|---|
| Car, i.i.d. data (existing) | 63% / 45% / 49% | 52% | 0.83 / 1.06 / 1.01 | 96% / 100% / 100% | 47% / 26% / 27% | 0.73 / 0.87 / 0.87 | 3/3 | 0.0020 / 0.0023 / 0.0015 | 0.0060 / 0.0071 / 0.0065 | 0.27 / 0.32 / 0.33 |
| Arm E: allocentric car | 55% / 2% / 18% | 25% | 0.94 / 2.17 / 1.58 | 100% / 100% / 100% | 42% / 1% / 10% | 0.94 / 0.96 / 0.96 | 1/3 | 0.0013 / 0.0015 / 0.0011 | 0.0089 / 0.0096 / 0.0092 | 0.32 / 0.70 / 0.56 |
| Arm O, O0: car, trajectory data | 42% / 46% / 29% | 39% | 1.17 / 1.06 / 1.32 | 100% / 100% / 100% | 37% / 27% / 24% | 0.84 / 0.90 / 0.86 | 3/3 | 0.0020 / 0.0024 / 0.0018 | 0.0083 / 0.0092 / 0.0084 | 0.36 / 0.34 / 0.41 |
| Arm O, O1: + multi-step inverse (λ_ms = 1) | 27% / 46% / 22% | 32% | 1.28 / 1.04 / 1.30 | 100% / 100% / 100% | 16% / 23% / 13% | 0.92 / 0.83 / 0.91 | 3/3 | 0.0025 / 0.0028 / 0.0019 | 0.0090 / 0.0099 / 0.0087 | 0.41 / 0.33 / 0.42 |
| Exploratory: + multi-step inverse (λ_ms = 10) | 2% / 5% / 1% | 3% | 1.55 / 1.39 / 1.46 | 100% / 98% / 100% | 0% / 2% / 0% | 0.89 / 0.80 / 0.90 | 3/3 | 0.0046 / 0.0069 / 0.0052 | 0.0130 / 0.0133 / 0.0132 | 0.59 / 0.53 / 0.56 |
| Dot world (existing) | 0% / 0% / 0% | 0% | | | | | 0/3 | | | 1.03 / 1.68 / 1.58 |

![Aliasing over training per condition](figs/exp3_alias.png)

**Verdicts (pre-registered rule).**
- Arm E vs the i.i.d. car: **no clear effect.** The mean falls from 52% to 25%, but seed 0 (55%) is above the control's lowest seed (45%). Seed 1 shows no aliasing at all (2%); seed 2 starts unaliased and drifts to 18%.
- O1 (λ_ms = 1) vs O0: **no clear effect.** The paired differences are −15, 0 and −7 points.
- O0 vs the i.i.d. car (trajectory data alone): **no clear effect** (mean 39% vs 52%).
- So the pre-registered downstream planning was not run.

**Exploratory: λ_ms = 10.** Under the same rule this condition *reduces* aliasing (2% / 5% / 1%; 0–2% of nearest far states in the other room). It is the only condition in which aliasing *decreases* during training (15–26% at epoch 5). It misses *removes* only because the x-probe R² is 0.80–0.90; both room-specific metrics are near zero, so x is probably encoded non-linearly rather than aliased. The cost: one-step forward loss 2.2–2.9× O0's and inverse loss 1.4–1.6×.

Because it gives the with/without-aliasing contrast that the seed experiment lacked, we ran the planning evaluation on O0 and λ_ms = 10 as an exploratory comparison, with the predictions fixed before running: (P1) fewer wall-crossing edges in the label-free graph; (P2) behind-the-wall failures shift from false edges to "no path"; (P3) behind-the-wall success may stay low because of coverage; (P4) same-room CEM and RQ1 lose at most 5 points.

| | O0 (trajectory data) same room | O0 (trajectory data) behind wall | λ_ms = 10 same room | λ_ms = 10 behind wall |
|---|---|---|---|---|
| CEM (30 iterations) | 91% (90 / 92 / 90) | 0% (0 / 0 / 0) | 86% (85 / 90 / 84) | 0% (0 / 0 / 0) |
| Inverse only | 9% (8 / 9 / 10) | 0% (0 / 0 / 0) | 9% (10 / 7 / 9) | 0% (0 / 0 / 0) |
| Roadmap + forward check | 20% (21 / 15 / 23) | 0% (0 / 0 / 0) | 16% (14 / 14 / 20) | 0% (0 / 0 / 0) |

| RQ1 iterations | O0 (trajectory data) default start | O0 (trajectory data) inverse start | λ_ms = 10 default start | λ_ms = 10 inverse start |
|---|---|---|---|---|
| 1 | 6% (5 / 7 / 6) | 24% (20 / 24 / 29) | 7% (9 / 9 / 3) | 27% (26 / 25 / 29) |
| 2 | 18% (17 / 17 / 19) | 44% (40 / 38 / 54) | 21% (26 / 15 / 21) | 41% (39 / 38 / 47) |
| 4 | 59% (63 / 56 / 57) | 74% (72 / 73 / 78) | 56% (48 / 55 / 66) | 69% (61 / 70 / 76) |
| 8 | 88% (85 / 90 / 88) | 88% (79 / 95 / 89) | 82% (72 / 84 / 89) | 82% (78 / 86 / 81) |
| 30 | 89% (86 / 90 / 90) | 90% (87 / 92 / 92) | 78% (77 / 75 / 82) | 86% (81 / 91 / 85) |

| Roadmap variant (2,000 nodes; mean over 3 training seeds x 3 data seeds) | O0 (trajectory data) same room | O0 (trajectory data) behind wall | λ_ms = 10 same room | λ_ms = 10 behind wall |
|---|---|---|---|---|
| Trajectory nodes + check (median threshold) + anchor | 53% (59 / 38 / 63) | 0% (0 / 0 / 0) | 28% (34 / 21 / 30) | 0% (0 / 0 / 0) |
| Random nodes + check (median threshold) + anchor | 51% (58 / 36 / 58) | 0% (0 / 0 / 0) | 22% (30 / 15 / 20) | 0% (0 / 0 / 0) |
| Oracle: true edges and links + anchor | 77% (78 / 73 / 81) | 33% (32 / 21 / 47) | 76% (78 / 74 / 75) | 34% (43 / 26 / 32) |
| Label-free + position gate (diagnostic) | 53% (58 / 40 / 61) | 14% (20 / 0 / 22) | 28% (36 / 19 / 30) | 1% (3 / 0 / 0) |
| Oracle + position gate (diagnostic) | 78% (78 / 73 / 81) | 41% (41 / 32 / 50) | 76% (78 / 73 / 75) | 34% (44 / 24 / 33) |

**Exploratory findings.**
1. **P1 fails.** Wall-crossing edges per training seed (mean over 3 data seeds): O0 2,362 / 5,228 / 883, λ_ms = 10 886 / 5,213 / 1,055. `diag_crosswall.py` shows that in every car model all of these edges join states about one room width apart (25–41 px); none joins states facing each other across the wall (≤ 16 px). So they are still twin edges.
2. **Why (corrected in the next experiment): the twin left the 4 px neighbourhood but not the one-step radius.** The roadmap considers every pair closer than `d_max`, the one-step latent displacement. The median twin distance is 1.03–1.68 × `d_max` in the dot world, but 0.27–0.41 × `d_max` in the i.i.d. car and O0 models and still only 0.53–0.59 × `d_max` with λ_ms = 10 (last column of the table above). We concluded that the relevant test is twin distance against `d_max`. **The next experiment shows this is wrong**: in the dot world up to 48% of twins are inside `d_max`, but the forward check rejects all of them; what matters is whether the check accepts the pair.
3. **P2 is weak.** "No path" rises from 23 to 50 and from 27 to 77 of 300 tasks in seeds 0 and 2, and is unchanged in seed 1 (75 vs 74). False edges still cause 74–82% of the failures.
4. **P4 fails: removing the aliasing this way costs planning quality.** CEM with 30 iterations drops from 89% to 78% (RQ1, default start), and the label-free roadmap in the same room from 53% to 28%. RQ3 flagging is unchanged (all far and behind-the-wall proposals flagged; 7–9% of good ones).
5. **One prediction does hold: the position gate stops helping the oracle roadmap.** With the gate, the oracle roadmap behind the wall gains 9 / 11 / 3 points for O0 and +1 / −2 / +1 for λ_ms = 10. This is consistent with the gate having nothing left to fix, but the O0 gains are small and the ranges wide.

**Caveats.**
- 3 seeds per condition, one toy environment; the arm E seeds disagree with each other, so the environment arm is inconclusive rather than negative.
- λ_ms = 10 was chosen after seeing the seed-0 pilot, and its planning comparison is exploratory.
- The multi-step inverse uses MSE on continuous actions; a classification loss on the discrete turn, as in AC-State, might behave differently.

**Next.** The next experiment uses the number of wall-crossing edges kept by the label-free graph as the target, and asks whether the roadmap works once they are rare.

## Experiment: can the label-free roadmap get behind the wall once wall-crossing links are rare?

**Correction to the previous experiment.** Finding 2 there said that, for planning, what matters is whether the twin lies outside the one-step radius `d_max`. That is wrong. `diag_twinedge.py` asks, for every state and its twin, whether the pair is inside `d_max` and whether the forward check (median threshold, as in the label-free roadmap) accepts it. In the dot world, 4–48% of twins are inside `d_max`, but the check accepts **none** of them. So a twin inside `d_max` is harmless as long as the forward check rejects it. The quantity that matters is how many wall-crossing links the label-free graph actually keeps. This experiment uses that count as its primary metric: the graph is built from the same roadmap data for every model, so the counts are comparable within a world, and paired by training seed.

| Model | Twin inside `d_max` | Forward check accepts the twin | True one-step edges accepted |
|---|---|---|---|
| Dot, seeds 0 / 1 / 2 | 48% / 4% / 5% | 0% / 0% / 0% | 47–49% |
| Car, i.i.d. data | 99–100% | 25% / 12% / 3% | 50–51% |
| Car, O0 (trajectory data) | 87–99% | 11% / 14% / 2% | 49–51% |
| Car, λ_ms = 10 | 93–99% | 1.5% / 6.3% / 2.3% | 50% |
| Allocentric car | 81–100% | 0.84% / 0.05% / 0.01% | 46–49% |

The exact-twin acceptance does not predict the graph's wall-crossing edge count well (it halves for λ_ms = 10 seed 1, but its graph keeps as many wall-crossing edges as O0), because roadmap nodes are rarely exact twins; most wall-crossing edges join near-twins (25–41 px apart, other headings).

### Part A: planning in the allocentric car world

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

![Experiment 4](figs/exp4.png)

**Findings (Part A).**
1. **With the wall-crossing links removed, the label-free roadmap gets behind the wall.** With the position gate it reaches 65% / 47% / 67% (seed means; 23–75% per data seed). In the egocentric car, the same diagnostic reaches only 0–22%. This answers what the seed experiment could not: in this world, data coverage is not what stops the label-free roadmap.
2. **Without the gate it still fails** (0% / 0% / 14%), even in seeds 1 and 2 where the graph keeps only 34–234 wall-crossing edges among about 30,000 (A1 holds in 4 of 9 graphs). The only clear label-free successes (42% with trajectory nodes, 37% with random nodes, both in seed 2) come from that seed; the 42% is the graph with the fewest wall-crossing edges (34).
3. **Shortest-path planning amplifies rare false edges** (`diag_paths.py`, table below): in seed 1, 211 of the 223 behind-the-wall paths (95%) contain a false wall-crossing edge, although such edges are fewer than 1% of the graph. A wall-crossing edge is a shortcut, so the shortest path selects it. This is the same mechanism as the false links at the two ends of each path in the trajectory-roadmap experiment.
4. A2 and A3 both fail: the label-free roadmap is not above 0 in two of three seeds, the gate adds 47–65 points, and "no path" stays at 19–26% of tasks with or without the gate. Coverage is a real but secondary obstacle here.
5. The position gate no longer helps the oracle roadmap in seed 1 (66% without, 64% with), the least aliased seed, but helps a lot in seed 0 (37% → 92%), the most aliased one.

### Part B: reducing wall-crossing edges in the egocentric car without the one-step cost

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

### Where the false edges are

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

## Experiment: making the label-free roadmap robust to a few false edges

**Question.** In the allocentric car, the label-free roadmap reaches 47–67% behind the wall once the position gate removes the wall-crossing links, but 0–14% without it, because shortest-path planning selects even a few dozen false shortcut edges. Can the roadmap be made robust to them **without labels and without retraining**? The same failure is described in the graph-planning literature: [Sparse Graphical Memory](https://arxiv.org/abs/2003.06417) (SGM; Emmons et al., 2020) notes that a single infeasible edge between distant states is exploited by the planner, and removes failed edges with "cleanup" rollouts; [Search on the Replay Buffer](https://arxiv.org/abs/1906.05253) (Eysenbach et al., 2019) uses ensembles of distance estimates to avoid such "wormholes".

**Variants** (`roadmap_robust.py`), all starting from the label-free roadmap of the previous experiments (`T+chk/q50@a`: 2,000 trajectory nodes, forward check with the median threshold, anchor policy, 3 roadmap-data seeds). The base variant reproduces the stored results task by task.
- **V1 soft cost:** edge cost = latent distance + hop × (1 + min(check error / τ, 1)), so edges with a check error near the threshold cost up to one extra hop. Form fixed in advance, not tuned.
- **V2 two-way check:** keep a near edge i → j only if j → i also passes the forward check (trajectory edges from the data are always kept). The candidate pairs are symmetric, so this needs no extra model calls.
- **V3 delete failed edges:** when the agent is on node i (within the "same state" radius) and steps along graph edge i → j, the edge is deleted and the cost-to-go recomputed if the agent's latent is not within the same-state radius of node j afterwards. This uses only the agent's own observation. **V3e** restores the graph for every task; **V3p** keeps the deletions for the following tasks (same-room tasks first, then behind-the-wall tasks, fixed order), closer to SGM's cleanup.
- **V2 + V3p.**
- Not tried: SGM's limit of k nearest successors per node; in an aliased latent the false near-twins are among the nearest neighbours.

**Rule fixed in advance** (per variant and world, 3 training seeds, each the mean of 3 roadmap-data seeds): *works* if the behind-the-wall mean is at least 30%, every training seed is above 0%, and same-room success is within 5 points of the base; *partial* if the behind-the-wall mean is at least 10 points above the base; otherwise *no clear effect*. Predictions: (P1) V2 keeps fewer wall-crossing edges; (P2) V3 helps more in the less aliased allocentric seeds 1 and 2 than in seed 0, because deciding "did I reach node j?" by latent distance can be fooled by aliasing; (P3) V1 alone has a small effect. Main world: the allocentric car (3 existing models); secondary: the egocentric car (`car_s0/1/2`). No model was retrained.

**Allocentric car** (generated by `table_exp5.py`; per training seed s0 / s1 / s2):

| Variant | Same room | Behind the wall | Wall-crossing edges (start → end of run) | Edges | Edges deleted (truly invalid) | Graph re-solves per behind-wall task |
|---|---|---|---|---|---|---|
| Base (label-free, T+chk/q50@a) | 95% (95 / 95 / 97) | 5% (0 / 0 / 14) | 6,377 → 6,377 | 30,766 | – | 0.0 |
| V1: soft edge cost | 96% (95 / 96 / 97) | 5% (0 / 1 / 14) | 6,377 → 6,377 | 30,766 | – | 0.0 |
| V2: two-way check | 89% (87 / 88 / 93) | 14% (0 / 16 / 24) | 635 → 635 | 5,928 | – | 0.0 |
| V3e: delete failed edges, per task | 96% (96 / 96 / 97) | 6% (0 / 2 / 16) | 6,377 → 6,377 | 30,766 | 15,618 (52%) | 17.2 |
| V3p: delete failed edges, persistent | 96% (96 / 96 / 97) | 31% (0 / 27 / 67) | 6,377 → 6,331 | 30,766 | 6,520 (54%) | 7.1 |
| V2 + V3p | 95% (94 / 95 / 96) | 21% (5 / 12 / 47) | 635 → 591 | 5,928 | 3,026 (40%) | 3.0 |

![Experiment 5](figs/exp5.png)

**Egocentric car:**

| Variant | Same room | Behind the wall | Wall-crossing edges (start → end of run) | Edges | Edges deleted (truly invalid) | Graph re-solves per behind-wall task |
|---|---|---|---|---|---|---|
| Base (label-free, T+chk/q50@a) | 55% (55 / 41 / 68) | 0% (0 / 0 / 0) | 30,659 → 30,659 | 28,122 | – | 0.0 |
| V1: soft edge cost | 57% (56 / 43 / 72) | 0% (0 / 0 / 0) | 30,659 → 30,659 | 28,122 | – | 0.0 |
| V2: two-way check | 50% (52 / 36 / 62) | 0% (0 / 0 / 0) | 9,198 → 9,198 | 12,863 | – | 0.0 |
| V3e: delete failed edges, per task | 61% (62 / 48 / 73) | 0% (0 / 0 / 0) | 30,659 → 30,637 | 28,122 | 7,528 (48%) | 7.2 |
| V3p: delete failed edges, persistent | 61% (62 / 48 / 73) | 0% (0 / 0 / 0) | 30,659 → 29,500 | 28,122 | 7,054 (45%) | 6.7 |
| V2 + V3p | 60% (59 / 47 / 72) | 0% (0 / 0 / 0) | 9,198 → 8,694 | 12,863 | 5,808 (39%) | 5.0 |

**Verdicts (pre-registered rule).**
- Allocentric car: **V3p works** (31%; 0.3% / 27% / 67%), **V2 + V3p is partial** (21%; 5% / 12% / 47%); V1, V2 and V3e show no clear effect.
- The V3p verdict needs a caveat: it passes "every seed above 0%" only through 1 success in 300 tasks for seed 0, and its mean is 1 point above the threshold. The "> 0%" condition fixed in advance was too weak; read V3p as working in two of three seeds.
- Egocentric car: no clear effect for any variant (0–0.3% behind the wall).

**Findings.**
1. **Persistent deletion of failed edges is the only variant that works, and it improves with use.** In seeds 1 and 2, behind-the-wall success over the fixed task sequence rises from about 0–27% to about 45–80% (rolling mean over 20 tasks, figure b), while same-room success is unchanged (96%). Deleting per task (V3e) does not help: within 80 steps the agent spends its budget discovering the same false edges again.
2. **P2 holds, but the explanation given here at first was wrong (corrected in the next experiment).** In seed 0 (twin closer than a 4 px neighbour for 55% of states), V3p reaches 0.3%. We first wrote that aliasing fools the latent check only in this seed; in fact the check accepts 97–100% of false wall-crossing edges in all three seeds, and V3p works in seeds 1 and 2 for a different reason (deleting the edges of nodes the agent wrongly believes it is on). The deletions themselves are imprecise: only 52–54% of the edges deleted by V3e and V3p are truly invalid (40% for V2 + V3p) (labels used for this diagnostic only), and V3p deletes only 46 of 6,377 wall-crossing edges, so its success comes mostly from deleting the few edges that the plans actually use.
3. **P1 holds, but V2 costs too much.** The two-way check removes 90% of the wall-crossing edges (6,377 → 635) but also 81% of all edges, so same-room success drops 6 points and, in seed 1, "no path" rises (77 → 117 of 300 tasks); behind the wall it reaches 14% (0% / 16% / 24%).
4. **V2 + V3p over-prunes.** On the already sparse two-way graph, wrong deletions disconnect the rooms ("no path" rises to 131–223 of 300 tasks), although this is the only variant with more than one success in seed 0 (5%).
5. **P3 holds:** the soft cost changes almost nothing (5%, as the base).
6. **Egocentric car: nothing reaches behind the wall**, as expected from its weak inverse model. V3 deletion does raise same-room success there from 55% to 61%.

**Caveats.**
- Only the 3 allocentric models; their seeds differ a lot, and the main positive result comes from two of them.
- V3p depends on the task order and lets the agent learn from earlier tasks; it is an online method and should be compared with other methods that learn from experience, not with one-shot planners.
- The check that decides a deletion uses the same latent that aliases; it accepts almost every false wall-crossing edge in all three seeds (next experiment).
- Deletions are permanent; with 46% of V3p's deleted edges truly valid, a longer task sequence could eventually disconnect the graph. A version that restores edges after a while was not tested.

**Next.** (a) Make the deletion check robust to aliasing, e.g. require the agent's latent to match node j *and* the forward model's prediction for the action taken. (b) Test V3p over a longer task sequence, with edge restoration. (c) The egocentric car needs a better local controller before any graph method can help. The next experiment takes up (a).

## Experiment: deletion rules aimed at mislocalisation

**Correction to the previous experiment.** Finding 2 there said that deletion fails in seed 0 because aliasing fools the latent check. A diagnostic run afterwards (`diag_verify.py`) shows that the check is fooled in **all three** seeds. On a held-out roadmap-data seed (9; the planning evaluations use 0–2), every wall-crossing edge and 6,000 other edges were executed once from the source node. The V3 check ("is the agent's latent within the same-state radius of node j?") accepts 97–100% of the false wall-crossing edges in every seed. No other single-step, label-free check separates them well either (thresholds calibrated without labels on 5,000 random real transitions):

| Check | Accepts false wall-crossing edges (s0 / s1 / s2) | Accepts other invalid edges | Rejects valid edges |
|---|---|---|---|
| arrive (V3) | 97% / 100% / 100% | 99% / 99% / 99% | 0% / 0% / 0% |
| inv_err <= q50 | 35% / 9% / 19% | 49% / 45% / 50% | 37% / 38% / 38% |
| inv_err <= q95 | 91% / 84% / 99% | 93% / 94% / 95% | 1% / 0% / 0% |
| fwd_err <= q50 | 74% / 71% / 92% | 66% / 67% / 74% | 14% / 18% / 15% |
| fwd_err <= q95 | 99% / 100% / 100% | 98% / 98% / 99% | 1% / 1% / 1% |
| pix >= q50 | 12% / 0% / 3% | 36% / 39% / 39% | 66% / 65% / 67% |
| pix >= q5 | 68% / 44% / 41% | 86% / 84% / 88% | 17% / 18% / 18% |

So V3p does not work by catching the false edges. Logging every deletion shows what it does: **89% of V3p's deletions (all 9 allocentric graphs; table below) happen while the agent is actually in the other room than the node it believes it is on**. The agent locates itself by the nearest node in latent space, often lands on a node across the wall, then fails to follow that node's outgoing edges, and deletes them, although about half are valid. Repeating this removes the mislocalised nodes from the plans. Seed 0 has 16–25 times more wall-crossing edges than seeds 1 and 2 (5,794 vs 354 and 229), which is the more likely reason the same mechanism does not help there within 100 tasks.

**Question.** Can a deletion rule aimed at this mislocalisation delete the false edges themselves, and help in seed 0? No labels, no retraining; the same models, tasks and roadmap-data seeds as the previous experiment.

**Variants** (`roadmap_robust.py --exp6`; all delete persistently, like V3p):
- **V3p rerun:** V3p again with the extra logging; it reproduces the previous experiment episode by episode.
- **V4: blame the previous edge.** If edge j → k fails right after edge i → j was confirmed, delete i → j as well. Since the check almost always confirms an edge, the failure of the next edge is more likely the previous edge's fault.
- **V5: V4 + localisation continuity.** The agent looks for "its" node first among the node it was on and that node's graph successors; only if none is within the same-state radius does it fall back to the nearest node anywhere.

**Rule fixed in advance** (tightened after the previous experiment): *works* if the behind-the-wall mean over the 3 training seeds is at least 30%, **every training seed at least 10%**, and same-room success within 5 points of the base; *better than V3p* if the behind-the-wall mean is at least 10 points above V3p's; otherwise *no clear effect*. Predictions: (P1) V4 and V5 delete more wall-crossing edges and a smaller share of valid edges than V3p; (P2) V4 and V5 beat V3p in seed 0; (P3) V5 makes a smaller share of its deletions while the agent is in the other room.

**Allocentric car** (generated by `table_exp6.py`):

| Variant | Same room | Behind the wall | Deletions | ... truly valid | ... wall-crossing | ... made while the agent was in the other room | ... blamed previous edges |
|---|---|---|---|---|---|---|---|
| V3p (rerun of experiment 5) | 96% (96 / 96 / 97) | 31% (0 / 27 / 67) | 6,520 | 46% | 46 | 89% | 0 |
| V4: V3p + blame the previous edge | 96% (96 / 96 / 97) | 33% (0 / 28 / 70) | 7,005 | 47% | 99 | 88% | 774 |
| V5: V4 + localisation continuity | 96% (96 / 96 / 97) | 35% (3 / 30 / 70) | 5,642 | 47% | 251 | 84% | 1,298 |

**Egocentric car:**

| Variant | Same room | Behind the wall | Deletions | ... truly valid | ... wall-crossing | ... made while the agent was in the other room | ... blamed previous edges |
|---|---|---|---|---|---|---|---|
| V3p (rerun of experiment 5) | 61% (62 / 48 / 73) | 0% (0 / 0 / 0) | 7,054 | 55% | 1159 | 61% | 0 |
| V4: V3p + blame the previous edge | 62% (63 / 48 / 73) | 0% (0 / 0 / 1) | 10,148 | 54% | 1991 | 57% | 2,812 |
| V5: V4 + localisation continuity | 63% (64 / 50 / 74) | 0% (0 / 0 / 1) | 9,803 | 51% | 2189 | 53% | 3,184 |

**Verdicts (pre-registered rule).** Both **no clear effect** in both worlds. In the allocentric car, V5's mean (35%) passes 30%, but seed 0 reaches only 3%; it is 4 points above V3p.

**Findings.**
1. **P1 holds only in half.** V4 and V5 delete more wall-crossing edges (46 → 99 → 251 over the 9 allocentric graphs), but the share of valid edges among the deletions does not fall (46% → 47% → 47%).
2. **P2 essentially fails.** In seed 0, V5 succeeds on 9 of 300 behind-the-wall tasks (V3p: 1). Seed 0 has thousands of wall-crossing edges; deleting a few hundred does not remove the shortcuts.
3. **P3 holds weakly.** Localisation continuity lowers the share of deletions made from the wrong room from 89% to 84%: the agent still often locates itself across the wall, because the fallback to the nearest node anywhere is needed whenever it drifts off its last node.
4. The egocentric car is unchanged (0–1% behind the wall); V4 and V5 raise same-room success slightly further (62–63%, base 55%).

**Caveats.** Same as the previous experiment: 3 allocentric models, a fixed task order, and evaluation on one environment. The diagnostic thresholds (median and 95th percentile) were not tuned.

**Next.** Single-step, latent-only checks cannot tell a blocked move from a completed one here, and the deletion heuristics do not overcome thousands of false edges. The remaining options need more information than one latent step: for example, a check over several steps (does the agent's latent trajectory continue as the graph predicts?), or using the raw observation rather than the latent to decide whether the agent moved. The next experiment tests the multi-step check.

## Experiment: multi-step blame windows

**Question.** A single-step check cannot expose a false wall-crossing edge, but perhaps a few steps can. After a false edge the agent is in the wrong room while believing it is on node j; when it follows the graph onwards, does the arrival check soon fail?

**Design diagnostic** (`diag_multistep.py`, held-out roadmap-data seed 9; allocentric car). Starting from a false wall-crossing edge, or from a valid edge, the agent follows the graph's shortest path towards a node at least 10 hops away in the room of j, checking arrival at every step:

| Start | Arrival check fails within 1 / 2 / 3 / 5 / 10 steps (s0; s1; s2) | Never fails in 10 steps |
|---|---|---|
| After a false wall-crossing edge | 12% / 47% / 76% / 94% / 100%; 67% / 84% / 96% / 96% / 99%; 36% / 98% / 99% / 100% / 100% | 0% / 1% / 0% |
| After a valid edge | 3% / 3% / 5% / 9% / 23%; 3% / 19% / 34% / 41% / 58%; 1% / 3% / 6% / 11% / 29% | 77% / 42% / 71% |

After a false edge the check fails within 3 steps in 76–99% of cases; after a valid edge in 5–34% (seed 1's local control is weaker). Within **1** step, the window V4 used, false edges fail in only 12% / 67% / 36% of cases, which explains why blaming only the previous edge did little. The window K = 3 was chosen from this held-out diagnostic.

**Variants** (`roadmap_robust.py --exp7`; persistent deletion, on top of V3p):
- **V6 chain blame:** when an edge fails, also delete the graph edges confirmed in the last 3 consecutive edge steps (a step that does not follow a graph edge breaks the chain).
- **V7 suspicion counting:** every traversed edge is scored "bad" if a failure follows within 3 edge steps and "good" if the next 3 edge steps all pass; it is deleted once bad ≥ 2 and bad > good.

**Rule fixed in advance:** as in the previous experiment (*works*: mean ≥ 30%, every seed ≥ 10%, same room within 5 points of the base; *better than V3p*: mean at least 10 points above V3p). Predictions: (P1) V6 and V7 delete more wall-crossing edges than V3p (46) and V4 (99); (P2) at least one reaches ≥ 10% in seed 0; (P3) V6 deletes a larger share of valid edges than V3p, V7 a smaller one; (P4) V6 may do worse than V3p in seed 1, where valid edges often fail within 3 steps.

**Allocentric car** (generated by `table_exp7.py`; V3p and V5 from the previous experiments for reference):

| Variant | Same room | Behind the wall | Deletions | ... truly valid | ... wall-crossing | ... made while the agent was in the other room | ... blamed (deleted because of a later failure) |
|---|---|---|---|---|---|---|---|
| V3p (reference) | 96% (96 / 96 / 97) | 31% (0 / 27 / 67) | 6,520 | 46% | 46 | 89% | 0 |
| V5 (reference, experiment 6) | 96% (96 / 96 / 97) | 35% (3 / 30 / 70) | 5,642 | 47% | 251 | 84% | 1,298 |
| V6: chain blame, last 3 edge steps | 96% (96 / 96 / 97) | 26% (0 / 31 / 48) | 9,831 | 49% | 346 | 55% | 4,555 |
| V7: suspicion counting, 3 edge steps | 96% (96 / 96 / 97) | 33% (0 / 32 / 66) | 8,067 | 48% | 201 | 71% | 1,822 |

**Egocentric car:**

| Variant | Same room | Behind the wall | Deletions | ... truly valid | ... wall-crossing | ... made while the agent was in the other room | ... blamed (deleted because of a later failure) |
|---|---|---|---|---|---|---|---|
| V3p (reference) | 61% (62 / 48 / 73) | 0% (0 / 0 / 0) | 7,054 | 55% | 1159 | 61% | 0 |
| V5 (reference, experiment 6) | 63% (64 / 50 / 74) | 0% (0 / 0 / 1) | 9,803 | 51% | 2189 | 53% | 3,184 |
| V6: chain blame, last 3 edge steps | 61% (63 / 48 / 73) | 0% (0 / 0 / 1) | 13,292 | 55% | 2615 | 43% | 6,423 |
| V7: suspicion counting, 3 edge steps | 61% (62 / 48 / 73) | 0% (0 / 0 / 1) | 8,327 | 53% | 1691 | 54% | 1,337 |

**Verdicts (pre-registered rule).** Both **no clear effect** in both worlds.

**Findings.**
1. **P1 holds:** V6 deletes 346 wall-crossing edges and V7 201, against 46 for V3p and 99 for V4.
2. **P2 fails: seed 0 stays at 0%.** Seed 0's graphs hold 5,794 wall-crossing edges; over the 100 + 100 tasks, V6 deletes 125 of them and V7 49. In seeds 1 and 2, with 354 and 229 such edges, V6 deletes 148 and 73. The deletion rate per task, not the accuracy of the blame, is what limits seed 0.
3. **P3 holds for V6, not V7:** the share of valid edges among the deletions is 49% (V6) and 48% (V7), against 46% for V3p.
4. **P4 fails in the predicted seed but the risk shows up elsewhere:** V6 does slightly better than V3p in seed 1 (31% vs 27%), but worse in seed 2 (48% vs 67%), where chain blame disconnects the graph ("no path" 118 vs 59 of 300 tasks).
5. Across experiments 5–7, the persistent deletion rules (V3p, V4, V5, V6, V7) land in a narrow band in the allocentric car: 27–32% in seed 1, 48–70% in seed 2, and 0–3% in seed 0.

**Caveats.** As before: 3 allocentric models, fixed task order, one environment. K = 3 and the bad ≥ 2 rule were not tuned beyond the held-out diagnostic.

**Next.** Graph repair from execution failures has reached a plateau here. Two open questions remain: whether seed 0 is limited only by the number of tasks (a much longer task sequence would test this), and, more fundamentally, whether the latent can be made to keep the rooms apart in the first place. The next experiment tests the first.

## Experiment: is seed 0 only short of tasks?

**Question.** Persistent graph repair helps in allocentric seeds 1 and 2 but not in seed 0, whose graphs hold 5,794 wall-crossing edges. Would it get there with many more tasks?

**Setup** (`roadmap_long.py`; no training). V3p and V7 on the 3 allocentric models and 3 roadmap-data seeds: the 100 same-room tasks, then **1,000** behind-the-wall tasks in a fixed order, deletions kept throughout. The first 100 behind-the-wall tasks are those of experiments 5–7 and reproduce their episodes exactly. Every 100 tasks we record success, the wall-crossing edges left, the deletions so far and their true validity (diagnostic only).

**Rule fixed in advance** (per training seed; blocks are means over the 3 data seeds): *slow but works* if success over the last 200 tasks is at least 30% and at least 20 points above the first 100; *plateau* if it is within 10 points of the first 100; *gets worse* if it is at least 10 points lower, or the "no path" share rises by at least 20 points. Predictions: (P1) seed 0 stays below 10% over the last 200 tasks under both rules; (P2) seeds 1 and 2 plateau or get worse.

**Results** (generated by `table_exp8.py`):

| Rule | Training seed | Tasks 1-100 | 101-200 | 201-400 | 401-800 | 801-1,000 | No path, first 100 → last 200 | Wall-crossing edges left (of start) | Deletions, truly valid | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| V3p: delete failed edges, persistent | 0 | 0% | 1% | 1% | 1% | 1% | 20% → 37% | 5,568 of 5,794 | 4,111, 49% | plateau |
| V3p: delete failed edges, persistent | 1 | 27% | 57% | 60% | 59% | 60% | 26% → 27% | 312 of 354 | 7,462, 43% | slow but works |
| V3p: delete failed edges, persistent | 2 | 67% | 58% | 64% | 64% | 62% | 20% → 33% | 219 of 229 | 2,324, 54% | plateau |
| V7: suspicion counting, 3 steps | 0 | 0% | 1% | 3% | 6% | 7% | 20% → 38% | 5,509 of 5,794 | 4,604, 49% | plateau |
| V7: suspicion counting, 3 steps | 1 | 32% | 43% | 50% | 50% | 51% | 29% → 41% | 209 of 354 | 8,848, 46% | between |
| V7: suspicion counting, 3 steps | 2 | 66% | 57% | 65% | 65% | 62% | 19% → 34% | 172 of 229 | 2,717, 54% | plateau |

![Experiment 8](figs/exp8.png)

**Findings.**
1. **P1 holds: seed 0 is not just short of tasks.** After 1,100 tasks it is at 1% (V3p) and 7% (V7) over the last 200, and its graphs still hold 5,509–5,568 of the 5,794 wall-crossing edges. About half of the 4,111–4,604 deletions removed valid edges.
2. **P2 fails for seed 1:** V3p rises from 27% to about 60% within the first 200 tasks and then stays there (*slow but works*; V7: 32% → 51%, *between*). Seed 2 stays at 62–67% (*plateau*).
3. **Repair converges fast and then stops.** Except V7 in seed 0 (next point), success stops changing after about 200–300 tasks; no seed collapses, although "no path" rises by 13–18 points in seeds 0 and 2.
4. V7 is the only rule whose seed-0 success keeps creeping up (0% → 7%), too slowly to matter within this budget.

**Conclusion for the graph-repair line.** Deleting edges from execution failures reaches about 50–65% behind the wall when a model's graph holds a few hundred false wall-crossing edges, and stays near 0% when it holds thousands. The remaining lever is the representation, not the repair rule.

## Experiment: can a label-free change to the representation keep the rooms apart?

**Question.** Experiments 5–8 repaired the graph after the fact; the false wall-crossing edges come from the latent, in which the two rooms lie close together (experiment 2: the room is linearly decodable at 94–100% but tiny in latent distance). The two rooms are shifted copies, so a state and its other-room twin have almost the same one-step dynamics (only the doorway differs), and one-step losses have little reason to separate them. Can a label-free change to the representation keep them apart?

**Arms** (pre-registration in `results/exp9_prereg.md`, written before any experiment-9 result):
- **W, whitened metric (no retraining)** (`make_whiten.py`): every latent is mapped to (z − μ) Σ^(-1/2), with the covariance Σ estimated from 20,000 states drawn like the training data and its eigenvalues floored at ε · λ_max. If the room is encoded along a low-variance direction, whitening should enlarge it. d_max, τ and r_reach are recalibrated in the new metric by the usual label-free rule. ε was chosen on held-out roadmap data seed 9 (`diag_whiten_select.py`): 0.1 in both worlds. Already on the held-out graphs, every ε *raised* the wall-crossing count summed over the models (allocentric: 4,898 unwhitened, 5,156 at ε = 0.1, 14,161 at ε = 0.001); the rule only chooses among the whitened values.
- **R, check negatives (retraining)** (`train.py --lam_neg`): SMWM loss + λ_R · mean relu(log κ + log mean e_pos − log e_neg), κ = 10, where e = ‖g(z, clamp(h(z, z′))) − z′‖² is the planner's own forward check, e_pos on the batch's real transitions and e_neg on random pairs (z_i, z′_j), j ≠ i. A random pair should fail the check by a wide margin; if twins sit on top of each other in latent space, it cannot. This is close to the contrastive negatives of C-SWM (Contrastive Structured World Models, [Kipf et al., 2020](https://arxiv.org/abs/1911.12247)), but the "classifier" is SMWM's own h and g. 2.2% (allocentric) and 1.2% (egocentric) of the random pairs are in fact one-step reachable (`diag_negpairs.py`; the design had estimated under 1%). λ_R was chosen on seed 0 by the experiment-3 rule (largest of {1, 0.1} with epoch-20 forward and inverse losses ≤ 1.5× the control): λ_R = 1 in both worlds (allocentric 0.28× / 1.23×; egocentric 0.21× / 1.42×).
- **Deviation from the pre-registration, found in a smoke test before the pilot** (seed 7, not an evaluation seed): with the gradient stopped through mean e_pos, as first written, the loss stays at exactly log 10 and the forward loss rises to about 1: encoder and forward model saturate so that e_neg and e_pos grow together. All R runs therefore let the gradient flow through mean e_pos, so the term also lowers the check error on real transitions. Which half of the term does the work is not tested here.
- **Models.** Allocentric car (main): controls `car_allo_s0..s4` (seeds 3 and 4 newly trained, same recipe). Egocentric car (secondary; its inverse model alone solves 7–15% of same-room tasks): `car_s0..s2`.

**Rule fixed in advance.** Primary metric: wall-crossing edges kept by the label-free graph T+chk/q50 (3 data seeds summed), paired by training seed. *Aliased seed*: control graph keeps ≥ 1,000 (allocentric seeds 0 and 3; all three egocentric seeds). *Fixes*: every aliased seed drops by ≥ 50%, no seed rises by > 50% and > 100 edges, and all costs hold: C1 the graph's valid-candidate kept fraction drops by ≤ 5 points, C2 same-room success of T+chk/q50@a drops by ≤ 5 points, and for R also C3 every seed's forward and inverse loss ≤ 1.5× its control and C4 RQ1 CEM (30 iterations, default start) drops by ≤ 5 points. *Reduces, with a cost*: edge conditions hold, a cost fails. Otherwise *no clear effect*. Predictions: (W1) W halves the edges in every aliased model; (W2) W lowers same-room success by > 5 points in at least one seed; (R1) R halves allocentric seed 0's edges and its label-free behind-the-wall success without repair exceeds 30%; (R2) R reduces the egocentric edges, but behind-the-wall success there stays near 0.

**Results** (generated by `table_exp9.py`; behind-the-wall columns are 300 tasks per model, "V3p" is persistent deletion over 100 tasks per data seed as in experiment 5, the position gate is a diagnostic):

Allocentric car (main):

| Condition | Seed | Wall-crossing edges (ds 0 / 1 / 2) | Total | Change | Valid candidates kept | Kept edges truly valid | Same room | Behind wall | Behind wall + V3p | Behind wall, position gate (diag.) | Twin closer than 4 px | Exact-twin acceptance | Fwd / inv loss vs control | CEM 30 iterations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Control (SMWM) | 0 | 1,148 / 1,189 / 3,457 | 5,794 | – | 38% | 51% | 95% | 0% | 0% | 65% | 55% | 0.84% | – | 95% |
| Control (SMWM) | 1 | 70 / 50 / 234 | 354 | – | 45% | 50% | 95% | 0% | 27% | 47% | 2% | 0.05% | – | 93% |
| Control (SMWM) | 2 | 34 / 52 / 143 | 229 | – | 39% | 50% | 97% | 14% | 67% | 67% | 18% | 0.01% | – | 94% |
| Control (SMWM) | 3 | 1,242 / 1,333 / 3,029 | 5,604 | – | 41% | 50% | 96% | 0% | 1% | 60% | 43% | 0.96% | – | 94% |
| Control (SMWM) | 4 | 0 / 4 / 12 | 16 | – | 42% | 42% | 95% | 21% | 67% | 56% | 0% | 0.00% | – | 98% |
| W: whitened metric | 0 | 1,214 / 1,160 / 3,454 | 5,828 | +1% | 41% | 48% | 92% | 0% | 17% | 61% | 34% | 0.92% | – | – |
| W: whitened metric | 1 | 110 / 81 / 242 | 433 | +22% | 46% | 50% | 93% | 2% | 23% | 47% | 2% | 0.08% | – | – |
| W: whitened metric | 2 | 14 / 34 / 61 | 109 | -52% | 41% | 50% | 96% | 14% | 53% | 66% | 5% | 0.01% | – | – |
| W: whitened metric | 3 | 982 / 1,062 / 2,521 | 4,565 | -19% | 44% | 52% | 95% | 0% | 10% | 58% | 23% | 0.71% | – | – |
| W: whitened metric | 4 | 1 / 1 / 2 | 4 | -75% | 45% | 40% | 94% | 34% | 74% | 71% | 0% | 0.00% | – | – |
| R: check negatives (λ_R = 1) | 0 | 0 / 0 / 1 | 1 | -100% | 33% | 77% | 96% | 77% | 84% | 77% | 0% | 0.00% | 0.28 / 1.23 | 81% |
| R: check negatives (λ_R = 1) | 1 | 0 / 0 / 2 | 2 | -99% | 31% | 77% | 96% | 86% | 88% | 86% | 0% | 0.00% | 0.32 / 1.19 | 78% |
| R: check negatives (λ_R = 1) | 2 | 0 / 0 / 1 | 1 | -100% | 32% | 75% | 96% | 88% | 75% | 89% | 0% | 0.00% | 0.34 / 1.26 | 69% |
| R: check negatives (λ_R = 1) | 3 | 0 / 0 / 1 | 1 | -100% | 37% | 75% | 96% | 68% | 74% | 66% | 0% | 0.00% | 0.36 / 1.30 | 65% |
| R: check negatives (λ_R = 1) | 4 | 0 / 0 / 1 | 1 | -94% | 35% | 74% | 98% | 78% | 90% | 78% | 0% | 0.00% | 0.32 / 1.26 | 84% |

Egocentric car (secondary):

| Condition | Seed | Wall-crossing edges (ds 0 / 1 / 2) | Total | Change | Valid candidates kept | Kept edges truly valid | Same room | Behind wall | Behind wall + V3p | Behind wall, position gate (diag.) | Twin closer than 4 px | Exact-twin acceptance | Fwd / inv loss vs control | CEM 30 iterations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Control (SMWM) | 0 | 3,602 / 6,105 / 5,023 | 14,730 | – | 39% | 65% | 55% | 0% | 0% | 3% | 63% | 25.29% | – | 95% |
| Control (SMWM) | 1 | 1,990 / 5,888 / 5,713 | 13,591 | – | 43% | 55% | 41% | 0% | 0% | 0% | 45% | 12.27% | – | 91% |
| Control (SMWM) | 2 | 263 / 1,424 / 651 | 2,338 | – | 39% | 75% | 68% | 0% | 0% | 13% | 49% | 2.85% | – | 89% |
| W: whitened metric | 0 | 5,230 / 8,840 / 7,188 | 21,258 | +44% | 43% | 53% | 41% | 0% | 0% | 3% | 45% | 25.39% | – | – |
| W: whitened metric | 1 | 3,412 / 8,792 / 8,418 | 20,622 | +52% | 47% | 39% | 24% | 0% | 0% | 0% | 21% | 12.24% | – | – |
| W: whitened metric | 2 | 202 / 1,167 / 489 | 1,858 | -21% | 43% | 64% | 52% | 0% | 0% | 5% | 14% | 1.80% | – | – |
| R: check negatives (λ_R = 1) | 0 | 0 / 0 / 0 | 0 | -100% | 37% | 85% | 70% | 29% | 23% | 29% | 0% | 0.00% | 0.21 / 1.42 | 74% |
| R: check negatives (λ_R = 1) | 1 | 0 / 0 / 0 | 0 | -100% | 38% | 86% | 72% | 32% | 18% | 32% | 0% | 0.00% | 0.27 / 1.20 | 56% |
| R: check negatives (λ_R = 1) | 2 | 0 / 0 / 0 | 0 | -100% | 36% | 83% | 70% | 26% | 38% | 26% | 0% | 0.00% | 0.50 / 1.56 | 74% |

![Experiment 9](figs/exp9.png)

**Verdicts (pre-registered rule).**
- **R: reduces, with a cost, in both worlds.** Allocentric: wall-crossing edges 5,794 → 1 and 5,604 → 1 in the two aliased seeds, and 1–2 in every seed; the cost conditions C1 (valid candidates kept 41% → 34%, mean) and C4 (CEM 95% → 75%) fail. Egocentric: 14,730 / 13,591 / 2,338 → 0 / 0 / 0; C3 fails in seed 2 (inverse loss 1.56× its control) and C4 fails (CEM 92% → 68%).
- **W: no clear effect in both worlds.** Allocentric aliased seeds +1% and −19%; egocentric +44%, +52%, −21%.

**Findings.**
1. **R1 holds, and more broadly: the label-free roadmap now gets behind the wall without any repair.** In the allocentric car, behind-the-wall success goes from 7% to 79% (mean of 5 seeds; 68–88% per seed), against 0–21% for the controls. It is also above what persistent deletion reached on the controls (33% mean; 82% with deletion on R). The kept edges are far more often truly executable (74–77% vs 42–51%), the twin is never closer than a 4 px neighbour (0% in every R model, against 0–55% for the controls), and same-room success is unchanged (97% vs 96%).
2. **R2 fails in the good direction.** In the egocentric car, where every earlier label-free roadmap and every repair rule stayed at 0–0.3% behind the wall, R reaches 26–32% (29% mean) and same-room success rises from 55% to 71%. The inverse model alone is no better (11% vs 12%), so the gain comes from the graph. For training seed 0 with roadmap-data seed 1 the graph does not connect the rooms at all (100 of 100 tasks "no path"): coverage of the doorway is now a visible limit.
3. **The cost is CEM.** RQ1 CEM with 30 iterations drops from 95% to 75% (allocentric) and from 92% to 68% (egocentric). In the allocentric car, more CEM iterations make R *worse* from the inverse start (94% at 1 iteration, 85% at 30), which is the signature of the search exploiting model errors. An exploratory diagnostic (`diag_cemcost.py`, added after seeing this; table below) is consistent with that: R makes latent distance track true distance *better* (Spearman 0.85 → 0.95 and 0.76 → 0.96), so the terminal cost is not what got worse, but the relative error of 5-step forward rollouts rises (0.26 → 0.35 and 0.28 → 0.47) while the 1-step error changes less (0.26 → 0.25 and 0.31 → 0.36). This is correlational, not a direct test.
4. **RQ1 in the egocentric car changes shape.** The inverse start still helps CEM, by more at one iteration (45% vs 9% with R, 26% vs 3% for the controls), but neither start reaches the controls' 30-iteration level.
5. **W1 fails and W2 holds only in the egocentric car** (same room 55% → 39%, mean; 41% → 24% in seed 1). Whitening amplifies many directions of the 64-dimensional latent at once (54 of 64 eigenvalues are below 1% of the largest in allocentric seed 0), and the room is not a separate low-variance direction among them: decodable by a linear probe is not the same as isolated.
6. The graph is more conservative with R: it keeps a smaller share of the truly executable candidates (C1), but a much larger share of what it keeps is executable.

| World | Model | CEM default start, 1 / 2 / 4 / 8 / 30 iterations | CEM inverse start, 1 / 2 / 4 / 8 / 30 | Inverse only (same room) | Spearman: latent vs true distance | Relative 1-step / 5-step rollout error |
|---|---|---|---|---|---|---|
| Allocentric | SMWM | 66 / 83 / 92 / 93 / 95 | 95 / 96 / 97 / 96 / 96 | 92% | 0.85 | 0.26 / 0.26 |
| Allocentric | R | 28 / 53 / 66 / 71 / 75 | 94 / 94 / 90 / 85 / 85 | 92% | 0.95 | 0.25 / 0.35 |
| Egocentric | SMWM | 3 / 16 / 52 / 88 / 92 | 26 / 44 / 70 / 87 / 91 | 12% | 0.76 | 0.31 / 0.28 |
| Egocentric | R | 9 / 34 / 64 / 65 / 68 | 45 / 58 / 70 / 73 / 76 | 11% | 0.96 | 0.36 / 0.47 |

**Caveats.**
- R trains on the very check that builds the graph, so a near-zero wall-crossing count is partly by construction. The behind-the-wall success in the environment is the independent test, and it is large; but the edge count alone should not be read as evidence that the latent "understands" the rooms.
- The pre-registered loss form collapsed; the form used lets gradients through the positive term too. Whether the negative half, the positive half, or both produce the effect is untested (experiment 10 tried: each half alone collapses the latent, so the question stays open).
- λ_R = 1 was the larger of two values, chosen by a loss-only rule; λ_R = 0.1 passed too and was not evaluated downstream, so the trade-off between graph quality and CEM is not mapped.
- One toy world with copied rooms; 5 allocentric and 3 egocentric training seeds. Random negatives work here because almost every random pair is far apart; in larger or more cluttered environments more random pairs would be truly reachable (2.2% here).

**Next.** (a) The ablation in the second caveat (experiment 10: each half alone collapses, so it is inconclusive). (b) Use the R latent for graph planning and keep a separately trained or unchanged forward model for CEM, or tune λ_R for the trade-off. (c) Test whether the effect survives in environments where rooms are not copies and random pairs are less often far apart.

## Experiment: which half of the check-negative term does the work?

**Question.** The R term of experiment 9, λ · mean relu(log κ + log mean e_pos − log e_neg), sends gradients through both halves: it pulls the check error on real transitions (e_pos) down and pushes it on random pairs (e_neg) up. Which half separates the rooms?

**Arms** (pre-registration in `results/exp10_prereg.md`; allocentric car, the two aliased training seeds 0 and 3, λ = 1, κ = 10, otherwise as R):
- **P, real-transition half only** (`--neg_detach_neg 1`): the same term with the gradient stopped through e_neg, so when the term is active is still decided by the random pairs; only the push on them is removed.
- **N, random-pair half only** (`--neg_detach_pos 1`): the originally pre-registered form, which had collapsed in a 4-epoch smoke test, now run for 20 epochs.

**Rule fixed in advance.** *Collapsed*: epoch-20 inverse training loss ≥ 0.25 (chance is about 0.33); collapsed models are reported by their losses only. Otherwise: *reproduces R* (both seeds ≤ 50% of the control's wall-crossing edges and behind-the-wall success within 15 points of R), *no effect* (both seeds > 50%), else *partial*. Predictions: (A1) P has no effect; (A2) N collapses in both seeds; (A3) P keeps CEM within 5 points of the control.

**Results** (`table_exp10.py`; latent spread from 2,000 states, `results/exp10_latent_spread.txt`):

| Arm | Seed | Epoch 1: fwd / inv / R-term | Epoch 5: fwd / inv / R-term | Epoch 20: fwd / inv / R-term | Collapsed (inv >= 0.25 at epoch 20) |
|---|---|---|---|---|---|
| Control (SMWM) | 0 | 0.004478 / 0.2139 / – | 0.002747 / 0.0243 / – | 0.001298 / 0.0089 / – | no |
| Control (SMWM) | 3 | 0.003895 / 0.1857 / – | 0.001940 / 0.0221 / – | 0.000939 / 0.0089 / – | no |
| R: both halves | 0 | 0.000933 / 0.2522 / 1.286 | 0.000186 / 0.0181 / 0.087 | 0.000357 / 0.0109 / 0.045 | no |
| R: both halves | 3 | 0.000649 / 0.2656 / 1.310 | 0.000181 / 0.0190 / 0.091 | 0.000339 / 0.0116 / 0.046 | no |
| P: real-transition half only | 0 | 0.000047 / 0.3347 / 2.307 | 0.000001 / 0.3346 / 2.304 | 0.000000 / 0.3346 / 2.303 | yes |
| P: real-transition half only | 3 | 0.000036 / 0.3345 / 2.306 | 0.000001 / 0.3346 / 2.304 | 0.000000 / 0.3346 / 2.303 | yes |
| N: random-pair half only | 0 | 0.764687 / 0.3357 / 2.303 | 0.044738 / 0.3347 / 2.303 | 0.017844 / 0.3346 / 2.303 | yes |
| N: random-pair half only | 3 | 0.788972 / 0.3352 / 2.303 | 0.048289 / 0.3346 / 2.303 | 0.021334 / 0.3345 / 2.303 | yes |

| Model | Total latent variance | Mean pairwise latent distance | Latent entries with abs > 0.99 |
|---|---|---|---|
| `car_allo_s0` | 2.97 | 2.28 | 0.00 |
| `car_allo_s3` | 1.93 | 1.85 | 0.00 |
| `car_allo_rn1_s0` | 0.862 | 1.22 | 0.00 |
| `car_allo_rn1_s3` | 0.888 | 1.23 | 0.00 |
| `car_allo_rnP_s0` | 3.49e-09 | 3.07e-05 | 0.00 |
| `car_allo_rnP_s3` | 4.28e-09 | 3.8e-05 | 0.00 |
| `car_allo_rnN_s0` | 0 | 0 | 1.00 |
| `car_allo_rnN_s3` | 0 | 0 | 1.00 |

**Verdicts (pre-registered rule).** P and N are both **collapsed** in both seeds, so neither was evaluated for planning.

**Findings.**
1. **A2 holds; A1 fails in a way the rule did not anticipate:** P does not train to a working model with no effect; it collapses from the first epoch. A3 cannot be tested.
2. **The two halves collapse in opposite ways.** P maps every image to the same point (latent variance about 4·10⁻⁹): with nothing pushing random pairs apart, the cheapest way to make the real-transition check error small is to make every latent equal, and the log in the term makes its gradient grow as that error shrinks, overpowering the inverse loss (whose weight is 10); this is an explanation consistent with the losses, not tested separately. N drives every latent entry to the tanh limit of ±1 (variance 0), so all latents are again identical. In both, the inverse loss stays at chance for all 20 epochs.
3. **Only the combination trains.** In R the two halves balance: pulling real transitions together is safe only while random pairs are pushed apart, and vice versa. So the ablation cannot say which half separates the rooms; it shows that neither half can be removed from this form of the term at λ = 1.

**Caveats.** Two seeds, one λ. A non-logarithmic version of the real-transition half (for example plain MSE on the check error), or a smaller λ, might not collapse and would allow a cleaner ablation; that was not part of this design.

## Limitations

- Toy environments, 64×64 pixels; 3 training seeds per world (5 for the allocentric car in experiment 9).
- Roadmap nodes are sampled uniformly over free states, including the doorway. Real offline data may not cover such bottlenecks.
- The CEM setup (H = 5, 300 samples, 30 iterations) is the one used here, not necessarily the paper's.
- The car world draws the heading as colour as well as a nose, to make it visible to the small official encoder.
- All three car-world models confuse the two rooms in their latents (see the seed experiment). No training change tried here (multi-step inverse terms at three strengths, or switched off halfway) reliably reduces the false wall-crossing links in the egocentric car without a cost. In the allocentric car they are rare in two of three seeds, and then shortest-path planning still finds them: a few dozen are enough to break the label-free roadmap. Deleting edges that fail during execution, and keeping the deletions across tasks, recovers 27–67% behind the wall in those two seeds, by removing nodes the agent wrongly locates itself on rather than by detecting the false edges; it does not help in the seed with thousands of false edges, even over 1,000 tasks. A label-free training term that makes the planner's forward check reject random state pairs (experiment 9) removes almost all wall-crossing edges and lets the label-free roadmap reach 79% (allocentric) and 29% (egocentric) behind the wall, but costs CEM 20–24 points. The trajectory-roadmap experiment uses only seed 0.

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

# objective vs environment (arms E and O); every run also keeps snapshots with --snap 5,10,15
for s in 0 1 2; do
  SMWM_ENV=env_car_allo python train.py --seed $s --out car_allo_s$s.pt --snap 5,10,15
  SMWM_ENV=env_car python train.py --seed $s --traj 8 --out car_o0_s$s.pt --snap 5,10,15
  for L in 1 10; do SMWM_ENV=env_car python train.py --seed $s --traj 8 --lam_ms $L --out car_o1l${L}_s$s.pt --snap 5,10,15; done
done   # (lam_ms = 10 on seeds 1 and 2 is the exploratory condition; the lam_ms choice is in results/exp3_lam_ms_choice.txt)
# (only the final checkpoints of this experiment are in the repository; training is deterministic, so --snap reproduces the snapshots exactly)
# diag_twin.py and diag_alias.py on every model and snapshot (SMWM_ENV=env_car_allo for car_allo_*), then
# planning for O0 and lam_ms = 10:
for m in car_o0_s0 car_o0_s1 car_o0_s2 car_o1l10_s0 car_o1l10_s1 car_o1l10_s2; do
  SMWM_ENV=env_car python plan_eval.py --model $m.pt --out results_$m.json
  SMWM_ENV=env_car python cem_inv30.py $m.pt cem_inv30_$m.json
  SMWM_ENV=env_car python roadmap_traj.py --model $m.pt --nodes 2000 --dseeds 0,1,2 \
    --variants T+chk/q50@a,R-chk/q50@a,T+oracle/oracle@a,T+chk/q50@ag,T+oracle/oracle@ag
  SMWM_ENV=env_car python diag_crosswall.py $m.pt
done
for s in 0 1 2; do SMWM_ENV=env_car python diag_crosswall.py car_s$s.pt; done
python table_exp3.py && python fig_exp3.py

# experiment 4: planning in the allocentric world, B1 / B2 in the egocentric car, false-edge diagnostics
# (run diagnostics one at a time: two PyTorch processes on 2 CPU cores slow each other down about 10x)
for s in 0 1 2; do
  SMWM_ENV=env_car python train.py --seed $s --traj 8 --lam_ms 10 --ms_until 10 --out car_o1l10u10_s$s.pt
  SMWM_ENV=env_car python train.py --seed $s --traj 8 --lam_ms 3 --out car_o1l3_s$s.pt
done
for m in car_allo_s0 car_allo_s1 car_allo_s2; do E=env_car_allo  # then the same for the B1/B2 models with E=env_car
  SMWM_ENV=$E python plan_eval.py --model $m.pt --out results_$m.json
  SMWM_ENV=$E python cem_inv30.py $m.pt cem_inv30_$m.json
  SMWM_ENV=$E python roadmap_traj.py --model $m.pt --nodes 2000 --dseeds 0,1,2 \
    --variants T+chk/q50@a,R-chk/q50@a,T+oracle/oracle@a,T+chk/q50@ag,T+oracle/oracle@ag
  for d in diag_crosswall diag_twinedge diag_twin diag_alias diag_paths; do SMWM_ENV=$E python $d.py $m.pt; done
done
python table_exp4.py && python fig_exp4.py

# experiment 5: robust label-free roadmaps (no training)
for s in 0 1 2; do SMWM_ENV=env_car_allo python roadmap_robust.py --model car_allo_s$s.pt; done
for s in 0 1 2; do SMWM_ENV=env_car python roadmap_robust.py --model car_s$s.pt; done
python table_exp5.py && python fig_exp5.py

# experiment 6: design diagnostic on held-out data seed 9, then the deletion rules aimed at mislocalisation
for s in 0 1 2; do SMWM_ENV=env_car_allo python diag_verify.py car_allo_s$s.pt; done
for s in 0 1 2; do SMWM_ENV=env_car_allo python roadmap_robust.py --model car_allo_s$s.pt --exp6; done
for s in 0 1 2; do SMWM_ENV=env_car python roadmap_robust.py --model car_s$s.pt --exp6; done
python table_exp6.py

# experiment 7: multi-step design diagnostic (held-out data seed 9), then the multi-step blame rules
for s in 0 1 2; do SMWM_ENV=env_car_allo python diag_multistep.py car_allo_s$s.pt; done
for s in 0 1 2; do SMWM_ENV=env_car_allo python roadmap_robust.py --model car_allo_s$s.pt --exp7; done
for s in 0 1 2; do SMWM_ENV=env_car python roadmap_robust.py --model car_s$s.pt --exp7; done
python table_exp7.py

# experiment 8: persistent repair over 1,000 behind-the-wall tasks
for s in 0 1 2; do SMWM_ENV=env_car_allo python roadmap_long.py --model car_allo_s$s.pt; done
python table_exp8.py && python fig_exp8.py

# experiment 9: representation changes (pre-registration: results/exp9_prereg.md; full queue: see results/exp9_queue.log)
SMWM_ENV=env_car_allo python diag_negpairs.py; SMWM_ENV=env_car python diag_negpairs.py
SMWM_ENV=env_car_allo python diag_whiten_select.py car_allo_s0.pt car_allo_s1.pt car_allo_s2.pt   # eps on data seed 9
SMWM_ENV=env_car python diag_whiten_select.py car_s0.pt car_s1.pt car_s2.pt
for s in 3 4; do SMWM_ENV=env_car_allo python train.py --seed $s --out car_allo_s$s.pt --snap 5,10,15; done
for s in 0 1 2 3 4; do SMWM_ENV=env_car_allo python train.py --seed $s --lam_neg 1 --out car_allo_rn1_s$s.pt --snap 5,10,15; done
for s in 0 1 2; do SMWM_ENV=env_car python train.py --seed $s --lam_neg 1 --out car_rn1_s$s.pt --snap 5,10,15; done
# (pilot: also --lam_neg 0.1 on seed 0 in each world, logs train_*rn01_s0.log; choice in results/exp9_lam_*.txt)
for s in 0 1 2 3 4; do SMWM_ENV=env_car_allo python make_whiten.py car_allo_s$s.pt 0.1 car_allo_s${s}_w.pt; done
for s in 0 1 2; do SMWM_ENV=env_car python make_whiten.py car_s$s.pt 0.1 car_s${s}_w.pt; done
# then, per model: plan_eval.py and cem_inv30.py (not for *_w), roadmap_traj.py with the five experiment-4 variants,
# diag_crosswall / diag_twinedge / diag_twin / diag_alias, and roadmap_robust.py --variants prune_p
python diag_cemcost.py ...   # exploratory, on the control and R models of both worlds
python table_exp9.py && python fig_exp9.py

# experiment 10: ablation of the two halves of the check-negative term (pre-registration: results/exp10_prereg.md)
for s in 0 3; do
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_neg 1 --neg_detach_neg 1 --out car_allo_rnP_s$s.pt --snap 5,10,15
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_neg 1 --neg_detach_pos 1 --out car_allo_rnN_s$s.pt --snap 5,10,15
done
python table_exp10.py

# animations
python anim.py dot; python anim.py car
```

Trained checkpoints are included in `checkpoints/` (about 1.7 MB each), and all evaluation outputs and logs are in `results/`. Everything runs on CPU. Training takes about 20–60 minutes per model, and a full evaluation about 10–60 minutes, depending on contention.

## Files

| File | Purpose |
|---|---|
| `env.py`, `env_car.py` | Two-room dot world and car world (rendering, dynamics, task helpers) |
| `train.py` | Official SMWM loss on these worlds; optional snapshots (`--snap`), trajectory data (`--traj`), multi-step inverse term (`--lam_ms`), switching it off after an epoch (`--ms_until`), and the check-negative term of experiments 9 and 10 (`--lam_neg`, `--neg_detach_pos`, `--neg_detach_neg`) |
| `plan_eval.py` | Planners and RQ1–RQ3 evaluation |
| `count_units.py` | Compute accounting in the unit above |
| `horizon_sweep.py`, `horizon_sweep2.py`, `diag_search_vs_model.py` | CEM horizon sweeps and the search-vs-model diagnostic |
| `cem_inv30.py` | The 30-iteration inverse-start CEM point |
| `roadmap_traj.py`, `table_roadmap_traj.py`, `fig_roadmap_traj.py` | Trajectory-roadmap experiment in the car world: variants, tables, figure |
| `diag_alias.py` | Latent aliasing between the rooms, and heading resolution |
| `diag_twin.py` | Is the room decodable from the latent, and is it salient in latent distance? |
| `table_car_seeds.py`, `fig_alias_seeds.py` | Car-world tables across training seeds, and the aliasing-over-training figure |
| `env_car_allo.py` | Car world with allocentric (world-frame) actions; mechanism control for the aliasing |
| `diag_crosswall.py` | Classifies the wall-crossing edges of the label-free roadmap by horizontal distance |
| `table_exp3.py`, `fig_exp3.py` | Tables, pre-registered verdicts and figure for the objective-vs-environment experiment |
| `diag_twinedge.py` | Does the forward check accept each state's other-room twin as a one-step edge? |
| `diag_paths.py` | Which false edges (wall-crossing, inside a room, first or last hop) lie on the label-free roadmap's behind-the-wall paths |
| `table_exp4.py`, `fig_exp4.py` | Tables, pre-registered verdicts and figure for experiment 4 |
| `roadmap_robust.py` | Label-free roadmap variants robust to false edges: soft cost, two-way check, deletion of failed edges, and the deletion rules of experiments 6 and 7 (`--exp6`, `--exp7`) |
| `table_exp5.py`, `fig_exp5.py` | Tables, pre-registered verdicts and figure for experiment 5 |
| `diag_verify.py` | Which label-free single-step check tells a traversed graph edge from a false one |
| `table_exp6.py` | Tables and pre-registered verdicts for experiment 6 |
| `diag_multistep.py` | After a false or a valid edge, how soon does the arrival check fail as the agent follows the graph? |
| `table_exp7.py` | Tables and pre-registered verdicts for experiment 7 |
| `roadmap_long.py` | Persistent graph repair over a sequence of 1,000 behind-the-wall tasks |
| `table_exp8.py`, `fig_exp8.py` | Tables, pre-registered verdicts and figure for experiment 8 |
| `make_whiten.py`, `diag_whiten_select.py` | Experiment 9, arm W: whitened latent metric (applied inside `plan_eval.WM`), and the choice of its shrinkage on held-out data |
| `diag_negpairs.py` | How many random negative pairs are truly one-step reachable |
| `diag_cemcost.py` | Exploratory: latent-distance ordering and multi-step rollout error (why CEM gets worse with R) |
| `table_exp9.py`, `fig_exp9.py` | Tables, pre-registered verdicts and figure for experiment 9 |
| `table_exp10.py` | Training-loss table and pre-registered verdicts for experiment 10 |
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
