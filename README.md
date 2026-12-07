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

## Results: car world (seed 0)

| | Same room | Behind the wall |
|---|---|---|
| CEM (30 iterations) | 94% | 0% |
| Inverse only | 11% | 0% |
| Roadmap, no forward check | 5% | 0% |
| Roadmap + forward check | 30% | 0% |

| Iterations | Forward / plan | CEM, default start | CEM from inverse proposal |
|---|---|---|---|
| 1 | 1,500 | 1.0% | 26.0% |
| 2 | 3,000 | 19.0% | 45.0% |
| 4 | 6,000 | 54.0% | 75.0% |
| 8 | 12,000 | 87.0% | 89.0% |
| 30 | 45,000 | 95.0% | 95.0% |

![RQ1 car](figs/rq1_units_car.png)
![Car example](figs/car_anim.gif)

- The inverse model alone is no longer enough (11%), but as CEM's starting point it still helps at small budgets. The gap closes by 8–30 iterations.
- The forward check still flags all far and behind-the-wall proposals (it wrongly flags 6% of good ones).
- The roadmap breaks. We first guessed that randomly sampled states are rarely one step apart; the trajectory-roadmap experiment below rules this out. The main causes are false links at the two ends of each plan and a latent that confuses the two rooms.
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

**Caveats.** There is only one car-world model seed, so the room aliasing may be specific to this seed; more seeds are the next step. The oracle and position-gate rows are diagnostics, not planners. Goals are encoded with a heading, but success only checks position (unchanged from the earlier runs, for comparability).

## Limitations

- Toy environments, 64×64 pixels; only 1–3 training seeds.
- Roadmap nodes are sampled uniformly over free states, including the doorway. Real offline data may not cover such bottlenecks.
- The CEM setup (H = 5, 300 samples, 30 iterations) is the one used here, not necessarily the paper's.
- The car world draws the heading as colour as well as a nose, to make it visible to the small official encoder.
- The car-world model (one seed) confuses the two rooms in its latent; see the trajectory-roadmap experiment.

## Reproduce

```bash
pip install -r requirements.txt

# dot world: train three seeds, then evaluate (results -> results/, checkpoints -> checkpoints/)
for s in 0 1 2; do
  python train.py --seed $s --out model_s$s.pt
  python plan_eval.py --model model_s$s.pt --out results_s$s.json
done
for s in 0 1 2; do python cem_inv30.py model_s$s.pt cem_inv30_s$s.json; done

# car world
SMWM_ENV=env_car python train.py --seed 0 --out car_s0.pt
SMWM_ENV=env_car python plan_eval.py --model car_s0.pt --out results_car_s0.json
SMWM_ENV=env_car python cem_inv30.py car_s0.pt cem_inv30_car.json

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
