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
- The roadmap breaks. Once heading matters, randomly sampled dataset states are rarely one step apart, and the check keeps 12% of invalid edges. Building the roadmap from trajectories (consecutive frames are one-step edges) is the obvious next step.
- Training notes: when the heading is drawn only as a 3-pixel nose, the inverse model does not learn at all, even when trained alone; the small encoder cannot see the heading. With a body colour per heading (the default, `CAR_COLOR=1`), joint training learns, but the inverse loss leaves chance level much later than in the dot world.

## Limitations

- Toy environments, 64×64 pixels; only 1–3 training seeds.
- Roadmap nodes are sampled uniformly over free states, including the doorway. Real offline data may not cover such bottlenecks.
- The CEM setup (H = 5, 300 samples, 30 iterations) is the one used here, not necessarily the paper's.
- The car world draws the heading as colour as well as a nose, to make it visible to the small official encoder.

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
