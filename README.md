# Inverse-Dynamics-Assisted Planning in Sensorimotor World Models

A small follow-up study on **Sensorimotor World Models (SMWM)** ([Ivashkov, Balestriero & Schölkopf, 2026](https://arxiv.org/abs/2606.20104)). It started as an "Academic Researcher" presentation in a computer vision seminar and continues as an open-ended study; the experiments after the presentation are in [`docs/`](docs/).

SMWM trains an encoder, a forward model `g(z, a)` and an inverse model `h(z, z')` jointly; the inverse loss is what prevents latent collapse. At planning time, however, the paper only uses the forward model inside CEM (Cross-Entropy Method). The authors note that *"inverse models themselves could be integrated into latent or hierarchical planners to reduce reliance on long autoregressive forward rollouts."* This repository tests that idea on toy environments.

> **Scope.** Everything here is a toy prototype: 64×64 pixel worlds, CPU-scale training, 3 training seeds per world (5 for the allocentric car in experiment 9). It is not an evaluation on the paper's environments (Reacher, Push-T, OGBench-Cube).

![Proposed architecture](figs/arch.png)

## Contents

- [Findings so far](#findings-so-far)
- [Idea](#idea) · [Research questions](#research-questions) · [Setup](#setup) · [Unit of compute](#unit-of-compute)
- Baseline results: [dot world](#results-dot-world-mean-of-3-training-seeds) · [why CEM fails behind the wall](#why-cem-fails-behind-the-wall-dot-world-seed-0) · [car world](#results-car-world-3-training-seeds)
- [Experiments 1–19](#experiments) (one page each in [`docs/`](docs/))
- [Limitations](#limitations) · [Reproduce](docs/reproduce.md) · [Files](#files)

## Findings so far

Toy worlds and 3–5 training seeds per condition; each point links to the page with the numbers and caveats.

1. **Far goals (RQ2), dot world.** The roadmap with a forward check reaches 100% of the goals behind the wall; CEM, the inverse model alone and the unchecked roadmap reach 0%. CEM fails because long forward rollouts are wrong, not because of the search or the horizon ([below](#why-cem-fails-behind-the-wall-dot-world-seed-0)).
2. **Efficiency (RQ1).** Starting CEM from the inverse model's proposal helps at small budgets (car world, 1 iteration: 26% vs 3%); with 8 or more iterations the two starts are equal. In the dot world the inverse model alone already solves same-room tasks, so the gain there says little.
3. **Reliability (RQ3).** The forward check flags every failing far or behind-the-wall proposal and wrongly flags about 3% (dot) and 6% (car) of good ones. It cannot see a latent that confuses two places, because `g` and `h` share that latent ([experiment 1](docs/exp01-trajectory-roadmaps.md)).
4. **Car world: the latent confuses the two rooms.** The room is linearly decodable (94–100%) but tiny in latent distance, in every egocentric car seed and not because of under-training ([2](docs/exp02-seed-aliasing.md)). Neither world-frame actions nor a multi-step inverse term removed this reliably without a cost ([3](docs/exp03-objective-vs-environment.md), [4](docs/exp04-rare-wall-crossing-links.md)).
5. **A few dozen false wall-crossing edges break shortest-path planning** ([4](docs/exp04-rare-wall-crossing-links.md)). Deleting edges that fail during execution, and keeping the deletions, reaches about 50–65% behind the wall when a graph holds a few hundred false edges and stays near 0% with thousands, even over 1,000 tasks. It works by removing nodes the agent wrongly locates itself on, not by detecting the false edges ([5](docs/exp05-robust-roadmaps.md)–[8](docs/exp08-long-task-sequences.md)).
6. **A label-free training term that makes the forward check reject random state pairs fixes the graph, at a cost** ([9](docs/exp09-representation.md)). It removes almost all wall-crossing edges; behind-the-wall success of the label-free roadmap, without repair, rises from 7% to 79% (allocentric car, 5 seeds) and from 0% to 29% (egocentric car). CEM with 30 iterations loses 20–24 points. Whitening the latent metric has no clear effect.
7. **Which part of that term does the work.** In its logarithmic form each half alone collapses the latent ([10](docs/exp10-check-negative-ablation.md)). In a form whose halves train alone, the random-pair half alone reproduces the full effect, and a plain real-transition term alone, with no random pairs, also removes the wall-crossing edges and gets most of the way (65% vs 85% behind the wall). Both together beat the original term on both counts in the two seeds tested: 85% vs 73% behind the wall, CEM 88% vs 73% (control 94%) ([11](docs/exp11-check-negative-ablation-nonlog.md)).
8. **A heavier forward loss alone also keeps the rooms apart.** Raising SMWM's forward-loss weight from 1 to an effective 65 (inverse weight 10) removes the wall-crossing edges, reaches 55% behind the wall and costs CEM only 2 points; the plain real-transition term of experiment 11 works the same way, without needing the inverse model. The random-pair term still gives the better roadmap (85%) ([12](docs/exp12-forward-weight-control.md)). Smaller weights (4, 16) shrink the false edges and the twin closeness gradually but leave behind-the-wall success at 0%, because hundreds to thousands of false edges remain; among the weights tested, the separation and a 20–42 point loss of the inverse model as a local controller both appear only at 65 ([13](docs/exp13-forward-weight-sweep.md)).
9. **Combining a moderate forward weight with a light random-pair term moves the trade-off but does not remove it.** At w = 16 with the random-pair term at a third of its experiment-11 weight, the false edges go and the inverse model and CEM stay at the unchanged model's level, but the roadmap reaches 62% and 75% behind the wall against 85% for the random-pair term with the plain real-transition term. A weaker random-pair term leaves 20–28 false edges per graph in one seed, and success falls to 0–3% ([14](docs/exp14-forward-weight-plus-random-pairs.md)).
10. **The in-room failures of those models come from near misses, not from false edges.** The forward check almost never keeps pairs more than one step apart. Most "invalid" in-room edges differ from the next node only in heading, which does not affect the allocentric car's motion. The failures that concentrate in single graphs come from one doorway edge, one step long, that the inverse action misses by 2.2 px; every behind-the-wall path must use the door ([15](docs/exp15-in-room-failures.md)).
11. **Preferring edges with a lower check error does not avoid them.** Re-weighting edge costs by the forward-check error, with no retraining, fixes the doorway bottleneck in two of four graphs but creates new failures elsewhere; over 12 models the mean behind-the-wall success changes by −2 points, although the same change gained 4 points on held-out graphs. The check error barely predicts which edges the inverse action will miss (AUROC 0.53–0.60) ([16](docs/exp16-error-weighted-costs.md)).
12. **Three graphs per model were too few; the picture holds, two comparisons do not.** On 10 fresh roadmap graphs per model, behind-the-wall success varies from graph to graph with a standard deviation of 13–30 points, and the earlier 3-graph means are off by a median of 9.5 points. The unchanged model and w = 16 still never get behind the wall, and every term that removes the wall-crossing edges still does. But the original term at λ = 0.1 is as good as B (76% / 72% vs 77% / 70%), and M003's weaker roadmap holds in one training seed only. Differences under about 10 points between these terms should not be read ([17](docs/exp17-ten-fresh-graphs.md)).
13. **On CEM and the inverse model, too, the original term at λ = 0.1 ties B.** Re-measured on 500 fresh tasks, only the original weight λ = 1 has a large CEM cost in both training seeds (18–24 points; R at λ 0.1 and B cost 4–14 depending on the seed) and only the heavy forward weight a clear inverse-model cost (19–36 points); the two training seeds of R at λ = 0.1 and of B disagree on which is better at CEM. The earlier 100-task numbers were within 2 points (median) of the new ones ([18](docs/exp18-cem-inverse-500-tasks.md)). *Revised by experiment 19: with four training seeds, B costs CEM less than R at λ 0.1.*
14. **With four training seeds, B and the random-pair term alone are the best balance, and M003 trades the roadmap for CEM.** Every term separates the rooms in all four seeds. B and N− reach about 71–72% behind the wall with CEM at 89% and cannot be told apart; R at λ 0.1 ties them behind the wall but costs CEM more (82%); M003 keeps CEM at the control's level (96%) and gives up about 6 points behind the wall ([19](docs/exp19-four-training-seeds.md)).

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

![The two-room world](figs/env.png)

- **Model:** the official SMWM toy code and loss (`third_party/smwm_toy/models.py`; CNN encoder, MLP forward and inverse models, λ = 10), trained on 50k random transitions for 20 epochs.
- **Dot world** (`env.py`): two rooms joined by a doorway; an action moves the agent by up to 8 px per axis and the wall blocks motion. Here an action *is* a displacement, the easiest case for an inverse model.
- **Car world** (`env_car.py`): same rooms, but the agent has one of 16 headings; an action is (turn up to ±90°, drive forward or backward up to 8 px). The same action moves the agent differently depending on its heading.
- **Allocentric car** (`env_car_allo.py`, from [experiment 3](docs/exp03-objective-vs-environment.md) on): the same car images, but an action is a world-frame displacement, as in the dot world, and the heading turns to face the direction of motion.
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
- The roadmap breaks in every seed (23–30% same room, 0% behind the wall). We first guessed that randomly sampled states are rarely one step apart; [experiment 1](docs/exp01-trajectory-roadmaps.md) rules this out. The main causes are false links at the two ends of each plan, and a latent that confuses the two rooms (in all 3 seeds; see [experiment 2](docs/exp02-seed-aliasing.md)).
- Training notes: when the heading is drawn only as a 3-pixel nose, the inverse model does not learn at all, even when trained alone; the small encoder cannot see the heading. With a body colour per heading (the default, `CAR_COLOR=1`), joint training learns, but the inverse loss leaves chance level much later than in the dot world.

The behind-the-wall numbers here are for the unchanged SMWM models; [experiment 9](docs/exp09-representation.md) changes them with a training term.

## Experiments

Each experiment has its own page in [`docs/`](docs/): question, rule fixed in advance, results, verdicts and caveats. Experiments 1–3 use the egocentric car; experiment 4 adds the allocentric car, which is the main world from experiment 5 on.

| # | Question | Result |
|---|---|---|
| [1](docs/exp01-trajectory-roadmaps.md) | Is the car-world roadmap failure caused by sparse nodes? | No. False links at both ends of each plan, waypoint deadlock (fixed by the anchor policy) and room aliasing |
| [2](docs/exp02-seed-aliasing.md) | Is the room aliasing specific to one seed? | No: all 3 egocentric car seeds alias, no dot seed does; the room is decodable but tiny in latent distance |
| [3](docs/exp03-objective-vs-environment.md) | Does the aliasing come from the objective or the environment? | No clear effect of world-frame actions or a multi-step inverse term (pre-registered); λ_ms = 10 reduces aliasing but hurts planning (exploratory) |
| [4](docs/exp04-rare-wall-crossing-links.md) | Can the label-free roadmap get behind the wall once wall-crossing links are rare? | Only with a position gate (47–67%); without it 0–14%, because shortest paths pick the few false edges |
| [5](docs/exp05-robust-roadmaps.md) | Can the label-free roadmap be made robust to a few false edges? | Persistent deletion of failed edges (V3p): 31% (0 / 27 / 67% per seed); the other variants no clear effect |
| [6](docs/exp06-mislocalisation.md) | Can deletion rules aimed at mislocalisation do better? | No clear effect; V3p works by deleting edges of nodes the agent wrongly locates itself on |
| [7](docs/exp07-multistep-blame.md) | Do multi-step blame windows help? | No clear effect (26% and 33%) |
| [8](docs/exp08-long-task-sequences.md) | Is seed 0 only short of tasks? | No: under 10% after 1,000 tasks; the other seeds plateau at 50–65% |
| [9](docs/exp09-representation.md) | Can a label-free change to the representation keep the rooms apart? | Check negatives (R): reduces, with a cost (79% / 29% behind the wall, CEM −20 to −24 points); whitened metric: no clear effect |
| [10](docs/exp10-check-negative-ablation.md) | Which half of the check-negative term does the work? | Each half alone collapses; open |
| [11](docs/exp11-check-negative-ablation-nonlog.md) | The same question, in a form whose halves train alone | Random-pair half alone: full effect; plain real-transition half alone: partial (edges removed too); both together beat R behind the wall and on CEM (2 seeds) |
| [12](docs/exp12-forward-weight-control.md) | Is the real-transition term just a heavier forward loss? | Yes, to first order: the same term with the true action removes the edges (55% behind the wall, CEM −2 points) |
| [13](docs/exp13-forward-weight-sweep.md) | How much forward weight does it take? | Edges fall gradually with the weight, but success needs w = 65 (0% at 4 and 16); the inverse cost also starts at 65 |
| [14](docs/exp14-forward-weight-plus-random-pairs.md) | Can w = 16 plus a light random-pair term keep both strengths? | No arm does: λ_N 0.03 keeps the inverse model and CEM but reaches 62% / 75% behind the wall (B: 85%); λ_N 0.01 leaves 73 false edges in one seed (1%) |
| [15](docs/exp15-in-room-failures.md) | Where do the in-room failures come from? (diagnostic) | Not from pairs more than one step apart: mostly heading-only mismatches (rarely harmful) and, where failures concentrate, one doorway edge missed by 2.2 px |
| [16](docs/exp16-error-weighted-costs.md) | Can error-weighted edge costs avoid the doorway near misses? | No clear effect over 12 models (−2 points); M003 reaches the experiment-14 bar by one point, through one graph |
| [17](docs/exp17-ten-fresh-graphs.md) | Which earlier claims survive 10 fresh roadmap graphs per model? | Graph-to-graph SD 13–30 points; most orderings hold; R at λ 0.1 ties B, and B vs M003 is unclear |
| [18](docs/exp18-cem-inverse-500-tasks.md) | What do the terms cost CEM and the inverse model, on 500 fresh tasks? | R at λ 0.1 ties B on both; only R at λ 1 costs CEM and only w = 65 the inverse model clearly |
| [19](docs/exp19-four-training-seeds.md) | Which differences between the leading terms survive four training seeds? | B ≈ N− (best balance); B better than R λ 0.1 on CEM; M003: better CEM, weaker roadmap |

## Limitations

- Toy environments, 64×64 pixels; 3 training seeds per world (5 for the allocentric car in experiment 9).
- Roadmap nodes are sampled uniformly over free states, including the doorway. Real offline data may not cover such bottlenecks.
- The CEM setup (H = 5, 300 samples, 30 iterations) is the one used here, not necessarily the paper's.
- The car world draws the heading as colour as well as a nose, to make it visible to the small official encoder.
- All three car-world models confuse the two rooms in their latents (see the seed experiment). No training change tried here (multi-step inverse terms at three strengths, or switched off halfway) reliably reduces the false wall-crossing links in the egocentric car without a cost. In the allocentric car they are rare in two of three seeds, and then shortest-path planning still finds them: a few dozen are enough to break the label-free roadmap. Deleting edges that fail during execution, and keeping the deletions across tasks, recovers 27–67% behind the wall in those two seeds, by removing nodes the agent wrongly locates itself on rather than by detecting the false edges; it does not help in the seed with thousands of false edges, even over 1,000 tasks. A label-free training term that makes the planner's forward check reject random state pairs (experiment 9) removes almost all wall-crossing edges and lets the label-free roadmap reach 79% (allocentric) and 29% (egocentric) behind the wall, but costs CEM 20–24 points; experiments 10 and 11 split the term: either half alone removes the wall-crossing edges, and a non-logarithmic version of both halves costs CEM 6 points (two seeds). The trajectory-roadmap experiment uses only seed 0.
- In the allocentric car, "truly valid" edges and the outcome label `invalid_edge_on_path` require the heading to match as well as the position, although the heading does not affect that car's motion; they overstate how wrong a graph is (experiment 15).
- Behind-the-wall success of one model varies from roadmap graph to roadmap graph with a standard deviation of 13–30 points; results of experiments 9–16 use 3 graphs per model, so their differences under about 10 points are within noise (experiment 17).

## Reproduce

```bash
pip install -r requirements.txt
```

The commands for every result are in [`docs/reproduce.md`](docs/reproduce.md). Trained checkpoints are in `checkpoints/`, and all evaluation outputs and logs in `results/`. Everything runs on CPU.

## Files

| File | Purpose |
|---|---|
| `env.py`, `env_car.py` | Two-room dot world and car world (rendering, dynamics, task helpers) |
| `train.py` | Official SMWM loss on these worlds; optional snapshots (`--snap`), trajectory data (`--traj`), multi-step inverse term (`--lam_ms`), switching it off after an epoch (`--ms_until`), the check-negative term of experiments 9 and 10 (`--lam_neg`, `--neg_detach_pos`, `--neg_detach_neg`), the plain real-transition term of experiment 11 (`--lam_pos`), and the true-action forward term of experiment 12 (`--lam_fwd_sum`) |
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
| `diag_spread.py` | Latent spread and forward-check statistics (collapse check, experiment 11) |
| `table_exp11.py` | Tables and pre-registered verdicts for experiment 11 |
| `table_exp12.py` | Table and pre-registered verdict for experiment 12 |
| `table_exp13.py` | Table and pre-registered verdicts for experiment 13 |
| `table_exp14.py` | Table and pre-registered verdicts for experiment 14 |
| `diag_inroom.py` | Classes in-room invalid edges by position and attributes failed episodes (experiment 15) |
| `table_diag_inroom.py` | Tables for experiment 15 |
| `roadmap_guard.py` | Label-free roadmap with error-weighted edge costs (experiment 16) |
| `table_exp16.py` | Table and pre-registered verdicts for experiment 16 |
| `table_exp17.py` | Tables and pre-registered verdicts for experiment 17 |
| `exp18_eval.py` | CEM and the inverse model on 500 fresh same-room tasks (experiment 18) |
| `table_exp18.py` | Tables and pre-registered verdicts for experiment 18 |
| `table_exp19.py` | Tables and pre-registered verdicts for experiment 19 |
| `diagnose.py` | Latent probe, PCA and roadmap connectivity |
| `figs.py`, `fig_rq1_units.py`, `fig_arch.py`, `fig_env.py`, `fig_latent.py`, `anim.py` | Figures and animations |
| `docs/` | One page per experiment, and the commands to reproduce everything |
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
