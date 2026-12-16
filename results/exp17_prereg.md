# Experiment 17: pre-registration (written before any run on the new roadmap-data seeds; committed before running)

Question: experiment 16 showed that the behind-the-wall success of one model on one roadmap graph can swing by 30-40
points between graphs. Every comparison in experiments 9-16 rests on 3 graphs per model (roadmap-data seeds 0-2). Which
of the earlier claims survive 10 fresh graphs per model?

## Design
- **Planner**: the label-free roadmap `T+chk/q50@a`, no repair, run through `roadmap_guard.py` with beta = 0 (which
  reproduces `roadmap_traj.py` task by task; experiment 16). Same 100 behind-the-wall tasks (budget 80) and 100 same-room
  tasks (budget 20) on every graph.
- **New graphs**: roadmap-data seeds 10-19 (2,000 trajectory nodes each, `trajectory_nodes(2000, 100 + ds)`). Seed 9 was
  used for design in experiments 15-16 and is excluded; seeds 0-2 are the earlier evaluation graphs.
- **Models** (allocentric car, training seeds 0 and 3, 20 models): control `car_allo_s*`, R (lambda 1) `car_allo_rn1_s*`,
  R (lambda 0.1) `car_allo_rn01_s*`, B `car_allo_b11_s*`, N- `car_allo_n11_s*`, P+ `car_allo_p11_s*`, w = 16
  `car_allo_w16_s*`, w = 65 `car_allo_f12_s*`, M003 `car_allo_m003_s*`, M001 `car_allo_m001_s*`.
- **Primary numbers**: per model, the mean behind-the-wall success over the 10 new graphs, its graph-to-graph standard
  deviation, and a 95% bootstrap interval over graphs (10,000 resamples, seed 0). Secondary: the pooled mean over all 13
  graphs (0-2 from the stored `roadmap_traj` results), same-room success, wall-crossing edges per graph.

## Rule (all on the 10 new graphs, each training seed separately)
For a claim "A is better than B": *holds* if mean(A) - mean(B) >= 5 points in both seeds; *reversed* if <= -5 points in
both; else *unclear*. For "A is about equal to B": *holds* if |mean(A) - mean(B)| < 10 points in both seeds; else *fails*.
- **C1** (exp. 9/11): B better than R (lambda 1).
- **C2** (exp. 11): N- about equal to B.
- **C3** (exp. 11): B better than P+.
- **C4** (exp. 12): w = 65 separates: mean >= control + 30 points in both seeds (holds / fails).
- **C5** (exp. 12): B better than w = 65.
- **C6** (exp. 13): w = 16 stays near 0%: mean <= 10% in both seeds (holds / fails).
- **C7** (exp. 14): B better than M003.
- **C8** (exp. 14 condition 2): M003 >= N-'s mean minus 15 points in both seeds (holds / fails), with N- measured on the
  same new graphs.
- **C9** (exp. 11, E4): R (lambda 0.1) separates, as C4.
- **Stability of 3-graph estimates**: for each of the 20 models, |mean over seeds 0-2 - mean over the 10 new graphs|;
  reported with its median and maximum, no verdict.

## Predictions
- P1: the graph-to-graph standard deviation is >= 10 points for most separating models.
- P2: C1, C3, C4, C5 and C6 hold; C2 holds.
- P3: C7 holds and C8 fails (M003's roadmap is weaker than B's, as in experiment 14).
- P4: for at least one model the 3-graph mean differs from the 10-graph mean by >= 10 points.
