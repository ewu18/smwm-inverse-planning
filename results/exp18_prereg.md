# Experiment 18: pre-registration (written before any run on the new task sets; committed before running)

Question: on 10 fresh roadmap graphs (experiment 17), R at lambda 0.1 ties B behind the wall. What do the terms cost the
other planners? Every CEM and inverse-only number so far comes from one set of 100 same-room tasks (task seed 11). This
experiment re-measures them on 500 new same-room tasks per model.

## Design
- **Tasks**: 5 new sets of 100 same-room tasks, `make_tasks(default_rng(t), "same", 100)` for t = 21, ..., 25 (task seed 11
  was the earlier evaluation set; seed 99 was used only to time the planners). Budget 20 steps, as before.
- **Planners** (`plan_eval.run_episode`): CEM with 30 iterations from the default start (`cem`, iters 30), CEM with 30
  iterations from the inverse proposal (`cem_inv`, iters 30), and the inverse model alone (`inv_greedy`). The CEM noise
  generator is `torch.Generator().manual_seed(t)` for task set t.
- **Models**: the 20 of experiment 17 (allocentric car, training seeds 0 and 3): control, R (lambda 1), R (lambda 0.1), B,
  N-, P+, w = 16, w = 65, M003, M001.
- **Numbers**: success over the 500 tasks per model and planner, with a 95% bootstrap interval over tasks (10,000
  resamples, seed 0); the old 100-task numbers alongside.

## Rule (each training seed separately; differences in points of success over the 500 tasks)
"A better than B" *holds* if the difference is >= 5 points in both seeds, is *reversed* at <= -5 in both, else *tie*.
- **Q1, CEM (default start), R (lambda 0.1) vs B**: holds / reversed / tie.
- **Q2, inverse only, R (lambda 0.1) vs B**: same.
- **Q3, the overall comparison of R (lambda 0.1) and B**: R (lambda 0.1) is the better trade-off if Q1 holds and Q2 is not
  reversed; B is if Q1 is reversed and Q2 does not hold; else neither is shown to be better.
- Earlier claims re-checked:
  - **C1** (exp. 9): R (lambda 1) costs CEM: its CEM success is >= 10 points below the control's in both seeds.
  - **C2** (exp. 11): B costs CEM less than R (lambda 1): B better than R (lambda 1) on CEM.
  - **C3** (exp. 12): w = 65 keeps CEM: within 5 points of the control in both seeds.
  - **C4** (exp. 14): M003 keeps CEM and the inverse model: CEM within 5 points of the control and inverse only within 10
    points of the control, in both seeds.
  - **C5** (exp. 12): w = 65 weakens the inverse model: inverse only >= 10 points below the control in both seeds.

## Predictions
- P1: Q1 tie, Q2 tie, so Q3 "neither shown to be better".
- P2: C1, C2, C3, C4 and C5 hold.
