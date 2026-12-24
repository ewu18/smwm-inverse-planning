# Experiment 19: pre-registration (written before any experiment-19 training; committed before training)

Question: experiments 17 and 18 left the leading training terms within training-seed noise of each other (two seeds
each). With two more training seeds, which differences between R (lambda 0.1), B, N- and M003 are real?

## Arms (allocentric car, new training seeds 1 and 2, `--snap 5,10,15`)
- R (lambda 0.1): `--lam_neg 0.1` -> `car_allo_rn01_s{1,2}`
- B: `--lam_pos 1 --lam_neg 0.1 --neg_detach_pos 1` -> `car_allo_b11_s{1,2}`
- N-: `--lam_neg 0.1 --neg_detach_pos 1` -> `car_allo_n11_s{1,2}`
- M003: `--lam_fwd_sum 0.234375 --lam_neg 0.03 --neg_detach_pos 1` -> `car_allo_m003_s{1,2}`
- Existing for seeds 1 and 2: control `car_allo_s{1,2}`, R (lambda 1) `car_allo_rn1_s{1,2}`.
Note: seeds 1 and 2 alias the rooms much less than seeds 0 and 3 (the control keeps 354 and 229 wall-crossing edges on
the earlier graphs against 5,794 and 5,604), so differences between terms may be smaller there.

## Environment check (before training)
The container's PyTorch changed to 2.15.0 since experiment 18. Re-running stored results under it reproduces them
exactly: the roadmap of `car_allo_b11_s0` on roadmap-data seed 10 (100 / 100 behind-the-wall tasks identical) and CEM on
task set 21 (100 / 100 identical); and retraining `car_allo_b11_s0` to epoch 10 gives loss lines and weights bit-identical
to the stored epoch-10 snapshot.

## Evaluation (the protocols of experiments 17 and 18)
For the 8 new models and the 4 existing seed-1/2 models: `diag_spread.py` (collapse check, as experiments 11-14), the
roadmap `T+chk/q50@a` without repair on roadmap-data seeds 10-19 (`roadmap_guard.py --betas 0`), and CEM (30 iterations),
CEM from the inverse proposal (30 iterations) and the inverse model alone on the 500 same-room tasks of task seeds 21-25
(`exp18_eval.py`). Seeds 0 and 3 come from experiments 17 and 18 unchanged.

## Rule (training seeds 0, 1, 2, 3, paired by seed; metrics: behind-the-wall success over the 10 graphs, CEM 30 over 500
## tasks, inverse only over 500 tasks)
For a pair (A, B) and a metric, with d_s = A - B in training seed s:
- *A better*: mean of d_s >= 5 points and d_s > 0 in at least 3 of the 4 seeds;
- *B better*: mean <= -5 points and d_s < 0 in at least 3 of the 4 seeds;
- else *tie*.
Pairs: **Q1** R (lambda 0.1) vs B; **Q2** N- vs B; **Q3** M003 vs B; **Q4** R (lambda 0.1) vs R (lambda 1). Each on the
three metrics (12 verdicts). A collapsed model (as experiments 11-14) is reported and its pairs are judged on the
remaining seeds with "at least 3 of 4" replaced by "all".
Reported, not in the rule: per-seed values, seed-to-seed range, separation against the control in seeds 1 and 2.

## Predictions
- P1: Q1 ties on all three metrics.
- P2: Q2 ties on the roadmap and the inverse model; N- better on CEM.
- P3: Q3: B better on the roadmap, M003 better on CEM, tie on the inverse model.
- P4: Q4: R (lambda 0.1) better on CEM, tie on the inverse model; R (lambda 0.1) better on the roadmap.
