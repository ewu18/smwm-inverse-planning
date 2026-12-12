# Experiment 10: pre-registration (written before any experiment-10 run)

Question: which half of the experiment-9 R loss does the work?
R = lam * mean relu(log kappa + log mean e_pos - log e_neg), gradients through both e_pos and e_neg.

## Arms (allocentric car, training seeds 0 and 3, lam = 1, kappa = 10, everything else as R)
- **P, positive half only** (`--neg_detach_neg 1`): same loss, gradient stopped through e_neg. When the
  term is active is still decided by the random pairs, exactly as in R; only the push on random pairs is
  removed. Models `car_allo_rnP_s{0,3}`.
- **N, negative half only** (`--neg_detach_pos 1`): the originally pre-registered form, which collapsed in
  the 4-epoch smoke test on seed 7; here run for the full 20 epochs. Models `car_allo_rnN_s{0,3}`.
- Controls `car_allo_s{0,3}` and R `car_allo_rn1_s{0,3}` exist from experiment 9.

## Evaluation
As in experiment 9: plan_eval + cem_inv30, roadmap_traj with the five experiment-4 variants,
diag_crosswall / diag_twinedge / diag_twin / diag_alias, roadmap_robust prune_p, plus diag_cemcost.

## Rule
- **Collapsed**: epoch-20 inverse training loss >= 0.25 (chance about 0.33-0.37; healthy about 0.009).
  Collapsed models are reported by their losses only and not evaluated for planning.
- For P and for N if not collapsed, paired by seed with the control and with R:
  - **Reproduces R**: in both seeds, wall-crossing edges (label-free graph T+chk/q50, 3 data seeds summed)
    <= 50% of the control, and behind-the-wall success (T+chk/q50@a, no repair) >= R's minus 15 points.
  - **No effect**: in both seeds, wall-crossing edges > 50% of the control.
  - **Partial**: otherwise.
- Reading: P reproduces + N collapses -> the real-transition half suffices (not a contrastive mechanism);
  P no effect + N collapses -> both halves are needed (negatives separate, positive half prevents collapse);
  P partial -> both contribute.

## Predictions
- A1: P has no effect (nothing pushes twins apart).
- A2: N collapses in both seeds.
- A3 (secondary, not in the verdict): if P does not collapse, its RQ1 CEM 30-iteration success is within
  5 points of the control (the CEM cost comes from the push on random pairs).
