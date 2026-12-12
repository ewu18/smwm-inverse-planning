# Experiment 11: pre-registration (written before any experiment-11 run on an evaluation seed; committed before training)

Question: which half of the check-negative idea separates the rooms, using a form in which each half can be
trained alone? (Experiment 10: in the logarithmic form of R, each half alone collapses.)

## Form
All arms: SMWM loss + some of the two terms below, with e = ||g(z, clamp(h(z, z'))) - z'||^2 (the planner's
forward check), e_pos on the batch's real transitions, e_neg on random pairs (cyclic shift), kappa = 10.
- **Positive term** (`--lam_pos 1`): lam_P * mean e_pos, lam_P = 1. Plain, not logarithmic.
- **Negative term** (`--lam_neg 0.1 --neg_detach_pos 1`): lam_N * mean relu(log kappa + log sg(mean e_pos) - log e_neg),
  lam_N = 0.1.
The positive term's gradient flows only through e_pos and the negative term's only through e_neg, so removing
one term removes exactly one gradient path (in R both paths came from one hinge).

## Smoke tests (allocentric car, training seed 7, not an evaluation seed; logs results/smoke11_*.log;
## latent statistics from diag_spread.py on held-out data seed 9)
| Run | Epochs | Inverse loss (last epoch) | Total latent variance | Random pairs with e_neg < kappa * mean e_pos |
|---|---|---|---|---|
| Control | 5 | 0.0189 | 1.99 | 28.5% |
| Positive term, lam_P = 1 | 5 / 10 | 0.0398 / 0.0212 | 0.116 / 0.26 | 89.6% / 27.5% |
| Positive term, lam_P = 0.1 | 5 | 0.0298 | 0.55 | 50.0% |
| Log positive half alone (exp-10 P), lam = 0.1 | 5 | 0.3345 (collapsed) | 7.6e-08 | 100% |
| Negative term, lam_N = 0.1 | 5 | 0.0225 (forward loss 16x control) | 18.3 (4% of entries saturated) | 25.9% |
| Both, lam_P = 1, lam_N = 1 | 5 | 0.0189 | 4.54 | 10.5% |
| Both, lam_P = 1, lam_N = 0.1 | 5 | 0.0186 | 0.96 | 12.0% |
Choice: lam_P = 1 (shrinks the latent early but recovers by epoch 10), lam_N = 0.1 (lam_N = 1 alone collapsed in
experiment 10); the smaller log weight does not rescue the log positive half.

## Arms (allocentric car, aliased training seeds 0 and 3)
- **B, both terms**: `car_allo_b11_s{0,3}`
- **P+, positive term only**: `car_allo_p11_s{0,3}`
- **N-, negative term only**: `car_allo_n11_s{0,3}`
- **R01, R at lam = 0.1** (the experiment-9 term with gradients through both halves, `--lam_neg 0.1`):
  `car_allo_rn01_s0` exists from the experiment-9 pilot (trained, never evaluated for planning);
  `car_allo_rn01_s3` is trained here with the same command. R01 differs from B only in the form of the
  real-transition half (inside the log hinge vs plain), so it narrows the gap between "B" and "R"; it is also
  one point of the lam_R trade-off between graph quality and CEM (next step 12).
- Existing: control `car_allo_s{0,3}`, R `car_allo_rn1_s{0,3}` (experiment 9).
- Training order: B, P+, N-, each seed 0 then 3, then R01 seed 3; all with `--snap 5,10,15` (only final
  checkpoints are committed). Evaluation in the same order, then R01 seed 0.

## Evaluation (as experiment 9, same tasks and roadmap-data seeds 0-2)
plan_eval + cem_inv30; roadmap_traj with the five experiment-4 variants; diag_crosswall / diag_twinedge /
diag_twin / diag_alias; roadmap_robust prune_p; diag_cemcost; diag_spread.

## Rule
- **Collapsed**: epoch-20 inverse training loss >= 0.25, or more than 50% of latent entries with |z| > 0.99
  (diag_spread). Collapsed models are reported by their losses and latent statistics only.
- Metrics as in `table_exp9.py`: wall-crossing edges = `diag_crosswall.py` total over roadmap-data seeds 0-2;
  behind-the-wall success = mean over the 3 data seeds of `cross@80` for `T+chk/q50@a` in `roadmap_traj`.
- Per seed, against that seed's control: *separates* = wall-crossing edges (T+chk/q50, 3 data seeds summed)
  <= 50% of the control and behind-the-wall success (T+chk/q50@a, no repair) >= control + 30 points.
- **Gate (B)**: B separates in both seeds -> the family shows the effect; the halves are judged against B.
  Otherwise the experiment is inconclusive about which half works, and P+ and N- are reported descriptively.
  Secondary, reported but not used in the verdict: whether B is within 15 points of R behind the wall.
- **Halves** (each of P+ and N-, if the gate passes):
  - *Carries the effect*: in both seeds, edges <= 50% of the control and behind-the-wall success >= B's minus 15 points.
  - *No effect*: in both seeds, edges > 50% of the control.
  - *Partial*: otherwise (including one collapsed seed).
- Reading: N- carries + P+ no effect -> the push on random pairs separates the rooms (contrastive mechanism);
  P+ carries + N- no effect -> pulling real transitions suffices; both carry -> either suffices;
  neither carries -> the two terms are needed together.
- Mechanism evidence required for any "carries" claim: twin closer than 4 px and exact-twin acceptance
  (diag_twin, diag_twinedge) must fall in the same direction as the edge count.
- **R01** is not part of the verdict: per seed it is reported as *separates* or not, and against B (is B within
  15 points of R01 behind the wall, and does it keep at least as few wall-crossing edges as 2x R01's?).
- Costs (reported, not in the verdict): forward / inverse loss vs control, CEM 30 iterations, valid candidates
  kept, same-room success, latent variance.

## Predictions
- E1: P+ has no effect (a state and its twin have the same one-step dynamics; seed-7 smoke: random-pair
  separation equal to the control at epoch 10).
- E2: N- is partial or carries the effect, with a larger CEM cost than P+.
- E3: B passes the gate.
- E4: R01 separates in at least one of the two seeds, and its CEM 30-iteration success is at least 5 points
  above R's (lam = 1) in both seeds.

## Disclosure
While designing this experiment, `diag_spread.py` was run on `car_allo_s0`, `car_allo_rn1_s0`,
`car_allo_rn01_s0` and `car_allo_rnP_s0` (latent variance, mean check error and the share of random pairs
with e_neg < kappa * mean e_pos on held-out data seed 9): for `car_allo_rn01_s0` that share is 7.9%
(control 18.4%, R 4.5%). No planning, graph or aliasing result of any experiment-11 or R01 model was seen.
