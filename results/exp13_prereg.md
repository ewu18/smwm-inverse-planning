# Experiment 13: pre-registration (written before any experiment-13 run on an evaluation seed; committed before training)

Question: experiment 12 showed that raising SMWM's forward-loss weight from 1 to an effective 65 (inverse
weight 10) keeps the two rooms apart. How does the effect depend on the weight: where does it start, is it graded
or threshold-like, and where does the inverse model start to suffer?

## Arms
Effective forward weight w = 1 + 64 * lam_fwd_sum (`--lam_fwd_sum`, experiment 12), allocentric car, training seeds 0
and 3, `--snap 5,10,15`, evaluated as experiments 11-12:
- w = 4 (`--lam_fwd_sum 0.046875`): `car_allo_w4_s{0,3}` (new)
- w = 16 (`--lam_fwd_sum 0.234375`): `car_allo_w16_s{0,3}` (new)
- w = 1: the unchanged SMWM models `car_allo_s{0,3}`; w = 65: F, `car_allo_f12_s{0,3}` (experiment 12).

## Smoke tests (training seed 7, 5 epochs; results/smoke13_*.log; diag_spread.py on held-out data seed 9)
| w | Forward loss | Inverse loss | Total latent variance | Random pairs passing kappa |
|---|---|---|---|---|
| 1 (control) | 0.0019 | 0.0189 | 1.99 | 28.5% |
| 4 | 0.0010 | 0.0209 | 1.03 | 31.0% |
| 16 | 0.00022 | 0.0372 | 0.145 | 71.5% |
| 65 (epoch 5 of the 10-epoch run) | 0.000085 | 0.0393 | – | – |
w = 16 shows the same early dip of the inverse loss as w = 65, which recovered by epoch 10 there.

## Rule
- **Collapsed**: as experiments 11-12. Metrics as experiments 11-12.
- *Separates* (per seed, against its control): wall-crossing edges <= 50% of the control and behind-the-wall
  success >= control + 30 points.
- **Q1, onset**: the smallest tested w (4, 16 or 65) that separates in both seeds.
- **Q2, shape**, from the edge counts as a share of the control's, per seed:
  - *Graded*: in both seeds, at least one of w = 4 and w = 16 lies between 10% and 50% of the control's edges.
  - *Threshold-like*: in both seeds, every tested w lies above 90% or below 10%.
  - *Mixed*: otherwise.
  - Non-monotone counts (a larger w with more edges than a smaller w, by more than 20% of the control's count)
    are reported as such.
- **Q3, inverse cost**: the smallest tested w at which inverse-only success (same room) is at least 10 points
  below the control's in both seeds.
- Reported, not in the rule: CEM 30 iterations, twin metrics, inverse loss, latent variance.

## Predictions
- P1: w = 4 does not separate in either seed (its seed-7 smoke statistics look like the control's).
- P2: onset at w = 16.
- P3: shape graded.
- P4: inverse cost starts at w = 16.
