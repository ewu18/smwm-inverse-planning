# Experiment 14: pre-registration (written before any experiment-14 run on an evaluation seed; committed before training)

Question: experiment 13 showed that an effective forward weight w = 16 halves the false wall-crossing edges and
the twin closeness without hurting the inverse model or CEM, but leaves behind-the-wall success at 0%. Experiment
11's random-pair term alone (N-, lam_N = 0.1, w = 1) reached 85% behind the wall but inflated the latent (forward
loss 8-11x the control). Can a light random-pair term on top of w = 16 keep both strengths: the random-pair term's
roadmap and w = 16's inverse model and CEM?

## Arms (allocentric car, training seeds 0 and 3, `--snap 5,10,15`, evaluated as experiments 11-13)
- **M003**: w = 16 + random-pair term at lam_N = 0.03 (`--lam_fwd_sum 0.234375 --lam_neg 0.03 --neg_detach_pos 1`): `car_allo_m003_s{0,3}`
- **M001**: the same at lam_N = 0.01 (`--lam_neg 0.01`): `car_allo_m001_s{0,3}`
- References: control `car_allo_s*`, w = 16 `car_allo_w16_s*` (experiment 13), N- `car_allo_n11_s*` and
  B `car_allo_b11_s*` (experiment 11), w = 65 `car_allo_f12_s*` (experiment 12).

## Smoke tests (training seed 7, 5 epochs; results/smoke14_*.log; diag_spread.py on held-out data seed 9)
| Run | Forward loss | Inverse loss | Random-pair term | Latent variance | Random pairs passing kappa |
|---|---|---|---|---|---|
| Control | 0.0019 | 0.0189 | – | 1.99 | 28.5% |
| w = 16 | 0.00022 | 0.0372 | – | 0.145 | 71.5% |
| w = 16 + lam_N 0.1 | 0.0060 | 0.0415 | 2.366 (flat from epoch 1) | 0.148 | 100% (median ratio 0.9) |
| w = 16 + lam_N 0.03 | 0.0011 | 0.0274 | 2.28 -> 0.34 | 1.07 | 28.0% |
| w = 16 + lam_N 0.01 | 0.00062 | 0.0333 | 2.03 -> 0.63 | 0.47 | 45.6% |
lam_N = 0.1 (the experiment-11 value) is dropped: the two terms fight, the random-pair term stays at log kappa from
epoch 1 and the forward check stops telling random pairs from real transitions.

## Rule
- **Collapsed**: as experiments 11-13. **Degenerate check**: 90% or more of random pairs passing kappa
  (diag_spread.py, held-out data seed 9). Collapsed or degenerate models are reported but not evaluated.
- Metrics as experiments 11-13. Per arm, in each seed:
  (1) *separates*: wall-crossing edges <= 50% of the control and behind-the-wall success >= control + 30 points;
  (2) behind-the-wall success >= N-'s minus 15 points (N-: 85% seed 0, 84% seed 3);
  (3) inverse only (same room) >= control's minus 10 points;
  (4) CEM 30 iterations >= control's minus 5 points.
- Verdict per arm: **keeps both** = (1)-(4) in both seeds; **separates with a cost** = (1) in both seeds but not
  all of (2)-(4); **no added effect** = (1) fails in both seeds; **partial** = otherwise.
- The answer to the question is yes if at least one arm keeps both.
- Reported, not in the rule: forward / inverse loss vs control, latent variance and saturation, twin metrics,
  comparison with B and w = 65.

## Predictions
- Q1: M003 keeps both.
- Q2: M001 separates in at least one seed.
- Q3: at least one arm keeps both.
