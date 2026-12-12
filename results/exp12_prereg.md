# Experiment 12: pre-registration (written before any experiment-12 run on an evaluation seed; committed before training)

Question: in experiment 11, the plain real-transition term alone (P+, lam_P * mean ||g(z, clamp(h(z, z'))) - z'||^2)
removed the wall-crossing edges with no random pairs at all. Does it work only by making the forward model more
accurate, or does it need the inverse model inside the term?

## Arm
- **F** (`--lam_fwd_sum 1`): SMWM loss + 1 * mean ||g(z, a) - z'||^2 with the TRUE action a, summed over latent
  dimensions: the P+ term with h(z, z') replaced by the true action (same weight and units). Allocentric car,
  training seeds 0 and 3 (`car_allo_f12_s{0,3}`), `--snap 5,10,15`, evaluated as experiment 11.
- References: control `car_allo_s{0,3}`, P+ `car_allo_p11_s{0,3}` (experiment 11).

## Smoke test (training seed 7, 10 epochs; results/smoke12_F.log; diag_spread.py on held-out data seed 9)
| Run (epoch 10) | Forward loss | Inverse loss | Total latent variance | Random pairs passing kappa |
|---|---|---|---|---|
| Control (5 epochs) | 0.0019 (epoch 5) | 0.0189 (epoch 5) | 1.99 | 28.5% |
| P+ | 0.000239 | 0.0212 | 0.26 | 27.5% |
| F | 0.000114 | 0.0184 | 0.17 | 29.0% |

## Rule
- **Collapsed**: as experiment 11 (epoch-20 inverse loss >= 0.25 or more than 50% of latent entries saturated).
- **Manipulation check**: F's epoch-20 forward loss <= 2x P+'s in both seeds. If it fails, a "no effect" verdict
  is reported as inconclusive (F would not have reached P+'s forward accuracy).
- Metrics as experiment 11 (`table_exp9.py` stats: wall-crossing edges over roadmap-data seeds 0-2,
  `T+chk/q50@a` behind-the-wall success).
- **Forward accuracy suffices**: in both seeds, edges <= 50% of the control and behind-the-wall success >= P+'s
  minus 15 points; and twin closer than 4 px and exact-twin acceptance below the control's in both seeds.
- **No effect** (the inverse model inside the term matters): in both seeds, edges > 50% of the control.
- **Partial**: otherwise.
- Costs (reported, not in the verdict): forward / inverse loss vs control, CEM 30 iterations, inverse only
  (same room), latent variance.

## Prediction
- F1: forward accuracy suffices (the seed-7 smoke statistics of F and P+ are nearly the same).
- F2 (exploratory): F's inverse-only success is as low as P+'s (within 10 points), i.e. P+'s weak local
  controller comes from the forward weighting, not from the inverse model inside the term.
