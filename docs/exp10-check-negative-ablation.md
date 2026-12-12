# Experiment 10: Which half of the check-negative term does the work?

[← Experiment 9](exp09-representation.md) · [Index](../README.md#experiments) · [Experiment 11 →](exp11-check-negative-ablation-nonlog.md)


**Question.** The R term of experiment 9, λ · mean relu(log κ + log mean e_pos − log e_neg), sends gradients through both halves: it pulls the check error on real transitions (e_pos) down and pushes it on random pairs (e_neg) up. Which half separates the rooms?

**Arms** (pre-registration in `results/exp10_prereg.md`; allocentric car, the two aliased training seeds 0 and 3, λ = 1, κ = 10, otherwise as R):
- **P, real-transition half only** (`--neg_detach_neg 1`): the same term with the gradient stopped through e_neg, so when the term is active is still decided by the random pairs; only the push on them is removed.
- **N, random-pair half only** (`--neg_detach_pos 1`): the originally pre-registered form, which had collapsed in a 4-epoch smoke test, now run for 20 epochs.

**Rule fixed in advance.** *Collapsed*: epoch-20 inverse training loss ≥ 0.25 (chance is about 0.33); collapsed models are reported by their losses only. Otherwise: *reproduces R* (both seeds ≤ 50% of the control's wall-crossing edges and behind-the-wall success within 15 points of R), *no effect* (both seeds > 50%), else *partial*. Predictions: (A1) P has no effect; (A2) N collapses in both seeds; (A3) P keeps CEM within 5 points of the control.

**Results** (`table_exp10.py`; latent spread from 2,000 states, `results/exp10_latent_spread.txt`):

| Arm | Seed | Epoch 1: fwd / inv / R-term | Epoch 5: fwd / inv / R-term | Epoch 20: fwd / inv / R-term | Collapsed (inv >= 0.25 at epoch 20) |
|---|---|---|---|---|---|
| Control (SMWM) | 0 | 0.004478 / 0.2139 / – | 0.002747 / 0.0243 / – | 0.001298 / 0.0089 / – | no |
| Control (SMWM) | 3 | 0.003895 / 0.1857 / – | 0.001940 / 0.0221 / – | 0.000939 / 0.0089 / – | no |
| R: both halves | 0 | 0.000933 / 0.2522 / 1.286 | 0.000186 / 0.0181 / 0.087 | 0.000357 / 0.0109 / 0.045 | no |
| R: both halves | 3 | 0.000649 / 0.2656 / 1.310 | 0.000181 / 0.0190 / 0.091 | 0.000339 / 0.0116 / 0.046 | no |
| P: real-transition half only | 0 | 0.000047 / 0.3347 / 2.307 | 0.000001 / 0.3346 / 2.304 | 0.000000 / 0.3346 / 2.303 | yes |
| P: real-transition half only | 3 | 0.000036 / 0.3345 / 2.306 | 0.000001 / 0.3346 / 2.304 | 0.000000 / 0.3346 / 2.303 | yes |
| N: random-pair half only | 0 | 0.764687 / 0.3357 / 2.303 | 0.044738 / 0.3347 / 2.303 | 0.017844 / 0.3346 / 2.303 | yes |
| N: random-pair half only | 3 | 0.788972 / 0.3352 / 2.303 | 0.048289 / 0.3346 / 2.303 | 0.021334 / 0.3345 / 2.303 | yes |

| Model | Total latent variance | Mean pairwise latent distance | Latent entries with abs > 0.99 |
|---|---|---|---|
| `car_allo_s0` | 2.97 | 2.28 | 0.00 |
| `car_allo_s3` | 1.93 | 1.85 | 0.00 |
| `car_allo_rn1_s0` | 0.862 | 1.22 | 0.00 |
| `car_allo_rn1_s3` | 0.888 | 1.23 | 0.00 |
| `car_allo_rnP_s0` | 3.49e-09 | 3.07e-05 | 0.00 |
| `car_allo_rnP_s3` | 4.28e-09 | 3.8e-05 | 0.00 |
| `car_allo_rnN_s0` | 0 | 0 | 1.00 |
| `car_allo_rnN_s3` | 0 | 0 | 1.00 |

**Verdicts (pre-registered rule).** P and N are both **collapsed** in both seeds, so neither was evaluated for planning.

**Findings.**
1. **A2 holds; A1 fails in a way the rule did not anticipate:** P does not train to a working model with no effect; it collapses from the first epoch. A3 cannot be tested.
2. **The two halves collapse in opposite ways.** P maps every image to the same point (latent variance about 4·10⁻⁹): with nothing pushing random pairs apart, the cheapest way to make the real-transition check error small is to make every latent equal, and the log in the term makes its gradient grow as that error shrinks, overpowering the inverse loss (whose weight is 10); this is an explanation consistent with the losses, not tested separately. N drives every latent entry to the tanh limit of ±1 (variance 0), so all latents are again identical. In both, the inverse loss stays at chance for all 20 epochs.
3. **Only the combination trains.** In R the two halves balance: pulling real transitions together is safe only while random pairs are pushed apart, and vice versa. So the ablation cannot say which half separates the rooms; it shows that neither half can be removed from this form of the term at λ = 1.

**Caveats.** Two seeds, one λ. A non-logarithmic version of the real-transition half (for example plain MSE on the check error), or a smaller λ, might not collapse and would allow a cleaner ablation; that was not part of this design.

---

[← Experiment 9](exp09-representation.md) · [Index](../README.md#experiments) · [Experiment 11 →](exp11-check-negative-ablation-nonlog.md)
