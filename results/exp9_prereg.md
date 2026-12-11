# Experiment 9: pre-registration (written before any experiment-9 result was seen)

Question: can a label-free change to the representation keep the two rooms apart, so that the
label-free graph keeps few false wall-crossing edges?

## Worlds and models
- Main: allocentric car. Controls `car_allo_s0..s4` (s3, s4 trained new, same recipe and
  `--snap 5,10,15` as s0..s2).
- Secondary: egocentric car, controls `car_s0..s2`. Edge counts and costs only; behind-the-wall
  success is reported but not interpreted (inverse model alone solves 7-15% of same-room tasks).

## Arms
- **W (no retraining)**: whitened latent metric (`make_whiten.py`). Covariance from 20,000 states
  drawn like the training data (seed 5). Eigenvalues floored at eps * lambda_max.
  eps in {1e-1, 1e-2, 1e-3}, one value per world, chosen on held-out roadmap data seed 9 only
  (`diag_whiten_select.py`), from the models that exist at selection time (allocentric s0-s2,
  egocentric s0-s2): among the eps values for which every model's valid-candidate kept fraction
  (graph stat `near_kept_valid_frac`) drops by at most 5 points against the unwhitened model, take the
  one with the fewest wall-crossing edges summed over the models. If none qualifies, W is reported
  as failing its own selection rule and not evaluated further in that world.
- **R (retraining)**: SMWM loss + lam_R * mean relu(log kappa + log sg(mean e_pos) - log e_neg),
  kappa = 10, e = ||g(z, clamp(h(z, z'))) - z'||^2 (the planner's forward check, squared), negatives
  z~ = the batch's next-state latents cyclically shifted by a random offset >= 1 (no pair with itself).
  lam_R chosen per world on training seed 0 from {0.1, 1}: the largest value whose epoch-20 one-step
  forward and inverse training losses are both <= 1.5x the control seed 0. If neither passes, try
  0.01; if that fails too, stop the R arm in that world and report.

## Primary metric
Wall-crossing edges kept by the label-free graph T+chk/q50 (2,000 trajectory nodes, data seeds 0-2
summed; `diag_crosswall.json` total), paired by training seed.

## Cost conditions (settled before results)
- C1 "true one-step edges accepted": the graph's valid-candidate kept fraction
  (`near_kept_valid_frac` of T+chk/q50@a in `roadmap_traj`, mean over 3 data seeds), mean over
  training seeds, drops by at most 5 points. (The design also mentioned diag_twinedge `true_accept`;
  it is about 50% by construction because tau is the median check error on real transitions, so it
  is reported but is not the cost test.)
- C2 same-room success of T+chk/q50@a (mean over data seeds, then training seeds) drops by at most
  5 points.
- R only: C3 every seed's epoch-20 one-step forward and inverse loss <= 1.5x its control; C4 RQ1 CEM
  30 iterations, default start, same-room success (mean over seeds) drops by at most 5 points.

## Verdict per arm and world
- "Aliased seed": control graph keeps >= 1,000 wall-crossing edges (sum of 3 data seeds).
- **Fixes**: every aliased seed's count drops by >= 50%; no seed rises by > 50% and > 100 edges;
  all cost conditions hold.
- **Reduces, with a cost**: the edge conditions hold, some cost condition fails.
- **No clear effect**: otherwise.
- If a world has no aliased seed among its controls, the edge condition is "no seed rises by > 50%
  and > 100 edges" only, and the verdict says so.

## Secondary (reported, not in the verdict)
Behind-the-wall success of T+chk/q50@a (no repair) and of V3p (`roadmap_robust.py`, prune_p, 3 data
seeds x 100 tasks); twin metric (`diag_twin.py`); room probe; `diag_alias.py`; diag_twinedge.

## Predictions
- W1: W reduces wall-crossing edges by >= 50% in every aliased model.
- W2: W lowers same-room success by > 5 points in at least one seed.
- R1: R reduces allocentric seed 0's edges by >= 50%, and its label-free behind-the-wall success
  without repair exceeds 30%.
- R2: in the egocentric car R also reduces the edges, but behind-the-wall success stays near 0.

## Recorded before training (no evaluation result seen)
- eps for arm W (rule above, `results/exp9_eps_choice.txt`): 0.1 in both worlds. Note: on the
  held-out graphs every eps *raised* the wall-crossing edge count summed over the three models
  (allocentric: none 4,898; 0.1: 5,156; 0.01: 6,216; 0.001: 14,161). The rule only chooses among the
  whitened values, so 0.1 is taken; W1 is expected to fail.
- Random negative pairs that are truly one-step reachable (`diag_negpairs.py`): 2.2% (allocentric)
  and 1.2% (egocentric), not "< 1%" as estimated in the design.
- **Deviation found in a smoke test, before the pilot.** With the gradient stopped through mean
  e_pos (as written above), the R loss sits at exactly log 10 from the first epoch and the forward
  loss rises to about 1 (lam_R = 1) or 0.06-0.09 (lam_R = 0.1) instead of about 0.001: the encoder and
  g saturate so that e_neg and e_pos grow together, and the inverse loss never leaves chance in 3
  epochs. Letting the gradient flow through mean e_pos (the loss then also lowers the check error on
  real transitions) removes this in the same smoke test (4 epochs, 10,240 transitions, seed 7, not an
  evaluation seed). The pilot and all R runs use this form (`--neg_detach_pos 0`, the default).
