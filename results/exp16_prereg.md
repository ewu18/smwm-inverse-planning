# Experiment 16: pre-registration (written before any experiment-16 run on the evaluation data; committed before running)

Question: experiment 15 traced the concentrated roadmap failures to single doorway edges that the forward check keeps
but the inverse action misses by about 2 px. Can a label-free change to the planner, which prefers edges with a lower
forward-check error, avoid them without retraining?

## Method (`roadmap_guard.py`)
Same graph as `T+chk/q50@a` (same nodes, kept edges, links, waypoint policy and tasks). Only the edge cost changes, from
d_ij + hop to d_ij + hop * (1 + beta * min(e_ij / tau, 2)), where e_ij = ||g(z_i, h(z_i, z_j)) - z_j|| is the edge's own
forward-check error and tau the q50 threshold. beta = 0 reproduces `roadmap_traj.py` task by task (checked on
`car_allo_m003_s3`, roadmap-data seed 0, 100 / 100 behind-the-wall tasks identical in success and steps; this
reproduces stored results and adds no information about the guard).

## Design diagnostics (held-out roadmap-data seed 9 only; results/exp16_design_auroc.txt, results/exp16_design_sweep.log)
- How well e / tau separates kept in-room edges whose inverse action reaches the next node's position from those it
  misses although the node is one step away: AUROC 0.53-0.60 over the 12 models (weak).
- Behind-the-wall success, mean of the 12 models, beta = 0 / 0.5 / 1 / 2 / 4 / 8 / 16: 66.8 / 67.6 / 68.5 / 70.2 /
  70.8 / 70.1 / 70.2%. Models better by >= 3 points: 0 / 3 / 6 / 5 / 5 / 5; worse by >= 3 points: 0 / 0 / 0 / 0 / 1 / 1.
  Same-room success 93.5-94.2% throughout.
- Choice (rule stated after the sweep on held-out data): the beta with the highest mean behind-the-wall success and no
  model worse by 3 points or more: **beta = 4**.

## Evaluation (roadmap-data seeds 0-2, the same 100 behind-the-wall and 100 same-room tasks)
beta = 4 for the 12 models of experiments 11, 12 and 14 that separate the rooms in at least one seed: B, N-, P+, w = 65,
M003, M001, training seeds 0 and 3 (`car_allo_{b11,n11,p11,f12,m003,m001}_s{0,3}`). The beta = 0 numbers are the stored
`roadmap_traj` results (`T+chk/q50@a`, `cross@80`, `same@20`).

## Rule
- **G1, M003 keeps both with the guard**: M003's behind-the-wall success at beta = 4 is >= 70% in seed 0 and >= 69% in
  seed 3 (experiment 14's condition (2), N- minus 15 points). Conditions (1), (3) and (4) of experiment 14 do not depend
  on the planner's edge costs and were already met by M003; (1) is re-checked on the new numbers.
- **G2, general effect** over the 12 models: *helps* if the mean behind-the-wall success rises by >= 3 points and no
  model drops by >= 5 points; *no clear effect* if the mean changes by less than 3 points; *mixed* otherwise.
- Same-room success: reported; any model dropping by >= 5 points is flagged.
- Exploratory: for the four graphs of experiment 15 where one doorway edge caused most failures, whether that edge still
  lies on failed planned paths at beta = 4 (`diag_inroom.bottleneck`, re-run with the guard).

## Predictions
- P1: G1 holds (M003 keeps both).
- P2: G2 = helps.
- P3: in at least three of the four doorway graphs, the doorway edge lies on fewer than half as many failed paths.
