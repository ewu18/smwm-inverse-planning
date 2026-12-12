# Experiment 2: Is the room aliasing specific to one seed?

[← Experiment 1](exp01-trajectory-roadmaps.md) · [Index](../README.md#experiments) · [Experiment 3 →](exp03-objective-vs-environment.md)


**Question.** The `car_s0` latent confuses the two rooms. Three explanations are possible:
1. *Seed accident:* other seeds do not alias.
2. *Under-training:* the inverse loss leaves chance level late (epoch 4), so 20 epochs may not be enough to separate the rooms.
3. *Objective:* in the car world, the inverse loss mainly needs heading and local motion. Absolute position matters only for transitions blocked by the wall (11%), and the two rooms look like shifted copies of each other, so nothing pushes the encoder to separate them.

More seeds separate (1) from (2) and (3). Snapshots during training separate (2) from (3).

**Setup.**
- Two more car models, `car_s1` and `car_s2`, with the same recipe as `car_s0` (λ = 10, 20 epochs, 50k transitions, no warmup). The seed changes both the initialisation and the training data. Checkpoints are also kept at epochs 5, 10 and 15 (`train.py --snap`).
- `car_s0` was retrained with snapshots. The rerun is bit-identical to the original (same loss log, maximum weight difference 0.0), so its snapshots (`car_s0_ep5/10/15.pt`) trace the original training.
- One extra run continues seed 1 to 60 epochs (`car_s1_e60`). Its first 20 epochs are identical to `car_s1`, since the learning rate is constant.
- Every model is re-evaluated on RQ1–RQ3 with the same tasks (results in the [car-world section of the README](../README.md#results-car-world-3-training-seeds)), and on five roadmap variants from the previous experiment with 3 roadmap-data seeds.
- **Rules fixed before running.**
  - A seed counts as failed training if its inverse loss is still above 0.05 at epoch 20. No seed failed (final inverse loss 0.0060–0.0071).
  - A model counts as *aliased* if, for more than 10% of query states, the latent-nearest state more than 4 px away lies in the other room, or if a linear probe predicts x with R² < 0.9.
- A second diagnostic (`diag_twin.py`) asks two questions separately.
  - Is the room *decodable* from the latent? A logistic-regression probe is trained on 80% of states and tested on the rest.
  - Is the room *salient* in latent distance? Each state's *twin* is the same y and heading in the other room, 33 px to the side. The diagnostic checks how often the twin is closer in latent space than a same-room state 4 px away.

**Aliasing at the end of training** (`diag_alias.py`):

| Model | Nearest far state in other room | Probe R² (x) | Aliased? |
|---|---|---|---|
| car, seed 0 | 46.8% | 0.73 | yes |
| car, seed 1 | 25.8% | 0.87 | yes |
| car, seed 2 | 26.8% | 0.87 | yes |
| car, seed 1, trained to 60 epochs | 24.0% | 0.897 | yes |
| dot, seeds 0 / 1 / 2 | 0.8% / 0.2% / 0.5% | 0.99 / 1.00 / 1.00 | no |

**Decodable but not salient** (`diag_twin.py`):

| Model | Epoch | Room probe accuracy | Twin closer than a 4 px neighbour | Median twin / 4 px distance ratio |
|---|---|---|---|---|
| dot, seeds 0 / 1 / 2 | 20 | 100% / 100% / 100% | 0% / 0% / 0% | 2.65 / 4.02 / 3.92 |
| car, seed 0 | 5 / 10 / 20 | 99.0% / 94.1% / 96.0% | 54% / 61% / 63% | 0.96 / 0.84 / 0.83 |
| car, seed 1 | 5 / 10 / 20 | 99.8% / 99.9% / 99.9% | 34% / 46% / 45% | 1.12 / 1.04 / 1.06 |
| car, seed 2 | 5 / 10 / 20 | 98.8% / 99.4% / 99.6% | 35% / 48% / 49% | 1.12 / 1.02 / 1.01 |
| car, seed 1, trained to 60 epochs | 20 / 40 / 60 | 99.9% / 100.0% / 100.0% | 45% / 44% / 43% | 1.06 / 1.07 / 1.07 |

![Aliasing over training](../figs/alias_seeds.png)

**Roadmap variants per training seed** (mean over 3 roadmap-data seeds, range in brackets; 2,000 nodes):

| Variant | Seed 0 same room | Seed 0 behind wall | Seed 1 same room | Seed 1 behind wall | Seed 2 same room | Seed 2 behind wall |
|---|---|---|---|---|---|---|
| Trajectory nodes + check (median threshold) + anchor | 55% (48–61) | 0% (0–0) | 41% (37–45) | 0% (0–0) | 68% (62–74) | 0% (0–0) |
| Random nodes + check (median threshold) + anchor | 53% (52–56) | 0% (0–0) | 33% (27–37) | 0% (0–0) | 63% (57–69) | 0% (0–0) |
| Oracle: true edges and links + anchor | 77% (71–82) | 25% (6–39) | 76% (75–77) | 26% (14–37) | 83% (78–90) | 36% (18–56) |
| Label-free + position gate (diagnostic) | 58% (54–60) | 3% (0–7) | 38% (34–41) | 0% (0–0) | 70% (67–74) | 13% (0–36) |
| Oracle + position gate (diagnostic) | 77% (74–81) | 53% (35–65) | 76% (74–78) | 36% (13–59) | 83% (80–89) | 41% (22–65) |

**Findings.**

1. **Not a seed accident.** All three car models are aliased under the rule fixed in advance; none of the three dot models is. Seed 0 is the most aliased (47% vs 26–27%).
2. **Not under-training (within the range tested).** The twin is already closer than a 4 px neighbour for 34–54% of states at epoch 5. The fraction rises until epoch 10 and then changes by at most 2 points until epoch 20, while the inverse loss keeps falling (0.012 → 0.007 for seed 1). Training seed 1 for 3 times as long (60 epochs) halves the inverse loss again (0.0071 → 0.0034) but leaves the aliasing in place: the twin is still closer than a 4 px neighbour for 43% of states, and 24% of nearest far states lie in the other room. Much longer training cannot be ruled out, but there is no sign of a trend. Longer training does not sharpen heading in latent distance either: the share of one-step heading changes that fall inside the "same state" radius rises from 83% (epoch 20) to 98% (epoch 60).
3. **The room is encoded, but it is tiny in latent distance.** A linear probe reads the room with 94–100% accuracy at every checkpoint. But the twin in the other room is about as close as a state 4 px away (median ratio 0.83–1.12), while in the dot world it is 2.6–4.0 times farther. The one-step radius `d_max` is about 3 times the 4 px distance, so about 48% of the states within `d_max` of a query lie in the other room in every car model. Planners that rely on latent distance (roadmap links, waypoint checks, CEM's terminal cost) therefore cannot tell the rooms apart, even though the information is there.
4. **The planned causal test is inconclusive.** The test needed some seeds with aliasing and some without; all three are aliased. In every seed, the label-free roadmap reaches 0% behind the wall.
5. **Removing aliasing exposes the coverage problem.** The position gate raises the oracle roadmap behind the wall in every seed (25 → 53%, 26 → 36%, 36 → 41%; ranges are wide), but barely helps the label-free roadmap (0 → 3%, 0 → 0%, 0 → 13%). Without the gate, 74–91% of the label-free behind-the-wall tasks (all of which fail) plan through a false edge. With the gate, most false wall-crossing links disappear, and 55–63% of the tasks then have no path at all: random-walk data rarely crosses the doorway (previous experiment, finding 7).
6. **Same-room roadmap success varies across seeds (41–68%) and does not follow the aliasing level.** Seeds 1 and 2 are equally aliased but reach 41% and 68%.
7. **RQ1–RQ3 conclusions hold in all seeds** (tables in the [car-world section of the README](../README.md#results-car-world-3-training-seeds)).

**Caveats.**
- Three seeds of one toy environment. "Recurring in this setup" is the strongest claim the data supports. It cannot separate the SMWM objective from the environment: the rooms are shifted copies of each other, and heading is drawn as colour. The dot world, with the same objective, does not alias.
- The twin diagnostic uses the known room offset; like the oracle rows, it is a diagnostic, not part of any planner.
- The nearest-neighbour metric in `diag_alias.py` under-reports aliasing early in training (2–5% at epoch 5 for seeds 1 and 2), when the twin metric already shows 34–35%. At epoch 5, the latent is coarse overall, so the nearest state more than 4 px away usually lies within 5 px horizontally, in the same room (364–392 of 400 queries). The aliasing rule was applied to the final models.

**Next.** The two open questions are now (a) whether aliasing comes from the objective or the environment, and (b) data coverage at the doorway. The next experiment takes up (a).

---

[← Experiment 1](exp01-trajectory-roadmaps.md) · [Index](../README.md#experiments) · [Experiment 3 →](exp03-objective-vs-environment.md)
