# In-room false edges: diagnostic plan (exploratory; written before running diag_inroom.py)

Observation (experiments 11, 12, 14): with a heavier forward loss (P+, F at w = 65, M003, M001), behind-the-wall
failures of the label-free roadmap (`T+chk/q50@a`) come from invalid edges *inside a room*, not from wall-crossing
edges; B and N- (experiment 11) have few. Why?

An edge i -> j is *invalid* when executing h(z_i, z_j) from node i's true state does not land within 2 px of node j
with the same heading (`roadmap_traj.exec_valid`). Each kept, invalid, non-wall-crossing edge is put in one class,
using the oracle action a* = pos_j - pos_i (the allocentric car's action is a world-frame displacement, and the
heading turns to face the motion):
- **R, reachable, inverse missed**: executing a* lands within 2 px of j with j's heading. The pair is one step apart;
  the inverse model's proposal is what fails.
- **H, heading-unreachable**: a* lands within 2 px of j's position but with another heading.
- **F, position-unreachable**: a* does not land within 2 px of j's position (too far or blocked).

Measured on the same graphs (2,000 trajectory nodes, roadmap-data seeds 0-2) and the same 100 behind-the-wall tasks
as `roadmap_traj.py`:
- graph level: how many kept in-room invalid edges fall in R, H and F; and, among kept edges whose pair is
  oracle-reachable, the share the inverse model fails on;
- path level: for the path planned at the start of each task (as `run_episode` records it), which classes its invalid
  in-room edges belong to.

Models: control, B, N-, P+, F (w = 65), w = 16, M003, M001; training seeds 0 and 3.
Consistency checks: graph statistics (edges, invalid edges, wall-crossing edges) must equal those stored by
`roadmap_traj.py`; for `car_allo_s0` the count of paths whose only invalid edges are in-room must equal
`diag_paths.py`'s.

Hypotheses (no verdict rule; reported as exploratory):
- H1, controller: in heavy-forward models the in-room invalid path edges are mostly class R, i.e. a weaker inverse
  model as a local controller (P+ and F have inverse-only success of 53-76% against 92-95% for the control).
- H2, geometry: they are mostly H or F, i.e. the forward check accepts pairs that are not one step apart.
- Expectation: H1 for P+ and F; M003 keeps inverse-only success at 92-93%, so if it shows the same pattern, H2 is
  needed for it.

## Addendum (written after the consistency run on `car_allo_s0`, before running any other model)
On the control, 97% of the kept in-room invalid edges are class H (heading-unreachable): 11,313 / 10,891 / 11,020
of about 12,000 per graph. In the allocentric car the heading only changes the image; the action is a world-frame
displacement, so a heading mismatch does not stop the agent from reaching the next node's *position*. An edge that is
invalid only in heading may therefore be harmless, and the label "invalid_edge_on_path" in `roadmap_traj.py`
(strict validity of the path planned at the start, given to any failed episode) may not name the cause of a failure.

Added classes, by *position*, for every kept in-room edge that is strictly invalid:
- **Hd, heading only**: the inverse model's action reaches j's position (within 2 px), only the heading differs.
- **Rp, position miss, reachable**: the inverse model misses j's position, but the oracle action a* reaches it.
- **Fp, position unreachable**: a* does not reach j's position.
Path level: for each of the 300 behind-the-wall tasks, the planned path's in-room edges in these classes, linked to
the stored outcome of the same episode in `roadmap_traj_<model>.json` (same task order). Reported: success rate of
paths with and without an Rp/Fp edge, and how many failed episodes had (a) an invalid wall-crossing edge, (b) an
in-room Rp/Fp edge but no (a), (c) only Hd edges, (d) a strictly valid path.
Revised expectation: if the heavy-forward models' failures are mostly in (b) with Rp edges, H1 (controller) holds;
mostly Fp, H2 (geometry); mostly (c) or (d), the in-room edges are not the cause and the attribution in experiments
11, 12 and 14 must be corrected.
