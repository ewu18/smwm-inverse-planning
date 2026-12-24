[Index](../README.md)

# Reproduce

```bash
pip install -r requirements.txt

# dot world: train three seeds, then evaluate (results -> results/, checkpoints -> checkpoints/)
for s in 0 1 2; do
  python train.py --seed $s --out model_s$s.pt
  python plan_eval.py --model model_s$s.pt --out results_s$s.json
done
for s in 0 1 2; do python cem_inv30.py model_s$s.pt cem_inv30_s$s.json; done

# car world: train three seeds (snapshots at epochs 5, 10, 15), then evaluate
for s in 0 1 2; do
  SMWM_ENV=env_car python train.py --seed $s --out car_s$s.pt --snap 5,10,15
  SMWM_ENV=env_car python plan_eval.py --model car_s$s.pt --out results_car_s$s.json
  SMWM_ENV=env_car python cem_inv30.py car_s$s.pt cem_inv30_car_s$s.json
done

# figures (after the car runs, since fig_rq1_units.py plots both worlds)
python figs.py && python fig_rq1_units.py && python fig_arch.py && python fig_env.py

# CEM diagnostics and compute accounting (dot world)
python horizon_sweep.py 0; python horizon_sweep2.py 0; python diag_search_vs_model.py 0
for s in 0 1 2; do python count_units.py model_s$s.pt; done

# trajectory roadmaps in the car world (CPU, about 2-3 hours for everything)
SMWM_ENV=env_car python roadmap_traj.py --nodes 2000 --dseeds 0,1,2 --variants all
SMWM_ENV=env_car python roadmap_traj.py --nodes 5000 --dseeds 0,1,2 --variants R-chk,R-chk@a,T-only@a,T+chk@a,T+chk/q50@a,T+oracle/oracle@a,R-chk@ag,T-only@ag,T+chk@ag,T+chk/q50@ag,T-only/q50@ag,T+oracle/oracle@ag
python table_roadmap_traj.py && python fig_roadmap_traj.py
for s in 0 1 2; do python diag_alias.py model_s$s.pt; done; SMWM_ENV=env_car python diag_alias.py car_s0.pt

# seed experiment: aliasing diagnostics, 60-epoch run, roadmap variants on seeds 1 and 2
# (car_s0_ep*.pt come from a bit-identical rerun of seed 0 with --snap; see results/train_car_s0_rerun.log)
SMWM_ENV=env_car python train.py --seed 1 --epochs 60 --out car_s1_e60.pt --snap 20,40
for s in 0 1 2; do python diag_twin.py model_s$s.pt; done
for m in car_s0 car_s1 car_s2; do for suf in _ep5 _ep10 _ep15 ""; do
  SMWM_ENV=env_car python diag_alias.py $m$suf.pt; SMWM_ENV=env_car python diag_twin.py $m$suf.pt; done; done
for m in car_s1_e60_ep20 car_s1_e60_ep40 car_s1_e60; do
  SMWM_ENV=env_car python diag_alias.py $m.pt; SMWM_ENV=env_car python diag_twin.py $m.pt; done
for s in 1 2; do SMWM_ENV=env_car python roadmap_traj.py --model car_s$s.pt --nodes 2000 --dseeds 0,1,2 \
  --variants T+chk/q50@a,R-chk/q50@a,T+oracle/oracle@a,T+chk/q50@ag,T+oracle/oracle@ag; done
python table_car_seeds.py && python fig_alias_seeds.py

# objective vs environment (arms E and O); every run also keeps snapshots with --snap 5,10,15
for s in 0 1 2; do
  SMWM_ENV=env_car_allo python train.py --seed $s --out car_allo_s$s.pt --snap 5,10,15
  SMWM_ENV=env_car python train.py --seed $s --traj 8 --out car_o0_s$s.pt --snap 5,10,15
  for L in 1 10; do SMWM_ENV=env_car python train.py --seed $s --traj 8 --lam_ms $L --out car_o1l${L}_s$s.pt --snap 5,10,15; done
done   # (lam_ms = 10 on seeds 1 and 2 is the exploratory condition; the lam_ms choice is in results/exp3_lam_ms_choice.txt)
# (only the final checkpoints of this experiment are in the repository; training is deterministic, so --snap reproduces the snapshots exactly)
# diag_twin.py and diag_alias.py on every model and snapshot (SMWM_ENV=env_car_allo for car_allo_*), then
# planning for O0 and lam_ms = 10:
for m in car_o0_s0 car_o0_s1 car_o0_s2 car_o1l10_s0 car_o1l10_s1 car_o1l10_s2; do
  SMWM_ENV=env_car python plan_eval.py --model $m.pt --out results_$m.json
  SMWM_ENV=env_car python cem_inv30.py $m.pt cem_inv30_$m.json
  SMWM_ENV=env_car python roadmap_traj.py --model $m.pt --nodes 2000 --dseeds 0,1,2 \
    --variants T+chk/q50@a,R-chk/q50@a,T+oracle/oracle@a,T+chk/q50@ag,T+oracle/oracle@ag
  SMWM_ENV=env_car python diag_crosswall.py $m.pt
done
for s in 0 1 2; do SMWM_ENV=env_car python diag_crosswall.py car_s$s.pt; done
python table_exp3.py && python fig_exp3.py

# experiment 4: planning in the allocentric world, B1 / B2 in the egocentric car, false-edge diagnostics
# (run diagnostics one at a time: two PyTorch processes on 2 CPU cores slow each other down about 10x)
for s in 0 1 2; do
  SMWM_ENV=env_car python train.py --seed $s --traj 8 --lam_ms 10 --ms_until 10 --out car_o1l10u10_s$s.pt
  SMWM_ENV=env_car python train.py --seed $s --traj 8 --lam_ms 3 --out car_o1l3_s$s.pt
done
for m in car_allo_s0 car_allo_s1 car_allo_s2; do E=env_car_allo  # then the same for the B1/B2 models with E=env_car
  SMWM_ENV=$E python plan_eval.py --model $m.pt --out results_$m.json
  SMWM_ENV=$E python cem_inv30.py $m.pt cem_inv30_$m.json
  SMWM_ENV=$E python roadmap_traj.py --model $m.pt --nodes 2000 --dseeds 0,1,2 \
    --variants T+chk/q50@a,R-chk/q50@a,T+oracle/oracle@a,T+chk/q50@ag,T+oracle/oracle@ag
  for d in diag_crosswall diag_twinedge diag_twin diag_alias diag_paths; do SMWM_ENV=$E python $d.py $m.pt; done
done
python table_exp4.py && python fig_exp4.py

# experiment 5: robust label-free roadmaps (no training)
for s in 0 1 2; do SMWM_ENV=env_car_allo python roadmap_robust.py --model car_allo_s$s.pt; done
for s in 0 1 2; do SMWM_ENV=env_car python roadmap_robust.py --model car_s$s.pt; done
python table_exp5.py && python fig_exp5.py

# experiment 6: design diagnostic on held-out data seed 9, then the deletion rules aimed at mislocalisation
for s in 0 1 2; do SMWM_ENV=env_car_allo python diag_verify.py car_allo_s$s.pt; done
for s in 0 1 2; do SMWM_ENV=env_car_allo python roadmap_robust.py --model car_allo_s$s.pt --exp6; done
for s in 0 1 2; do SMWM_ENV=env_car python roadmap_robust.py --model car_s$s.pt --exp6; done
python table_exp6.py

# experiment 7: multi-step design diagnostic (held-out data seed 9), then the multi-step blame rules
for s in 0 1 2; do SMWM_ENV=env_car_allo python diag_multistep.py car_allo_s$s.pt; done
for s in 0 1 2; do SMWM_ENV=env_car_allo python roadmap_robust.py --model car_allo_s$s.pt --exp7; done
for s in 0 1 2; do SMWM_ENV=env_car python roadmap_robust.py --model car_s$s.pt --exp7; done
python table_exp7.py

# experiment 8: persistent repair over 1,000 behind-the-wall tasks
for s in 0 1 2; do SMWM_ENV=env_car_allo python roadmap_long.py --model car_allo_s$s.pt; done
python table_exp8.py && python fig_exp8.py

# experiment 9: representation changes (pre-registration: results/exp9_prereg.md; full queue: see results/exp9_queue.log)
SMWM_ENV=env_car_allo python diag_negpairs.py; SMWM_ENV=env_car python diag_negpairs.py
SMWM_ENV=env_car_allo python diag_whiten_select.py car_allo_s0.pt car_allo_s1.pt car_allo_s2.pt   # eps on data seed 9
SMWM_ENV=env_car python diag_whiten_select.py car_s0.pt car_s1.pt car_s2.pt
for s in 3 4; do SMWM_ENV=env_car_allo python train.py --seed $s --out car_allo_s$s.pt --snap 5,10,15; done
for s in 0 1 2 3 4; do SMWM_ENV=env_car_allo python train.py --seed $s --lam_neg 1 --out car_allo_rn1_s$s.pt --snap 5,10,15; done
for s in 0 1 2; do SMWM_ENV=env_car python train.py --seed $s --lam_neg 1 --out car_rn1_s$s.pt --snap 5,10,15; done
# (pilot: also --lam_neg 0.1 on seed 0 in each world, logs train_*rn01_s0.log; choice in results/exp9_lam_*.txt)
for s in 0 1 2 3 4; do SMWM_ENV=env_car_allo python make_whiten.py car_allo_s$s.pt 0.1 car_allo_s${s}_w.pt; done
for s in 0 1 2; do SMWM_ENV=env_car python make_whiten.py car_s$s.pt 0.1 car_s${s}_w.pt; done
# then, per model: plan_eval.py and cem_inv30.py (not for *_w), roadmap_traj.py with the five experiment-4 variants,
# diag_crosswall / diag_twinedge / diag_twin / diag_alias, and roadmap_robust.py --variants prune_p
python diag_cemcost.py ...   # exploratory, on the control and R models of both worlds
python table_exp9.py && python fig_exp9.py

# experiment 10: ablation of the two halves of the check-negative term (pre-registration: results/exp10_prereg.md)
for s in 0 3; do
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_neg 1 --neg_detach_neg 1 --out car_allo_rnP_s$s.pt --snap 5,10,15
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_neg 1 --neg_detach_pos 1 --out car_allo_rnN_s$s.pt --snap 5,10,15
done
python table_exp10.py

# experiment 11: non-collapsing ablation (pre-registration and smoke tests on seed 7: results/exp11_prereg.md, results/smoke11_*.log)
for s in 0 3; do
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_pos 1 --lam_neg 0.1 --neg_detach_pos 1 --out car_allo_b11_s$s.pt --snap 5,10,15
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_pos 1 --out car_allo_p11_s$s.pt --snap 5,10,15
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_neg 0.1 --neg_detach_pos 1 --out car_allo_n11_s$s.pt --snap 5,10,15
done
SMWM_ENV=env_car_allo python train.py --seed 3 --lam_neg 0.1 --out car_allo_rn01_s3.pt --snap 5,10,15
# then, per model (and car_allo_rn01_s0): diag_spread.py (>> results/exp11_latent_spread.txt), and unless collapsed the
# experiment-9 evaluation: plan_eval.py, cem_inv30.py, roadmap_traj.py with the five experiment-4 variants,
# diag_crosswall / diag_twinedge / diag_twin / diag_alias, roadmap_robust.py --variants prune_p, diag_cemcost.py
python table_exp11.py > results/table_exp11.txt

# experiment 12: forward-weight control (pre-registration and seed-7 smoke test: results/exp12_prereg.md, results/smoke12_F.log)
for s in 0 3; do SMWM_ENV=env_car_allo python train.py --seed $s --lam_fwd_sum 1 --out car_allo_f12_s$s.pt --snap 5,10,15; done
# then, per model: diag_spread.py (>> results/exp12_latent_spread.txt) and the experiment-11 evaluation
python table_exp12.py > results/table_exp12.txt

# experiment 13: forward-weight sweep, effective w = 1 + 64 * lam_fwd_sum (pre-registration and smoke tests: results/exp13_prereg.md, results/smoke13_*.log)
for s in 0 3; do
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_fwd_sum 0.046875 --out car_allo_w4_s$s.pt --snap 5,10,15
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_fwd_sum 0.234375 --out car_allo_w16_s$s.pt --snap 5,10,15
done
# then, per model: diag_spread.py (>> results/exp13_latent_spread.txt) and the experiment-11 evaluation
python table_exp13.py > results/table_exp13.txt

# experiment 14: w = 16 plus a light random-pair term (pre-registration and smoke tests: results/exp14_prereg.md, results/smoke14_*.log)
for s in 0 3; do
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_fwd_sum 0.234375 --lam_neg 0.03 --neg_detach_pos 1 --out car_allo_m003_s$s.pt --snap 5,10,15
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_fwd_sum 0.234375 --lam_neg 0.01 --neg_detach_pos 1 --out car_allo_m001_s$s.pt --snap 5,10,15
done
# then, per model: diag_spread.py (>> results/exp14_latent_spread.txt); unless collapsed or degenerate, the experiment-11 evaluation
python table_exp14.py > results/table_exp14.txt

# experiment 15: in-room failure diagnostic (plan: results/diag_inroom_plan.md); no training
for m in s0 s3 b11_s0 b11_s3 n11_s0 n11_s3 p11_s0 p11_s3 f12_s0 f12_s3 m003_s0 m003_s3 m001_s0 m001_s3 w16_s0 w16_s3; do
  SMWM_ENV=env_car_allo python diag_inroom.py car_allo_$m.pt
done
python table_diag_inroom.py > results/table_diag_inroom.txt
SMWM_ENV=env_car_allo python -c "import diag_inroom as d; [d.bottleneck(m, ds) for m, ds in [('car_allo_m003_s0.pt', 1), ('car_allo_p11_s0.pt', 1), ('car_allo_p11_s3.pt', 0), ('car_allo_f12_s3.pt', 0)]]" > results/diag_inroom_bottleneck.txt

# experiment 16: error-weighted edge costs (pre-registration: results/exp16_prereg.md)
M="b11_s0 b11_s3 n11_s0 n11_s3 p11_s0 p11_s3 f12_s0 f12_s3 m003_s0 m003_s3 m001_s0 m001_s3"
for m in $M; do SMWM_ENV=env_car_allo python roadmap_guard.py --model car_allo_$m.pt --auroc 9; done        # design, held-out
for m in $M; do SMWM_ENV=env_car_allo python roadmap_guard.py --model car_allo_$m.pt --dseeds 9 --betas 0,0.5,1,2,4,8,16; done
for m in $M; do SMWM_ENV=env_car_allo python roadmap_guard.py --model car_allo_$m.pt --dseeds 0,1,2 --betas 4; done  # evaluation
python table_exp16.py > results/table_exp16.txt
SMWM_ENV=env_car_allo python -c "import diag_inroom as d; [d.bottleneck(m, ds, 4.0) for m, ds in [('car_allo_m003_s0.pt', 1), ('car_allo_p11_s0.pt', 1), ('car_allo_p11_s3.pt', 0), ('car_allo_f12_s3.pt', 0)]]" > results/exp16_bottleneck.txt

# experiment 17: 10 fresh roadmap graphs per model (pre-registration: results/exp17_prereg.md)
for m in s0 s3 rn1_s0 rn1_s3 rn01_s0 rn01_s3 b11_s0 b11_s3 n11_s0 n11_s3 p11_s0 p11_s3 w16_s0 w16_s3 f12_s0 f12_s3 m003_s0 m003_s3 m001_s0 m001_s3; do
  SMWM_ENV=env_car_allo python roadmap_guard.py --model car_allo_$m.pt --dseeds 10,11,12,13,14,15,16,17,18,19 --betas 0
done
python table_exp17.py > results/table_exp17.txt

# experiment 18: CEM and the inverse model on 500 fresh same-room tasks (pre-registration: results/exp18_prereg.md)
for m in s0 s3 rn1_s0 rn1_s3 rn01_s0 rn01_s3 b11_s0 b11_s3 n11_s0 n11_s3 p11_s0 p11_s3 w16_s0 w16_s3 f12_s0 f12_s3 m003_s0 m003_s3 m001_s0 m001_s3; do
  SMWM_ENV=env_car_allo python exp18_eval.py car_allo_$m.pt
done
python table_exp18.py > results/table_exp18.txt

# experiment 19: training seeds 1 and 2 for the leading terms (pre-registration: results/exp19_prereg.md)
for s in 1 2; do
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_neg 0.1 --out car_allo_rn01_s$s.pt --snap 5,10,15
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_pos 1 --lam_neg 0.1 --neg_detach_pos 1 --out car_allo_b11_s$s.pt --snap 5,10,15
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_neg 0.1 --neg_detach_pos 1 --out car_allo_n11_s$s.pt --snap 5,10,15
  SMWM_ENV=env_car_allo python train.py --seed $s --lam_fwd_sum 0.234375 --lam_neg 0.03 --neg_detach_pos 1 --out car_allo_m003_s$s.pt --snap 5,10,15
done
for m in s1 s2 rn1_s1 rn1_s2 rn01_s1 rn01_s2 b11_s1 b11_s2 n11_s1 n11_s2 m003_s1 m003_s2; do
  SMWM_ENV=env_car_allo python diag_spread.py car_allo_$m.pt   # >> results/exp19_latent_spread.txt
  SMWM_ENV=env_car_allo python roadmap_guard.py --model car_allo_$m.pt --dseeds 10,11,12,13,14,15,16,17,18,19 --betas 0
  SMWM_ENV=env_car_allo python exp18_eval.py car_allo_$m.pt
done
python table_exp19.py > results/table_exp19.txt

# animations
python anim.py dot; python anim.py car
```

Trained checkpoints are included in `checkpoints/` (about 1.7 MB each; for experiments 3, 4, 9 and 10 only the final checkpoints), and all evaluation outputs and logs are in `results/`. Everything runs on CPU. Training takes about 20–60 minutes per model, and a full evaluation about 10–60 minutes, depending on contention.
