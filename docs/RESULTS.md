# Detailed results

Details behind the [README](../README.md): the matched sweep first, then the unmatched July 2026 runs.

## Matched sweep

Where the README figures come from (files in `results/matched_sweep/`):

| Figure | Value | Source and calculation |
|---|---|---|
| Reward per engine, IQM [95% CI] | PhysX 26.2 [24.4, 27.8], Newton 17.6 [15.7, 21.5] | `training.json`, `arms`: IQM of the 10 final rewards |
| Reward difference | 8.5 [3.8, 11.2] | `training.json`, `physx_minus_newton`: IQM of the 10 per-seed differences, so it is not exactly 26.2 minus 17.6 |
| Difference without seeds 0 and 1 | 8.61 [1.96, 12.29] | `training.json`, `without_seeds_known_before`: the same over seeds 2 to 9 |
| "Almost entirely linear-velocity tracking" | 7.50 of a mean gap of 7.49 | reward-term table below; the other terms sum to about zero |
| Final policies, each on its own engine | 12.1 [6.5, 14.5] | `evaluation.json`, `own_engine`: IQM of the 10 per-seed differences |
| Differences under about 4 may be missed | 75% power at 4 | `results/power/power_check.json`, explained in [HARNESS](HARNESS.md) |
| July speed and memory | table in the July section below | means and IQMs, also in [report.md](../report.md) |

Rewards are still rising at 300 iterations (mean gain from iteration 249 to 299: PhysX +4.6, Newton +3.7).
The training curves overlap at iteration 100 (gap -0.07 [-0.28, 0.31]) and separate afterwards: 1.4 at 150, 3.4 at 200,
7.3 at 250 (IQM of paired seeds).

**Per reward term** (mean over seeds at iteration 299, in units of episode return):

| term | PhysX | Newton | PhysX - Newton |
|---|---:|---:|---:|
| track_lin_vel_xy_exp | 26.24 | 18.74 | +7.50 |
| track_ang_vel_z_exp | 11.28 | 11.51 | -0.23 |
| dof_acc_l2 | -3.19 | -4.06 | +0.88 |
| dof_torques_l2 | -2.15 | -1.61 | -0.54 |
| feet_air_time | -0.24 | -0.30 | +0.06 |
| action_rate_l2, ang_vel_xy_l2 | -4.65 | -4.42 | -0.23 |
| flat_orientation_l2, lin_vel_z_l2, dof_pos_limits | -1.19 | -1.21 | +0.01 |

The mean gap is 7.49. Episode length (988 and 996 steps) and terminations (97.7% and
98.1% time out) are nearly equal.

### Exploratory: the final policies without exploration noise

Protocol fixed in [`configs/eval_protocol.yaml`](../configs/eval_protocol.yaml) and committed
before any checkpoint was evaluated: mean action, the first episode of each of 256 envs,
one evaluation seed, the registered estimator. It does not change the training result.

| episode return, IQM [95% CI] | evaluated on PhysX | evaluated on Newton |
|---|---|---|
| PhysX-trained | **33.7** [32.1, 35.1] | 31.7 [30.8, 32.9] |
| Newton-trained | 20.3 [18.2, 22.7] | **22.1** [19.3, 26.9] |

| PhysX-trained minus Newton-trained | IQM difference [95% CI] | seeds favouring Newton |
|---|---|---|
| each on its own engine (primary) | 12.1 [6.5, 14.5] | 1 of 10 |
| both on PhysX | 13.2 [10.2, 16.0] | 0 of 10 |
| both on Newton | 10.3 [5.0, 12.5] | 2 of 10 |

So in this evaluation the gap also appears without exploration noise, on either engine.
Averaged over the 10 checkpoints of a cell, 2.1% to 6.6% of episodes end in a fall; single
checkpoints reach 17.6% (a Newton-trained policy evaluated on PhysX). July's smaller
cross-evaluation had Newton ahead (29.9 and 28.3, three policies per engine); it used
unmatched training and kept the first 64 episodes to finish, so the two are not comparable.

### Contact observations (not a cause)

From the open-loop rollouts (one action tape, one robot, `results/matched_sweep/contact.json`):

- standing with zero action, the hip joints drift by 0.11 to 0.13 rad on Newton and by
  0.003 to 0.013 rad on PhysX (step 49);
- all four feet are loaded from step 7 on both engines; after that the cross-engine gap is
  more than 10 times the same-engine spread for 96% of steps (base position, joint
  position) and 81% (joint velocity).

**Newton constraint overflow.** Seeds 2, 6 and 9 logged 24 `nefc overflow` warnings (7, 15
and 2), asking for up to 80 constraint rows. The row limit `njmax` is configured 65, 68 in
effect: the Newton solver raises it at startup, as all 10 Newton logs say. In MuJoCo-Warp the
rows beyond the limit are not written, so that environment is solved without them for that
step. That is rare among about 59 million environment solver steps per run; its effect was
not tested.

## July 2026 runs: stock configs, NOT matched

**Nothing in this section is the matched result above.** In these runs only the PhysX arm
had startup material and base-mass randomization (see [Limitations](#limitations-of-the-july-runs)). With
stock configs, Newton stepped about 2x faster than PhysX (1.93x at 2048 envs) and had 1.64x
higher end-to-end training throughput.

Three things are measured:

1. **Compute**: pure-step throughput scaling over `num_envs` (10 timed repeats per
   point), end-to-end RL training throughput, and per-process VRAM (n=10 training
   seeds per backend).
2. **Learning**: reward curves from the July run, reported as IQM over 10
   seeds with 95% bootstrap CIs, for the two arms as configured.
3. **Dynamics equivalence**: an open-loop probe. In two repeats per backend of this
   one-environment rollout on one GPU, each backend reproduced itself exactly (exploratory,
   specific to this setup). It quantifies their cross-backend divergence on the same asset,
   and documenting two migration footguns (joint-ordering mismatch, joint-drive
   gain representation).

### July headline measurements (stock configs, NOT matched)

| July 2026, unmatched | PhysX (with startup DR) | Newton (no startup DR) | ratio |
|---|---|---|---|
| Pure-step throughput @2048 envs (env-steps/s) | 247,140 ± 14,538 | 477,471 ± 49,831 | **1.93x** |
| Pure-step throughput @4096 envs (env-steps/s) | 371,229 ± 18,567 | 732,796 ± 62,073 | **1.97x** |
| End-to-end training fps, IQM over 10 seeds | 147,155 | 241,070 | **1.64x** |
| Training wall-clock, mean of 10 runs (s) | 115.7 | 79.3 | **1.46x** |
| Per-process VRAM, training peak, stock configs, reflecting stock buffer sizing (MiB) | 3247 | 617 | **5.3x** |
| July final reward @300 iters (unmatched, not the matched result), IQM [95% CI] (mean±std: 29.8±2.7 / 19.6±3.5) | 30.4 [28.7, 31.1] | 19.5 [16.8, 22.4] | - |

![scaling](../results/strengthen/fig_scaling.png)

**Reading the numbers**

- The pure-stepping speedup (~2x) is larger than the end-to-end training speedup
  (1.64x), because learning overhead is backend-independent. Use the number that
  matches your workload.
- In the July run, at equal wall-clock Newton is ahead, and at equal
  iterations PhysX is higher by iteration 300 (see both learning-curve figures in
  [report.md](../report.md)). The reward gap describes the two arms as configured.
  The matched comparison above is the one without that confound.
- Newton's near-flat memory curve (304→566 MiB while quadrupling envs, vs
  2451→3553 MiB for PhysX) directly buys `num_envs` headroom on
  memory-constrained GPUs. The VRAM figures are stock-config footprints: the
  stock PhysX arm pre-allocates a large patch pool
  (`gpu_max_rigid_patch_count = 10·2¹⁵`) while stock Newton sizes tight
  per-env buffers (`njmax=65, nconmax=35`). See Limitations in
  [report.md](../report.md).

Every number traces to an on-disk artifact under `results/` (tensorboard event extracts, JSON, CSV), never stdout,
which Kit captures.

### Limitations of the July runs

- Scope: single task (Go2 flat velocity), single robot, single GPU, Isaac Lab 3.0.
  The Newton backend in Isaac Lab 3.0 is experimental, so numbers will move as it
  matures. All results and claims are about Isaac Lab simulation.
- Config mismatch: the resolved training configs differ outside the backend
  selector. Startup material and base-mass randomization are present only in the
  PhysX arm
  ([`results/strengthen/config_semantic_comparison.md`](../results/strengthen/config_semantic_comparison.md)
  has the field-by-field audit). Reward and learning results therefore describe
  the two arms as configured. Throughput and VRAM artifacts measure stock-config
  behavior directly.
- Solver settings: stock on both sides
  (`MJWarpSolverCfg(njmax=65, nconmax=35, cone="pyramidal", integrator="implicitfast")`,
  1 substep, deliberately not retuned). The throughput probe uses zero-action stepping.
- VRAM: figures are stock-config footprints, so a tuned-buffer comparison would
  narrow the gap.

## Summary, formerly on the front page

**In this task PhysX training reached higher reward than Newton after 300 iterations. That is a result about 300 iterations of one task, not about which engine is better or closer to a real robot.**

In this Go2 flat-ground task with matched configurations, PhysX training reached higher
training reward than Newton at 300 iterations (IQM difference 8.5, 95% interval 3.8 to
11.2, 10 seeds), almost entirely from linear-velocity tracking.

| training reward at iteration 299 | PhysX | Newton |
|---|---|---|
| IQM over 10 seeds [95% CI] | 26.2 [24.4, 27.8] | 17.6 [15.7, 21.5] |

![Training reward of both engines over 300 iterations](../results/matched_sweep/training_curves.png)

The gap also appears when the final policies are run without exploration noise, on either engine (each on its own engine: 12.1 [6.5, 14.5], exploratory). Reward terms, per-engine evaluation, fall rates and solver warnings are in [docs/RESULTS.md](RESULTS.md).

## What this does not show

- **Final performance.** Rewards were still rising at 300 iterations.
- **A cause.** Solver settings and contact handling differ between the engines, and neither was tuned.
- **A clean sweep.** Two of the ten seeds (4 and 6) favour Newton. PhysX seeds 0 and 1 were already known from two stopped sweeps; without seeds 0 and 1 the difference is 8.61 [1.96, 12.29].
- **Small differences or equality.** With 10 runs per engine, differences under about 4 may be missed.
- **Other robots, tasks or hardware.** One task, one robot, one GPU, simulation only. The Newton backend in Isaac Lab 3.0 is experimental.
- **Matched speed.** The machine was busy during the sweep, so no matched throughput is reported.

## July 2026 table, formerly on the front page

Speed and memory come from older runs. **Nothing in this section is the matched result above.** Only the PhysX arm
randomized friction and mass at startup, memory reflects stock buffer sizes, and machine load was not recorded.

| July 2026, unmatched | PhysX (with startup randomization) | Newton (no startup randomization) | ratio |
|---|---|---|---|
| Pure-step throughput @2048 envs (env-steps/s) | 247,140 ± 14,538 | 477,471 ± 49,831 | **1.93x** |
| End-to-end training fps, IQM over 10 seeds | 147,155 | 241,070 | **1.64x** |
| Per-process VRAM, training peak (MiB) | 3247 | 617 | **5.3x** |

More measurements, including an open-loop dynamics probe: [docs/RESULTS.md](RESULTS.md) and
[report.md](../report.md).
