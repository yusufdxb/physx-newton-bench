# PhysX vs Newton (MuJoCo-Warp) in Isaac Lab 3.0: an end-to-end comparison

Experimental comparison of the **PhysX** solver vs Newton's **MuJoCo-Warp**
solver on the stock flat-terrain quadruped velocity-tracking task
(`Isaac-Velocity-Flat-Unitree-Go2-v0`).

**Scope:** throughput and VRAM numbers measure stock-config behavior. Learning
numbers describe the two arms as configured: the resolved configs under
`results/strengthen/params/` differ in startup material and base-mass
randomization, which are present only in the PhysX arm
(`python3 scripts/compare_semantic_configs.py --fail-on-unsafe` reports this).
The numbers below are the auditable record of the run that was performed.

Measurement dates: 2026-06-13 (pilot, dynamics probe) and 2026-07-02
(strengthened suite reported here). A 3-seed pilot preceded this; everything
below supersedes it with 10 timed probe repeats per point and n=10 training
seeds per backend.

---

## Environment

| Item | Value |
|---|---|
| Isaac Lab | **3.0.0** (git `a4a7602f`) |
| Newton / Warp / mujoco-warp | **1.0.0** / **1.12.0** / **3.5.0.2** |
| rsl-rl-lib / torch | 5.0.1 / 2.10.0+cu128 |
| GPU | one consumer Blackwell-architecture NVIDIA GPU |
| Driver / CUDA | 570.211.01 / 12.8 |
| `env_capture.txt` | records a **different, later** environment (Isaac Lab `7eb8572d`, other Newton, Warp and rsl-rl versions). It does not describe the runs below. |

**Backend selection.** Isaac Lab 3.0 selects the physics backend with the Hydra
`presets=` override (`presets=physx` / `presets=newton`). The task ships both arms
in a single `PhysicsCfg(PresetCfg)`:

```python
class PhysicsCfg(PresetCfg):
    default = PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    newton  = NewtonCfg(solver_cfg=MJWarpSolverCfg(
                  njmax=65, nconmax=35, cone="pyramidal",
                  impratio=1, integrator="implicitfast"),
              num_substeps=1, debug_mode=False)
    physx = default
```

The preset swaps the physics manager. In the committed resolved configs, robot,
rewards, observations, `sim.dt = 0.005`, `decimation = 4`, and the full rsl_rl/PPO
config are shared, and the event configuration differs: PhysX has startup
material and base-mass randomization that Newton lacks.
**Both backends integrate one physics step per `sim.dt` at 200 Hz**
(Newton `num_substeps: 1`; PhysX has no substep multiplier in this config, only
solver iteration counts): the resolved per-run configs for one run of each
backend are committed under
[`results/strengthen/params/`](results/strengthen/params/), and the two
`agent.yaml` files are identical up to `run_name`. Newton solver params are the
stock shipped values: **deliberately not retuned**; this is a stock-vs-stock
comparison, and that includes each backend's stock memory sizing (see
Limitations).

> Operational note: Kit captures the process stdout fd, so post-init `print()`
> is swallowed. All metrics are read from on-disk artifacts (tensorboard event
> files, JSON), never stdout.

---

## 1. Pure-step throughput and per-process VRAM vs `num_envs`

Zero-action stepping, 10 warmup steps excluded, then **10 independently timed
blocks of 100 steps** per point (`scripts/probe_sweep.py`); VRAM is per-PID
(`nvidia-smi --query-compute-apps`), not whole-GPU. Raw:
`results/strengthen/probe_*.json`.

| num_envs | PhysX steps/s | Newton steps/s | ratio | PhysX VRAM (MiB, stock config) | Newton VRAM (MiB, stock config) |
|---|---|---|---|---|---|
| 256  | 36,877 ± 2,829   | 82,281 ± 10,609  | 2.23x | 2451 | 304 |
| 1024 | 136,708 ± 9,811  | 282,463 ± 33,819 | 2.07x | 2723 | 368 |
| 2048 | 247,140 ± 14,538 | 477,471 ± 49,831 | 1.93x | 3019 | 434 |
| 4096 | 371,229 ± 18,567 | 732,796 ± 62,073 | 1.97x | 3553 | 566 |

![scaling](results/strengthen/fig_scaling.png)

- Newton holds a ~2x stepping advantage across the whole sweep on this GPU.
- **What "zero-action" means here:** the task's action term offsets the *default
  joint positions*, so zero action = the DCMotor PD holding the default standing
  pose. The probe steps a standing robot (~4 foot contacts per env, far from
  `nconmax=35` saturation), not a collapsed one.
- **Known artifact, kept in the statistics:** all envs start together, so the
  synchronized 1000-step episode-timeout reset lands in the **last** timed block
  for both backends (visible as a ~15–25% dip in the final repeat in the raw
  JSONs). It hits both backends equally and is included in the mean ± std. The
  *first* block shows no JIT slowdown: warmup was sufficient (Newton's first
  block is its fastest).
- **VRAM** is the stock-config footprint: the stock PhysX arm pre-allocates a
  large GPU buffer pool (`gpu_max_rigid_patch_count = 10 * 2**15`), while the
  stock Newton arm sizes tight per-env contact/constraint buffers
  (`njmax=65, nconmax=35`). The footprints are what a stock-config user
  experiences.
- An earlier single-shot probe (n=1) read 2.23x at 2048 envs; with 10 repeats the
  mean is 1.93x. Point estimates from single probes are noisy at the ±10% level -
  hence the repeats.

## 2. End-to-end training (n=10 seeds per backend, arms as configured)

2048 envs, 300 iterations, identical stock PPO hyperparameters. Manifest:
`results/strengthen/manifest10.csv`; per-iteration extract:
`results/strengthen/results10.csv`. All 20 runs exited 0.

Reward rows describe the two arms as configured (event configuration differs,
see Limitations).

| metric | PhysX | Newton |
|---|---|---|
| training fps, IQM [95% CI] | 147,155 [145,943, 148,544] | 241,070 [240,527, 242,441] |
| training fps, mean ± std over seeds | 147,187 ± 2,203 | 241,608 ± 2,195 |
| total wall per run, mean ± std (s) | 115.7 ± 1.8 | 79.3 ± 0.4 |
| per-process VRAM peak, mean, stock-config buffer sizing (MiB) | 3247 | 617 |
| final reward @300 iters, IQM [95% CI] | 30.36 [28.71, 31.09] | 19.48 [16.77, 22.36] |
| final reward @300 iters, mean ± std | 29.78 ± 2.65 | 19.63 ± 3.45 |

(IQM + 95% stratified-bootstrap CIs per rliable/Agarwal et al. 2021, which
targets exactly this few-run regime; plain mean ± std given alongside so
nothing hides in the aggregator choice.)

End-to-end training throughput advantage is **1.64x**: smaller than the ~2x
pure-stepping gap because the learning side (PPO update, logging) is
backend-independent. Quote whichever matches your workload; both are real.

## 3. Learning curves (both views, arms as configured)

![learning vs wall-clock](results/strengthen/fig_learning.png)
![learning vs iteration](results/strengthen/fig_learning_iter.png)

- **Vs wall-clock** (first figure): at every equal time budget within Newton's
  61 s training window, Newton's IQM reward is ahead: cheaper iterations
  compound.
- **Vs iteration** (second figure): the curves track each other for ~90
  iterations, then diverge; PhysX reaches a clearly higher reward on this
  asset by iteration 300 (non-overlapping CIs there). These July arms were not matched.
- Interpretation: the curves compare the two committed arms. Section 4 shows the
  two backends can integrate different dynamics (one open-loop action tape), and the arms also differ in their
  event configuration (see Limitations). An asymptotic-quality comparison is on
  the Roadmap.

## 4. Open-loop dynamics-equivalence probe

Same asset, `num_envs=1`, all randomization off, `base_contact` termination off,
identical initial state, identical open-loop action tape (50-step zero-hold, then
per-joint sinusoids; 6.0 s), actions remapped to canonical joint order per
backend. Scripts: `record_dynamics.py`, `compare_dynamics.py`. Raw:
`results/pillar1/`.

- **Each backend reproduced itself exactly in our repeats** (two recordings per
  backend, one environment, this software and one GPU; exploratory, not a property of
  either engine): same-backend divergence is exactly 0.0 m / 0.0 rad,
  so the cross-backend gap is not RNG or harness noise. A bit-identical repeat
  does **not** show how far a tiny state difference grows through contact, so the
  late-time magnitudes below cannot be separated from ordinary sensitive
  dependence. `scripts/divergence.py` reports `no_sensitivity_baseline` for these
  recordings; `scripts/run_matched.sh` records the perturbed rollouts it needs.
- **Cross-backend divergence is large and partly systematic:** base position
  diverges to 0.41 m and orientation to 25° over 6 s (5 cm crossed at 1.72 s);
  mean joint RMSE 0.176 rad. During the initial 1 s zero-action hold the largest
  joint gap is zero through step 5, 0.029 rad at step 10 and 0.118 rad at step 49.
  Newton reports all four feet loaded from step 7, so the hold gap develops under
  contact and is not a contact-free PD difference.
- **The recorded foot forces are not usable for PhysX.** The recorder indexed the
  contact sensor with the articulation's body order, which differs for PhysX: three
  feet read zero through the hold. The foot-force correlation in
  `results/pillar1/dynamics_summary.json` is withdrawn, and `compare_dynamics.py` now
  reports none for such a recording. The fixed
  recorder was checked on 2026-12-21 on both engines (`scripts/check_foot_contacts.py`,
  `results/foot_contacts/tilted_drops.json`): standing support is 0.996 (PhysX) and 1.003
  (Newton) of the robot's weight, and in drops tilted towards each corner no airborne foot
  reads a force, which no other assignment of the four channels satisfies. A first version
  of the check, flexing one leg at a time, failed on both engines because the robot tips
  onto the flexed leg (`leg_lifts_failed.json`). The July recording was not repeated.
- **Footgun 1: joint and body ordering differ.** PhysX enumerates
  joint-type-major (`FL_hip, FR_hip, RL_hip, …`), Newton leg-major
  (`FL_hip, FL_thigh, FL_calf, …`) on the same asset. Feeding one backend's
  action vector to the other without remapping silently commands different
  joints. The harness remaps to a canonical order everywhere.
- **Footgun 2: joint-drive gain representation differs at the data level, but
  effective PD is identical.** With the Go2's `DCMotorCfg(stiffness=25,
  damping=0.5)` (explicit Python-side PD applied as effort), the PhysX data path
  reports physics-level joint stiffness/damping 0/0, while Newton reports
  25/0.5. Traced through Isaac Lab and MJWarp source and confirmed on the live
  model (`scripts/check_effort_mode.py`,
  `results/strengthen/effort_mode_check.json`): **`mjw_model.nu == 0`**: all 12
  joints import as effort-mode, MJWarp builds zero PD actuators, and the echoed
  gains are never consumed. The comparison here is therefore a true
  single-PD-vs-single-PD comparison. The underlying write-order defect in Isaac
  Lab's Newton articulation path (which turns into genuine double-PD for assets
  whose USD authors nonzero drive gains) is tracked upstream in
  isaac-sim/IsaacLab#5806; our trace and live measurement are posted there.

Consequence for RL: the two arms in section 3 also differ in startup material and
base-mass randomization (PhysX only), so the reward gap there cannot be attributed
to contact dynamics or to the solver. This probe shows that the backends can produce
different trajectories with randomization off; it does not explain the reward gap.
Cross-backend and sim-to-real transfer require re-validation.

## Matched-config gate (added after the runs above)

`scripts/run_benchmark.py` refuses to train an unmatched PhysX/Newton pair. The matched
10-seed sweep ran to completion on 2026-12-22. Its result, its limits, the exploratory
checkpoint evaluation and the contact observations are in the [README](README.md) and
[docs/RESULTS.md](docs/RESULTS.md) (files in `results/matched_sweep/`). Nothing in sections 1 to 4 was
produced with the gate: those numbers come from unmatched July runs. No matched
throughput has been measured.

## Roadmap

- Run the idle throughput repeat; a claim about final performance needs a longer matched run.
- Add per-backend tuning, including tuned memory buffers, to the comparison.
- Evaluate transfer of trained policies across backends.

## Limitations

- Scope: single task (Go2 flat velocity), single robot, single GPU. All results
  come from Isaac Lab 3.0 simulation. The Newton backend in Isaac Lab 3.0 is
  experimental, so numbers will move as it matures.
- Config mismatch: the resolved configs differ outside the backend selector
  (startup material and base-mass randomization exist only in the PhysX arm).
  The learning results describe the two arms as configured. Throughput and VRAM
  results measure stock-config behavior.
- VRAM: figures are stock-config footprints, so a tuned-buffer comparison would
  narrow the gap.
- Solver settings are stock on both sides, with no per-backend tuning. The
  throughput probe uses zero actions, and policy-driven stepping can differ.
- Dynamics probe: one action tape, one dt/decimation, no perturbation baseline. Neither
  the late-time gap nor the size of the hold-phase gap can be separated from sensitive
  dependence through contact.
