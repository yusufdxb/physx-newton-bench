# PhysX vs Newton Automated Verification, Divergence & Performance Report

- **Verification engine**: `ivf` `0.1.0rc2` (external pinned dependency)
- **Historical stock run provenance**: `confounded-historical` (`publication_safe=False`)
- **Matched live GPU rerun**: `not present in this report invocation`

---

## 1. Configuration Parity & Confound Gate (Historical Stock Arms)

> **CONFOUNDED-HISTORICAL**: The committed stock-config learning run fails closed under `config_validator.py` (IVF verdict `INVALID_EXPERIMENT`). The PhysX arm enables startup mass and rigid-body material randomization that the Newton arm lacks. Historical stock reward numbers describe the two arms *as configured*, not a backend-only delta.

| Control | Status | Detail |
|---|---|---|
| `physics_dt` | **PASS** | sim.dt matches across backends. |
| `substeps_and_control_rate` | **PASS** | Both arms step 1 substep/dt with decimation=4 (50.0 Hz). |
| `solver_iterations` | **PASS** | Articulation solver iteration counts match; backend-native solver blocks recorded. |
| `friction_and_material_randomization` | **FAIL** | Friction/material configuration or startup randomization differs across arms. |
| `mass_randomization` | **FAIL** | Mass randomization (add_base_mass / base_com / spawn mass_props) differs across arms. |
| `action_space_and_scale` | **PASS** | Action space and joint_pos scale match. |
| `observation_space` | **PASS** | Observation terms, noise, and corruption flags match. |
| `actuators` | **PASS** | Actuator model and PD/effort limits match. |
| `rewards_and_terminations` | **PASS** | Reward and termination terms match. |
| `episode_length_and_num_envs` | **PASS** | Episode length and num_envs match. |
| `seeds_and_ppo_hyperparams` | **PASS** | Seeds, horizon, and PPO architecture/hyperparameters match. |

### Blocking Confounds Detected

- `env.events.add_base_mass` (`uncontrolled_confound`): Startup base-mass domain randomization differs between PhysX and Newton arms.
- `env.events.physics_material` (`uncontrolled_confound`): Startup rigid-body material/friction randomization differs between arms.

---

## 3. Open-Loop Numerical Divergence & IVF Evidence Seal (Pillar 1)

- **Horizon**: `300` steps (`5.98` s at `dt=0.02` s; settle phase `0..50`)
- **IVF Validation Verdict**: `FAIL` (exit `1`; validity `31/34` passed, `0` failed, `2` explicitly unverifiable)
- **IVF Integrity Seal**: `verified=True` (`13` checksummed files)
- **Threshold crossings**: `>5 cm` base pos at `1.72` s, `>5°` base ori at `1.86` s, `>0.05 rad` joint L∞ at `0.24` s

| Signal | L2 Mean | L2 Max | L∞ Settle Max | L∞ Max | 1-Wasserstein | KS D (p-val) |
|---|---:|---:|---:|---:|---:|---:|
| Base position (m) | 0.1688 | 0.4065 | 0.0345 | 0.4021 | 0.0599 | 0.244 (4.67e-24) |
| Joint position (rad) | 0.5975 | 1.1423 | 0.1182 | 0.5597 | 0.0971 | 0.121 (1.35e-23) |
| Joint velocity (rad/s) | 2.6189 | 8.7988 | 2.2632 | 6.4220 | 0.1068 | 0.035 (2.54e-02) |
| Foot contact force (N) | 75.2850 | 152.3104 | 99.9651 | 99.9651 | 26.1862 | 0.691 (1.11e-251) |

- **Base orientation geodesic error**: settle-end `1.62°`, final `25.22°`, max `30.26°` (`0.5282` rad).
- **Worst joint by RMSE**: `RL_calf_joint` (`0.2690` rad).

### IVF Oracles

| Oracle | Status | Summary |
|---|---|---|
| `finite_state` | **pass** | invariant 'finite_state' held over 21000 elements across 5 signal(s) |
| `unit_quaternion` | **pass** | invariant 'unit_quaternion' held over 2400 elements across 1 signal(s) |
| `root_pos_agreement` | **fail** | root_link_pos_w: worst max absolute error 4.065e-01 m exceeds 5.000e-02 m; first violation at step 86 |
| `joint_vel_agreement` | **fail** | joint_vel: worst max absolute error 8.799e+00 rad/s exceeds 5.000e-01 rad/s; first violation at step 7 |
| `joint_pos_agreement` | **fail** | joint_pos: worst max absolute error 1.142e+00 rad exceeds 5.000e-02 rad; first violation at step 7 |
| `action_replay` | **pass** | both subjects consumed the same action stream (f8edfe6522fedc3f…) |

---

## 4. Historical Stock-Config Suite (`confounded-historical`, n=10 seeds)

| Metric | PhysX (stock, with startup DR) | Newton (stock, no startup DR) | Paired Effect / Ratio |
|---|---|---|---|
| Final reward @300 iters, IQM [95% CI] *(confounded)* | 30.36 [28.67, 31.14] | 19.48 [16.84, 22.50] | Δ=+10.15 [7.08, 12.94], d_z=2.01, Cliff's δ=+0.96 |
| Training FPS, IQM [95% CI] | 147,155 [145,851, 148,556] | 241,070 [240,534, 242,537] | **1.64x** [1.62, 1.66] |
| Mean iter time (ms/iter), IQM [95% CI] | 338.0 [334.9, 341.1] | 207.6 [206.5, 208.1] | Δ=+130.9 ms |
