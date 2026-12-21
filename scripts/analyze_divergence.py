#!/usr/bin/env python3
"""Numerical divergence, distributional shift, effect-size, and IVF validation analysis.

Computes:
1. Open-loop trajectory divergence (L2, Linf, geodesic quaternion error, settle vs active
   phase breakdown, threshold crossing times, A/A repeatability, 1-Wasserstein & KS shift).
2. Training & step-time statistical comparisons (IQM + stratified bootstrap 95% CIs,
   mean +- std, paired seed-matched Cohen's d_z, Cliff's delta, 1-Wasserstein & KS shift,
   throughput speedup ratios).
3. IVF trajectory_bundle/v1 export and sealed manifest validation via `ivf.bundle`,
   `ivf.manifest`, `ivf.runner`, and `ivf.evidence`.

Every output carries explicit provenance metadata from `config_validator.py` so
historical confounded runs are never conflated with matched-config runs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import ivf
import ivf.bundle
import ivf.evidence
import ivf.manifest
import ivf.runner
import numpy as np
import yaml

from config_validator import BENCH_DIR, DEFAULT_PARAMS_DIR, validate_config_pair

DEFAULT_PILLAR1_DIR = BENCH_DIR / "results" / "pillar1"
DEFAULT_STRENGTHEN_DIR = BENCH_DIR / "results" / "strengthen"
ENV_COUNTS = (256, 1024, 2048, 4096)


# --------------------------------------------------------------------------------------
# Statistical primitives (deterministic, pure NumPy)
# --------------------------------------------------------------------------------------


def iqm(values: np.ndarray | list[float]) -> float:
    """Interquartile mean (mean of the middle 50%, Agarwal et al. 2021)."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    if arr.size == 0:
        raise ValueError("Cannot compute IQM of an empty array.")
    n = arr.size
    lo = int(math.floor(n * 0.25))
    hi = int(math.ceil(n * 0.75))
    if hi <= lo:
        return float(np.mean(arr))
    return float(np.mean(arr[lo:hi]))


def bootstrap_ci(
    values: np.ndarray | list[float],
    stat_fn: Any = iqm,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for a 1-D sample."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot bootstrap an empty array.")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    reps = np.array([stat_fn(arr[row]) for row in idx], dtype=np.float64)
    lo = float(np.percentile(reps, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(reps, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def stratified_bootstrap_ratio_ci(
    num_values: np.ndarray | list[float],
    den_values: np.ndarray | list[float],
    stat_fn: Any = iqm,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Stratified bootstrap CI for stat(num) / stat(den), resampling each arm independently."""
    num = np.asarray(num_values, dtype=np.float64)
    den = np.asarray(den_values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_idx = rng.integers(0, num.size, size=(n_boot, num.size))
    d_idx = rng.integers(0, den.size, size=(n_boot, den.size))
    ratios = np.array(
        [stat_fn(num[nr]) / stat_fn(den[dr]) for nr, dr in zip(n_idx, d_idx, strict=True)],
        dtype=np.float64,
    )
    return (
        float(np.percentile(ratios, 100.0 * (alpha / 2.0))),
        float(np.percentile(ratios, 100.0 * (1.0 - alpha / 2.0))),
    )


def wasserstein_1d(u: np.ndarray | list[float], v: np.ndarray | list[float]) -> float:
    """Exact empirical 1-Wasserstein (Earth Mover's) distance between two 1-D samples."""
    u_arr = np.sort(np.asarray(u, dtype=np.float64).ravel())
    v_arr = np.sort(np.asarray(v, dtype=np.float64).ravel())
    if u_arr.size == 0 or v_arr.size == 0:
        raise ValueError("Cannot compute 1-Wasserstein distance on empty inputs.")
    all_vals = np.concatenate((u_arr, v_arr))
    all_vals.sort(kind="mergesort")
    deltas = np.diff(all_vals)
    if deltas.size == 0:
        return 0.0
    u_cdf = np.searchsorted(u_arr, all_vals[:-1], side="right") / float(u_arr.size)
    v_cdf = np.searchsorted(v_arr, all_vals[:-1], side="right") / float(v_arr.size)
    return float(np.sum(np.abs(u_cdf - v_cdf) * deltas))


def ks_2samp(u: np.ndarray | list[float], v: np.ndarray | list[float]) -> dict[str, float]:
    """Two-sample Kolmogorov-Smirnov statistic D and asymptotic Kolmogorov p-value."""
    u_arr = np.sort(np.asarray(u, dtype=np.float64).ravel())
    v_arr = np.sort(np.asarray(v, dtype=np.float64).ravel())
    if u_arr.size == 0 or v_arr.size == 0:
        raise ValueError("Cannot compute KS statistic on empty inputs.")
    all_vals = np.concatenate((u_arr, v_arr))
    u_cdf = np.searchsorted(u_arr, all_vals, side="right") / float(u_arr.size)
    v_cdf = np.searchsorted(v_arr, all_vals, side="right") / float(v_arr.size)
    stat = float(np.max(np.abs(u_cdf - v_cdf)))
    n_eff = (u_arr.size * v_arr.size) / float(u_arr.size + v_arr.size)
    lam = (math.sqrt(n_eff) + 0.12 + 0.11 / math.sqrt(n_eff)) * stat
    if lam <= 0.0:
        pval = 1.0
    else:
        # Asymptotic Kolmogorov distribution survival function: 2 * sum_{k=1}^inf (-1)^(k-1) exp(-2 k^2 lam^2)
        terms = [((-1.0) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam)) for k in range(1, 101)]
        pval = float(min(1.0, max(0.0, 2.0 * sum(terms))))
    return {
        "statistic": stat,
        "p_value_asymptotic": pval,
        "n_left": int(u_arr.size),
        "n_right": int(v_arr.size),
    }


def cliffs_delta(x: np.ndarray | list[float], y: np.ndarray | list[float]) -> float:
    """Non-parametric Cliff's delta effect size in [-1, 1]."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size == 0 or y_arr.size == 0:
        raise ValueError("Cannot compute Cliff's delta on empty arrays.")
    diff = x_arr[:, None] - y_arr[None, :]
    greater = float(np.sum(diff > 0))
    less = float(np.sum(diff < 0))
    return (greater - less) / float(x_arr.size * y_arr.size)


def paired_effect_sizes(
    left: np.ndarray | list[float],
    right: np.ndarray | list[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired seed-matched effect sizes for (left - right)."""
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if x.shape != y.shape or x.size == 0:
        raise ValueError("Paired effect sizes require non-empty arrays of identical shape.")
    diff = x - y
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
    cohens_dz = (mean_diff / std_diff) if std_diff > 0.0 else (0.0 if mean_diff == 0.0 else float("inf"))
    ci_lo, ci_hi = bootstrap_ci(diff, stat_fn=np.mean, n_boot=n_boot, seed=seed)
    iqm_diff = iqm(diff)
    iqm_lo, iqm_hi = bootstrap_ci(diff, stat_fn=iqm, n_boot=n_boot, seed=seed + 1)
    return {
        "n_pairs": int(diff.size),
        "mean_paired_diff": mean_diff,
        "mean_paired_diff_ci95": [ci_lo, ci_hi],
        "iqm_paired_diff": iqm_diff,
        "iqm_paired_diff_ci95": [iqm_lo, iqm_hi],
        "std_paired_diff": std_diff,
        "cohens_dz": cohens_dz,
        "cliffs_delta": cliffs_delta(x, y),
        "wasserstein_1": wasserstein_1d(x, y),
        "ks_2samp": ks_2samp(x, y),
    }


# --------------------------------------------------------------------------------------
# Open-loop trajectory divergence
# --------------------------------------------------------------------------------------


def quat_geodesic_rad(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Geodesic angle in radians between unit quaternions of shape (..., 4)."""
    q1_norm = q1 / np.maximum(np.linalg.norm(q1, axis=-1, keepdims=True), 1e-12)
    q2_norm = q2 / np.maximum(np.linalg.norm(q2, axis=-1, keepdims=True), 1e-12)
    dots = np.clip(np.abs(np.sum(q1_norm * q2_norm, axis=-1)), -1.0, 1.0)
    return 2.0 * np.arccos(dots)


def _signal_divergence_metrics(
    a: np.ndarray,
    b: np.ndarray,
    *,
    settle_steps: int,
) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    l2_per_step = np.linalg.norm(diff, axis=-1)
    linf_per_step = np.max(np.abs(diff), axis=-1)
    settle_slice = slice(0, min(settle_steps, diff.shape[0]))
    active_slice = slice(min(settle_steps, diff.shape[0]), diff.shape[0])
    return {
        "l2_mean": float(np.mean(l2_per_step)),
        "l2_rmse": float(np.sqrt(np.mean(l2_per_step**2))),
        "l2_max": float(np.max(l2_per_step)),
        "l2_final": float(l2_per_step[-1]),
        "l2_settle_max": float(np.max(l2_per_step[settle_slice])),
        "l2_active_max": float(np.max(l2_per_step[active_slice]))
        if active_slice.start < diff.shape[0]
        else 0.0,
        "linf_mean": float(np.mean(linf_per_step)),
        "linf_max": float(np.max(linf_per_step)),
        "linf_final": float(linf_per_step[-1]),
        "linf_settle_max": float(np.max(linf_per_step[settle_slice])),
        "linf_active_max": float(np.max(linf_per_step[active_slice]))
        if active_slice.start < diff.shape[0]
        else 0.0,
        "wasserstein_1": wasserstein_1d(a, b),
        "ks_2samp": ks_2samp(a, b),
    }


def _first_cross_s(series: np.ndarray, threshold: float, dt: float) -> float | None:
    idx = np.where(series > threshold)[0]
    return float(idx[0] * dt) if idx.size > 0 else None


def analyze_pillar1_trajectories(
    pillar1_dir: Path,
    *,
    control_dt: float = 0.02,
    settle_steps: int = 50,
) -> dict[str, Any]:
    """Compute complete state-space divergence, repeatability, and distributional shift."""
    p = np.load(pillar1_dir / "traj_physx.npz", allow_pickle=True)
    n = np.load(pillar1_dir / "traj_newton.npz", allow_pickle=True)

    horizon = int(p["root_pos"].shape[0])
    if n["root_pos"].shape[0] != horizon:
        raise ValueError(f"Horizon mismatch: PhysX={horizon}, Newton={n['root_pos'].shape[0]}")

    root_pos_err = np.linalg.norm(
        p["root_pos"].astype(np.float64) - n["root_pos"].astype(np.float64), axis=-1
    )
    ori_err_rad = quat_geodesic_rad(p["root_quat"].astype(np.float64), n["root_quat"].astype(np.float64))
    ori_err_deg = np.degrees(ori_err_rad)
    jp_linf = np.max(np.abs(p["joint_pos"].astype(np.float64) - n["joint_pos"].astype(np.float64)), axis=-1)

    joints = [str(x) for x in p["joint_names_canon"]]
    per_joint_rmse = np.sqrt(
        np.mean((p["joint_pos"].astype(np.float64) - n["joint_pos"].astype(np.float64)) ** 2, axis=0)
    )
    per_joint_w1 = {
        joints[i]: wasserstein_1d(p["joint_pos"][:, i], n["joint_pos"][:, i]) for i in range(len(joints))
    }

    # Same-backend repeatability (A/A)
    repeatability: dict[str, Any] = {}
    for backend, f1, f2 in (
        ("physx", "traj_physx.npz", "traj_physx2.npz"),
        ("newton", "traj_newton.npz", "traj_newton2.npz"),
    ):
        p2 = pillar1_dir / f2
        if p2.exists():
            a1 = np.load(pillar1_dir / f1, allow_pickle=True)
            a2 = np.load(p2, allow_pickle=True)
            repeatability[backend] = {
                "root_pos_linf_m": float(np.max(np.abs(a1["root_pos"] - a2["root_pos"]))),
                "root_quat_max_deg": float(
                    np.max(np.degrees(quat_geodesic_rad(a1["root_quat"], a2["root_quat"])))
                ),
                "joint_pos_linf_rad": float(np.max(np.abs(a1["joint_pos"] - a2["joint_pos"]))),
                "joint_vel_linf_rad_s": float(np.max(np.abs(a1["joint_vel"] - a2["joint_vel"]))),
                "deterministic_exact": bool(
                    np.array_equal(a1["root_pos"], a2["root_pos"])
                    and np.array_equal(a1["joint_pos"], a2["joint_pos"])
                ),
            }

    try:
        display_pillar1 = pillar1_dir.resolve().relative_to(BENCH_DIR.resolve()).as_posix()
    except ValueError:
        display_pillar1 = pillar1_dir.name

    return {
        "pillar1_dir": display_pillar1,
        "horizon_steps": horizon,
        "control_dt_s": control_dt,
        "horizon_s": float((horizon - 1) * control_dt),
        "settle_steps": settle_steps,
        "signals": {
            "root_pos_m": _signal_divergence_metrics(p["root_pos"], n["root_pos"], settle_steps=settle_steps),
            "joint_pos_rad": _signal_divergence_metrics(
                p["joint_pos"], n["joint_pos"], settle_steps=settle_steps
            ),
            "joint_vel_rad_s": _signal_divergence_metrics(
                p["joint_vel"], n["joint_vel"], settle_steps=settle_steps
            ),
            "foot_force_n": _signal_divergence_metrics(
                p["foot_force"], n["foot_force"], settle_steps=settle_steps
            ),
            "root_orientation": {
                "geodesic_rad_mean": float(np.mean(ori_err_rad)),
                "geodesic_rad_max": float(np.max(ori_err_rad)),
                "geodesic_rad_final": float(ori_err_rad[-1]),
                "geodesic_deg_settle_end": float(ori_err_deg[min(settle_steps, horizon - 1)]),
                "geodesic_deg_max": float(np.max(ori_err_deg)),
                "geodesic_deg_final": float(ori_err_deg[-1]),
            },
        },
        "threshold_crossings_s": {
            "root_pos_gt_5cm": _first_cross_s(root_pos_err, 0.05, control_dt),
            "root_ori_gt_5deg": _first_cross_s(ori_err_deg, 5.0, control_dt),
            "joint_pos_linf_gt_0p05rad": _first_cross_s(jp_linf, 0.05, control_dt),
        },
        "per_joint_pos_rmse_rad": {joints[i]: float(per_joint_rmse[i]) for i in range(len(joints))},
        "per_joint_pos_wasserstein_1": per_joint_w1,
        "worst_joint": joints[int(np.argmax(per_joint_rmse))],
        "repeatability": repeatability,
    }


# --------------------------------------------------------------------------------------
# IVF trajectory_bundle/v1 export and sealed validation
# --------------------------------------------------------------------------------------


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def export_pillar1_to_ivf_bundles(
    pillar1_dir: Path,
    out_dir: Path,
    *,
    control_dt: float = 0.02,
    physics_dt: float = 0.005,
    decimation: int = 4,
    hardware_label: str = "consumer Blackwell-architecture NVIDIA GPU",
) -> dict[str, Any]:
    """Export pillar1 open-loop trajectories into strict IVF `trajectory_bundle/v1` bundles."""
    tape = np.load(pillar1_dir / "tape.npz")["tape"].astype(np.float32)  # (H, 12)
    horizon, act_dim = tape.shape
    actions_3d = tape[:, None, :]  # (H, 1, 12)

    exported: dict[str, Any] = {}
    for backend in ("physx", "newton"):
        traj = np.load(pillar1_dir / f"traj_{backend}.npz", allow_pickle=True)
        model = json.loads((pillar1_dir / f"model_{backend}.json").read_text(encoding="utf-8"))
        bundle_dir = out_dir / f"go2-openloop-{backend}"
        bundle_dir.mkdir(parents=True, exist_ok=True)

        joints = [str(x) for x in traj["joint_names_canon"]]
        root_pos = traj["root_pos"].astype(np.float32)[:, None, :]  # (H, 1, 3)
        root_quat = traj["root_quat"].astype(np.float32)[:, None, :]  # (H, 1, 4)
        joint_pos = traj["joint_pos"].astype(np.float32)[:, None, :]  # (H, 1, 12)
        joint_vel = traj["joint_vel"].astype(np.float32)[:, None, :]  # (H, 1, 12)
        foot_force = traj["foot_force"].astype(np.float32)[:, None, :]  # (H, 1, 4)

        np.savez_compressed(
            bundle_dir / ivf.bundle.PAYLOAD_FILE,
            __actions__=actions_3d,
            root_link_pos_w=root_pos,
            root_link_quat_w=root_quat,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            foot_force=foot_force,
        )

        init_digest = _sha256_array(
            np.concatenate([root_pos[0].ravel(), root_quat[0].ravel(), joint_pos[0].ravel()])
        )
        solver_settings = (
            {"manager": "PhysxCfg", "gpu_max_rigid_patch_count": 327680}
            if backend == "physx"
            else {
                "manager": "NewtonCfg",
                "solver": "mujoco_warp",
                "integrator": "implicitfast",
                "num_substeps": 1,
            }
        )
        metadata = {
            "backend": backend,
            "scenario_name": "go2_flat_openloop_pillar1",
            "device": "cuda:0",
            "horizon": int(horizon),
            "num_envs": 1,
            "physics_dt": physics_dt,
            "seed": 0,
            "capture_contract": {
                "schema": ivf.bundle.SCHEMA,
                "run_status": "completed",
                "declared_steps": int(horizon),
                "captured_steps": int(horizon),
                "task": {
                    "id": "Isaac-Velocity-Flat-Unitree-Go2-v0",
                    "variant": "openloop_pillar1_no_randomization",
                    "joint_names": joints,
                    "config_digest_sha256": hashlib.sha256(
                        json.dumps(
                            {"task": "Isaac-Velocity-Flat-Unitree-Go2-v0", "joints": joints}, sort_keys=True
                        ).encode()
                    ).hexdigest(),
                },
                "backend": {
                    "id": backend,
                    "features": ["articulation", "revolute_joint", "contact_sensor"],
                    "solver_settings": solver_settings,
                },
                "software": {
                    "isaaclab": "3.0.0",
                    "ivf": ivf.__version__,
                    "numpy": np.__version__,
                },
                "hardware": {
                    "gpu": hardware_label,
                    "driver": "redacted",
                    "cuda_device_count": 1,
                },
                "seed": {
                    "value": 0,
                    "env_ids": [0],
                    "env_order": "single-env canonical remapped",
                },
                "timing": {
                    "physics_dt": physics_dt,
                    "control_dt": control_dt,
                    "decimation": decimation,
                    "warmup_steps": 0,
                    "action_applied": "before_physics_step",
                    "capture_hook": "pre_step_canonical",
                },
                "frames": {
                    "convention": "world_z_up_right_handed",
                    "length_unit": "m",
                    "angle_unit": "rad",
                },
                "quaternion": {
                    "layout": "wxyz",
                    "scalar_first": True,
                    "normalized": True,
                    "hemisphere": "unconstrained",
                },
                "reset": {
                    "semantics": "writes_pose_and_velocity",
                    "applied_before_step": 0,
                    "initial_state_digest": init_digest,
                    "randomized_fields": [],
                },
                "termination": {
                    "declared": True,
                    "on_termination": "disabled_for_openloop_alignment",
                    "signal": "root_link_pos_w",
                    "condition": "none",
                },
                "arrays": {
                    "root_link_pos_w": {
                        "shape": [int(horizon), 1, 3],
                        "dtype": "float32",
                        "unit": "m",
                        "frame": "world_z_up_right_handed",
                        "semantics": "base world position",
                    },
                    "root_link_quat_w": {
                        "shape": [int(horizon), 1, 4],
                        "dtype": "float32",
                        "unit": "dimensionless",
                        "frame": "world_z_up_right_handed",
                        "semantics": "base world orientation quaternion (wxyz)",
                    },
                    "joint_pos": {
                        "shape": [int(horizon), 1, len(joints)],
                        "dtype": "float32",
                        "unit": "rad",
                        "frame": "joint",
                        "semantics": f"canonical joint positions {joints}",
                    },
                    "joint_vel": {
                        "shape": [int(horizon), 1, len(joints)],
                        "dtype": "float32",
                        "unit": "rad/s",
                        "frame": "joint",
                        "semantics": f"canonical joint velocities {joints}",
                    },
                    "foot_force": {
                        "shape": [int(horizon), 1, 4],
                        "dtype": "float32",
                        "unit": "N",
                        "frame": "world_z_up_right_handed",
                        "semantics": "foot net contact force magnitude [FL, FR, RL, RR]",
                    },
                },
                "model_joint_count": len(model.get("joint_names", [])),
            },
        }
        (bundle_dir / ivf.bundle.METADATA_FILE).write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        ivf.bundle.finalize_v1(bundle_dir, run_status="completed")
        loaded = ivf.bundle.load_v1(bundle_dir, verify_checksums=True)
        exported[backend] = {
            "path": str(bundle_dir),
            "bundle_sha256": loaded.bundle_sha256,
            "captured_steps": loaded.contract.captured_steps,
        }
    return exported


def build_ivf_manifest_dict(
    physx_bundle: dict[str, Any],
    newton_bundle: dict[str, Any],
    *,
    horizon: int,
    name: str = "go2-flat-pillar1-physx-vs-newton",
    root_pos_tol_m: float = 0.05,
    root_quat_tol_rad: float = 0.08726646259971647,  # 5 deg
    joint_pos_tol_rad: float = 0.05,
) -> dict[str, Any]:
    """Construct a schema-valid `ivf.validation/v1` manifest for Go2 open-loop validation."""
    return {
        "schema_version": "ivf.validation/v1",
        "name": name,
        "description": (
            "IVF offline validation of PhysX vs Newton open-loop Unitree Go2 trajectories "
            "exported from physx-newton-bench Pillar 1 recordings."
        ),
        "subjects": {
            "baseline": {
                "kind": "parity_bundle",
                "label": "PhysX Go2 open-loop capture",
                "path": physx_bundle["path"],
                "bundle_sha256": physx_bundle["bundle_sha256"],
            },
            "candidate": {
                "kind": "parity_bundle",
                "label": "Newton/MJWarp Go2 open-loop capture",
                "path": newton_bundle["path"],
                "bundle_sha256": newton_bundle["bundle_sha256"],
            },
        },
        "workload": {
            "task": "Isaac-Velocity-Flat-Unitree-Go2-v0",
            "num_envs": 1,
            "steps": int(horizon),
            "warmup_steps": 0,
            "seeds": [0],
        },
        "controls": {
            "require_same": [
                "action_sequence",
                "control_frequency",
                "seeds",
                "num_envs",
                "horizon",
                "task_variant",
                "frame_convention",
                "quaternion_convention",
                "reset_semantics",
                "environment_ordering",
                "action_timing",
            ],
            "allow_different": [
                "solver_specific_parameters",
            ],
            "unsupported_or_unverifiable": [
                "asset_binary_identity",
                "backend_internal_state",
            ],
        },
        "oracles": [
            {
                "type": "invariant",
                "name": "finite_state",
                "check": "finite_state",
            },
            {
                "type": "invariant",
                "name": "unit_quaternion",
                "check": "unit_quaternion",
                "signals": ["root_link_quat_w"],
                "tolerance": {
                    "value": 1.0e-4,
                    "unit": "dimensionless",
                    "scope": "deviation of |q| from 1 across all steps",
                    "rationale": "float32 quaternion normalization guard",
                    "aggregation": "max",
                    "min_samples": 1,
                    "kind": "numerical",
                },
            },
            {
                "type": "trajectory_equivalence",
                "name": "root_pos_agreement",
                "signal": "root_link_pos_w",
                "metric": "absolute",
                "tolerance": {
                    "value": root_pos_tol_m,
                    "unit": "m",
                    "scope": "per-step L2 base position error across 300-step open-loop horizon",
                    "rationale": "5 cm base position divergence threshold matching Pillar 1 report",
                    "aggregation": "max",
                    "min_samples": 50,
                    "kind": "engineering",
                },
            },
            {
                "type": "trajectory_equivalence",
                "name": "joint_vel_agreement",
                "signal": "joint_vel",
                "metric": "absolute",
                "tolerance": {
                    "value": 0.5,
                    "unit": "rad/s",
                    "scope": "per-step max-abs joint velocity error across 12 canonical Go2 joints",
                    "rationale": (
                        "0.5 rad/s joint velocity divergence threshold for 300-step open-loop horizon"
                    ),
                    "aggregation": "max",
                    "min_samples": 50,
                    "kind": "engineering",
                },
            },
            {
                "type": "trajectory_equivalence",
                "name": "joint_pos_agreement",
                "signal": "joint_pos",
                "metric": "absolute",
                "tolerance": {
                    "value": joint_pos_tol_rad,
                    "unit": "rad",
                    "scope": "per-step max-abs joint position error across 12 canonical Go2 joints",
                    "rationale": "0.05 rad (~2.9 deg) joint tracking divergence threshold",
                    "aggregation": "max",
                    "min_samples": 50,
                    "kind": "engineering",
                },
            },
            {
                "type": "metamorphic",
                "name": "action_replay",
                "relation": "action_replay_consumption",
            },
        ],
        "verdict_policy": {
            "invalid_experiment_on_control_violation": True,
            "inconclusive_on_insufficient_samples": True,
            "unsupported_is_failure": False,
        },
    }


def run_ivf_trajectory_validation(
    pillar1_dir: Path,
    *,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Export pillar1 captures to `trajectory_bundle/v1`, run `ivf.runner.validate`, and verify seal."""
    cleanup_tmp: tempfile.TemporaryDirectory[str] | None = None
    if work_dir is None:
        cleanup_tmp = tempfile.TemporaryDirectory(prefix="pnb-ivf-")
        root = Path(cleanup_tmp.name)
    else:
        root = work_dir
        root.mkdir(parents=True, exist_ok=True)

    try:
        bundles_dir = root / "bundles"
        results_dir = root / "evidence"
        exported = export_pillar1_to_ivf_bundles(pillar1_dir, bundles_dir)
        horizon = exported["physx"]["captured_steps"]
        manifest_dict = build_ivf_manifest_dict(exported["physx"], exported["newton"], horizon=horizon)
        manifest_path = root / "go2_pillar1_manifest.yaml"
        manifest_path.write_text(yaml.safe_dump(manifest_dict, sort_keys=False), encoding="utf-8")

        manifest = ivf.manifest.load_manifest(manifest_path)
        run_result = ivf.runner.validate(manifest, results_root=results_dir)
        evidence_dir = run_result.bundle_path
        bundle = ivf.evidence.EvidenceBundle.open(evidence_dir)
        seal_problems = bundle.verify()
        checksum_lines = [
            line
            for line in (evidence_dir / ivf.evidence.CHECKSUM_FILE).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        validity_checks = run_result.validity.checks if run_result.validity is not None else []

        return {
            "ivf_version": ivf.__version__,
            "verdict": str(run_result.verdict.value),
            "exit_code": int(run_result.verdict.exit_code),
            "reason_codes": list(run_result.reason_codes),
            "bundle_digests": {
                "physx": exported["physx"]["bundle_sha256"],
                "newton": exported["newton"]["bundle_sha256"],
            },
            "validity": {
                "passed": sum(1 for c in validity_checks if c.status == "pass"),
                "failed": sum(1 for c in validity_checks if c.status == "fail"),
                "unverifiable": sum(1 for c in validity_checks if c.status == "unverifiable"),
                "total": len(validity_checks),
            },
            "oracles": [
                {
                    "name": o.name,
                    "status": o.status,
                    "summary": o.summary,
                    "reason_codes": list(o.reason_codes),
                }
                for o in run_result.outcomes
            ],
            "seal_verified": len(seal_problems) == 0,
            "seal_problems": seal_problems,
            "seal_verified_file_count": len(checksum_lines),
            "evidence_dir": str(evidence_dir) if work_dir is not None else "<ephemeral>",
        }
    finally:
        if cleanup_tmp is not None:
            cleanup_tmp.cleanup()


# --------------------------------------------------------------------------------------
# Training & probe performance analysis
# --------------------------------------------------------------------------------------


def analyze_training_and_probes(
    strengthen_dir: Path,
    params_dir: Path,
    *,
    results_csv_name: str = "results10.csv",
    manifest_csv_name: str = "manifest10.csv",
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Analyze training reward, FPS, wall-clock, step time, and pure-step probes."""
    manifest_path = strengthen_dir / manifest_csv_name
    results_path = strengthen_dir / results_csv_name

    parity = validate_config_pair(params_dir, manifest_path=manifest_path if manifest_path.exists() else None)

    # Probes
    probes: dict[str, Any] = {}
    for ne in ENV_COUNTS:
        pp = strengthen_dir / f"probe_physx_{ne}.json"
        pn = strengthen_dir / f"probe_newton_{ne}.json"
        if pp.exists() and pn.exists():
            dp = json.loads(pp.read_text(encoding="utf-8"))
            dn = json.loads(pn.read_text(encoding="utf-8"))
            p_all = np.asarray(dp["env_steps_per_sec_all"], dtype=np.float64)
            n_all = np.asarray(dn["env_steps_per_sec_all"], dtype=np.float64)
            ratio_ci = stratified_bootstrap_ratio_ci(n_all, p_all, stat_fn=np.mean, n_boot=n_boot, seed=seed)
            probes[str(ne)] = {
                "physx_sps_mean": float(dp["env_steps_per_sec_mean"]),
                "physx_sps_std": float(dp["env_steps_per_sec_std"]),
                "newton_sps_mean": float(dn["env_steps_per_sec_mean"]),
                "newton_sps_std": float(dn["env_steps_per_sec_std"]),
                "speedup_ratio_mean": float(dn["env_steps_per_sec_mean"] / dp["env_steps_per_sec_mean"]),
                "speedup_ratio_ci95": list(ratio_ci),
                "physx_vram_mib": dp.get("proc_vram_mib"),
                "newton_vram_mib": dn.get("proc_vram_mib"),
                "sps_wasserstein_1": wasserstein_1d(p_all, n_all),
                "sps_ks_2samp": ks_2samp(p_all, n_all),
            }

    # Training curves & manifest
    training: dict[str, Any] = {}
    if results_path.exists() and manifest_path.exists():
        by_run: dict[tuple[str, int], list[dict[str, str]]] = {}
        with results_path.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                by_run.setdefault((row["backend"], int(row["seed"])), []).append(row)
        manifest_rows = list(csv.DictReader(manifest_path.open("r", encoding="utf-8")))
        manifest_by_key = {(r["backend"], int(r["seed"])): r for r in manifest_rows}

        physx_seeds = sorted(s for (b, s) in by_run if b == "physx")
        newton_seeds = sorted(s for (b, s) in by_run if b == "newton")
        common_seeds = sorted(set(physx_seeds) & set(newton_seeds))

        per_arm: dict[str, dict[str, list[float]]] = {}
        for backend in ("physx", "newton"):
            finals: list[float] = []
            fps_means: list[float] = []
            iter_ms_means: list[float] = []
            walls: list[float] = []
            vrams: list[float] = []
            for s in common_seeds:
                rows = sorted(by_run[(backend, s)], key=lambda r: int(r["iteration"]))
                finals.append(float(rows[-1]["mean_reward"]))
                fps_vals = np.array([float(r["total_fps"]) for r in rows], dtype=np.float64)
                warmup_skip = min(10, max(0, len(rows) - 1))
                fps_means.append(float(np.nanmean(fps_vals[warmup_skip:])))
                wall_arr = np.array([float(r["train_wall_s"]) for r in rows], dtype=np.float64)
                iter_dt = np.diff(wall_arr)
                if iter_dt.size > 0:
                    iter_ms_means.append(float(np.mean(iter_dt) * 1000.0))
                m_row = manifest_by_key.get((backend, s))
                if m_row:
                    walls.append(float(m_row["total_wall_s"]))
                    if m_row.get("proc_peak_mib"):
                        vrams.append(float(m_row["proc_peak_mib"]))
            per_arm[backend] = {
                "final_reward": finals,
                "train_fps": fps_means,
                "iter_time_ms": iter_ms_means,
                "total_wall_s": walls,
                "proc_vram_mib": vrams,
            }

        def summarize_arm(vals: list[float], bseed: int) -> dict[str, Any]:
            arr = np.asarray(vals, dtype=np.float64)
            ci_lo, ci_hi = bootstrap_ci(arr, stat_fn=iqm, n_boot=n_boot, seed=bseed)
            return {
                "n": int(arr.size),
                "iqm": iqm(arr),
                "iqm_ci95": [ci_lo, ci_hi],
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
                "per_seed": [float(v) for v in arr],
            }

        p_arm, n_arm = per_arm["physx"], per_arm["newton"]
        fps_ratio_ci = stratified_bootstrap_ratio_ci(
            n_arm["train_fps"], p_arm["train_fps"], stat_fn=iqm, n_boot=n_boot, seed=seed + 10
        )
        training = {
            "common_seeds": common_seeds,
            "provenance_status": parity["provenance_status"],
            "publication_safe_for_backend_only_learning_claims": parity["publication_safe"],
            "physx": {
                "final_reward": summarize_arm(p_arm["final_reward"], seed + 1),
                "train_fps": summarize_arm(p_arm["train_fps"], seed + 2),
                "iter_time_ms": summarize_arm(p_arm["iter_time_ms"], seed + 3),
                "total_wall_s": summarize_arm(p_arm["total_wall_s"], seed + 4)
                if p_arm["total_wall_s"]
                else None,
                "proc_vram_peak_mean_mib": float(np.mean(p_arm["proc_vram_mib"]))
                if p_arm["proc_vram_mib"]
                else None,
            },
            "newton": {
                "final_reward": summarize_arm(n_arm["final_reward"], seed + 5),
                "train_fps": summarize_arm(n_arm["train_fps"], seed + 6),
                "iter_time_ms": summarize_arm(n_arm["iter_time_ms"], seed + 7),
                "total_wall_s": summarize_arm(n_arm["total_wall_s"], seed + 8)
                if n_arm["total_wall_s"]
                else None,
                "proc_vram_peak_mean_mib": float(np.mean(n_arm["proc_vram_mib"]))
                if n_arm["proc_vram_mib"]
                else None,
            },
            "paired_comparisons_physx_minus_newton": {
                "final_reward": paired_effect_sizes(
                    p_arm["final_reward"], n_arm["final_reward"], n_boot=n_boot, seed=seed + 20
                ),
                "train_fps": paired_effect_sizes(
                    p_arm["train_fps"], n_arm["train_fps"], n_boot=n_boot, seed=seed + 21
                ),
                "iter_time_ms": paired_effect_sizes(
                    p_arm["iter_time_ms"], n_arm["iter_time_ms"], n_boot=n_boot, seed=seed + 22
                ),
            },
            "throughput_speedup_newton_over_physx": {
                "iqm_ratio": float(iqm(n_arm["train_fps"]) / iqm(p_arm["train_fps"])),
                "iqm_ratio_ci95": list(fps_ratio_ci),
            },
        }

    return {
        "config_parity": {
            "publication_safe": parity["publication_safe"],
            "provenance_status": parity["provenance_status"],
            "dr_profile": parity["dr_profile"],
            "ivf_verdict": parity["ivf_contract"]["verdict"],
            "blocking_differences": parity["blocking_differences"],
            "digests": parity["digests"],
        },
        "probes": probes,
        "training": training,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pillar1-dir", type=Path, default=DEFAULT_PILLAR1_DIR)
    parser.add_argument("--strengthen-dir", type=Path, default=DEFAULT_STRENGTHEN_DIR)
    parser.add_argument("--params-dir", type=Path, default=DEFAULT_PARAMS_DIR)
    parser.add_argument("--results-csv", type=str, default="results10.csv")
    parser.add_argument("--manifest-csv", type=str, default="manifest10.csv")
    parser.add_argument("--ivf-work-dir", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args(argv)

    trajectory = analyze_pillar1_trajectories(args.pillar1_dir)
    ivf_validation = run_ivf_trajectory_validation(args.pillar1_dir, work_dir=args.ivf_work_dir)
    performance = analyze_training_and_probes(
        args.strengthen_dir,
        args.params_dir,
        results_csv_name=args.results_csv,
        manifest_csv_name=args.manifest_csv,
        n_boot=args.n_boot,
    )

    payload = {
        "schema_version": 1,
        "ivf_version": ivf.__version__,
        "trajectory_divergence": trajectory,
        "ivf_trajectory_validation": ivf_validation,
        "performance_and_learning": performance,
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[DIVERGENCE] wrote {args.out_json}")

    print(
        f"[DIVERGENCE] root_pos_l2_max={trajectory['signals']['root_pos_m']['l2_max']:.4f}m "
        f"ori_max={trajectory['signals']['root_orientation']['geodesic_deg_max']:.2f}deg "
        f"joint_linf_max={trajectory['signals']['joint_pos_rad']['linf_max']:.4f}rad "
        f"ivf_verdict={ivf_validation['verdict']} (seal_verified={ivf_validation['seal_verified']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
