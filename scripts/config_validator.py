#!/usr/bin/env python3
"""Fail-closed configuration parity and confound validator with IVF contract integration.

Compares resolved PhysX and Newton benchmark arm configurations field-by-field across
physics timestep, substeps, decimation, solver settings, friction/material randomization,
mass randomization, action scale, observation space, actuators, rewards, terminations,
episode length, seeds, environment count, and PPO hyperparameters.

Exits non-zero (code 2) whenever any uncontrolled confound or unallowlisted difference
exists, preventing silent comparison across unmatched experimental arms.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import ivf
import yaml

BENCH_DIR = Path(os.environ.get("BENCH_DIR", Path(__file__).resolve().parents[1]))
DEFAULT_PARAMS_DIR = BENCH_DIR / "results" / "strengthen" / "params"
BACKENDS = ("physx", "newton")

EXIT_PASS = 0
EXIT_CONFOUNDED = 2


@dataclass(frozen=True)
class FieldDifference:
    path: str
    physx: Any
    newton: Any
    classification: str
    rationale: str


@dataclass(frozen=True)
class ParityCheck:
    control: str
    passed: bool
    classification: str
    physx_summary: Any
    newton_summary: Any
    detail: str


def load_yaml(path: Path) -> Any:
    """Load an Isaac Lab YAML dump (supports !!python/tuple and builtins.slice tags)."""
    with path.open("r", encoding="utf-8") as handle:
        return yaml.load(handle, Loader=yaml.UnsafeLoader)


def normalize(value: Any) -> Any:
    """Convert YAML-loaded Python objects into deterministic JSON-serializable primitives."""
    if isinstance(value, slice):
        return {"__slice__": [normalize(value.start), normalize(value.stop), normalize(value.step)]}
    if isinstance(value, (tuple, list)):
        return [normalize(v) for v in value]
    if isinstance(value, dict):
        return {str(k): normalize(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, float) and math.isnan(value):
        return "__NaN__"
    return value


def canonical_sha256(obj: Any) -> str:
    payload = json.dumps(normalize(obj), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def get_path(root: Any, path: str, default: Any = None) -> Any:
    cur = root
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def _is_disabled_event(val: Any) -> bool:
    return val is None or val == "<missing>"


def _effective_substeps(env_cfg: dict[str, Any]) -> int:
    substeps = get_path(env_cfg, "sim.physics.num_substeps")
    if substeps is None:
        # PhysX integrates one step per sim.dt without a separate substep multiplier.
        return 1
    return int(substeps)


def recursive_diff(a: Any, b: Any, path: str = "") -> list[tuple[str, Any, Any]]:
    out: list[tuple[str, Any, Any]] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            next_path = f"{path}.{key}" if path else key
            if key not in a:
                out.append((next_path, "<missing>", b[key]))
            elif key not in b:
                out.append((next_path, a[key], "<missing>"))
            else:
                out.extend(recursive_diff(a[key], b[key], next_path))
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((f"{path}.length", len(a), len(b)))
        for idx, (x, y) in enumerate(zip(a, b, strict=False)):
            out.extend(recursive_diff(x, y, f"{path}[{idx}]"))
        return out
    if a != b:
        out.append((path, a, b))
    return out


def summarize_value(value: Any, max_len: int = 160) -> str:
    text = json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else repr(value)
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def classify_difference(kind: str, path: str, physx: Any, newton: Any) -> tuple[str, str]:
    """Classify a recursive config difference under a strict allowlist."""
    if kind == "env":
        if path == "sim.physics.num_substeps":
            if newton == 1 and physx == "<missing>":
                return (
                    "required_backend_specific",
                    "Newton declares num_substeps=1, matching PhysX's single step per sim.dt.",
                )
            return (
                "uncontrolled_confound",
                f"Substep count differs: PhysX uses 1 step/dt while Newton sets num_substeps={newton!r}.",
            )
        if path.startswith("sim.physics.") or path == "sim.physics":
            return (
                "required_backend_specific",
                "Backend physics manager and solver/buffer settings are selected by the preset.",
            )
        if path == "scene.contact_forces.class_type":
            return (
                "required_backend_specific",
                "Contact sensor implementation class follows the selected physics backend package.",
            )
        if path.startswith("scene.contact_forces.") and path.endswith("_shape_prim_expr"):
            if (physx == "<missing>" and newton == []) or (newton == "<missing>" and physx == []):
                return (
                    "harmless_representation",
                    "Newton serializes empty contact-sensor shape filter lists where PhysX omits them.",
                )
            return (
                "uncontrolled_confound",
                "Non-empty contact-sensor shape filter differs across backends.",
            )
        if path == "log_dir":
            return (
                "harmless_representation",
                "Output log directory differs only by timestamp and backend label.",
            )
        if path.startswith("events."):
            if _is_disabled_event(physx) and _is_disabled_event(newton):
                return (
                    "harmless_representation",
                    "Event term is disabled in both arms (null in one arm, omitted in the other).",
                )
            if path == "events.add_base_mass" or path.startswith("events.add_base_mass."):
                return (
                    "uncontrolled_confound",
                    "Startup base-mass domain randomization differs between PhysX and Newton arms.",
                )
            if path == "events.physics_material" or path.startswith("events.physics_material."):
                return (
                    "uncontrolled_confound",
                    "Startup rigid-body material/friction randomization differs between arms.",
                )
            return (
                "uncontrolled_confound",
                f"Event term '{path}' differs across backends and is not matched.",
            )
    if kind == "agent" and path == "run_name":
        return (
            "harmless_representation",
            "Run name labels the TensorBoard/checkpoint output directory only.",
        )
    return (
        "unknown",
        f"Difference at '{kind}.{path}' is outside the backend-specific allowlist and must be matched.",
    )


def _events_match(p_env: dict[str, Any], n_env: dict[str, Any], event_name: str) -> tuple[bool, Any, Any]:
    p_val = get_path(p_env, f"events.{event_name}", "<missing>")
    n_val = get_path(n_env, f"events.{event_name}", "<missing>")
    if _is_disabled_event(p_val) and _is_disabled_event(n_val):
        return True, None, None
    return p_val == n_val, p_val, n_val


def _read_manifest_seeds(manifest_path: Path | None) -> dict[str, list[int]] | None:
    if manifest_path is None or not manifest_path.exists():
        return None
    seeds: dict[str, set[int]] = {b: set() for b in BACKENDS}
    exits: dict[str, set[str]] = {b: set() for b in BACKENDS}
    with manifest_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            backend = row.get("backend", "")
            if backend in seeds:
                seeds[backend].add(int(row["seed"]))
                exits[backend].add(str(row.get("exit_code", "")))
    return {
        "physx_seeds": sorted(seeds["physx"]),
        "newton_seeds": sorted(seeds["newton"]),
        "physx_exits": sorted(exits["physx"]),
        "newton_exits": sorted(exits["newton"]),
    }


def evaluate_parity_checks(
    env_physx: dict[str, Any],
    env_newton: dict[str, Any],
    agent_physx: dict[str, Any],
    agent_newton: dict[str, Any],
    manifest_path: Path | None = None,
) -> list[ParityCheck]:
    """Run explicit named parity checks covering every required comparison control."""
    checks: list[ParityCheck] = []

    # 1. Physics dt
    p_dt, n_dt = get_path(env_physx, "sim.dt"), get_path(env_newton, "sim.dt")
    dt_ok = (
        p_dt is not None
        and n_dt is not None
        and math.isclose(float(p_dt), float(n_dt), rel_tol=0.0, abs_tol=1e-12)
    )
    checks.append(
        ParityCheck(
            control="physics_dt",
            passed=dt_ok,
            classification="matched" if dt_ok else "uncontrolled_confound",
            physx_summary=p_dt,
            newton_summary=n_dt,
            detail="sim.dt matches across backends." if dt_ok else "sim.dt differs across backends.",
        )
    )

    # 2. Substeps & decimation / control frequency
    p_sub, n_sub = _effective_substeps(env_physx), _effective_substeps(env_newton)
    p_dec, n_dec = get_path(env_physx, "decimation"), get_path(env_newton, "decimation")
    sub_ok = p_sub == n_sub and p_dec == n_dec and p_dec is not None
    p_hz = (1.0 / (float(p_dt) * int(p_dec))) if (p_dt and p_dec) else None
    n_hz = (1.0 / (float(n_dt) * int(n_dec))) if (n_dt and n_dec) else None
    checks.append(
        ParityCheck(
            control="substeps_and_control_rate",
            passed=sub_ok and dt_ok,
            classification="matched" if (sub_ok and dt_ok) else "uncontrolled_confound",
            physx_summary={"substeps": p_sub, "decimation": p_dec, "control_hz": p_hz},
            newton_summary={"substeps": n_sub, "decimation": n_dec, "control_hz": n_hz},
            detail=(
                f"Both arms step {p_sub} substep/dt with decimation={p_dec} ({p_hz:.1f} Hz)."
                if (sub_ok and dt_ok and p_hz is not None)
                else "Substeps, decimation, or control frequency differ."
            ),
        )
    )

    # 3. Solver iterations (articulation solver counts must match; backend solver block recorded)
    p_art = {
        "pos_iters": get_path(
            env_physx, "scene.robot.spawn.articulation_props.solver_position_iteration_count"
        ),
        "vel_iters": get_path(
            env_physx, "scene.robot.spawn.articulation_props.solver_velocity_iteration_count"
        ),
    }
    n_art = {
        "pos_iters": get_path(
            env_newton, "scene.robot.spawn.articulation_props.solver_position_iteration_count"
        ),
        "vel_iters": get_path(
            env_newton, "scene.robot.spawn.articulation_props.solver_velocity_iteration_count"
        ),
    }
    art_ok = p_art == n_art
    checks.append(
        ParityCheck(
            control="solver_iterations",
            passed=art_ok,
            classification="matched" if art_ok else "uncontrolled_confound",
            physx_summary={
                "articulation": p_art,
                "backend_solver": {
                    "min_pos": get_path(env_physx, "sim.physics.min_position_iteration_count"),
                    "max_pos": get_path(env_physx, "sim.physics.max_position_iteration_count"),
                },
            },
            newton_summary={
                "articulation": n_art,
                "backend_solver": {
                    "iterations": get_path(env_newton, "sim.physics.solver_cfg.iterations"),
                    "ls_iterations": get_path(env_newton, "sim.physics.solver_cfg.ls_iterations"),
                    "integrator": get_path(env_newton, "sim.physics.solver_cfg.integrator"),
                },
            },
            detail=(
                "Articulation solver iteration counts match; backend-native solver blocks recorded."
                if art_ok
                else "Articulation solver iteration counts differ."
            ),
        )
    )

    # 4. Friction / material randomization
    mat_ev_ok, p_mat_ev, n_mat_ev = _events_match(env_physx, env_newton, "physics_material")
    sim_mat_ok = get_path(env_physx, "sim.physics_material") == get_path(env_newton, "sim.physics_material")
    terr_mat_ok = get_path(env_physx, "scene.terrain.physics_material") == get_path(
        env_newton, "scene.terrain.physics_material"
    )
    mat_ok = mat_ev_ok and sim_mat_ok and terr_mat_ok
    checks.append(
        ParityCheck(
            control="friction_and_material_randomization",
            passed=mat_ok,
            classification="matched" if mat_ok else "uncontrolled_confound",
            physx_summary={"startup_event_enabled": p_mat_ev is not None, "event": summarize_value(p_mat_ev)},
            newton_summary={
                "startup_event_enabled": n_mat_ev is not None,
                "event": summarize_value(n_mat_ev),
            },
            detail=(
                "Base physics materials and startup material randomization match."
                if mat_ok
                else "Friction/material configuration or startup randomization differs across arms."
            ),
        )
    )

    # 5. Mass randomization
    mass_ev_ok, p_mass_ev, n_mass_ev = _events_match(env_physx, env_newton, "add_base_mass")
    com_ev_ok, p_com_ev, n_com_ev = _events_match(env_physx, env_newton, "base_com")
    spawn_mass_ok = get_path(env_physx, "scene.robot.spawn.mass_props") == get_path(
        env_newton, "scene.robot.spawn.mass_props"
    )
    mass_ok = mass_ev_ok and com_ev_ok and spawn_mass_ok
    checks.append(
        ParityCheck(
            control="mass_randomization",
            passed=mass_ok,
            classification="matched" if mass_ok else "uncontrolled_confound",
            physx_summary={
                "add_base_mass_enabled": p_mass_ev is not None,
                "base_com_enabled": p_com_ev is not None,
            },
            newton_summary={
                "add_base_mass_enabled": n_mass_ev is not None,
                "base_com_enabled": n_com_ev is not None,
            },
            detail=(
                "Mass properties and startup mass randomization match."
                if mass_ok
                else "Mass randomization (add_base_mass / base_com / spawn mass_props) differs across arms."
            ),
        )
    )

    # 6. Action scale & action space
    p_act, n_act = get_path(env_physx, "actions"), get_path(env_newton, "actions")
    act_ok = p_act == n_act
    checks.append(
        ParityCheck(
            control="action_space_and_scale",
            passed=act_ok,
            classification="matched" if act_ok else "uncontrolled_confound",
            physx_summary={"scale": get_path(env_physx, "actions.joint_pos.scale")},
            newton_summary={"scale": get_path(env_newton, "actions.joint_pos.scale")},
            detail="Action space and joint_pos scale match." if act_ok else "Action configuration differs.",
        )
    )

    # 7. Observation space
    p_obs, n_obs = get_path(env_physx, "observations"), get_path(env_newton, "observations")
    obs_ok = p_obs == n_obs
    checks.append(
        ParityCheck(
            control="observation_space",
            passed=obs_ok,
            classification="matched" if obs_ok else "uncontrolled_confound",
            physx_summary={"policy_terms": sorted((get_path(env_physx, "observations.policy") or {}).keys())},
            newton_summary={
                "policy_terms": sorted((get_path(env_newton, "observations.policy") or {}).keys())
            },
            detail="Observation terms, noise, and corruption flags match."
            if obs_ok
            else "Observation space differs.",
        )
    )

    # 8. Actuators
    p_actu, n_actu = (
        get_path(env_physx, "scene.robot.actuators"),
        get_path(env_newton, "scene.robot.actuators"),
    )
    actu_ok = p_actu == n_actu
    checks.append(
        ParityCheck(
            control="actuators",
            passed=actu_ok,
            classification="matched" if actu_ok else "uncontrolled_confound",
            physx_summary=summarize_value(p_actu),
            newton_summary=summarize_value(n_actu),
            detail="Actuator model and PD/effort limits match."
            if actu_ok
            else "Actuator configuration differs.",
        )
    )

    # 9. Rewards & Terminations
    rew_ok = get_path(env_physx, "rewards") == get_path(env_newton, "rewards")
    term_ok = get_path(env_physx, "terminations") == get_path(env_newton, "terminations")
    checks.append(
        ParityCheck(
            control="rewards_and_terminations",
            passed=rew_ok and term_ok,
            classification="matched" if (rew_ok and term_ok) else "uncontrolled_confound",
            physx_summary={"rewards_match": rew_ok, "terminations_match": term_ok},
            newton_summary={"rewards_match": rew_ok, "terminations_match": term_ok},
            detail=(
                "Reward and termination terms match."
                if (rew_ok and term_ok)
                else "Rewards and/or terminations differ."
            ),
        )
    )

    # 10. Episode length & num_envs
    p_ep, n_ep = get_path(env_physx, "episode_length_s"), get_path(env_newton, "episode_length_s")
    p_fin, n_fin = get_path(env_physx, "is_finite_horizon"), get_path(env_newton, "is_finite_horizon")
    p_ne, n_ne = get_path(env_physx, "scene.num_envs"), get_path(env_newton, "scene.num_envs")
    ep_ok = (p_ep == n_ep) and (p_fin == n_fin) and (p_ne == n_ne)
    checks.append(
        ParityCheck(
            control="episode_length_and_num_envs",
            passed=ep_ok,
            classification="matched" if ep_ok else "uncontrolled_confound",
            physx_summary={"episode_length_s": p_ep, "is_finite_horizon": p_fin, "num_envs": p_ne},
            newton_summary={"episode_length_s": n_ep, "is_finite_horizon": n_fin, "num_envs": n_ne},
            detail="Episode length and num_envs match." if ep_ok else "Episode length or num_envs differ.",
        )
    )

    # 11. Seeds & PPO / training horizon
    p_seed_pair = (get_path(env_physx, "seed"), get_path(agent_physx, "seed"))
    n_seed_pair = (get_path(env_newton, "seed"), get_path(agent_newton, "seed"))
    manifest_info = _read_manifest_seeds(manifest_path)
    manifest_ok = True
    if manifest_info is not None:
        manifest_ok = (
            manifest_info["physx_seeds"] == manifest_info["newton_seeds"]
            and len(manifest_info["physx_seeds"]) > 0
            and manifest_info["physx_exits"] == ["0"]
            and manifest_info["newton_exits"] == ["0"]
        )
    ppo_keys = (
        "max_iterations",
        "num_steps_per_env",
        "actor",
        "critic",
        "algorithm",
        "empirical_normalization",
        "obs_groups",
    )
    ppo_ok = all(get_path(agent_physx, k) == get_path(agent_newton, k) for k in ppo_keys)
    seed_ok = (p_seed_pair == n_seed_pair) and manifest_ok and ppo_ok
    checks.append(
        ParityCheck(
            control="seeds_and_ppo_hyperparams",
            passed=seed_ok,
            classification="matched" if seed_ok else "uncontrolled_confound",
            physx_summary={
                "config_seeds": list(p_seed_pair),
                "max_iterations": get_path(agent_physx, "max_iterations"),
                "manifest_seeds": manifest_info["physx_seeds"] if manifest_info else None,
            },
            newton_summary={
                "config_seeds": list(n_seed_pair),
                "max_iterations": get_path(agent_newton, "max_iterations"),
                "manifest_seeds": manifest_info["newton_seeds"] if manifest_info else None,
            },
            detail=(
                "Seeds, horizon, and PPO architecture/hyperparameters match."
                if seed_ok
                else "Seeds, manifest coverage, or PPO hyperparameters differ."
            ),
        )
    )

    return checks


def infer_dr_profile(env_physx: dict[str, Any], env_newton: dict[str, Any]) -> str:
    """Classify the startup domain-randomization parity profile of the two arms."""
    p_mass = not _is_disabled_event(get_path(env_physx, "events.add_base_mass", "<missing>"))
    n_mass = not _is_disabled_event(get_path(env_newton, "events.add_base_mass", "<missing>"))
    p_mat = not _is_disabled_event(get_path(env_physx, "events.physics_material", "<missing>"))
    n_mat = not _is_disabled_event(get_path(env_newton, "events.physics_material", "<missing>"))
    if not p_mass and not n_mass and not p_mat and not n_mat:
        return "matched_without_dr"
    if p_mass and n_mass and p_mat and n_mat:
        if get_path(env_physx, "events.add_base_mass") == get_path(
            env_newton, "events.add_base_mass"
        ) and get_path(env_physx, "events.physics_material") == get_path(
            env_newton, "events.physics_material"
        ):
            return "matched_with_dr"
        return "mismatched_dr_parameters"
    return "asymmetric_dr_confound"


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(BENCH_DIR.resolve()).as_posix()
    except ValueError:
        return path.name


def validate_config_pair(
    params_dir: Path,
    manifest_path: Path | None = None,
    *,
    preset_name: str | None = None,
) -> dict[str, Any]:
    """Validate PhysX vs Newton config pair and return an IVF-aligned audit summary."""
    env_physx = normalize(load_yaml(params_dir / "env_physx.yaml"))
    env_newton = normalize(load_yaml(params_dir / "env_newton.yaml"))
    agent_physx = normalize(load_yaml(params_dir / "agent_physx.yaml"))
    agent_newton = normalize(load_yaml(params_dir / "agent_newton.yaml"))

    diffs: list[FieldDifference] = []
    for kind, p_cfg, n_cfg in (("env", env_physx, env_newton), ("agent", agent_physx, agent_newton)):
        for path, p_val, n_val in recursive_diff(p_cfg, n_cfg):
            classification, rationale = classify_difference(kind, path, p_val, n_val)
            diffs.append(FieldDifference(f"{kind}.{path}", p_val, n_val, classification, rationale))

    checks = evaluate_parity_checks(env_physx, env_newton, agent_physx, agent_newton, manifest_path)
    counts: dict[str, int] = {}
    for diff in diffs:
        counts[diff.classification] = counts.get(diff.classification, 0) + 1

    failed_checks = [c for c in checks if not c.passed]
    blocking_diffs = [d for d in diffs if d.classification in {"uncontrolled_confound", "unknown"}]
    publication_safe = (len(failed_checks) == 0) and (len(blocking_diffs) == 0)
    dr_profile = infer_dr_profile(env_physx, env_newton)

    digests = {
        "env_physx_sha256": canonical_sha256(env_physx),
        "env_newton_sha256": canonical_sha256(env_newton),
        "agent_physx_sha256": canonical_sha256(agent_physx),
        "agent_newton_sha256": canonical_sha256(agent_newton),
    }
    digests["parity_contract_sha256"] = canonical_sha256(
        {
            "digests": digests,
            "checks": [asdict(c) for c in checks],
            "blocking_diffs": [asdict(d) for d in blocking_diffs],
        }
    )

    ivf_contract = {
        "ivf_version": ivf.__version__,
        "schema": "physx_newton_bench.config_parity/v1",
        "verdict": "PASS" if publication_safe else "INVALID_EXPERIMENT",
        "reason_codes": (
            []
            if publication_safe
            else sorted(
                {f"PNB-CONFOUND-{c.control.upper()}" for c in failed_checks}
                | {f"PNB-DIFF-{d.classification.upper()}" for d in blocking_diffs}
            )
        ),
        "require_same": [c.control for c in checks],
        "allow_different": ["sim.physics.*", "scene.contact_forces.class_type"],
        "failed_controls": [c.control for c in failed_checks],
    }

    return {
        "schema_version": 1,
        "preset": preset_name or dr_profile,
        "dr_profile": dr_profile,
        "params_dir": _display_path(params_dir),
        "publication_safe": publication_safe,
        "provenance_status": "matched-config-verified" if publication_safe else "confounded-historical",
        "classification_counts": counts,
        "digests": digests,
        "ivf_contract": ivf_contract,
        "parity_checks": [asdict(c) for c in checks],
        "blocking_differences": [asdict(d) for d in blocking_diffs],
        "differences": [asdict(d) for d in diffs],
    }


def render_markdown(summary: dict[str, Any]) -> str:
    ivf_c = summary["ivf_contract"]
    lines = [
        "# Configuration Parity & Confound Validation Report",
        "",
        f"- **IVF Verdict**: `{ivf_c['verdict']}` (IVF `{ivf_c['ivf_version']}`)",
        f"- **Publication safe**: `{summary['publication_safe']}`",
        f"- **DR profile**: `{summary['dr_profile']}`",
        f"- **Provenance status**: `{summary['provenance_status']}`",
        f"- **Parity contract SHA-256**: `{summary['digests']['parity_contract_sha256']}`",
        "",
        "## Parity Controls",
        "",
        "| Control | Status | Classification | Detail |",
        "|---|---|---|---|",
    ]
    for check in summary["parity_checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        lines.append(
            f"| `{check['control']}` | **{status}** | `{check['classification']}` | {check['detail']} |"
        )

    lines.extend(["", "## Blocking Differences (Uncontrolled Confounds / Unknown)", ""])
    if summary["blocking_differences"]:
        lines.extend(
            [
                "| Path | Classification | PhysX | Newton | Rationale |",
                "|---|---|---|---|---|",
            ]
        )
        for diff in summary["blocking_differences"]:
            lines.append(
                f"| `{diff['path']}` | `{diff['classification']}` | "
                f"`{summarize_value(diff['physx'], 80)}` | `{summarize_value(diff['newton'], 80)}` | "
                f"{diff['rationale']} |"
            )
    else:
        lines.append("None — zero uncontrolled confounds or unallowlisted differences.")

    lines.extend(
        [
            "",
            "## Config Digests",
            "",
            f"- `env_physx.yaml`: `{summary['digests']['env_physx_sha256']}`",
            f"- `env_newton.yaml`: `{summary['digests']['env_newton_sha256']}`",
            f"- `agent_physx.yaml`: `{summary['digests']['agent_physx_sha256']}`",
            f"- `agent_newton.yaml`: `{summary['digests']['agent_newton_sha256']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params-dir", type=Path, default=DEFAULT_PARAMS_DIR)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--preset-name", type=str, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument(
        "--allow-confounded-historical",
        action="store_true",
        help=(
            "Write an audit report stamped 'confounded-historical' without failing exit code "
            "(never sets publication_safe=true)."
        ),
    )
    args = parser.parse_args(argv)

    summary = validate_config_pair(
        args.params_dir,
        manifest_path=args.manifest,
        preset_name=args.preset_name,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_markdown(summary), encoding="utf-8")

    print(
        f"[CONFIG-PARITY] verdict={summary['ivf_contract']['verdict']} "
        f"publication_safe={summary['publication_safe']} "
        f"dr_profile={summary['dr_profile']} "
        f"blocking={len(summary['blocking_differences'])}"
    )
    if not summary["publication_safe"] and not args.allow_confounded_historical:
        for diff in summary["blocking_differences"]:
            print(f"  [CONFOUND] {diff['path']}: {diff['rationale']}")
        return EXIT_CONFOUNDED
    return EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
