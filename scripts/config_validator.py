#!/usr/bin/env python3
"""Refuse a PhysX vs Newton comparison whose two arms are not configured alike.

Input is the pair of resolved configs (env.yaml and agent.yaml per backend), either
resolved before launch by resolve_configs.py or dumped by a training run.

Each arm must equal the preset's reference configs value by value, so a setting that
only one engine reads cannot be changed unnoticed, even when both configs change alike.
The two arms must also be identical outside the values the preset declares as backend
specific. IVF's experiment-validity layer (ivf.validity) makes the control checks.

What a PASS does not cover is listed under `unverifiable` in the preset.

Exit codes: 0 matched, 2 not matched.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import ivf.manifest
import ivf.signals
import ivf.validity
import numpy as np
import yaml
from rollout_cfg import rollout_reference

BENCH_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PRESET = BENCH_DIR / "configs" / "presets" / "matched_without_dr.yaml"
BACKENDS = ("physx", "newton")
ABSENT = "<absent>"

# IVF controls every arm pair must satisfy, and what each one is computed from here.
REQUIRE_SAME = (
    "control_frequency",  # sim.dt * decimation
    "seeds",
    "num_envs",
    "task_variant",  # digest of env + agent with the pinned backend values removed
    "asset_identity",  # digest of scene.robot.spawn
    "initial_state_distribution",  # digest of init_state and reset events
)
# IVF checks about captured runs. No run is judged here: IVF only sees placeholder rows.
RUN_CHECKS = ("V-11", "V-12", "V-19")
UNVERIFIABLE_CONTROLS = ("asset_binary_identity", "initial_state_realization", "backend_internal_state")


class _Loader(yaml.SafeLoader):
    """SafeLoader plus the two Python tags Isaac Lab writes. Never constructs other objects."""


_Loader.add_constructor(
    "tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node, deep=True)
)
_Loader.add_constructor(
    "tag:yaml.org,2002:python/object/apply:builtins.slice",
    lambda loader, node: {"__slice__": loader.construct_sequence(node, deep=True)},
)


def load_yaml(path: Path) -> Any:
    return yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)


def normalize(value: Any) -> Any:
    """JSON-serializable form, so that two configs compare and hash by content."""
    return json.loads(json.dumps(value, sort_keys=True))


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def get_path(root: Any, path: str) -> Any:
    for part in path.split("."):
        if not isinstance(root, dict) or part not in root:
            return ABSENT
        root = root[part]
    return root


def drop_path(root: dict, path: str) -> None:
    *parents, leaf = path.split(".")
    for part in parents:
        root = root.get(part)
        if not isinstance(root, dict):
            return
    root.pop(leaf, None)


def recursive_diff(a: Any, b: Any, path: str = "") -> list[tuple[str, Any, Any]]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            sub = f"{path}.{key}" if path else key
            out.extend(recursive_diff(a.get(key, ABSENT), b.get(key, ABSENT), sub))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [
            d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in recursive_diff(x, y, f"{path}[{i}]")
        ]
    return [] if a == b and type(a) is type(b) else [(path, a, b)]


def load_arm(params_dir: Path, backend: str) -> dict[str, Any]:
    return {
        kind: normalize(load_yaml(Path(params_dir) / f"{kind}_{backend}.yaml")) for kind in ("env", "agent")
    }


def _shared_config(arm: dict[str, Any], preset: dict[str, Any], backend: str) -> dict[str, Any]:
    """The part of a config that must be identical across backends."""
    shared = copy.deepcopy(arm)
    for path in preset["backend_specific"][backend]:
        drop_path(shared["env"], path)
    for name in preset["disabled_events"]:
        if get_path(shared["env"], f"events.{name}") in (None, ABSENT):
            drop_path(shared["env"], f"events.{name}")
    # Output locations and labels only.
    drop_path(shared["env"], "log_dir")
    drop_path(shared["agent"], "run_name")
    return shared


def canonical(arm: dict[str, Any]) -> dict[str, Any]:
    """A config with only what legitimately varies between runs of one setup removed.

    Removed: seed, env count, iteration count (checked separately) and output labels.
    Isaac Lab also expands a few paths when it creates the environment, so a dumped
    config is mapped back to the form it had before launch.
    """

    def unexpand(key: str, value: Any) -> Any:
        if isinstance(value, dict):
            return {k: unexpand(k, v) for k, v in value.items()}
        if isinstance(value, list):
            return [unexpand(key, v) for v in value]
        if isinstance(value, str) and key == "spawn_path" and value.startswith("/World/"):
            return None
        if isinstance(value, str) and key == "prim_path":
            return value.replace("/World/envs/env_.*", "{ENV_REGEX_NS}")
        return value

    out = unexpand("", copy.deepcopy(arm))
    env = out["env"]
    for key in ("log_dir", "seed"):
        env.pop(key, None)
    if isinstance(env.get("events"), dict):
        env["events"] = {k: v for k, v in env["events"].items() if v is not None}
    scene = env.get("scene") or {}
    num_envs = scene.pop("num_envs", None)
    terrain = scene.get("terrain")
    if isinstance(terrain, dict):
        if terrain.get("env_spacing") == scene.get("env_spacing"):
            terrain["env_spacing"] = None
        if terrain.get("num_envs") == num_envs:
            terrain["num_envs"] = 1
    if "agent" in out:
        for key in ("seed", "max_iterations", "run_name", "experiment_name"):
            out["agent"].pop(key, None)
    return out


def run_matches(
    params_dir: Path, backend: str, *, seed: int, num_envs: int, max_iterations: int, planned_hash: str
) -> bool:
    """Did a finished run use exactly the config that would be launched for it now?"""
    try:
        arm = {kind: normalize(load_yaml(Path(params_dir) / f"{kind}.yaml")) for kind in ("env", "agent")}
    except (OSError, yaml.YAMLError):
        return False
    requested = [
        (arm["env"], "seed", seed),
        (arm["env"], "scene.num_envs", num_envs),
        (arm["agent"], "seed", seed),
        (arm["agent"], "max_iterations", max_iterations),
    ]
    same = all(get_path(cfg, path) == want for cfg, path, want in requested)
    return same and digest(canonical(arm)) == planned_hash


def reference_arm(preset: dict[str, Any], backend: str) -> dict[str, Any]:
    return load_arm(BENCH_DIR / preset["reference_dir"], backend)


def _against_reference(arm: dict, reference: dict, backend: str) -> list[str]:
    return [
        f"{backend} {path}: differs from the reference: expected {want!r:.80}, got {got!r:.80}"
        for path, got, want in recursive_diff(canonical(arm), canonical(reference))
    ]


def validate_rollout(env: dict[str, Any], preset: dict[str, Any], backend: str) -> list[str]:
    """Problems with the env config an open-loop recording used (see record_dynamics.py)."""
    reference = rollout_reference(reference_arm(preset, backend)["env"])
    problems = _against_reference({"env": env}, {"env": reference}, backend)
    if get_path(env, "scene.num_envs") != 1:
        problems.append(f"{backend} env.scene.num_envs: a rollout uses 1 env")
    return problems


def _signal_set(role: str, index: int, arm: dict, shared: dict) -> ivf.signals.SignalSet:
    env = arm["env"]
    dt, decimation = get_path(env, "sim.dt"), get_path(env, "decimation")
    num_envs = get_path(env, "scene.num_envs")
    events = env.get("events") or {}
    reset = {
        "init_state": get_path(env, "scene.robot.init_state"),
        "events": {k: v for k, v in events.items() if isinstance(v, dict) and v.get("mode") == "reset"},
    }
    spawn = get_path(env, "scene.robot.spawn")
    numeric = isinstance(dt, float) and isinstance(decimation, int) and dt > 0 and decimation > 0
    metadata = {
        "physics_dt": dt if numeric else None,
        "control_frequency_hz": 1.0 / (dt * decimation) if numeric else None,
        "seed": None if env.get("seed") is None else (env["seed"], arm["agent"].get("seed")),
        "task_variant": digest(shared),
        "asset_identity": None if spawn == ABSENT else digest(spawn),
        "initial_state_digest": None if reset["init_state"] == ABSENT else digest(reset),
        "solver_settings": get_path(env, "sim.physics"),
    }
    # IVF compares captured signals. There are none yet, so each arm carries one
    # placeholder row per environment holding its arm index.
    rows = num_envs if isinstance(num_envs, int) and num_envs > 0 else 0
    return ivf.signals.SignalSet(
        role=role, signals={"arm_index": np.full((1, rows, 1), index, dtype=np.float64)}, metadata=metadata
    )


def _ivf_report(physx: ivf.signals.SignalSet, newton: ivf.signals.SignalSet) -> ivf.validity.ValidityReport:
    subject = {"kind": "synthetic", "system": "damped_pendulum"}
    manifest = ivf.manifest.parse_manifest(
        yaml.safe_dump(
            {
                "schema_version": "ivf.validation/v1",
                "name": "config-parity",
                "subjects": {"baseline": subject, "candidate": subject},
                "workload": {
                    "task": "config-parity",
                    "num_envs": 1,
                    "steps": 1,
                    "warmup_steps": 0,
                    "seeds": [0],
                },
                "controls": {
                    "require_same": list(REQUIRE_SAME),
                    "allow_different": ["solver_specific_parameters"],
                    "unsupported_or_unverifiable": list(UNVERIFIABLE_CONTROLS),
                },
                # The parser requires one oracle. None is run: only the validity layer is used.
                "oracles": [{"type": "invariant", "name": "unused", "check": "finite_state"}],
            }
        )
    )
    return ivf.validity.check_experiment(manifest, physx, newton)


def validate(
    physx: dict[str, Any],
    newton: dict[str, Any],
    preset: dict[str, Any],
    *,
    seed: int,
    num_envs: int | None = None,
    max_iterations: int | None = None,
) -> dict[str, Any]:
    """Judge one (seed, PhysX config, Newton config) pair against the preset."""
    arms = {"physx": physx, "newton": newton}
    shared = {b: _shared_config(arms[b], preset, b) for b in BACKENDS}
    problems: list[str] = []

    for backend in BACKENDS:
        env, agent = arms[backend]["env"], arms[backend]["agent"]
        expected = [(env, "env", k, v) for k, v in preset["expected_env"].items()]
        expected += [(agent, "agent", k, v) for k, v in preset["expected_agent"].items()]
        expected += [
            (env, "env", "scene.num_envs", num_envs or preset["num_envs"]),
            (env, "env", "seed", seed),
            (agent, "agent", "seed", seed),
            (agent, "agent", "max_iterations", max_iterations or preset["max_iterations"]),
        ]
        expected += [(env, "env", k, v) for k, v in preset["backend_specific"][backend].items()]
        expected += [(env, "env", k, v) for k, v in preset["read_by_physx_only"].items()]
        for cfg, kind, path, want in expected:
            got = get_path(cfg, path)
            if recursive_diff(got, normalize(want)):
                problems.extend(
                    f"{backend} {kind}.{sub}: expected {w!r}, got {g!r}"
                    for sub, g, w in recursive_diff(got, normalize(want), path)
                )
        for name in preset["disabled_events"]:
            if get_path(env, f"events.{name}") not in (None, ABSENT):
                problems.append(f"{backend} env.events.{name}: must be disabled")

    for backend in BACKENDS:
        problems.extend(_against_reference(arms[backend], reference_arm(preset, backend), backend))

    differences = recursive_diff(shared["physx"], shared["newton"])
    problems.extend(f"arms differ at {p}: physx={a!r:.80} newton={b!r:.80}" for p, a, b in differences)

    report = _ivf_report(
        *(
            _signal_set(r, i, arms[b], shared[b])
            for i, (r, b) in enumerate(zip(("baseline", "candidate"), BACKENDS, strict=True))
        )
    )
    for check in report.checks:
        if check.status == "fail":
            problems.append(f"ivf {check.check_id} {check.name}: {check.reason_code}")
        elif check.status == "unverifiable" and check.check_id != "V-UNVERIFIABLE":
            problems.append(f"ivf {check.check_id} {check.name}: a required value is missing")

    return {
        "preset": preset["name"],
        "seed": seed,
        "matched": not problems,
        "problems": problems,
        "ivf_version": ivf.__version__,
        "ivf_reason_codes": report.reason_codes(),
        "ivf_checks": [
            {
                "id": c.check_id,
                "name": c.name,
                "status": "not_applicable" if c.check_id in RUN_CHECKS else c.status,
            }
            for c in report.checks
        ],
        "unmatched_by_engine_design": preset["backend_specific"],
        "unverifiable": preset["unverifiable"],
        "read_by_physx_only": preset["read_by_physx_only"],
        "seed_normalized_sha256": {b: digest(canonical(arms[b])) for b in BACKENDS},
        "config_sha256": {
            f"{kind}_{b}": digest(arms[b][kind]) for b in BACKENDS for kind in ("env", "agent")
        },
    }


def validate_dir(params_dir: Path, preset: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return validate(load_arm(params_dir, "physx"), load_arm(params_dir, "newton"), preset, **kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--params-dir", type=Path, help="holds {env,agent}_{physx,newton}.yaml")
    source.add_argument("--rollout-env", type=Path, help="env yaml dumped by record_dynamics.py")
    parser.add_argument("--backend", choices=BACKENDS, help="required with --rollout-env")
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.rollout_env:
        if not args.backend:
            parser.error("--rollout-env needs --backend")
        env = normalize(load_yaml(args.rollout_env))
        problems = validate_rollout(env, load_yaml(args.preset), args.backend)
        print(f"[PARITY] rollout {args.backend} problems={len(problems)}")
        for problem in problems:
            print(f"  {problem}")
        return 2 if problems else 0
    result = validate_dir(args.params_dir, load_yaml(args.preset), seed=args.seed)
    if args.out_json:
        args.out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[PARITY] matched={result['matched']} problems={len(result['problems'])}")
    for problem in result["problems"]:
        print(f"  {problem}")
    return 0 if result["matched"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
