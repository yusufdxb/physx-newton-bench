#!/usr/bin/env python3
"""Reproducible benchmark execution harness with fail-closed IVF & config-parity gating.

Validates PhysX vs Newton configuration parity via `config_validator.py` and checks
IVF offline contract readiness BEFORE launching any simulator process. Refuses
confounded comparisons with exit code 2 unless explicitly tagged
`--allow-confounded-historical` (in which case provenance is permanently stamped
`confounded-historical`).

Supports `--dry-run` / `--preflight-only` on CPU-only hosts and CI runners, plus live
GPU execution when `ISAACLAB_PATH` and `ISAACLAB_PYTHON` are configured on a compatible
Isaac Lab 3.0 + Newton workstation.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import ivf
import ivf.env
import numpy as np
import yaml

from config_validator import (
    BENCH_DIR,
    DEFAULT_PARAMS_DIR,
    EXIT_CONFOUNDED,
    EXIT_PASS,
    render_markdown,
    validate_config_pair,
)

PRESETS_DIR = BENCH_DIR / "configs" / "presets"
EXIT_UNAVAILABLE = 3

BUILTIN_PRESETS = {
    "matched_without_dr": PRESETS_DIR / "matched_without_dr.yaml",
    "matched_with_dr": PRESETS_DIR / "matched_with_dr.yaml",
}


def load_preset(preset: str, preset_file: Path | None = None) -> dict[str, Any]:
    """Load a declarative preset YAML or synthesize the historical stock record."""
    if preset_file is not None:
        return yaml.safe_load(preset_file.read_text(encoding="utf-8"))
    if preset in BUILTIN_PRESETS:
        return yaml.safe_load(BUILTIN_PRESETS[preset].read_text(encoding="utf-8"))
    if preset == "historical_stock":
        return {
            "schema_version": "physx_newton_bench.preset/v1",
            "name": "historical_stock",
            "description": "Historical stock Isaac Lab 3.0 Go2 presets (known startup DR confound).",
            "task": "Isaac-Velocity-Flat-Unitree-Go2-v0",
            "dr_profile": "asymmetric_dr_confound",
            "reference_params_dir": "results/strengthen/params",
            "shared_invariants": {
                "sim_dt": 0.005,
                "substeps": 1,
                "decimation": 4,
                "control_hz": 50.0,
                "episode_length_s": 20.0,
                "action_scale": 0.25,
                "num_envs": 2048,
                "max_iterations": 300,
                "seeds": list(range(10)),
            },
            "arms": {
                "physx": {"preset_arg": "presets=physx", "hydra_overrides": ["presets=physx"]},
                "newton": {"preset_arg": "presets=newton", "hydra_overrides": ["presets=newton"]},
            },
        }
    raise ValueError(f"Unknown preset: {preset!r}")


def build_arm_commands(
    preset_cfg: dict[str, Any],
    *,
    seeds: list[int],
    num_envs: int,
    max_iterations: int,
    experiment_name: str,
    isaaclab_python: str = "$ISAACLAB_PYTHON",
) -> list[dict[str, Any]]:
    """Build deterministic training commands for every (backend, seed) pair."""
    task = preset_cfg["task"]
    commands: list[dict[str, Any]] = []
    for backend in ("physx", "newton"):
        overrides = list(preset_cfg["arms"][backend]["hydra_overrides"])
        for seed in seeds:
            run_name = f"{backend}_{preset_cfg['name']}_s{seed}"
            cmd = [
                isaaclab_python,
                "scripts/reinforcement_learning/rsl_rl/train.py",
                "--task",
                task,
                "--headless",
                "--num_envs",
                str(num_envs),
                "--max_iterations",
                str(max_iterations),
                "--seed",
                str(seed),
                "--experiment_name",
                experiment_name,
                "--run_name",
                run_name,
                "--logger",
                "tensorboard",
                *overrides,
            ]
            commands.append(
                {
                    "backend": backend,
                    "seed": seed,
                    "run_name": run_name,
                    "command": cmd,
                }
            )
    return commands


def collect_public_safe_environment(hardware_label: str) -> dict[str, Any]:
    """Capture reproducibility environment metadata without leaking paths or hostnames."""
    ivf_env = ivf.env.run_doctor()
    return {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.machine()}",
        "numpy": np.__version__,
        "pyyaml": yaml.__version__,
        "ivf": ivf.__version__,
        "ivf_offline_capable": bool(ivf_env.capabilities.get("offline", False)),
        "hardware_label": hardware_label,
    }


def _sanitize_yaml_paths(src_path: Path, dst_path: Path, isaaclab_path: Path) -> None:
    text = src_path.read_text(encoding="utf-8")
    sanitized = text.replace(str(isaaclab_path), "$ISAACLAB_PATH")
    dst_path.write_text(sanitized, encoding="utf-8")


def run_benchmark(
    *,
    preset: str,
    preset_file: Path | None = None,
    params_dir: Path | None = None,
    out_dir: Path,
    seeds: list[int] | None = None,
    num_envs: int | None = None,
    max_iterations: int | None = None,
    dry_run: bool = False,
    allow_confounded_historical: bool = False,
    hardware_label: str = "unspecified-cpu-preflight",
) -> tuple[int, dict[str, Any]]:
    """Run preflight validation and (unless dry_run) execute matched GPU training."""
    preset_cfg = load_preset(preset, preset_file)
    resolved_params_dir = (
        params_dir
        if params_dir is not None
        else (BENCH_DIR / preset_cfg.get("reference_params_dir", str(DEFAULT_PARAMS_DIR)))
    )
    invariants = preset_cfg.get("shared_invariants", {})
    eff_seeds = list(seeds) if seeds is not None else list(invariants.get("seeds", [0, 1, 2]))
    eff_num_envs = int(num_envs if num_envs is not None else invariants.get("num_envs", 2048))
    eff_max_iters = int(
        max_iterations if max_iterations is not None else invariants.get("max_iterations", 300)
    )
    experiment_name = f"go2flat_{preset_cfg['name']}"

    # 1. Fail-closed config parity & IVF contract gate
    parity = validate_config_pair(resolved_params_dir, preset_name=preset_cfg["name"])
    env_meta = collect_public_safe_environment(hardware_label)

    if not parity["publication_safe"] and not allow_confounded_historical:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config_parity.json").write_text(
            json.dumps(parity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (out_dir / "config_parity.md").write_text(render_markdown(parity), encoding="utf-8")
        refusal = {
            "schema_version": 1,
            "status": "REFUSED_CONFOUNDED_CONFIG",
            "preset": preset_cfg["name"],
            "provenance_tag": "refused-confounded",
            "publication_safe": False,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "environment": env_meta,
            "config_digests": parity["digests"],
            "ivf_contract": parity["ivf_contract"],
            "blocking_differences": parity["blocking_differences"],
        }
        (out_dir / "benchmark_manifest.json").write_text(
            json.dumps(refusal, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return EXIT_CONFOUNDED, refusal

    if not parity["publication_safe"]:
        provenance_tag = "confounded-historical"
    elif dry_run:
        provenance_tag = "matched-preflight-only"
    else:
        provenance_tag = "matched-live-gpu"

    planned_commands = build_arm_commands(
        preset_cfg,
        seeds=eff_seeds,
        num_envs=eff_num_envs,
        max_iterations=eff_max_iters,
        experiment_name=experiment_name,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_parity.json").write_text(
        json.dumps(parity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "config_parity.md").write_text(render_markdown(parity), encoding="utf-8")

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "PREFLIGHT_VERIFIED" if dry_run else "PENDING_LIVE_EXECUTION",
        "preset": preset_cfg["name"],
        "task": preset_cfg["task"],
        "dr_profile": parity["dr_profile"],
        "provenance_tag": provenance_tag,
        "publication_safe": parity["publication_safe"],
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "parameters": {
            "seeds": eff_seeds,
            "num_envs": eff_num_envs,
            "max_iterations": eff_max_iters,
            "experiment_name": experiment_name,
        },
        "environment": env_meta,
        "config_digests": parity["digests"],
        "ivf_contract": parity["ivf_contract"],
        "planned_commands": planned_commands,
    }

    if dry_run:
        (out_dir / "benchmark_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return EXIT_PASS, manifest

    # 2. Live execution requires ISAACLAB_PATH and ISAACLAB_PYTHON
    isaaclab_path_str = os.environ.get("ISAACLAB_PATH")
    isaaclab_python_str = os.environ.get("ISAACLAB_PYTHON")
    if not isaaclab_path_str or not isaaclab_python_str:
        manifest["status"] = "BLOCKED_SIMULATOR_UNAVAILABLE"
        manifest["blocker"] = (
            "Live execution requires ISAACLAB_PATH and ISAACLAB_PYTHON pointing to an Isaac Lab 3.0 "
            "checkout and Python interpreter with PhysX + Newton/MuJoCo-Warp on a compatible NVIDIA GPU."
        )
        (out_dir / "benchmark_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return EXIT_UNAVAILABLE, manifest

    isaaclab_path = Path(isaaclab_path_str).resolve()
    isaaclab_python = Path(isaaclab_python_str)
    if not isaaclab_path.is_dir() or not isaaclab_python.is_file():
        manifest["status"] = "BLOCKED_SIMULATOR_UNAVAILABLE"
        manifest["blocker"] = (
            f"Configured ISAACLAB_PATH ({isaaclab_path}) or "
            f"ISAACLAB_PYTHON ({isaaclab_python}) does not exist."
        )
        (out_dir / "benchmark_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return EXIT_UNAVAILABLE, manifest

    # 3. Execute live arms sequentially & verify post-run dumped configs
    live_commands = build_arm_commands(
        preset_cfg,
        seeds=eff_seeds,
        num_envs=eff_num_envs,
        max_iterations=eff_max_iters,
        experiment_name=experiment_name,
        isaaclab_python=str(isaaclab_python),
    )
    logs_dir = out_dir / "logs"
    post_params_dir = out_dir / "params"
    logs_dir.mkdir(parents=True, exist_ok=True)
    post_params_dir.mkdir(parents=True, exist_ok=True)

    run_env = os.environ.copy()
    run_env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    run_env["PYTHONUNBUFFERED"] = "1"

    manifest_rows: list[dict[str, Any]] = []
    for entry in live_commands:
        log_file = logs_dir / f"train_{entry['run_name']}.log"
        t0 = time.perf_counter()
        with log_file.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(
                entry["command"], cwd=str(isaaclab_path), env=run_env, stdout=lf, stderr=subprocess.STDOUT
            )
        wall_s = time.perf_counter() - t0
        exp_root = isaaclab_path / "logs" / "rsl_rl" / experiment_name
        matches = sorted(
            exp_root.glob(f"*_{entry['run_name']}"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        run_log_dir = matches[0] if matches else None
        sanitized_log_dir = (
            str(run_log_dir).replace(str(isaaclab_path), "$ISAACLAB_PATH") if run_log_dir else ""
        )
        manifest_rows.append(
            {
                "backend": entry["backend"],
                "seed": entry["seed"],
                "run_name": entry["run_name"],
                "exit_code": proc.returncode,
                "total_wall_s": f"{wall_s:.6f}",
                "log_dir": sanitized_log_dir,
            }
        )
        if entry["seed"] == eff_seeds[0] and run_log_dir is not None:
            _sanitize_yaml_paths(
                run_log_dir / "params" / "env.yaml",
                post_params_dir / f"env_{entry['backend']}.yaml",
                isaaclab_path,
            )
            _sanitize_yaml_paths(
                run_log_dir / "params" / "agent.yaml",
                post_params_dir / f"agent_{entry['backend']}.yaml",
                isaaclab_path,
            )

    csv_path = out_dir / "manifest_live.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["backend", "seed", "run_name", "exit_code", "total_wall_s", "log_dir"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Post-run fail-closed config-parity re-verification on actual dumped YAMLs
    post_parity = validate_config_pair(
        post_params_dir, manifest_path=csv_path, preset_name=preset_cfg["name"]
    )
    manifest["post_run_config_parity"] = {
        "publication_safe": post_parity["publication_safe"],
        "dr_profile": post_parity["dr_profile"],
        "digests": post_parity["digests"],
        "ivf_contract": post_parity["ivf_contract"],
    }
    manifest["status"] = "COMPLETED_VERIFIED" if post_parity["publication_safe"] else "POST_RUN_PARITY_FAILED"
    (out_dir / "benchmark_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not post_parity["publication_safe"] and not allow_confounded_historical:
        return EXIT_CONFOUNDED, manifest
    return EXIT_PASS, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=["matched_without_dr", "matched_with_dr", "historical_stock"],
        default="matched_without_dr",
    )
    parser.add_argument("--preset-file", type=Path, default=None)
    parser.add_argument("--params-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=BENCH_DIR / "results" / "preflight")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--dry-run", "--preflight-only", dest="dry_run", action="store_true")
    parser.add_argument("--allow-confounded-historical", action="store_true")
    parser.add_argument("--hardware-label", type=str, default="unspecified-cpu-preflight")
    args = parser.parse_args(argv)

    code, manifest = run_benchmark(
        preset=args.preset,
        preset_file=args.preset_file,
        params_dir=args.params_dir,
        out_dir=args.out_dir,
        seeds=args.seeds,
        num_envs=args.num_envs,
        max_iterations=args.max_iterations,
        dry_run=args.dry_run,
        allow_confounded_historical=args.allow_confounded_historical,
        hardware_label=args.hardware_label,
    )
    print(
        f"[BENCHMARK] status={manifest['status']} preset={manifest['preset']} "
        f"provenance={manifest['provenance_tag']} publication_safe={manifest['publication_safe']}"
    )
    if code != 0 and "blocker" in manifest:
        print(f"[BENCHMARK] blocker: {manifest['blocker']}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
