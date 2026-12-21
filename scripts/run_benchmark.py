#!/usr/bin/env python3
"""Run the matched PhysX vs Newton training benchmark, refusing unmatched configs.

    ISAACLAB_PATH=... ISAACLAB_PYTHON=... python scripts/run_benchmark.py --out-dir results/matched_run

1. Resolve the configs every run would use, from the installed Isaac Lab (CPU only).
2. Gate each seed's PhysX/Newton pair. Any failure stops here: nothing is trained.
3. Train the runs one at a time, alternating which backend goes first.
4. Gate the configs each finished pair actually dumped. A failure stops the sweep.
5. Parse the TensorBoard logs and write summary.json and summary.md (analyze_matched.py).

--resolve-only stops after step 2 and needs no GPU. --plan prints the commands only.
There is no option to run unmatched configs. Exit codes: 0 done, 1 a run failed or
timed out, 2 configs not matched, 3 environment not usable.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import analyze_matched
from config_validator import BACKENDS, BENCH_DIR, DEFAULT_PRESET, load_yaml, validate_dir

EXIT_OK, EXIT_RUN_FAILED, EXIT_UNMATCHED, EXIT_ENVIRONMENT = 0, 1, 2, 3
VERSION_PROBE = (
    "import importlib.metadata as m, json; print(json.dumps({p: m.version(p) for p in "
    "('isaaclab','isaaclab_physx','isaaclab_newton','newton','warp-lang','mujoco-warp','rsl-rl-lib','torch')}))"
)


def schedule(seeds: list[int]) -> list[tuple[str, int]]:
    """(backend, seed) in run order. Alternating the leader spreads drift over both arms."""
    return [(b, s) for i, s in enumerate(seeds) for b in (BACKENDS if i % 2 == 0 else BACKENDS[::-1])]


def common_args(preset: dict, backend: str, seed: int, args: argparse.Namespace) -> list[str]:
    return [
        "--task", preset["task"],
        "--num_envs", str(args.num_envs or preset["num_envs"]),
        "--seed", str(seed),
        "--max_iterations", str(args.max_iterations or preset["max_iterations"]),
        "--experiment_name", args.experiment_name,
        "--run_name", f"{backend}_s{seed}",
    ]  # fmt: skip


def train_command(python: str, preset: dict, backend: str, seed: int, args: argparse.Namespace) -> list[str]:
    return [
        python, "scripts/reinforcement_learning/rsl_rl/train.py",
        *common_args(preset, backend, seed, args),
        "--headless", "--logger", "tensorboard",
        *preset["overrides"][backend],
    ]  # fmt: skip


def gate(params_dir: Path, preset: dict, seed: int, args: argparse.Namespace) -> dict:
    return validate_dir(
        params_dir, preset, seed=seed, num_envs=args.num_envs, max_iterations=args.max_iterations
    )


def copy_params(src: Path, dst: Path, backend: str, isaaclab: Path) -> None:
    """Copy one backend's env.yaml and agent.yaml, replacing the local Isaac Lab path."""
    dst.mkdir(parents=True, exist_ok=True)
    for kind in ("env", "agent"):
        text = (src / f"{kind}.yaml").read_text(encoding="utf-8")
        (dst / f"{kind}_{backend}.yaml").write_text(
            text.replace(str(isaaclab), "$ISAACLAB_PATH"), encoding="utf-8"
        )


def other_gpu_processes() -> list[str]:
    if shutil.which("nvidia-smi") is None:
        return []
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=30,
    )  # fmt: skip
    return [line for line in out.stdout.splitlines() if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def git_commit(repo: Path) -> str:
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def resolve_and_gate(python: str, preset: dict, args: argparse.Namespace, out: Path, isaaclab: Path) -> bool:
    results = []
    for seed in args.seeds:
        params = out / "resolved" / f"s{seed}"
        for backend in BACKENDS:
            raw = out / "resolved" / f"raw_{backend}_s{seed}"
            command = [
                python, str(BENCH_DIR / "scripts" / "resolve_configs.py"),
                *common_args(preset, backend, seed, args),
                "--out", str(raw), *preset["overrides"][backend],
            ]  # fmt: skip
            proc = subprocess.run(command, cwd=out, capture_output=True, text=True, timeout=600)
            if proc.returncode != 0:
                print(proc.stdout[-2000:], proc.stderr[-2000:], sep="\n", file=sys.stderr)
                raise RuntimeError(f"config resolution failed for {backend} seed {seed}")
            copy_params(raw, params, backend, isaaclab)
            shutil.rmtree(raw)
        results.append(gate(params, preset, seed, args))
    for result in results:
        if result["seed_normalized_sha256"] != results[0]["seed_normalized_sha256"]:
            result["matched"] = False
            result["problems"].append(f"config differs from seed {results[0]['seed']}")
    write_json(out / "parity_before_launch.json", results)
    for result in results:
        for problem in result["problems"]:
            print(f"[PARITY] seed {result['seed']}: {problem}", file=sys.stderr)
    return all(r["matched"] for r in results)


def run(args: argparse.Namespace) -> int:
    preset = load_yaml(args.preset)
    args.seeds = args.seeds if args.seeds is not None else preset["seeds"]
    args.experiment_name = f"pnb_{preset['name']}_{time.strftime('%Y%m%dT%H%M%S')}"

    if args.plan:
        for backend, seed in schedule(args.seeds):
            print(" ".join(train_command("$ISAACLAB_PYTHON", preset, backend, seed, args)))
        return EXIT_OK

    isaaclab = Path(os.environ.get("ISAACLAB_PATH", "")).resolve()
    python = os.environ.get("ISAACLAB_PYTHON", "")
    if not os.environ.get("ISAACLAB_PATH") or not isaaclab.is_dir() or not Path(python).is_file():
        print("Set ISAACLAB_PATH and ISAACLAB_PYTHON.", file=sys.stderr)
        return EXIT_ENVIRONMENT
    out = args.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        print(f"{out} is not empty; results from two sweeps must not mix.", file=sys.stderr)
        return EXIT_ENVIRONMENT
    if not args.resolve_only and (busy := other_gpu_processes()):
        print(f"GPU already has compute processes, not timing on it: {busy}", file=sys.stderr)
        return EXIT_ENVIRONMENT
    out.mkdir(parents=True, exist_ok=True)

    if not resolve_and_gate(python, preset, args, out, isaaclab):
        print("[BENCHMARK] refused: configs are not matched. Nothing was trained.", file=sys.stderr)
        return EXIT_UNMATCHED
    if args.resolve_only:
        print(f"[BENCHMARK] configs matched for seeds {args.seeds}")
        return EXIT_OK

    versions = subprocess.run([python, "-c", VERSION_PROBE], capture_output=True, text=True, timeout=120)
    write_json(
        out / "run_record.json",
        {
            "preset": preset["name"],
            "seeds": args.seeds,
            "num_envs": args.num_envs or preset["num_envs"],
            "max_iterations": args.max_iterations or preset["max_iterations"],
            "bench_commit": git_commit(BENCH_DIR),
            "isaaclab_commit": git_commit(isaaclab),
            "versions": json.loads(versions.stdout) if versions.returncode == 0 else "unavailable",
            "hardware": args.hardware_label,
        },
    )
    env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONUNBUFFERED": "1"}
    (out / "logs").mkdir()
    rows: list[dict] = []
    fields = ["backend", "seed", "run_name", "exit_code", "total_wall_s", "log_dir"]
    done: set[tuple[str, int]] = set()
    before = json.loads((out / "parity_before_launch.json").read_text(encoding="utf-8"))
    planned = {r["seed"]: r["seed_normalized_sha256"] for r in before}
    for backend, seed in schedule(args.seeds):
        name = f"{backend}_s{seed}"
        started = time.perf_counter()
        with (out / "logs" / f"{name}.log").open("w", encoding="utf-8") as log:
            try:
                code = subprocess.run(
                    train_command(python, preset, backend, seed, args),
                    cwd=isaaclab, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=args.run_timeout,
                ).returncode  # fmt: skip
            except subprocess.TimeoutExpired:
                code = -1
        wall = time.perf_counter() - started
        found = sorted((isaaclab / "logs" / "rsl_rl" / args.experiment_name).glob(f"*_{name}"))
        log_dir = str(found[-1]).replace(str(isaaclab), "$ISAACLAB_PATH") if found else ""
        rows.append(dict(zip(fields, [backend, seed, name, code, f"{wall:.3f}", log_dir], strict=True)))
        with (out / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        if code != 0 or not found:
            print(f"[BENCHMARK] stop: {name} exit={code} log_dir={log_dir!r}", file=sys.stderr)
            return EXIT_RUN_FAILED
        copy_params(found[-1] / "params", out / "params" / f"s{seed}", backend, isaaclab)
        done.add((backend, seed))
        if all((b, seed) in done for b in BACKENDS):
            result = gate(out / "params" / f"s{seed}", preset, seed, args)
            if result["seed_normalized_sha256"] != planned[seed]:
                result["matched"] = False
                result["problems"].append("dumped config differs from the one resolved before launch")
            write_json(out / "params" / f"s{seed}" / "parity.json", result)
            if not result["matched"]:
                print(f"[BENCHMARK] stop: seed {seed} ran unmatched: {result['problems']}", file=sys.stderr)
                return EXIT_UNMATCHED

    parse = [python, str(BENCH_DIR / "scripts" / "parse_events.py"), str(out / "manifest.csv")]
    subprocess.run(
        [*parse, str(out / "results.csv")],
        env={**env, "ISAACLAB_PATH": str(isaaclab)}, check=True, timeout=600,
    )  # fmt: skip
    return analyze_matched.main(["--run-dir", str(out), "--preset", str(args.preset)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    parser.add_argument("--out-dir", type=Path, default=BENCH_DIR / "results" / "matched_run")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--run-timeout", type=float, default=1800.0, help="seconds per training run")
    parser.add_argument("--hardware-label", default="single consumer NVIDIA GPU")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--resolve-only", action="store_true")
    try:
        return run(parser.parse_args(argv))
    except RuntimeError as error:
        print(f"[BENCHMARK] {error}", file=sys.stderr)
        return EXIT_ENVIRONMENT


if __name__ == "__main__":
    raise SystemExit(main())
