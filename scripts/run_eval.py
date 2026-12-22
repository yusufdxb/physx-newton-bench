#!/usr/bin/env python3
"""Run configs/eval_protocol.yaml over the final checkpoints of a finished sweep.

    ISAACLAB_PATH=... ISAACLAB_PYTHON=... uv run python scripts/run_eval.py \\
        --sweep results/matched_run --out-dir results/eval_run [--yield-command CMD]

One process per (evaluation engine, training engine) pair. Cells already written are not
computed again. Refuses to start beside another GPU compute process, except ones named
with --allow-gpu-process. Exit codes as for run_benchmark.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import harness
from config_validator import BACKENDS, BENCH_DIR, load_yaml

PROTOCOL = BENCH_DIR / "configs" / "eval_protocol.yaml"


def checkpoints(sweep: Path, isaaclab: Path, name: str) -> dict[str, list[dict]]:
    manifest = sweep / "training" / "manifest.csv"
    with (manifest if manifest.is_file() else sweep / "manifest.csv").open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["exit_code"] == "0"]
    out: dict[str, list[dict]] = {b: [] for b in BACKENDS}
    for row in rows:
        path = Path(row["log_dir"].replace("$ISAACLAB_PATH", str(isaaclab))) / name
        if not path.is_file():
            raise FileNotFoundError(path)
        out[row["backend"]].append({"seed": int(row["seed"]), "path": str(path)})
    return {b: sorted(v, key=lambda c: c["seed"]) for b, v in out.items()}


def foreign_gpu_processes(allowed: list[str]) -> list[str]:
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=30, check=True,
    )  # fmt: skip
    lines = [line for line in out.stdout.splitlines() if line.strip()]
    return [line for line in lines if not any(name in line for name in allowed)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--yield-command")
    parser.add_argument("--allow-gpu-process", action="append", default=[])
    args = parser.parse_args(argv)
    harness.handle_stop_signals()
    protocol = load_yaml(PROTOCOL)
    isaaclab = Path(os.environ["ISAACLAB_PATH"]).resolve()
    python = os.environ["ISAACLAB_PYTHON"]
    out = args.out_dir.resolve()
    (out / "cells").mkdir(parents=True, exist_ok=True)
    policies = checkpoints(args.sweep.resolve(), isaaclab, protocol["checkpoint"])
    env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONUNBUFFERED": "1"}
    time_file = out / "gpu_seconds.json"
    spent = json.loads(time_file.read_text()) if time_file.is_file() else []
    budget = protocol["budget_gpu_minutes"] * 60
    try:
        for train in BACKENDS:
            for evaluate in BACKENDS:
                todo = [
                    c for c in policies[train]
                    if not (out / "cells" / f"{train}_s{c['seed']}_on_{evaluate}.json").is_file()
                ]  # fmt: skip
                if not todo:
                    continue
                if harness.yield_requested(args.yield_command):
                    harness.say("[EVAL] yielded; run the same command to continue")
                    return harness.EXIT_YIELDED
                if others := foreign_gpu_processes(args.allow_gpu_process):
                    harness.say(f"[EVAL] other GPU compute processes, not starting: {others}")
                    return 3
                if (left := budget - sum(spent)) <= 0:
                    harness.say("[EVAL] GPU time budget used up")
                    return 1
                job = f"{train}_on_{evaluate}"
                listing = out / f"{job}.checkpoints.json"
                listing.write_text(json.dumps(todo), encoding="utf-8")
                command = [
                    python, str(BENCH_DIR / "scripts" / "evaluate_sweep.py"),
                    "--task", protocol["task"], "--headless", "--device", "cuda:0",
                    "--eval-backend", evaluate, "--train-backend", train,
                    "--checkpoints", str(listing), "--out-dir", str(out / "cells"),
                    "--num-envs", str(protocol["num_envs"]), "--seed", str(protocol["seed"]),
                    f"presets={evaluate}", f"hydra.run.dir={out / 'hydra' / job}",
                ]  # fmt: skip
                started = time.monotonic()
                code, reason, _ = harness.run_group(
                    command, log=out / f"{job}.log", cwd=out, env=env,
                    timeout=min(900.0, left), yield_command=args.yield_command,
                )  # fmt: skip
                spent.append(round(time.monotonic() - started, 1))
                time_file.write_text(json.dumps(spent), encoding="utf-8")
                harness.say(f"[EVAL] {job}: {reason} exit={code} after {spent[-1]} s")
                if reason in ("yield", "signal"):
                    return harness.EXIT_YIELDED
                if code != 0:
                    return 1
    except harness.Stopped:
        return harness.EXIT_YIELDED
    except harness.GpuStillHeld:
        return harness.EXIT_GPU_HELD
    harness.say(f"[EVAL] all cells written; {sum(spent) / 60:.1f} GPU minutes of process time")
    return 0


if __name__ == "__main__":
    sys.exit(main())
