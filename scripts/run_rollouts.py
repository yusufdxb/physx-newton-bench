#!/usr/bin/env python3
"""Record the open-loop rollouts of both engines and compare them (arm 2 of run_matched.sh).

One nominal and eight perturbed rollouts per engine, then divergence.py. Running the
same command again continues where it stopped. Every launch is written to attempts.jsonl.
Unfinished recordings are repeated; a finished one is never repeated, and if it no longer
agrees with the attempt log the sweep is not resumed.
Exit codes as for run_benchmark.py.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import sys
from pathlib import Path

import numpy as np

import divergence
from config_validator import (
    BACKENDS,
    BENCH_DIR,
    DEFAULT_PRESET,
    load_yaml,
    normalize,
    validate_rollout,
)
from harness import (
    EXIT_GPU_HELD,
    EXIT_YIELDED,
    AttemptLog,
    GpuStillHeld,
    ResumeRefused,
    Stopped,
    YieldCommandFailed,
    atomic_write,
    check_stop,
    disk_shortage,
    file_digest,
    fingerprint,
    handle_stop_signals,
    open_record,
    run_group,
    say,
    sync_tree,
    yield_requested,
)

PERTURBED = 8
PERTURB_RAD = 1e-4
TAPE = BENCH_DIR / "results" / "pillar1" / "tape.npz"


def tags() -> list[tuple[str, int]]:
    return [(backend, k) for backend in BACKENDS for k in range(PERTURBED + 1)]


def command(python: str, task: str, backend: str, k: int, out: Path, horizon: int) -> list[str]:
    return [
        python, str(BENCH_DIR / "scripts" / "record_dynamics.py"),
        "--task", task, "--headless",
        "--tag", f"{backend}_p{k}", "--outdir", str(out), "--tape", str(out / "tape.npz"),
        "--horizon", str(horizon),
        "--perturb-rad", str(PERTURB_RAD if k else 0), "--perturb-seed", str(k),
        f"presets={backend}",
    ]  # fmt: skip


def complete(out: Path, preset: dict, backend: str, tag: str, horizon: int) -> list[str]:
    """Why this recording does not count; empty if it does."""
    trajectory, env = out / f"traj_{tag}.npz", out / f"env_{tag}.yaml"
    if not trajectory.is_file() or not env.is_file():
        return ["no trajectory or no env config"]
    try:
        steps = len(np.load(trajectory)["joint_pos"])
    except Exception as error:  # a partially written archive can fail in several ways
        return [f"unreadable trajectory: {type(error).__name__}"]
    if steps != horizon:
        return [f"{steps} of {horizon} steps"]
    return validate_rollout(normalize(load_yaml(env)), preset, backend)


def run(args: argparse.Namespace) -> int:
    preset = load_yaml(args.preset)
    isaaclab = Path(os.environ.get("ISAACLAB_PATH", "")).resolve()
    python = os.environ.get("ISAACLAB_PYTHON", "")
    if not os.environ.get("ISAACLAB_PATH") or not isaaclab.is_dir() or not Path(python).is_file():
        print("Set ISAACLAB_PATH and ISAACLAB_PYTHON.", file=sys.stderr)
        return 3
    out = args.out_dir.resolve()
    horizon = len(np.load(TAPE)["tape"])
    identity = fingerprint(python, isaaclab, args.preset, tape_sha256=file_digest(TAPE))
    _, resumed = open_record(out, identity)
    if not (out / "tape.npz").is_file():
        atomic_write(out / "tape.npz", TAPE.read_bytes())
    elif file_digest(out / "tape.npz") != file_digest(TAPE):
        raise ResumeRefused("the action tape in the output directory was changed")
    (out / "load").mkdir(exist_ok=True)

    attempts = AttemptLog(out)
    finished = attempts.finished()
    env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES", "PYTHONUNBUFFERED": "1"}
    for backend, k in tags():
        tag = f"{backend}_p{k}"
        trajectory = out / f"traj_{tag}.npz"
        if tag in finished:
            unchanged = trajectory.is_file() and file_digest(trajectory) == finished[tag]["sha256"]
            if not unchanged or complete(out, preset, backend, tag, horizon):
                raise ResumeRefused(
                    f"{tag} finished earlier but its files are missing or changed; start a new directory"
                )
            continue
        for leftover in (trajectory, out / f"env_{tag}.yaml", out / f"model_{tag}.json"):
            leftover.unlink(missing_ok=True)
        check_stop()
        if shortage := disk_shortage(out):
            say(f"[ROLLOUT] stop before {tag}: {shortage}; free space and run again")
            return EXIT_YIELDED
        if yield_requested(args.yield_command):
            print(f"[ROLLOUT] yielded before {tag}; run the same command to resume")
            return EXIT_YIELDED
        number = attempts.start(tag)
        try:
            code, reason, load = run_group(
                command(python, preset["task"], backend, k, out, horizon),
                log=out / f"{tag}.a{number}.log", env=env,
                timeout=args.run_timeout, yield_command=args.yield_command,
            )  # fmt: skip
        except Exception as error:
            attempts.end(number, f"stopped: {type(error).__name__}: {error}")
            raise
        if reason in ("yield", "signal"):
            attempts.end(number, f"stopped: {reason}")
            print(f"[ROLLOUT] stopped during {tag} ({reason}); it will be recorded again")
            return EXIT_YIELDED
        if code != 0:
            attempts.end(number, f"failed: {reason}", exit_code=code)
            say(f"[ROLLOUT] stop: {tag} {reason} exit={code}")
            return 1
        if problems := complete(out, preset, backend, tag, horizon):
            attempts.end(number, "rejected", problems=problems)
            say(f"[ROLLOUT] stop: {tag}: {problems}")
            return 2 if (out / f"env_{tag}.yaml").is_file() and trajectory.is_file() else 1
        sync_tree(out)
        atomic_write(out / "load" / f"{tag}.json", json.dumps(load, sort_keys=True) + "\n")
        attempts.end(number, "finished", sha256=file_digest(trajectory))

    def files(backend: str) -> list[str]:
        return [str(out / f"traj_{backend}_p{k}.npz") for k in range(1, PERTURBED + 1)]

    return divergence.main(
        ["--a", str(out / "traj_physx_p0.npz"), "--b", str(out / "traj_newton_p0.npz"),
         "--perturbed-a", *files("physx"), "--perturbed-b", *files("newton"),
         "--out-json", str(args.result)]
    )  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True, help="where to write divergence.json")
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    parser.add_argument("--run-timeout", type=float, default=900.0, help="seconds per recording")
    parser.add_argument("--yield-command", help="shell command; exit 0 means stop now and free the GPU")
    handle_stop_signals()
    try:
        return run(parser.parse_args(argv))
    except Stopped as error:
        say(f"[ROLLOUT] {error}; no recorder is left running")
        return EXIT_YIELDED
    except GpuStillHeld as error:
        say(f"[ROLLOUT] GPU may still be held: {error}")
        return EXIT_GPU_HELD
    except (RuntimeError, ResumeRefused, YieldCommandFailed) as error:
        say(f"[ROLLOUT] {error}")
        return 3
    except OSError as error:
        if error.errno != errno.ENOSPC:
            raise
        say(f"[ROLLOUT] the disk is full: {error}; free space and run again")
        return EXIT_YIELDED


if __name__ == "__main__":
    raise SystemExit(main())
