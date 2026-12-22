#!/usr/bin/env python3
"""Run the matched PhysX vs Newton training benchmark, refusing unmatched configs.

    ISAACLAB_PATH=... ISAACLAB_PYTHON=... python scripts/run_benchmark.py --out-dir results/matched_run

1. Resolve the configs every run would use, from the installed Isaac Lab (CPU only).
2. Gate each seed's PhysX/Newton pair. Any failure stops here: nothing is trained.
3. Train the runs one at a time, alternating which backend goes first.
4. Gate the configs each finished pair actually dumped. A failure stops the sweep.
5. Parse the TensorBoard logs and write summary.json and summary.md (analyze_matched.py).

Running the same command on the same --out-dir continues a stopped sweep. Every launch is
written to attempts.jsonl before it starts. A run counts as finished only if it exited 0,
logged every iteration and dumped the config that was planned; unfinished runs are
repeated, and every attempt is listed in the summary. A finished run is never repeated:
if the manifest or its files no longer agree with the attempt log, or the commit, code,
preset, Isaac Lab or package versions changed, the sweep is not resumed.

--yield-command CMD is polled during runs; exit 0 means yield, exit 1 means go on. On a
yield, SIGINT, SIGTERM or SIGHUP the current run's processes are stopped and the harness
exits 4, ready to resume, after checking that the GPU was released
(exit 5 if it cannot). Machine load is recorded
for every run (machine_load.py); --require-idle only keeps runs within its limits.

--resolve-only stops after step 2 and needs no GPU. --plan prints the commands only.
There is no option to run unmatched configs. Exit codes: 0 done, 1 a run failed or
timed out, 2 configs not matched, 3 environment not usable or resume refused,
4 yielded, signalled or waiting for an idle machine, 5 GPU may still be held.
"""

from __future__ import annotations

import argparse
import csv
import errno
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import analyze_matched
import machine_load
from config_validator import BACKENDS, BENCH_DIR, DEFAULT_PRESET, load_yaml, run_matches, validate_dir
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
from machine_load import violations

EXIT_OK, EXIT_RUN_FAILED, EXIT_UNMATCHED, EXIT_ENVIRONMENT = 0, 1, 2, 3
FIELDS = ["backend", "seed", "run_name", "exit_code", "total_wall_s", "log_dir"]
IDLE_PRECHECK_SAMPLES = 6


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
        atomic_write(dst / f"{kind}_{backend}.yaml", text.replace(str(isaaclab), "$ISAACLAB_PATH"))


def other_gpu_processes() -> list[str]:
    if shutil.which("nvidia-smi") is None:
        return []
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=30,
    )  # fmt: skip
    return [line for line in out.stdout.splitlines() if line.strip()]


def write_json(path: Path, value: object) -> None:
    atomic_write(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def resolve_and_gate(python: str, preset: dict, args: argparse.Namespace, out: Path, isaaclab: Path) -> bool:
    results = []
    for seed in args.seeds:
        check_stop()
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


def load_before_launch() -> dict:
    """Load of the whole machine before a run; nothing belongs to us yet."""
    sampler = machine_load.Sampler(pgid=-1)
    for _ in range(IDLE_PRECHECK_SAMPLES):
        check_stop()
        time.sleep(machine_load.SAMPLE_S)
        sampler.sample()
    return machine_load.summarize(sampler.samples)


def logged_rewards(python: str, log_dir: str, env: dict, scratch: Path) -> dict[int, float]:
    """{iteration: mean reward} of one run, read with parse_events.py."""
    manifest, result = scratch / "one_manifest.csv", scratch / "one_results.csv"
    write_manifest(manifest, [dict(zip(FIELDS, ["physx", 0, "one", 0, 0, log_dir], strict=True))])
    result.unlink(missing_ok=True)
    subprocess.run(
        [python, str(BENCH_DIR / "scripts" / "parse_events.py"), str(manifest), str(result)],
        env=env, capture_output=True, timeout=600,
    )  # fmt: skip
    rewards = {}
    if result.exists():
        with result.open(encoding="utf-8") as handle:
            rewards = {int(r["iteration"]): float(r["mean_reward"]) for r in csv.DictReader(handle)}
    manifest.unlink(missing_ok=True)
    result.unlink(missing_ok=True)
    return rewards


def write_manifest(path: Path, rows: list[dict]) -> None:
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, text.getvalue())


def read_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if any(set(row) != set(FIELDS) or None in row.values() for row in rows):
        raise ResumeRefused(f"{path} is damaged")
    return rows


def finished_runs(
    python: str, out: Path, record: dict, planned: dict, env: dict, isaaclab: Path, attempts: AttemptLog
) -> list[dict]:
    """The manifest rows of finished runs, checked against the attempt log.

    A row the manifest lacks (a crash between the two writes, or an edit) is restored from
    the log, so the run is kept, not repeated.
    """

    def refuse(run_name: str, why: str) -> None:
        raise ResumeRefused(f"{run_name}: {why}. A finished run is not repeated; start a new directory.")

    rows = read_manifest(out / "manifest.csv")
    finished = attempts.finished()
    names = [row["run_name"] for row in rows]
    for run_name in sorted(set(names) - set(finished)):
        refuse(run_name, "the manifest and the attempt log disagree")
    for run_name, attempt in finished.items():
        if run_name not in names:
            print(f"[BENCHMARK] restoring the manifest row of {run_name} from the attempt log")
            rows.append({key: str(attempt["row"][key]) for key in FIELDS})
    rows.sort(key=lambda row: finished[row["run_name"]]["attempt"])
    names = [row["run_name"] for row in rows]
    if len(names) != len(set(names)):
        refuse("manifest", "a run is listed twice")
    experiment = f"$ISAACLAB_PATH/logs/rsl_rl/{record['experiment_name']}/"
    for row in rows:
        run_name, attempt = row["run_name"], finished[row["run_name"]]
        backend, seed = run_name.rsplit("_s", 1)
        if any(row[key] != str(attempt["row"][key]) for key in FIELDS):
            refuse(run_name, "the manifest row differs from the attempt log")
        if not row["log_dir"].startswith(experiment) or not row["log_dir"].endswith(f"_{run_name}"):
            refuse(run_name, "its log directory is not one of this sweep's")
        load = out / "load" / f"{run_name}.json"
        if not load.is_file() or file_digest(load) != attempt["load_sha256"]:
            refuse(run_name, "its load record is missing or changed")
        log_dir = Path(row["log_dir"].replace("$ISAACLAB_PATH", str(isaaclab)))
        if not run_matches(
            log_dir / "params", backend, seed=int(seed), num_envs=record["num_envs"],
            max_iterations=record["max_iterations"], planned_hash=planned[int(seed)][backend],
        ):  # fmt: skip
            refuse(run_name, "its dumped config is missing or changed")
        if len(logged_rewards(python, row["log_dir"], env, out)) != record["max_iterations"]:
            refuse(run_name, "its log no longer holds every iteration")
        copy_params(log_dir / "params", out / "params" / f"s{seed}", backend, isaaclab)
    return rows


def planned_hashes(out: Path) -> dict[int, dict]:
    try:
        before = json.loads((out / "parity_before_launch.json").read_text(encoding="utf-8"))
        return {r["seed"]: r["seed_normalized_sha256"] for r in before}
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ResumeRefused(f"parity_before_launch.json is damaged: {error}") from error


def gate_pair(out: Path, preset: dict, seed: int, planned: dict, args: argparse.Namespace) -> bool:
    result = gate(out / "params" / f"s{seed}", preset, seed, args)
    if result["seed_normalized_sha256"] != planned[seed]:
        result["matched"] = False
        result["problems"].append("dumped config differs from the one resolved before launch")
    write_json(out / "params" / f"s{seed}" / "parity.json", result)
    if not result["matched"]:
        say(f"[BENCHMARK] stop: seed {seed} ran unmatched: {result['problems']}")
    return result["matched"]


def run(args: argparse.Namespace) -> int:
    preset = load_yaml(args.preset)
    args.seeds = args.seeds if args.seeds is not None else preset["seeds"]
    args.experiment_name = f"{args.experiment_prefix}_{preset['name']}_{time.strftime('%Y%m%dT%H%M%S')}"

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
    if args.resolve_only and out.exists() and any(out.iterdir()):
        print(f"{out} is not empty.", file=sys.stderr)
        return EXIT_ENVIRONMENT
    identity = fingerprint(
        python, isaaclab, args.preset,
        preset=preset["name"], seeds=args.seeds, hardware=args.hardware_label,
        num_envs=args.num_envs or preset["num_envs"],
        max_iterations=args.max_iterations or preset["max_iterations"],
    )  # fmt: skip
    record, resumed = open_record(out, identity, experiment_name=args.experiment_name)
    args.experiment_name = record["experiment_name"]

    previous = planned_hashes(out) if resumed and (out / "parity_before_launch.json").is_file() else None
    shutil.rmtree(out / "resolved", ignore_errors=True)
    if not resolve_and_gate(python, preset, args, out, isaaclab):
        say("[BENCHMARK] refused: configs are not matched. Nothing was trained.")
        return EXIT_UNMATCHED
    if args.resolve_only:
        print(f"[BENCHMARK] configs matched for seeds {args.seeds}")
        return EXIT_OK
    planned = planned_hashes(out)
    if previous is not None and planned != previous:
        raise ResumeRefused("the configs resolved now differ from the ones this sweep started with")

    env = {
        **os.environ,
        "OMNI_KIT_ACCEPT_EULA": "YES",
        "PYTHONUNBUFFERED": "1",
        "ISAACLAB_PATH": str(isaaclab),
    }
    for sub in ("logs", "load"):
        (out / sub).mkdir(exist_ok=True)
    attempts = AttemptLog(out)
    rows = finished_runs(python, out, record, planned, env, isaaclab, attempts)
    write_manifest(out / "manifest.csv", rows)
    done = {(r["backend"], int(r["seed"])) for r in rows}
    todo = [run_id for run_id in schedule(args.seeds) if run_id not in done]
    if resumed:
        print(f"[BENCHMARK] resuming: {len(done)} runs finished, {len(todo)} to run")
    for seed in args.seeds:
        if all((b, seed) in done for b in BACKENDS) and not gate_pair(out, preset, seed, planned, args):
            return EXIT_UNMATCHED
    if todo and (busy := other_gpu_processes()):
        say(f"GPU already has compute processes, not starting: {busy}")
        return EXIT_ENVIRONMENT

    for backend, seed in todo:
        name = f"{backend}_s{seed}"
        check_stop()
        if shortage := disk_shortage(out, isaaclab / "logs", minimum=args.min_free_gib):
            say(f"[BENCHMARK] stop before {name}: {shortage}; free space and run again")
            return EXIT_YIELDED
        if yield_requested(args.yield_command):
            print(f"[BENCHMARK] yielded before {name}; run the same command to resume")
            return EXIT_YIELDED
        if args.require_idle and (found := violations(load_before_launch())):
            print(f"[BENCHMARK] machine busy before {name}: {found}; run again to resume")
            return EXIT_YIELDED
        experiment = isaaclab / "logs" / "rsl_rl" / args.experiment_name
        earlier = set(experiment.glob(f"*_{name}"))
        number = attempts.start(name, experiment=args.experiment_name)
        started = time.perf_counter()
        try:
            code, reason, load = run_group(
                train_command(python, preset, backend, seed, args),
                log=out / "logs" / f"{name}.a{number}.log", cwd=isaaclab, env=env,
                timeout=args.run_timeout, yield_command=args.yield_command,
            )  # fmt: skip
        except Exception as error:
            attempts.end(number, f"stopped: {type(error).__name__}: {error}")
            raise
        wall = time.perf_counter() - started
        found = sorted(set(experiment.glob(f"*_{name}")) - earlier)
        log_dir = str(found[-1]).replace(str(isaaclab), "$ISAACLAB_PATH") if found else ""
        if reason in ("yield", "signal"):
            attempts.end(number, f"stopped: {reason}", log_dir=log_dir)
            print(f"[BENCHMARK] stopped during {name} ({reason}); that run will be repeated on resume")
            return EXIT_YIELDED
        rewards = logged_rewards(python, log_dir, env, out) if found else {}
        iterations = record["max_iterations"]
        complete = (
            code == 0
            and found
            and len(rewards) == iterations
            and run_matches(
                found[-1] / "params", backend, seed=seed, num_envs=record["num_envs"],
                max_iterations=iterations, planned_hash=planned[seed][backend],
            )
        )  # fmt: skip
        result = {"log_dir": log_dir, "exit_code": code, "iterations": len(rewards)}
        if len(rewards) == iterations:
            result["final_reward"] = rewards[max(rewards)]
        if not complete:
            if code != 0 or not found:
                outcome, exit_status = f"failed: {reason}", EXIT_RUN_FAILED
            elif len(rewards) != iterations:
                outcome, exit_status = "incomplete log", EXIT_RUN_FAILED
            else:
                outcome, exit_status = "unplanned config", EXIT_UNMATCHED
            attempts.end(number, outcome, **result)
            say(f"[BENCHMARK] stop: {name} {outcome} exit={code} log_dir={log_dir!r}")
            return exit_status
        if args.require_idle and (problems := violations(load)):
            attempts.end(number, "discarded: machine busy", load_violations=problems, **result)
            print(f"[BENCHMARK] {name} ran on a busy machine ({problems}); not kept, run again")
            return EXIT_YIELDED
        sync_tree(found[-1])  # the simulator's files must survive whatever the log says
        write_json(out / "load" / f"{name}.json", load)
        row = dict(zip(FIELDS, [backend, seed, name, code, f"{wall:.3f}", log_dir], strict=True))
        attempts.end(
            number, "finished", row=row,
            load_sha256=file_digest(out / "load" / f"{name}.json"), **result,
        )  # fmt: skip
        rows.append(row)
        write_manifest(out / "manifest.csv", rows)
        copy_params(found[-1] / "params", out / "params" / f"s{seed}", backend, isaaclab)
        done.add((backend, seed))
        if all((b, seed) in done for b in BACKENDS) and not gate_pair(out, preset, seed, planned, args):
            return EXIT_UNMATCHED

    parse = [python, str(BENCH_DIR / "scripts" / "parse_events.py"), str(out / "manifest.csv")]
    subprocess.run([*parse, str(out / "results.csv")], env=env, check=True, timeout=600)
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
    parser.add_argument("--experiment-prefix", default="pnb", help="names the Isaac Lab log directory")
    parser.add_argument("--min-free-gib", type=float, default=0.0, help="can only raise the minimum")
    parser.add_argument("--yield-command", help="shell command; exit 0 means stop now and free the GPU")
    parser.add_argument("--require-idle", action="store_true", help="only keep runs within the idle limits")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--resolve-only", action="store_true")
    handle_stop_signals()
    try:
        return run(parser.parse_args(argv))
    except Stopped as error:
        say(f"[BENCHMARK] {error}; nothing of this sweep is left running")
        return EXIT_YIELDED
    except GpuStillHeld as error:
        say(f"[BENCHMARK] GPU may still be held: {error}")
        return EXIT_GPU_HELD
    except (RuntimeError, ResumeRefused, YieldCommandFailed) as error:
        say(f"[BENCHMARK] {error}")
        return EXIT_ENVIRONMENT
    except OSError as error:
        if error.errno != errno.ENOSPC:
            raise
        say(f"[BENCHMARK] the disk is full: {error}; free space and run again")
        return EXIT_YIELDED


if __name__ == "__main__":
    raise SystemExit(main())
