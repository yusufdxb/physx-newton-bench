#!/usr/bin/env python3
"""Summarize a matched sweep written by run_benchmark.py.

Refuses (exit 2) unless every seed's dumped configs pass the parity gate again and are
the same, seed aside, as each other and as the configs resolved before launch, and
(exit 1) unless every run exited 0 and logged all its iterations. The first
WARMUP_ITERATIONS of each run are left out of throughput. Intervals are 95%
percentile bootstrap over seeds; with fewer than 3 seeds none is reported.

Throughput is reported only if every run stayed within the idle limits in
machine_load.py. Reward does not depend on that.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from config_validator import BACKENDS, DEFAULT_PRESET, load_yaml, validate_dir
from harness import AttemptLog, ResumeRefused, atomic_write
from machine_load import LIMITS, violations

WARMUP_ITERATIONS = 10
N_BOOT = 10_000
# Added before the full sweep, with two pairs from stopped sweeps already seen. The
# estimator was not changed. Numbers: scripts/power_check.py.
READING = (
    "Seeds label runs; in the few repeats of this configuration so far, Newton did not reproduce "
    "per seed (exploratory, not a property of the engine). Intervals include run-to-run "
    "variation. Differences under about 4 may be missed. All attempts are listed."
)
DETECTABLE_REWARD = 4.0  # what 10 runs per engine reliably detect, see scripts/power_check.py


def resolution(value: float, ci: list[float] | None, *, null: float, detectable: float | None = None) -> str:
    """What a result does and does not show. A null result is never read as equality."""
    if ci is None:
        return "Not resolved by this experiment: fewer than 3 seeds, so there is no interval."
    if ci[0] <= null <= ci[1]:
        return (
            f"Not resolved by this experiment: the 95% interval includes {null:g}. "
            "This does not show that the two engines are equivalent."
        )
    text = f"The 95% interval excludes {null:g} in this experiment."
    if detectable is not None and abs(value - null) < detectable:
        text += (
            f" The difference is below the about {detectable:g} that 10 runs per engine reliably "
            "detect, so read it with caution."
        )
    return text


class UnmatchedError(Exception):
    pass


def iqm(values: np.ndarray) -> float:
    ordered = np.sort(values)
    n = len(ordered)
    return float(ordered[int(np.floor(n * 0.25)) : int(np.ceil(n * 0.75))].mean())


def bootstrap(n: int, statistic) -> list[float] | None:
    """95% interval of statistic(seed_indices), resampling seeds."""
    if n < 3:
        return None
    rng = np.random.default_rng(0)
    reps = [statistic(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    return [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]


def require_one_config(planned: dict[int, dict], dumped: dict[int, dict]) -> None:
    """Refuse to pool seeds whose seed-normalized config hashes differ."""
    expected = planned.get(next(iter(dumped)))
    for seed, hashes in dumped.items():
        if expected is None or planned.get(seed) != expected or hashes != expected:
            raise UnmatchedError(f"seed {seed} does not share one config with the sweep, not pooling")


def summarize(run_dir: Path, preset: dict) -> dict:
    record = json.loads((run_dir / "run_record.json").read_text(encoding="utf-8"))
    seeds, iterations = record["seeds"], record["max_iterations"]
    before = json.loads((run_dir / "parity_before_launch.json").read_text(encoding="utf-8"))
    dumped = {}
    for seed in seeds:
        result = validate_dir(
            run_dir / "params" / f"s{seed}", preset, seed=seed,
            num_envs=record["num_envs"], max_iterations=iterations,
        )  # fmt: skip
        if not result["matched"]:
            raise UnmatchedError(f"seed {seed} is not matched: {result['problems']}")
        dumped[seed] = result["seed_normalized_sha256"]
    require_one_config({r["seed"]: r["seed_normalized_sha256"] for r in before}, dumped)

    attempts = AttemptLog(run_dir)
    finished = attempts.finished()
    with (run_dir / "manifest.csv").open(encoding="utf-8") as handle:
        listed = {r["run_name"]: r["log_dir"] for r in csv.DictReader(handle)}
    if listed != {name: a["row"]["log_dir"] for name, a in finished.items()}:
        raise RuntimeError("the manifest and the attempt log disagree")
    with (run_dir / "manifest.csv").open(encoding="utf-8") as handle:
        exits = {(r["backend"], int(r["seed"])): r["exit_code"] for r in csv.DictReader(handle)}
    rows: dict[tuple[str, int], list[dict]] = {}
    with (run_dir / "results.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.setdefault((row["backend"], int(row["seed"])), []).append(row)

    metrics: dict[str, dict[str, np.ndarray]] = {}
    for backend in BACKENDS:
        fps, reward = [], []
        for seed in seeds:
            run = sorted(rows.get((backend, seed), []), key=lambda r: int(r["iteration"]))
            if exits.get((backend, seed)) != "0" or len(run) != iterations:
                raise RuntimeError(f"{backend} seed {seed}: incomplete ({len(run)}/{iterations} iterations)")
            if iterations <= WARMUP_ITERATIONS:
                raise RuntimeError(f"needs more than {WARMUP_ITERATIONS} iterations")
            fps.append(np.mean([float(r["total_fps"]) for r in run[WARMUP_ITERATIONS:]]))
            reward.append(float(run[-1]["mean_reward"]))
        metrics[backend] = {"training_fps": np.array(fps), "final_reward": np.array(reward)}

    loads = {}
    for backend in BACKENDS:
        for seed in seeds:
            path = run_dir / "load" / f"{backend}_s{seed}.json"
            load = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
            loads[f"{backend}_s{seed}"] = {"violations": violations(load), "load": load}
    idle = not any(entry["violations"] for entry in loads.values())

    n = len(seeds)
    p, q = metrics["physx"], metrics["newton"]
    arms = {
        b: {
            name: {"iqm": iqm(v), "ci95": bootstrap(n, lambda i, v=v: iqm(v[i])), "per_seed": v.tolist()}
            for name, v in m.items()
            if idle or name != "training_fps"
        }
        for b, m in metrics.items()
    }
    ratio = lambda i: iqm(q["training_fps"][i]) / iqm(p["training_fps"][i])  # noqa: E731
    difference = p["final_reward"] - q["final_reward"]
    ratio_value, ratio_ci = ratio(np.arange(n)) if idle else None, bootstrap(n, ratio) if idle else None
    reward_value, reward_ci = iqm(difference), bootstrap(n, lambda i: iqm(difference[i]))
    return {
        "record": record,
        "warmup_iterations_excluded": WARMUP_ITERATIONS,
        "n_seeds": n,
        "arms": arms,
        "throughput": "reported" if idle else "not reported: machine busy",
        "idle_limits": LIMITS,
        "load": loads,
        "newton_over_physx_training_fps": (
            {"value": ratio_value, "ci95": ratio_ci, "reading": resolution(ratio_value, ratio_ci, null=1.0)}
            if idle
            else None
        ),
        "physx_minus_newton_final_reward": {
            "iqm": reward_value,
            "ci95": reward_ci,
            "reading": resolution(reward_value, reward_ci, null=0.0, detectable=DETECTABLE_REWARD),
        },
        "reading_this": READING,
        "attempts": [
            {k: a.get(k) for k in ("attempt", "run", "started_utc", "outcome", "final_reward")}
            for a in attempts.attempts()
        ],
        "unmatched_by_engine_design": preset["backend_specific"],
        "unverifiable": preset["unverifiable"],
    }


def render(summary: dict) -> str:
    def fmt(value, ci, digits):
        return f"{value:,.{digits}f}" + (f" [{ci[0]:,.{digits}f}, {ci[1]:,.{digits}f}]" if ci else "")

    record = summary["record"]
    lines = [
        f"# Matched sweep: {record['preset']}",
        "",
        f"Measured in simulation. {summary['n_seeds']} seeds per backend, {record['num_envs']} envs, "
        f"{record['max_iterations']} iterations, {record['hardware']}. First "
        f"{summary['warmup_iterations_excluded']} iterations excluded from throughput.",
        "",
        summary["reading_this"],
        "",
        "| metric (IQM [95% CI over seeds]) | PhysX | Newton |",
        "|---|---|---|",
    ]
    idle = summary["throughput"] == "reported"
    for name, digits in (("training_fps", 0), ("final_reward", 2)):
        if name == "training_fps" and not idle:
            lines.append(f"| {name} | {summary['throughput']} | {summary['throughput']} |")
            continue
        cells = [
            fmt(summary["arms"][b][name]["iqm"], summary["arms"][b][name]["ci95"], digits) for b in BACKENDS
        ]
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    ratio, diff = summary["newton_over_physx_training_fps"], summary["physx_minus_newton_final_reward"]
    lines.append("")
    if idle:
        lines += [
            f"Newton / PhysX training fps: {fmt(ratio['value'], ratio['ci95'], 2)}",
            ratio["reading"],
            "",
        ]
    lines += (
        [
            f"PhysX - Newton final reward (IQM of paired seeds): {fmt(diff['iqm'], diff['ci95'], 2)}",
            diff["reading"],
            "",
            "## Machine load per run",
            "",
            "Share of CPU used by other processes, 1-minute load on "
            f"{next(iter(summary['load'].values()))['load']['cpu_count']} CPUs, other GPU compute processes.",
            "",
            "| run | other CPU mean | p95 | load1 mean | other GPU processes | counts for throughput |",
            "|---|---:|---:|---:|---:|---|",
        ]
        if all(e["load"] for e in summary["load"].values())
        else ["", "## Machine load: records missing", ""]
    )
    for run_name, entry in summary["load"].items():
        load = entry["load"]
        if not load or not load.get("other_cpu_share"):
            continue
        gpu = load.get("other_gpu_processes")
        lines.append(
            f"| {run_name} | {load['other_cpu_share']['mean']:.0%} | {load['other_cpu_share']['p95']:.0%} "
            f"| {load['load1']['mean']:.1f} | {int(gpu['max']) if gpu else 'unknown'} "
            f"| {'; '.join(entry['violations']) or 'yes'} |"
        )
    lines += [
        "",
        "## All attempts",
        "",
        "| attempt | run | outcome | final reward |",
        "|---:|---|---|---:|",
        *[
            f"| {a['attempt']} | {a['run']} | {a['outcome']} | "
            f"{'' if a['final_reward'] is None else format(a['final_reward'], '.2f')} |"
            for a in summary["attempts"]
        ],
        "",
        "Matched configuration is not matched physics. Not covered by the parity gate:",
        "",
        *[f"- {item}" for item in summary["unverifiable"]],
        "- each engine's own solver settings (listed in summary.json)",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    args = parser.parse_args(argv)
    try:
        summary = summarize(args.run_dir, load_yaml(args.preset))
    except (RuntimeError, FileNotFoundError, ResumeRefused) as error:
        print(f"refused: {error}")
        return 1
    except UnmatchedError as error:
        print(f"refused: {error}")
        return 2
    atomic_write(args.run_dir / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    atomic_write(args.run_dir / "summary.md", render(summary))
    print(f"wrote {args.run_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
