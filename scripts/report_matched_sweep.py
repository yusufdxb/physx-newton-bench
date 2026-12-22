#!/usr/bin/env python3
"""Write the compact result files of a finished matched sweep and its evaluation.

    ISAACLAB_PATH=... uv run --with tensorboard python scripts/report_matched_sweep.py \\
        --sweep results/matched_run --eval results/eval_run --out-dir results/matched_sweep

Reads the sweep output, the TensorBoard logs its manifest points to and the cells of
run_eval.py. Writes only numbers: no paths, host names, wall times or throughput. The
estimator is the registered one from analyze_matched.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np

from analyze_matched import bootstrap, iqm, resolution
from config_validator import BACKENDS, load_yaml
from harness import AttemptLog

SEEDS = range(10)
KNOWN_BEFORE = (0, 1)  # PhysX seeds already seen in the stopped sweeps
CURVE_ITERATIONS = (50, 100, 150, 200, 250, 299)
EPISODE_S = 20.0  # Isaac Lab logs Episode_Reward/* as the episode sum divided by this


def paired(a: list[float], b: list[float]) -> dict:
    """IQM of per-seed differences a - b with the registered percentile bootstrap."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return {
        "iqm_difference": iqm(d),
        "ci95": bootstrap(len(d), lambda i: iqm(d[i])),
        "mean_difference": float(d.mean()),
        "per_seed": d.tolist(),
    }


def arm(values: list[float]) -> dict:
    v = np.asarray(values, dtype=float)
    return {"iqm": iqm(v), "ci95": bootstrap(len(v), lambda i: iqm(v[i])), "per_seed": v.tolist()}


def training(curves: dict[tuple[str, int], dict[int, float]]) -> dict:
    """Everything that follows from the reward curves alone."""
    final = {b: [curves[b, s][max(curves[b, s])] for s in SEEDS] for b in BACKENDS}
    difference = paired(final["physx"], final["newton"])
    rest = [s for s in SEEDS if s not in KNOWN_BEFORE]
    return {
        "metric": "mean training reward at iteration 299 (with exploration noise)",
        "arms": {b: arm(final[b]) for b in BACKENDS},
        "physx_minus_newton": difference,
        "reading": resolution(difference["iqm_difference"], difference["ci95"], null=0.0, detectable=4.0),
        "seeds_favouring_newton": [s for s in SEEDS if difference["per_seed"][s] <= 0],
        "without_seeds_known_before": {
            "excluded": list(KNOWN_BEFORE),
            **paired([final["physx"][s] for s in rest], [final["newton"][s] for s in rest]),
        },
        "gain_iteration_249_to_299": {
            b: float(np.mean([curves[b, s][299] - curves[b, s][249] for s in SEEDS])) for b in BACKENDS
        },
        "gap_by_iteration": {
            str(i): paired([curves["physx", s][i] for s in SEEDS], [curves["newton", s][i] for s in SEEDS])
            for i in CURVE_ITERATIONS
        },
    }


def evaluation(cells: dict[tuple[str, str, int], dict]) -> dict:
    """cells: {(train engine, evaluation engine, seed): result of evaluate_sweep.py}."""

    def column(train: str, on: str, key: str) -> list[float]:
        return [cells[train, on, s][key] for s in SEEDS]

    groups = {}
    for train in BACKENDS:
        for on in BACKENDS:
            terms = list(cells[train, on, 0]["term_returns"])
            groups[f"{train}_trained_on_{on}"] = {
                "return": arm(column(train, on, "mean_return")),
                "fall_rate": column(train, on, "fall_rate"),
                "mean_length_steps": column(train, on, "mean_length_steps"),
                "term_returns_mean": {
                    t: float(np.mean([cells[train, on, s]["term_returns"][t] for s in SEEDS])) for t in terms
                },
            }
    comparisons = {}
    for name, p_on, n_on in (
        ("own_engine", "physx", "newton"),
        ("both_on_physx", "physx", "physx"),
        ("both_on_newton", "newton", "newton"),
    ):
        result = paired(column("physx", p_on, "mean_return"), column("newton", n_on, "mean_return"))
        low, high = result["ci95"]
        result["reading"] = (
            "Not shown to carry over to evaluation without exploration noise; not equivalence."
            if low <= 0 <= high
            else "PhysX-trained policies also score higher in this evaluation."
            if low > 0
            else "The order reverses in this evaluation."
        )
        comparisons[name] = result
    first = cells["physx", "physx", 0]
    return {
        "exploratory": True,
        "protocol": "configs/eval_protocol.yaml",
        "episodes_per_checkpoint_and_engine": first["num_episodes"],
        "eval_seed": first["eval_seed"],
        "physx_minus_newton_trained": comparisons,
        "groups": groups,
        "checkpoint_sha256": {
            f"{t}_s{s}": cells[t, t, s]["checkpoint_sha256"] for t in BACKENDS for s in SEEDS
        },
    }


def read_events(sweep: Path, isaaclab: str) -> dict[tuple[str, int], dict[str, dict[int, float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    out = {}
    with (sweep / "training" / "manifest.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            log_dir = Path(row["log_dir"].replace("$ISAACLAB_PATH", isaaclab))
            accumulator = EventAccumulator(
                str(next(log_dir.glob("events.out.*"))), size_guidance={"scalars": 0}
            )
            accumulator.Reload()
            out[row["backend"], int(row["seed"])] = {
                tag: {e.step: e.value for e in accumulator.Scalars(tag)}
                for tag in accumulator.Tags()["scalars"]
                if tag == "Train/mean_reward"
                or tag == "Train/mean_episode_length"
                or tag.startswith("Episode_")
            }
    return out


def reward_terms(events: dict) -> dict:
    """Per-term training reward at the last iteration, in units of episode return."""
    out = {}
    for tag in sorted(events["physx", 0]):
        if tag == "Train/mean_reward":
            continue
        scale = EPISODE_S if tag.startswith("Episode_Reward/") else 1.0
        means = {b: float(np.mean([events[b, s][tag][299] * scale for s in SEEDS])) for b in BACKENDS}
        out[tag] = {**means, "physx_minus_newton": means["physx"] - means["newton"]}
    return out


def contact_observations(sweep: Path) -> dict:
    """The nominal rollouts and the divergence result of arm 2."""
    standing = {}
    for backend in BACKENDS:
        z = np.load(sweep / "dynamics" / f"traj_{backend}_p0.npz")
        hips = [i for i, name in enumerate(z["joint_names_canon"]) if "hip" in str(name)]
        force = z["foot_force"]
        standing[backend] = {
            "hip_drift_rad_at_step_49": np.abs(z["joint_pos"][49] - z["joint_pos"][0])[hips].tolist(),
            "first_step_all_feet_over_1N": int(np.argmax((force > 1.0).sum(axis=1) == 4)),
            "mean_foot_force_n_steps_20_to_49": force[20:50].mean(axis=0).tolist(),
        }
    divergence = json.loads((sweep / "divergence.json").read_text(encoding="utf-8"))
    keys = (
        "status",
        "first_excess_step",
        "fraction_of_steps_over",
        "cross_max",
        "baseline_max",
        "n_perturbed",
    )
    return {
        "note": "Observations from one action tape on one robot. Not a cause of the reward gap.",
        "standing": standing,
        "divergence": {signal: {k: v[k] for k in keys} for signal, v in divergence.items()},
    }


def newton_row_limit(sweep: Path) -> dict:
    """njmax as configured (resolved config) and as the Newton solver reported using it."""
    configured = {
        load_yaml(p)["sim"]["physics"]["solver_cfg"]["njmax"]
        for p in (sweep / "training" / "params").glob("s*/env_newton.yaml")
    }
    if len(configured) != 1:
        raise ValueError(f"Newton runs do not share one configured njmax: {configured}")
    (configured,) = configured
    in_effect = set()
    for path in (sweep / "training" / "logs").glob("newton_*.log"):
        text = path.read_text(encoding="utf-8", errors="replace")
        changed = re.findall(r"njmax is changed from (\d+) to (\d+)", text)
        in_effect.add(int(changed[-1][1]) if changed else configured)
    if len(in_effect) != 1:
        raise ValueError(f"Newton logs do not agree on the njmax in effect: {in_effect}")
    return {"njmax_configured": configured, "njmax_in_effect": in_effect.pop()}


def live_check_record(directory: Path) -> dict:
    """Attempt numbers, runs and outcomes of a live_check.py run. Nothing else."""
    attempts = AttemptLog(directory / "training").attempts()
    return {"attempts": [{k: a[k] for k in ("attempt", "run", "outcome")} for a in attempts]}


def plot(curves: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    for backend, color in (("physx", "#2a78d6"), ("newton", "#1baf7a")):
        steps = sorted(curves[backend, 0])
        values = np.array([[curves[backend, s][i] for i in steps] for s in SEEDS])
        for row in values:
            axis.plot(steps, row, color=color, alpha=0.25, linewidth=0.8)
        axis.plot(
            steps, [iqm(values[:, k]) for k in range(len(steps))], color=color, label=f"{backend} (IQM)"
        )
    axis.set_xlabel("PPO iteration")
    axis.set_ylabel("mean training reward")
    axis.set_title("Matched configs, 10 seeds per engine (simulation)")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=110)


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--live-check", type=Path, help="directory of the live_check.py run before the sweep")
    args = parser.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    events = read_events(args.sweep, os.environ["ISAACLAB_PATH"])
    curves = {key: value["Train/mean_reward"] for key, value in events.items()}
    with (out / "training_curves.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["backend", "seed", "iteration", "mean_reward"])
        for (backend, seed), curve in sorted(curves.items()):
            writer.writerows([backend, seed, i, repr(curve[i])] for i in sorted(curve))
    write(out / "training.json", training(curves))
    write(out / "reward_terms.json", reward_terms(events))
    write(out / "contact.json", contact_observations(args.sweep))
    if args.live_check:
        write(out / "live_check.json", live_check_record(args.live_check))
    plot(curves, out / "training_curves.png")

    cells = {}
    for path in (args.eval / "cells").glob("*.json"):
        cell = json.loads(path.read_text(encoding="utf-8"))
        cells[cell["train_backend"], cell["eval_backend"], cell["seed"]] = cell
    write(out / "evaluation.json", evaluation(cells))

    record = json.loads((args.sweep / "training" / "run_record.json").read_text(encoding="utf-8"))
    log = (args.sweep / "training" / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
    outcomes = [e["outcome"] for e in map(json.loads, log) if "outcome" in e]
    parity = [
        json.loads(p.read_text(encoding="utf-8"))["matched"]
        for p in (args.sweep / "training" / "params").glob("s*/parity.json")
    ]
    overflow = {}
    for path in sorted((args.sweep / "training" / "logs").glob("*.log")):
        run = path.name.split(".")[0]
        asked = [
            int(line.rsplit(" ", 1)[1])
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if "nefc overflow" in line
        ]
        if asked:
            overflow[run] = {"warnings": len(asked), "rows_needed_max": max(asked)}
    write(
        out / "provenance.json",
        {
            "record": {k: record[k] for k in record if k not in ("experiment_name",)},
            "runs_finished": outcomes.count("finished"),
            "attempts": len(outcomes),
            "seed_pairs_matched_after_run": sum(parity),
            "throughput": "not reported: machine busy",
            "newton_nefc_overflow": {**newton_row_limit(args.sweep), "runs": overflow},
        },
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
