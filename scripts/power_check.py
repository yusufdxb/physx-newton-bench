#!/usr/bin/env python3
"""What can the pre-set reward analysis resolve with 10 runs per engine?

    uv run python scripts/power_check.py --out-json results/power/power_check.json

Basis of the reading text in analyze_matched.py. Inputs are committed files: final
reward (last iteration) of the July runs per seed, and the repeated runs in
results/load_check. The simulation is synthetic: normal final rewards with those
spreads, unrelated between engines for a seed, scored with the estimator of the
analysis (IQM of per-seed differences, 95% percentile bootstrap over seeds). The PhysX
spread comes from July runs with randomization on, so it is an assumption.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from compare_repeats import pooled_sd
from config_validator import BENCH_DIR

N_SEEDS = 10
TRIALS = 4000
BOOTSTRAPS = 2000
TRUE_DIFFERENCES = (0.0, 2.0, 3.0, 4.0, 5.0)


def july_final_rewards(path: Path) -> dict[str, list[float]]:
    last: dict[tuple[str, int], tuple[int, float]] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key, step = (row["backend"], int(row["seed"])), int(row["iteration"])
            if step >= last.get(key, (-1, 0.0))[0]:
                last[key] = (step, float(row["mean_reward"]))
    return {
        b: [v for (backend, _), (_, v) in sorted(last.items()) if backend == b] for b in ("physx", "newton")
    }


def interval_of_iqm(differences: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    n = len(differences)
    samples = np.sort(differences[rng.integers(0, n, (BOOTSTRAPS, n))], axis=1)
    iqm = samples[:, int(np.floor(n * 0.25)) : int(np.ceil(n * 0.75))].mean(axis=1)
    low, high = np.percentile(iqm, [2.5, 97.5])
    return float(low), float(high)


def simulate(sd_a: float, sd_b: float, difference: float, trials: int = TRIALS, seed: int = 0) -> dict:
    """Coverage of the true difference, median half width and share of intervals excluding 0."""
    rng = np.random.default_rng(seed)
    covered = detected = 0
    widths = []
    for _ in range(trials):
        sample = difference + rng.normal(0, sd_a, N_SEEDS) - rng.normal(0, sd_b, N_SEEDS)
        low, high = interval_of_iqm(sample, rng)
        covered += low <= difference <= high
        detected += not low <= 0 <= high
        widths.append((high - low) / 2)
    return {
        "coverage": covered / trials,
        "median_half_width": float(np.median(widths)),
        "share_excluding_zero": detected / trials,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rewards", type=Path, default=BENCH_DIR / "results/strengthen/results10.csv")
    parser.add_argument(
        "--repeats", type=Path, default=BENCH_DIR / "results/load_check/repeats_2026-12-21.json"
    )
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    july = july_final_rewards(args.rewards)
    sd = {b: statistics.stdev(v) for b, v in july.items()}
    seeds = json.loads(args.repeats.read_text(encoding="utf-8"))["newton"]["seeds"]
    within, dof = pooled_sd([[r["last_iteration"] for r in s["runs"]] for s in seeds.values()])
    result = {
        "inputs": {
            "sd_between_seeds_july": sd,
            "newton_sd_between_repeats_of_a_seed": within,
            "newton_repeat_dof": dof,
            "newton_share_of_variance_explained_by_seed": max(0.0, 1 - (within / sd["newton"]) ** 2),
        },
        "n_seeds": N_SEEDS,
        "trials": args.trials,
        "true_difference": {
            str(d): simulate(sd["physx"], sd["newton"], d, args.trials) for d in TRUE_DIFFERENCES
        },
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
