#!/usr/bin/env python3
"""Is a cross-engine trajectory gap larger than what each engine does on its own?

Contact-rich rollouts amplify tiny differences, so late-time distance between two
engines is expected even if their physics agreed. The baseline is therefore a set of
same-engine rollouts whose initial state is perturbed by a tiny seeded offset, for
both engines. The cross-engine distance counts as excess where it is more than FACTOR
times the largest same-engine distance at that step (and above FLOOR).

A bit-identical repeat shows determinism, not sensitivity. If every baseline distance
is zero the status is `no_sensitivity_baseline` and nothing is attributed.

Growth rates (per second, slope of log distance from FLOOR to half the series maximum)
describe how fast each gap opens. They do not enter the status.

FACTOR and FLOOR were fixed before any perturbed rollout was recorded.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

FACTOR = 10.0
FLOOR = 1e-4  # rad, rad/s or m: below this a gap is not worth attributing
CONTROL_DT = 0.02  # s, sim.dt 0.005 x decimation 4
NOT_EQUIVALENCE = (
    "Not equivalence: in these rollouts the cross-engine gap was not told apart from each "
    "engine's own spread. That does not show the engines behave the same."
)
SIGNALS = ("root_pos", "joint_pos", "joint_vel")


def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-step L2 distance between two (steps, dim) trajectories."""
    if a.shape != b.shape:
        raise ValueError(f"trajectory shapes differ: {a.shape} vs {b.shape}")
    return np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), axis=-1)


def growth_rate(d: np.ndarray, dt: float, *, low: float, high: float) -> float | None:
    """Slope of log(d) against time from the first step above low until d reaches high."""
    above = np.flatnonzero(d > low)
    if above.size == 0:
        return None
    start = above[0]
    saturated = np.flatnonzero(d[start:] >= high)
    end = start + saturated[0] if saturated.size else len(d)
    if end - start < 3 or np.any(d[start:end] <= 0):
        return None
    return float(np.polyfit(np.arange(start, end) * dt, np.log(d[start:end]), 1)[0])


def _rate(d: np.ndarray, dt: float, floor: float) -> float | None:
    return growth_rate(d, dt, low=floor, high=0.5 * float(d.max()))


def excess(
    nominal_a: np.ndarray,
    nominal_b: np.ndarray,
    perturbed_a: list[np.ndarray],
    perturbed_b: list[np.ndarray],
    *,
    factor: float = FACTOR,
    floor: float = FLOOR,
    dt: float = CONTROL_DT,
) -> dict:
    """Compare the A-B distance with the same-engine spread of both A and B."""
    cross = distance(nominal_a, nominal_b)
    within = [
        distance(x, y)
        for runs in ([nominal_a, *perturbed_a], [nominal_b, *perturbed_b])
        for x, y in itertools.combinations(runs, 2)
    ]
    if not perturbed_a or not perturbed_b or not any(np.any(d > 0) for d in within):
        return {
            "status": "no_sensitivity_baseline",
            "cross_max": float(cross.max()),
            "first_excess_step": None,
        }
    baseline = np.max(within, axis=0)
    over = np.flatnonzero((cross > factor * baseline) & (cross > floor))
    rates = [rate for d in within if (rate := _rate(d, dt, floor)) is not None]
    note = {} if over.size else {"note": NOT_EQUIVALENCE}
    return {
        **note,
        "status": "exceeds_baseline" if over.size else "within_baseline",
        "first_excess_step": int(over[0]) if over.size else None,
        "fraction_of_steps_over": float(over.size / len(cross)),
        "cross_max": float(cross.max()),
        "baseline_max": float(baseline.max()),
        "cross_growth_per_s": _rate(cross, dt, floor),
        "baseline_growth_per_s_median": float(np.median(rates)) if rates else None,
        "n_perturbed": [len(perturbed_a), len(perturbed_b)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--a", type=Path, required=True, help="nominal trajectory npz, engine A")
    parser.add_argument("--b", type=Path, required=True, help="nominal trajectory npz, engine B")
    parser.add_argument("--perturbed-a", type=Path, nargs="*", default=[])
    parser.add_argument("--perturbed-b", type=Path, nargs="*", default=[])
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    result = {
        signal: excess(
            np.load(args.a)[signal],
            np.load(args.b)[signal],
            [np.load(p)[signal] for p in args.perturbed_a],
            [np.load(p)[signal] for p in args.perturbed_b],
        )
        for signal in SIGNALS
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out_json:
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
