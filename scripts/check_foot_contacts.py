#!/usr/bin/env python3
"""Check record_dynamics.py foot forces against the robot's weight and known leg lifts.

    check_foot_contacts.py make-tape TAPE.npz
    record_dynamics.py --tape TAPE.npz --tag physx ... presets=physx     (and newton)
    check_foot_contacts.py check DIR --out-json RESULT.json

The tape holds the default stance for 2 s, then flexes one leg at a time and puts it back.
The weight check would pass with swapped feet, so each lifted foot must also be the one
that reads zero. Limits below were fixed before the first run.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HOLD, LIFT, REST = 100, 25, 50
LEGS = ["FL", "FR", "RL", "RR"]
THIGH, CALF = 2.0, -3.0          # actions; the task scales them by 0.25 rad
WEIGHT_TOL = 0.05                # support force against weight, mean over the last 0.5 s of the hold
LOADED_N, UNLOADED_N = 5.0, 1.0  # every foot in the hold; the lifted foot
GRAVITY = 9.81


def lift_start(leg: int) -> int:
    return HOLD + leg * (LIFT + REST)


def make_tape(joints: list[str]) -> np.ndarray:
    tape = np.zeros((lift_start(len(LEGS)), len(joints)), dtype=np.float32)
    for i, leg in enumerate(LEGS):
        s = slice(lift_start(i), lift_start(i) + LIFT)
        tape[s, joints.index(f"{leg}_thigh_joint")] = THIGH
        tape[s, joints.index(f"{leg}_calf_joint")] = CALF
    return tape


def check(force: np.ndarray, feet: list[str], mass_kg: float) -> dict:
    """force: (steps, feet) contact force magnitude in N."""
    weight = mass_kg * GRAVITY
    settled = force[HOLD - 25:HOLD]
    support = float(settled.sum(1).mean())
    problems = []
    if abs(support - weight) > WEIGHT_TOL * weight:
        problems.append(f"support {support:.1f} N, weight {weight:.1f} N")
    for f, v in zip(feet, settled.mean(0), strict=True):
        if v < LOADED_N:
            problems.append(f"{f} reads {v:.2f} N while standing")
    lifts = {}
    for i, leg in enumerate(LEGS):
        window = force[lift_start(i) + 5:lift_start(i) + LIFT]
        mean = {f: float(v) for f, v in zip(feet, window.mean(0), strict=True)}
        lifts[leg] = mean
        lifted = f"{leg}_foot"
        if mean[lifted] > UNLOADED_N or min(mean, key=mean.get) != lifted:
            problems.append(f"lifting {leg}: feet read {mean}")
    return {
        "passed": not problems, "problems": problems, "mass_kg": mass_kg, "weight_n": weight,
        "support_n": support, "support_over_weight": support / weight,
        "standing_n": {f: float(v) for f, v in zip(feet, settled.mean(0), strict=True)},
        "mean_force_while_lifting_n": lifts,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make-tape").add_argument("tape", type=Path)
    c = sub.add_parser("check")
    c.add_argument("dir", type=Path)
    c.add_argument("--out-json", type=Path)
    a = p.parse_args()
    if a.cmd == "make-tape":
        joints = [f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf")]
        np.savez(a.tape, tape=make_tape(joints))
        return 0
    result = {}
    for backend in ("physx", "newton"):
        t = np.load(a.dir / f"traj_{backend}.npz")
        mass = float(np.sum(json.loads((a.dir / f"model_{backend}.json").read_text())["default_mass"]))
        result[backend] = check(t["foot_force"], [str(f) for f in t["foot_names_canon"]], mass)
    text = json.dumps(result, indent=2) + "\n"
    print(text, end="")
    if a.out_json:
        a.out_json.write_text(text)
    return 0 if all(r["passed"] for r in result.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
