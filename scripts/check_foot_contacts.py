#!/usr/bin/env python3
"""Check record_dynamics.py foot forces against the robot's weight and the feet's heights.

    check_foot_contacts.py runs                    # tag and recorder options of each rollout
    check_foot_contacts.py check DIR --out-json RESULT.json

Two independent checks per engine, with limits fixed before the runs they judge:

1. Standing still, the four feet must carry the robot's weight.
2. The robot is dropped tilted towards each corner, so the feet land one after another. Foot
   heights come from the articulation and forces from the contact sensor, which name and order
   bodies separately. A foot in the air must read no force. Of the 24 ways to assign the four
   force channels to the four feet, only the recorder's own may satisfy that.

An earlier version flexed one leg at a time and expected that foot to read zero. It failed on
both engines, because the robot tips onto the flexed leg and unloads the opposite corner.
That cannot be told apart from swapped labels, so heights are used instead.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HOLD = 100
DROP_TILTS = {"fl": (-12, 12), "fr": (12, 12), "rl": (-12, -12), "rr": (12, -12)}  # roll, pitch deg
WEIGHT_TOL = 0.05      # mean support over the last 0.5 s of the 2 s hold
LOADED_N = 5.0         # every foot while standing
AIR_M, FORCE_N = 0.045, 1.0  # foot frame height in the air (radius 0.022 m), force that counts
GRAVITY = 9.81


def violations(force: np.ndarray, height: np.ndarray) -> dict[tuple[int, ...], int]:
    """Samples with force on an airborne foot, per assignment of force channels to feet."""
    air = height > AIR_M
    return {p: int(((force[:, p] > FORCE_N) & air).sum()) for p in itertools.permutations(range(4))}


def check(hold: dict, drops: list[dict], feet: list[str], mass_kg: float) -> dict:
    weight = mass_kg * GRAVITY
    settled = hold["foot_force"][HOLD - 25:HOLD]
    support = float(settled.sum(1).mean())
    standing = {f: float(v) for f, v in zip(feet, settled.mean(0), strict=True)}
    force = np.concatenate([r["foot_force"] for r in (hold, *drops)])
    height = np.concatenate([r["foot_height"] for r in (hold, *drops)])
    v = violations(force, height)
    own = v.pop((0, 1, 2, 3))
    closest = min(v, key=v.get)
    problems = []
    if abs(support - weight) > WEIGHT_TOL * weight:
        problems.append(f"support {support:.1f} N, weight {weight:.1f} N")
    problems += [f"{f} reads {n:.2f} N while standing" for f, n in standing.items() if n < LOADED_N]
    if own:
        problems.append(f"{own} samples with force on a foot in the air")
    if v[closest] == 0:
        problems.append(f"force order {[feet[i] for i in closest]} fits too; the order is not established")
    return {
        "passed": not problems, "problems": problems, "mass_kg": mass_kg, "weight_n": weight,
        "support_n": support, "support_over_weight": support / weight, "standing_n": standing,
        "airborne_foot_samples": int((height > AIR_M).sum()),
        "loaded_foot_samples": int((force > FORCE_N).sum()),
        "violations_recorded_order": own,
        "violations_closest_other_order": {"order": [feet[i] for i in closest], "samples": v[closest]},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("runs")
    sub.add_parser("make-tape").add_argument("tape", type=Path)
    c = sub.add_parser("check")
    c.add_argument("dir", type=Path)
    c.add_argument("--out-json", type=Path)
    a = p.parse_args()
    if a.cmd == "runs":
        print("hold 0 0")
        for name, (roll, pitch) in DROP_TILTS.items():
            print(f"drop_{name} {roll} {pitch}")
        return 0
    if a.cmd == "make-tape":
        np.savez(a.tape, tape=np.zeros((HOLD, 12), dtype=np.float32))
        return 0
    result = {}
    for backend in ("physx", "newton"):
        names = ["hold", *(f"drop_{k}" for k in DROP_TILTS)]
        runs = [np.load(a.dir / f"traj_{backend}_{n}.npz") for n in names]
        mass = float(np.sum(json.loads((a.dir / f"model_{backend}_hold.json").read_text())["default_mass"]))
        result[backend] = check(runs[0], runs[1:], [str(f) for f in runs[0]["foot_names_canon"]], mass)
    text = json.dumps(result, indent=2) + "\n"
    print(text, end="")
    if a.out_json:
        a.out_json.write_text(text)
    return 0 if all(r["passed"] for r in result.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
