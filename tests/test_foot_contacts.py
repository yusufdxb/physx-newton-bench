"""The foot-contact check accepts correct recordings and refuses every wrong foot order."""

import itertools

import numpy as np
import pytest
from check_foot_contacts import HOLD, check

FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
MASS = 15.0


def recordings():
    share = MASS * 9.81 / 4
    hold = {"foot_force": np.full((HOLD, 4), share), "foot_height": np.full((HOLD, 4), 0.022)}
    drops = []
    for first in range(4):  # this foot lands alone, then all do
        height = np.full((20, 4), 0.1)
        height[5:, first] = 0.022
        height[12:] = 0.022
        drops.append({"foot_height": height, "foot_force": np.where(height < 0.03, 40.0, 0.0)})
    return hold, drops


def reorder(run, order):
    return {**run, "foot_force": run["foot_force"][:, order]}


def test_correct_recording_passes():
    result = check(*recordings(), FEET, MASS)
    assert result["passed"], result["problems"]


@pytest.mark.parametrize("order", [p for p in itertools.permutations(range(4)) if p != (0, 1, 2, 3)])
def test_every_other_foot_order_is_refused(order):
    hold, drops = recordings()
    result = check(reorder(hold, list(order)), [reorder(d, list(order)) for d in drops], FEET, MASS)
    assert not result["passed"]
    assert result["violations_recorded_order"] > 0


def test_three_silent_feet_are_refused():
    hold, drops = recordings()
    hold["foot_force"][:, :3] = 0.0
    assert len(check(hold, drops, FEET, MASS)["problems"]) >= 4


def test_order_that_the_data_cannot_settle_is_refused():
    hold, _ = recordings()
    result = check(hold, [], FEET, MASS)  # all feet always on the ground
    assert any("not established" in p for p in result["problems"])
