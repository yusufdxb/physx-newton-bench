"""Idle limits and load sampling. Samples are synthetic except the /proc readings."""

import os
import subprocess
import sys

import pytest

import machine_load
from machine_load import summarize, violations

IDLE = {"other_cpu_share": 0.02, "load1": 3.0, "gpu_util": 80.0, "other_gpu_processes": 0}


def test_idle_run_counts():
    assert violations(summarize([IDLE] * 10)) == []


@pytest.mark.parametrize(
    ("samples", "word"),
    [
        ([dict(IDLE, other_cpu_share=0.2)] * 10, "on average"),
        ([IDLE] * 8 + [dict(IDLE, other_cpu_share=0.9)], "95th percentile"),
        ([IDLE] * 9 + [dict(IDLE, other_gpu_processes=1)], "GPU compute process"),
        ([IDLE] * 9 + [{"other_cpu_share": 0.0, "other_gpu_processes": None}], "GPU state unknown"),
        ([IDLE] * 4, "load samples"),
    ],
)
def test_busy_or_unknown_runs_do_not_count(samples, word):
    assert any(word in v for v in violations(summarize(samples)))


def test_missing_record_does_not_count():
    assert violations(None) == ["no load record"]


def test_own_cpu_time_is_attributed_to_the_group():
    burn = "x = 0\nwhile True: x += 1"
    child = subprocess.Popen([sys.executable, "-c", burn], start_new_session=True)
    try:
        before = machine_load.group_ticks(child.pid)
        start = os.times().elapsed
        while os.times().elapsed - start < 1.0:
            pass
        used = (machine_load.group_ticks(child.pid) - before) / os.sysconf("SC_CLK_TCK")
    finally:
        child.kill()
        child.wait()
    assert used > 0.1  # a busy loop on a possibly loaded machine still gets some of one core
    assert machine_load.busy_ticks() > 0
