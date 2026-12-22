"""Process-group control with real processes."""

import os
import signal
import subprocess
import sys
import time

import pytest

import harness
import machine_load

# a parent that ignores SIGTERM and has a child of its own
STUBBORN = """
import signal, subprocess, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c",
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)"])
print(child.pid, flush=True)
time.sleep(600)
"""


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(harness, "STOP_GRACE_S", 0.5)
    monkeypatch.setattr(machine_load, "gpu_sample", lambda pgid: {"other_gpu_processes": 0})
    monkeypatch.setattr(machine_load, "SAMPLE_S", 0.1)


def gone(pid):
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


def test_timeout_kills_a_group_that_ignores_sigterm(tmp_path):
    code, reason, load = harness.run_group(
        [sys.executable, "-c", STUBBORN], log=tmp_path / "log", timeout=1.5
    )
    assert reason == "timeout" and code != 0
    assert gone(int((tmp_path / "log").read_text().split()[0]))
    assert load["n_samples"] >= 5


def test_sigterm_to_the_harness_stops_the_simulator(tmp_path):
    script = f"""
import sys; sys.path.insert(0, {str(harness.BENCH_DIR / "scripts")!r})
from pathlib import Path
import harness, machine_load
harness.STOP_GRACE_S = 0.5
harness.interrupt_on_sigterm()
harness.run_group([sys.executable, "-c", {STUBBORN!r}], log=Path({str(tmp_path / "log")!r}), timeout=600)
"""
    parent = subprocess.Popen([sys.executable, "-c", script], stderr=subprocess.DEVNULL)
    log = tmp_path / "log"
    for _ in range(100):
        if log.is_file() and log.read_text().strip():
            break
        time.sleep(0.1)
    child = int(log.read_text().split()[0])
    parent.send_signal(signal.SIGTERM)
    parent.wait(timeout=30)
    assert gone(child)


def test_an_interrupt_right_after_launch_still_stops_the_group(tmp_path, monkeypatch):
    class Interrupted:
        def __init__(self, pgid):
            Interrupted.pgid = pgid
            raise KeyboardInterrupt

    monkeypatch.setattr(machine_load, "Sampler", Interrupted)
    with pytest.raises(KeyboardInterrupt):
        harness.run_group([sys.executable, "-c", STUBBORN], log=tmp_path / "log", timeout=600)
    assert gone(Interrupted.pgid)


def test_a_hanging_yield_command_counts_as_yield(monkeypatch):
    monkeypatch.setattr(harness, "YIELD_CMD_TIMEOUT_S", 0.3)
    assert harness.yield_requested("sleep 5")
    assert not harness.yield_requested("exit 1")
    assert not harness.yield_requested(None)
