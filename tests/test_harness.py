"""Process control with real processes. The GPU queries are faked."""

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

# the simulator starts a helper in a session of its own, which a group kill would miss
OWN_SESSION = """
import os, subprocess, sys, time
helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
print(os.getpid(), helper.pid, flush=True)
time.sleep(600)
"""

PARENT = """
import sys; sys.path.insert(0, {scripts!r})
from pathlib import Path
import harness, machine_load
harness.STOP_GRACE_S = 0.5
machine_load.gpu_sample = lambda pgid, tag=None: {{"other_gpu_processes": 0}}
machine_load.gpu_compute_pids = lambda: []
harness.handle_stop_signals()
code, reason, _ = harness.run_group([sys.executable, "-c", {sim!r}], log=Path({log!r}), timeout=600)
sys.exit(0 if reason == "signal" else 9)
"""


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    harness._stop_signal.clear()
    monkeypatch.setattr(harness, "STOP_GRACE_S", 0.5)
    monkeypatch.setattr(machine_load, "gpu_sample", lambda pgid, tag=None: {"other_gpu_processes": 0})
    monkeypatch.setattr(machine_load, "gpu_compute_pids", lambda: [])
    monkeypatch.setattr(machine_load, "SAMPLE_S", 0.1)


def gone(pid):
    for _ in range(100):
        if not harness._running(pid):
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


def launch(tmp_path):
    log = tmp_path / "log"
    code = PARENT.format(scripts=str(harness.BENCH_DIR / "scripts"), sim=OWN_SESSION, log=str(log))
    parent = subprocess.Popen([sys.executable, "-c", code])
    for _ in range(600):
        if log.is_file() and len(log.read_text().split()) == 2:
            break
        time.sleep(0.1)
    return parent, [int(p) for p in log.read_text().split()]


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_a_signal_to_the_harness_stops_every_process_of_the_run(tmp_path, sig):
    parent, pids = launch(tmp_path)
    parent.send_signal(sig)
    assert parent.wait(timeout=60) == 0
    assert all(gone(pid) for pid in pids)


def test_a_killed_harness_takes_the_simulator_with_it(tmp_path):
    parent, (simulator, helper) = launch(tmp_path)
    parent.kill()
    parent.wait(timeout=30)
    try:
        assert gone(simulator)  # its own children are not covered by this
    finally:
        os.kill(helper, signal.SIGKILL)


def test_an_interrupt_right_after_launch_still_stops_the_group(tmp_path, monkeypatch):
    class Interrupted:
        def __init__(self, pgid, tag=None):
            Interrupted.pgid = pgid
            raise KeyboardInterrupt

    monkeypatch.setattr(machine_load, "Sampler", Interrupted)
    with pytest.raises(KeyboardInterrupt):
        harness.run_group([sys.executable, "-c", STUBBORN], log=tmp_path / "log", timeout=600)
    assert gone(Interrupted.pgid)


def test_gpu_memory_that_is_not_released_is_reported_loudly(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(harness, "GPU_RELEASE_S", 0.3)
    mine = []
    real = machine_load.run_pids

    def remember(pgid, tag=None, leader_start=None):
        found = real(pgid, tag, leader_start)
        mine.extend(found)
        return found

    monkeypatch.setattr(machine_load, "run_pids", remember)
    monkeypatch.setattr(machine_load, "gpu_compute_pids", lambda: mine[:1])
    with pytest.raises(harness.GpuStillHeld):
        harness.run_group(
            [sys.executable, "-c", "import time; time.sleep(600)"], log=tmp_path / "log", timeout=1
        )
    assert "THE GPU MAY STILL BE HELD" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("pids", "word"), [(None, "cannot be queried"), ([2**22 + 1], "cannot be identified")]
)
def test_a_gpu_that_cannot_be_checked_is_not_called_released(monkeypatch, pids, word):
    monkeypatch.setattr(machine_load, "gpu_compute_pids", lambda: pids)
    assert word in " ".join(harness._gpu_blockers(set(), "no-such-tag"))


def test_another_users_gpu_process_does_not_block_the_yield(monkeypatch):
    monkeypatch.setattr(machine_load, "gpu_compute_pids", lambda: [os.getpid()])
    assert harness._gpu_blockers(set(), "no-such-tag") == []


def test_a_hanging_yield_command_counts_as_yield_and_a_broken_one_raises(monkeypatch):
    monkeypatch.setattr(harness, "YIELD_CMD_TIMEOUT_S", 0.3)
    assert harness.yield_requested("sleep 5")
    assert not harness.yield_requested("exit 1")
    assert not harness.yield_requested(None)
    for broken in ("exit 2", "/no/such/command", "kill -TERM $$"):
        with pytest.raises(harness.YieldCommandFailed):
            harness.yield_requested(broken)
