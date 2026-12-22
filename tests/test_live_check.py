"""live_check.py against the stub simulator and a fake nvidia-smi. Proves the script's
logic only; the check itself is for the real simulator."""

import os
import signal
import subprocess
import sys
import time

import pytest
from conftest import RESOLVED
from test_run_benchmark import STUB
from test_run_matched import executable

import harness
from config_validator import BENCH_DIR

# the stub train.py writes its pid to STUB_GPU; it is "on the GPU" while it lives
SMI = r"""#!/bin/sh
case "$1" in
  --query-gpu*) echo "0, 210, 405, 0" ;;
  *) case "$1" in *used_memory*) ;; *) [ -e "$STUCK" ] && echo 4194999 ;; esac
     pid="$(cat "$STUB_GPU" 2>/dev/null)"
     if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
       case "$1" in *used_memory*) echo "$pid, 100" ;; *) echo "$pid" ;; esac
     fi ;;
esac
"""


def start_check(tmp_path, sleep, *extra):
    (tmp_path / "bin").mkdir()
    (tmp_path / "isaaclab").mkdir()
    executable(tmp_path / "bin" / "nvidia-smi", SMI)
    python = executable(tmp_path / "python", STUB.format(python=sys.executable, resolved=str(RESOLVED)))
    env = {
        **os.environ,
        "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "ISAACLAB_PATH": str(tmp_path / "isaaclab"),
        "ISAACLAB_PYTHON": python,
        "STUB_TRAINED": str(tmp_path / "trained"),
        "STUB_GPU": str(tmp_path / "gpu.pid"),
        "STUCK": str(tmp_path / "stuck"),
        "STUB_SLEEP": str(sleep),
        "STUB_MODE": "",
    }
    script = str(BENCH_DIR / "scripts" / "live_check.py")
    command = [sys.executable, script, "--out-dir", str(tmp_path / "live"), *extra]
    log = (tmp_path / "output").open("w")
    return subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)


def run_check(tmp_path, sleep, *extra):
    process = start_check(tmp_path, sleep, *extra)
    return process.wait(timeout=600), (tmp_path / "output").read_text()


def gone(pid):
    for _ in range(300):
        if not harness._running(pid):
            return True
        time.sleep(0.1)
    return False


def on_gpu(tmp_path):
    """Wait for the stub simulator to be running; return its pid."""
    marker = tmp_path / "gpu.pid"
    for _ in range(600):
        if marker.is_file() and marker.read_text():
            return int(marker.read_text())
        time.sleep(0.1)
    raise AssertionError((tmp_path / "output").read_text())


def test_live_check_passes_on_a_stack_that_behaves(tmp_path):
    code, output = run_check(tmp_path, 25)  # longer than the 15 s yield poll
    assert code == 0, output
    assert "PASSED" in output and "FAIL" not in output
    assert "nothing of this check is left on the GPU" in output


def test_live_check_fails_if_runs_cannot_be_stopped_in_time(tmp_path):
    code, output = run_check(tmp_path, 2)  # the run ends before the yield poll
    assert code == 1
    assert "FAIL 2 yield" in output


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_a_signal_to_the_live_check_stops_the_simulator(tmp_path, sig):
    process = start_check(tmp_path, 600)
    simulator = on_gpu(tmp_path)
    process.send_signal(sig)
    assert process.wait(timeout=120) == 4, (tmp_path / "output").read_text()
    assert gone(simulator)


def test_a_killed_live_check_still_stops_the_simulator(tmp_path):
    process = start_check(tmp_path, 600)
    simulator = on_gpu(tmp_path)
    process.kill()
    process.wait(timeout=30)
    assert gone(simulator)


def test_the_yield_command_stops_a_later_step_too(tmp_path):
    # becomes true after step 3, so it interrupts step 4, which has no yield flag of its own
    log = tmp_path / "live" / "training" / "attempts.jsonl"
    code, output = run_check(
        tmp_path, 25, "--yield-command", f"test -f '{log}' && grep -q 'stopped: signal' '{log}'"
    )
    assert code == 4, output
    assert "ok   3 SIGINT: exit 4" in output and "4 resume" not in output
    assert gone(int((tmp_path / "gpu.pid").read_text()))


def test_a_yield_command_that_is_already_true_launches_nothing(tmp_path):
    code, output = run_check(tmp_path, 25, "--yield-command", "true")
    assert code == 4, output
    assert not (tmp_path / "trained").exists()


def test_a_gpu_that_cannot_be_confirmed_released_exits_5(tmp_path):
    process = start_check(tmp_path, 600)
    on_gpu(tmp_path)
    (tmp_path / "stuck").write_text("")  # nvidia-smi now lists a process nobody can identify
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=180) == 5
    assert "MAY STILL BE HELD" in (tmp_path / "output").read_text()
