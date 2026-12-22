"""live_check.py against the stub simulator and a fake nvidia-smi. Proves the script's
logic only; the check itself is for the real simulator."""

import os
import subprocess
import sys

from conftest import RESOLVED
from test_run_benchmark import STUB
from test_run_matched import executable

from config_validator import BENCH_DIR

# the stub train.py writes its pid to STUB_GPU; it is "on the GPU" while it lives
SMI = r"""#!/bin/sh
case "$1" in
  --query-gpu*) echo "0, 210, 405, 0" ;;
  *) pid="$(cat "$STUB_GPU" 2>/dev/null)"
     if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
       case "$1" in *used_memory*) echo "$pid, 100" ;; *) echo "$pid" ;; esac
     fi ;;
esac
"""


def run_check(tmp_path, sleep):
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
        "STUB_SLEEP": str(sleep),
        "STUB_MODE": "",
    }
    command = [
        sys.executable,
        str(BENCH_DIR / "scripts" / "live_check.py"),
        "--out-dir",
        str(tmp_path / "live"),
    ]
    return subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)


def test_live_check_passes_on_a_stack_that_behaves(tmp_path):
    result = run_check(tmp_path, sleep=25)  # longer than the 15 s yield poll
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASSED" in result.stdout and "FAIL" not in result.stdout


def test_live_check_fails_if_runs_cannot_be_stopped_in_time(tmp_path):
    result = run_check(tmp_path, sleep=2)  # the run ends before the yield poll
    assert result.returncode == 1
    assert "FAIL 2 yield" in result.stdout
