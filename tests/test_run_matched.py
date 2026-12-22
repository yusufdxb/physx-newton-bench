"""run_matched.sh with a stub recorder: stale, missing or unmatched rollouts stop it.

All files here are synthetic.
"""

import os
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import RESOLVED

from config_validator import BENCH_DIR

RECORDER = r"""#!{python}
import os, sys
from pathlib import Path

sys.path.insert(0, {scripts!r})
import numpy as np
import yaml
from config_validator import load_yaml, normalize
from rollout_cfg import rollout_reference

args = sys.argv[1:]
if args[0] == "-c":
    print("{{}}")
    sys.exit(0)
tag, out = args[args.index("--tag") + 1], Path(args[args.index("--outdir") + 1])
mode = os.environ["STUB_MODE"]
if mode == "hang":
    (out.parent.parent / "recorder.pid").write_text(str(os.getpid()))
    import time
    time.sleep(600)
with open(out.parent.parent / "recorded", "a") as handle:
    handle.write(tag + "\n")
if mode == "crash_late" and tag == "newton_p3":
    sys.exit(1)
if mode == "writes_nothing":
    sys.exit(0)
env = rollout_reference(normalize(load_yaml(Path({resolved!r}) / f"env_{{tag.split('_')[0]}}.yaml")))
if mode == "unmatched":
    env["sim"]["dt"] = 0.004
(out / f"env_{{tag}}.yaml").write_text(yaml.safe_dump(env))
steps = 100 if mode == "short" else int(args[args.index("--horizon") + 1])
x = np.full((steps, 3), float(tag.startswith("newton")) + 1e-6 * int(tag[-1]))
np.savez(out / f"traj_{{tag}}.npz", root_pos=x, joint_pos=x, joint_vel=x)
"""

# PNB_PYTHON: fake the training sweep, run everything else for real.
HARNESS = r"""#!/bin/sh
case "$1" in *run_benchmark.py) mkdir -p "$3" && : > "$3/run_record.json"; exit 0 ;; esac
exec {python} "$@"
"""

# Hermetic: the rollout harness samples the GPU, so give it an idle fake one.
SMI = r"""#!/bin/sh
case "$1" in --query-gpu*) echo "0, 210, 405, 0" ;; esac
"""


def executable(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.fixture
def run(tmp_path):
    (tmp_path / "bin").mkdir()
    harness_python = executable(tmp_path / "bin" / "harness", HARNESS.format(python=sys.executable))
    executable(tmp_path / "bin" / "nvidia-smi", SMI)
    recorder = executable(
        tmp_path / "python",
        RECORDER.format(python=sys.executable, scripts=str(BENCH_DIR / "scripts"), resolved=str(RESOLVED)),
    )

    def go(mode, extra=(), background=False):
        env = {
            **os.environ,
            "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "ISAACLAB_PATH": str(tmp_path),
            "ISAACLAB_PYTHON": recorder,
            "PNB_PYTHON": harness_python,
            "STUB_MODE": mode,
        }
        script = ["bash", str(BENCH_DIR / "scripts" / "run_matched.sh"), str(tmp_path / "out"), *extra]
        if background:
            return subprocess.Popen(script, env=env, stderr=subprocess.DEVNULL)
        return subprocess.run(script, env=env, capture_output=True, text=True, timeout=300), tmp_path / "out"

    assert shutil.which("bash")
    return go


def test_matched_rollouts_reach_the_divergence_analysis(run):
    result, out = run("ok")
    assert result.returncode == 0, result.stderr
    assert (out / "divergence.json").exists()


@pytest.mark.parametrize("mode", ["writes_nothing", "unmatched", "short"])
def test_missing_short_or_unmatched_rollout_stops_the_script(run, mode):
    result, out = run(mode)
    assert result.returncode != 0
    assert not (out / "divergence.json").exists()


def recorded(out):
    return (out.parent / "recorded").read_text().split()


def test_rollouts_resume_where_they_stopped(run):
    result, out = run("crash_late")
    assert result.returncode == 1
    first = recorded(out)
    assert first[-1] == "newton_p3"
    result, out = run("ok")
    assert result.returncode == 0, result.stderr
    again = recorded(out)[len(first) :]
    assert again == [f"newton_p{k}" for k in range(3, 9)]


@pytest.mark.parametrize("damage", ["changed", "deleted"])
def test_a_finished_rollout_that_was_touched_is_not_recorded_again(run, damage):
    result, out = run("crash_late")
    first = recorded(out)
    trajectory = out / "dynamics" / "traj_physx_p2.npz"
    trajectory.write_bytes(b"truncated") if damage == "changed" else trajectory.unlink()
    result, out = run("ok")
    assert result.returncode == 3 and recorded(out) == first
    assert "finished earlier" in result.stderr


def test_a_signal_to_the_script_stops_the_recorder(run, tmp_path):
    result = run("hang", background=True)
    pid_file = tmp_path / "recorder.pid"
    for _ in range(300):
        if pid_file.is_file() and pid_file.read_text():
            break
        time.sleep(0.1)
    result.send_signal(signal.SIGTERM)
    assert result.wait(timeout=60) == 4
    assert not Path(f"/proc/{pid_file.read_text()}").exists()


def test_yield_is_passed_on_with_its_own_exit_code(run):
    result, out = run("ok", ["--yield-command", "true"])
    assert result.returncode == 4, result.stderr
    assert not (out.parent / "recorded").exists()


def test_a_directory_that_is_not_a_stopped_run_is_refused(run, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "notes.txt").write_text("something else")
    result, out = run("ok")
    assert result.returncode == 3
    assert not (out.parent / "recorded").exists()


def test_rollouts_of_a_different_setup_are_not_continued(run):
    result, out = run("ok")
    assert result.returncode == 0, result.stderr
    record = out / "dynamics" / "run_record.json"
    record.write_text(record.read_text().replace('"isaaclab_commit": "', '"isaaclab_commit": "x'))
    result, _ = run("ok")
    assert result.returncode == 3
    assert "isaaclab_commit" in result.stderr


def test_a_kill_during_the_first_write_does_not_lock_the_directory(run, tmp_path):
    (tmp_path / "out" / "training").mkdir(parents=True)
    (tmp_path / "out" / "training" / "run_record.json.tmp").write_text('{"ben')
    result, out = run("ok")
    assert result.returncode == 0, result.stderr
