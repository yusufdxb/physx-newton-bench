"""run_matched.sh with a stub recorder: stale, missing or unmatched rollouts stop it.

All files here are synthetic.
"""

import os
import shutil
import stat
import subprocess
import sys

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
tag, out = args[args.index("--tag") + 1], Path(args[args.index("--outdir") + 1])
mode = os.environ["STUB_MODE"]
if mode == "writes_nothing":
    sys.exit(0)
env = rollout_reference(normalize(load_yaml(Path({resolved!r}) / f"env_{{tag.split('_')[0]}}.yaml")))
if mode == "unmatched":
    env["sim"]["dt"] = 0.004
(out / f"env_{{tag}}.yaml").write_text(yaml.safe_dump(env))
x = np.full((5, 3), float(tag.startswith("newton")) + 1e-6 * int(tag[-1]))
np.savez(out / f"traj_{{tag}}.npz", root_pos=x, joint_pos=x, joint_vel=x)
"""

# `uv run python SCRIPT ...`: skip the training sweep, run everything else for real.
UV = r"""#!/bin/sh
shift 2
case "$1" in *run_benchmark.py) exit 0 ;; esac
exec {python} "$@"
"""


def executable(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.fixture
def run(tmp_path):
    (tmp_path / "bin").mkdir()
    executable(tmp_path / "bin" / "uv", UV.format(python=sys.executable))
    recorder = executable(
        tmp_path / "python",
        RECORDER.format(python=sys.executable, scripts=str(BENCH_DIR / "scripts"), resolved=str(RESOLVED)),
    )

    def go(mode):
        env = {
            **os.environ,
            "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "ISAACLAB_PATH": str(tmp_path),
            "ISAACLAB_PYTHON": recorder,
            "STUB_MODE": mode,
        }
        script = ["bash", str(BENCH_DIR / "scripts" / "run_matched.sh"), str(tmp_path / "out")]
        return subprocess.run(script, env=env, capture_output=True, text=True, timeout=300), tmp_path / "out"

    assert shutil.which("bash")
    return go


def test_matched_rollouts_reach_the_divergence_analysis(run):
    result, out = run("ok")
    assert result.returncode == 0, result.stderr
    assert (out / "divergence.json").exists()


@pytest.mark.parametrize("mode", ["writes_nothing", "unmatched"])
def test_missing_or_unmatched_rollout_stops_the_script(run, mode):
    result, out = run(mode)
    assert result.returncode != 0
    assert not (out / "divergence.json").exists()


def test_leftovers_from_an_earlier_attempt_are_refused(run):
    assert run("ok")[0].returncode == 0
    result, _ = run("writes_nothing")
    assert result.returncode == 3
