"""The harness refuses before training, stops on drift, and summarizes only matched runs.

Isaac Lab is replaced by a stub interpreter that serves the committed resolved configs.
All numbers it produces are synthetic.
"""

import json
import stat
import sys

import pytest
from conftest import RESOLVED

import analyze_matched
import run_benchmark

STUB = r"""#!{python}
import csv, json, os, sys
from pathlib import Path

script, args = sys.argv[1], sys.argv[2:]
if script == "-c":
    print(json.dumps({{"isaaclab": "stub"}}))
    sys.exit(0)


def option(name):
    return args[args.index(name) + 1]


def write_params(out, mutate):
    backend, seed = option("--run_name").split("_s")
    out.mkdir(parents=True)
    for kind in ("env", "agent"):
        text = Path({resolved!r}, f"{{kind}}_{{backend}}.yaml").read_text()
        text = text.replace("seed: 0", f"seed: {{seed}}")
        text = text.replace("max_iterations: 300", "max_iterations: " + option("--max_iterations"))
        if backend == "newton" and mutate and kind == "env":
            text = text.replace("decimation: 4", "decimation: 2")
        (out / f"{{kind}}.yaml").write_text(text)


mode = os.environ.get("STUB_MODE", "")
if script.endswith("resolve_configs.py"):
    write_params(Path(option("--out")), mode == "bad_resolve")
elif script.endswith("train.py"):
    Path(os.environ["STUB_TRAINED"]).open("a").write(option("--run_name") + "\n")
    run = Path("logs/rsl_rl", option("--experiment_name"), "now_" + option("--run_name")).resolve()
    write_params(run / "params", mode == "drift")
    sys.exit(1 if mode == "crash" else 0)
else:  # parse_events.py
    with open(args[0]) as manifest, open(args[1], "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["backend", "seed", "run_name", "iteration", "mean_reward", "train_wall_s", "total_fps"])
        for row in csv.DictReader(manifest):
            for i in range(20):
                # warmup iterations are absurdly slow: they must not reach the summary
                fps = 1 if i < 10 else (100 if row["backend"] == "physx" else 200) + int(row["seed"])
                writer.writerow([row["backend"], row["seed"], row["run_name"], i, i, i, fps])
"""


@pytest.fixture
def stub(tmp_path, monkeypatch):
    python = tmp_path / "python"
    python.write_text(STUB.format(python=sys.executable, resolved=str(RESOLVED)))
    python.chmod(python.stat().st_mode | stat.S_IXUSR)
    (tmp_path / "isaaclab").mkdir()
    monkeypatch.setenv("ISAACLAB_PATH", str(tmp_path / "isaaclab"))
    monkeypatch.setenv("ISAACLAB_PYTHON", str(python))
    monkeypatch.setenv("STUB_TRAINED", str(tmp_path / "trained"))
    monkeypatch.setattr(run_benchmark, "other_gpu_processes", list)

    def run(mode="", extra=()):
        monkeypatch.setenv("STUB_MODE", mode)
        args = ["--out-dir", str(tmp_path / "out"), "--seeds", "0", "1", "2", "--max-iterations", "20"]
        code = run_benchmark.main([*args, *extra])
        trained = tmp_path / "trained"
        return code, trained.read_text().split() if trained.exists() else [], tmp_path / "out"

    return run


def test_unmatched_configs_are_refused_before_any_training(stub):
    code, trained, out = stub("bad_resolve")
    assert code == 2
    assert trained == []
    assert not (out / "summary.json").exists()
    assert not json.loads((out / "parity_before_launch.json").read_text())[0]["matched"]


def test_resolve_only_trains_nothing(stub):
    code, trained, _ = stub(extra=["--resolve-only"])
    assert code == 0
    assert trained == []


def test_drift_in_a_dumped_config_stops_the_sweep(stub):
    code, trained, out = stub("drift")
    assert code == 2
    assert trained == ["physx_s0", "newton_s0"]
    assert not (out / "summary.json").exists()


def test_failed_run_stops_the_sweep(stub):
    code, trained, _ = stub("crash")
    assert code == 1
    assert trained == ["physx_s0"]


def test_matched_sweep_alternates_arms_and_excludes_warmup(stub, preset):
    code, trained, out = stub()
    assert code == 0
    assert trained == ["physx_s0", "newton_s0", "newton_s1", "physx_s1", "physx_s2", "newton_s2"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["arms"]["physx"]["training_fps"]["per_seed"] == [100, 101, 102]
    assert summary["newton_over_physx_training_fps"]["value"] == pytest.approx(201 / 101)
    low, high = summary["newton_over_physx_training_fps"]["ci95"]
    assert low <= 201 / 101 <= high
    assert str(out.parent) not in (out / "params" / "s0" / "env_physx.yaml").read_text()

    # analysis re-runs the gate: tampering with a dumped config is refused
    env = out / "params" / "s1" / "env_newton.yaml"
    env.write_text(env.read_text().replace("decimation: 4", "decimation: 2"))
    (out / "summary.json").unlink()
    assert analyze_matched.main(["--run-dir", str(out)]) == 2
    assert not (out / "summary.json").exists()


def test_stale_output_directory_is_refused(stub):
    stub()
    code, _, _ = stub()
    assert code == 3


def test_busy_gpu_is_refused(stub, monkeypatch):
    monkeypatch.setattr(run_benchmark, "other_gpu_processes", lambda: ["123, 4000 MiB"])
    code, trained, _ = stub()
    assert code == 3
    assert trained == []


def test_no_interval_below_three_seeds():
    assert analyze_matched.bootstrap(2, lambda i: 0.0) is None


def test_plan_prints_exact_overrides(capsys):
    assert run_benchmark.main(["--plan", "--seeds", "0"]) == 0
    physx, newton = capsys.readouterr().out.strip().splitlines()
    assert "env.events.add_base_mass=null" in physx and "presets=newton" in newton
