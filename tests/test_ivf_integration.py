from __future__ import annotations

import json
import os
from pathlib import Path

import ivf
import ivf.bundle
import ivf.env
import ivf.evidence
import ivf.manifest
import ivf.runner
import numpy as np
import yaml

import analyze_divergence as ad

REPO_ROOT = Path(__file__).resolve().parents[1]
PILLAR1_DIR = REPO_ROOT / "results" / "pillar1"


def test_ivf_external_dependency_offline_capable() -> None:
    env = ivf.env.run_doctor()
    assert env.capabilities.get("offline") is True
    assert ivf.__version__.startswith("0.1.")


def test_pillar1_ivf_bundle_export_and_sealed_validation(tmp_path: Path) -> None:
    result = ad.run_ivf_trajectory_validation(PILLAR1_DIR, work_dir=tmp_path)
    assert result["verdict"] == "FAIL"
    assert result["exit_code"] == 1
    assert result["validity"]["failed"] == 0
    assert result["seal_verified"] is True
    assert result["seal_problems"] == []
    assert result["seal_verified_file_count"] >= 10

    oracle_status = {o["name"]: o["status"] for o in result["oracles"]}
    assert oracle_status["finite_state"] == "pass"
    assert oracle_status["unit_quaternion"] == "pass"
    assert oracle_status["action_replay"] == "pass"
    assert oracle_status["root_pos_agreement"] == "fail"
    assert oracle_status["joint_pos_agreement"] == "fail"
    assert oracle_status["joint_vel_agreement"] == "fail"

    # Tampering with a sealed file must be detected by ivf.evidence.EvidenceBundle.verify()
    evidence_dir = Path(result["evidence_dir"])
    verdict_path = evidence_dir / "verdict.json"
    os.chmod(verdict_path, 0o644)
    verdict_path.write_text(verdict_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    tamper_problems = ivf.evidence.EvidenceBundle.open(evidence_dir).verify()
    assert tamper_problems, "Expected IVF seal verification to detect file tampering"


def test_ivf_sub_tolerance_synthetic_trajectories_pass(tmp_path: Path) -> None:
    synth_dir = tmp_path / "synthetic_matched"
    synth_dir.mkdir()
    p = np.load(PILLAR1_DIR / "traj_physx.npz", allow_pickle=True)
    tape = np.load(PILLAR1_DIR / "tape.npz")
    model_p = json.loads((PILLAR1_DIR / "model_physx.json").read_text(encoding="utf-8"))

    # Construct a matched-trajectory synthetic control with sub-tolerance numerical perturbation
    np.savez(synth_dir / "tape.npz", tape=tape["tape"])
    np.savez(synth_dir / "traj_physx.npz", **{k: p[k] for k in p.files})
    cand = {k: p[k].copy() for k in p.files}
    cand["root_pos"] = cand["root_pos"] + np.float32(1.0e-4)
    cand["joint_pos"] = cand["joint_pos"] + np.float32(1.0e-4)
    cand["joint_vel"] = cand["joint_vel"] + np.float32(1.0e-3)
    np.savez(synth_dir / "traj_newton.npz", **cand)
    for backend in ("physx", "newton"):
        (synth_dir / f"model_{backend}.json").write_text(json.dumps(model_p), encoding="utf-8")

    result = ad.run_ivf_trajectory_validation(synth_dir, work_dir=tmp_path / "ivf_out")
    assert result["verdict"] == "PASS"
    assert result["exit_code"] == 0
    assert result["validity"]["failed"] == 0
    assert result["seal_verified"] is True
    assert all(o["status"] == "pass" for o in result["oracles"])


def test_ivf_control_frequency_mismatch_returns_invalid_experiment(tmp_path: Path) -> None:
    bundles_dir = tmp_path / "bundles"
    exported = ad.export_pillar1_to_ivf_bundles(PILLAR1_DIR, bundles_dir)

    # Mutate Newton bundle control_dt and re-finalize to simulate a timing confound
    newton_dir = Path(exported["newton"]["path"])
    meta_path = newton_dir / ivf.bundle.METADATA_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["capture_contract"]["timing"]["control_dt"] = 0.04
    meta["capture_contract"]["timing"]["decimation"] = 8
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for extra in (ivf.bundle.COMPLETION_MARKER, ivf.bundle.CHECKSUM_FILE):
        p = newton_dir / extra
        if p.exists():
            p.unlink()
    ivf.bundle.finalize_v1(newton_dir, run_status="completed")
    reloaded = ivf.bundle.load_v1(newton_dir, verify_checksums=True)
    exported["newton"]["bundle_sha256"] = reloaded.bundle_sha256

    manifest_dict = ad.build_ivf_manifest_dict(
        exported["physx"],
        exported["newton"],
        horizon=exported["physx"]["captured_steps"],
    )
    manifest_path = tmp_path / "mismatched_timing.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest_dict, sort_keys=False), encoding="utf-8")
    run_res = ivf.runner.validate(ivf.manifest.load_manifest(manifest_path), results_root=tmp_path / "ev")
    assert run_res.verdict.value == "INVALID_EXPERIMENT"
    assert run_res.verdict.exit_code == 4
