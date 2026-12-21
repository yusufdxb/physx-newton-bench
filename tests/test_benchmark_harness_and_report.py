from __future__ import annotations

import json
from pathlib import Path

import generate_report as gr
import run_benchmark as rb
from config_validator import EXIT_CONFOUNDED, EXIT_PASS

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_harness_refuses_confounded_historical_without_explicit_flag(tmp_path: Path) -> None:
    rc, manifest = rb.run_benchmark(
        preset="historical_stock",
        out_dir=tmp_path / "refused",
        dry_run=True,
        allow_confounded_historical=False,
    )
    assert rc == EXIT_CONFOUNDED
    assert manifest["status"] == "REFUSED_CONFOUNDED_CONFIG"
    assert manifest["publication_safe"] is False
    assert (tmp_path / "refused" / "benchmark_manifest.json").exists()
    assert (tmp_path / "refused" / "config_parity.json").exists()


def test_harness_allows_historical_only_when_explicitly_tagged(tmp_path: Path) -> None:
    rc, manifest = rb.run_benchmark(
        preset="historical_stock",
        out_dir=tmp_path / "hist_ok",
        dry_run=True,
        allow_confounded_historical=True,
    )
    assert rc == EXIT_PASS
    assert manifest["provenance_tag"] == "confounded-historical"
    assert manifest["publication_safe"] is False


def test_harness_matched_without_dr_preflight_passes_with_digests(tmp_path: Path) -> None:
    rc, manifest = rb.run_benchmark(
        preset="matched_without_dr",
        out_dir=tmp_path / "matched_preflight",
        seeds=[0, 1, 2],
        dry_run=True,
    )
    assert rc == EXIT_PASS
    assert manifest["status"] == "PREFLIGHT_VERIFIED"
    assert manifest["provenance_tag"] == "matched-preflight-only"
    assert manifest["publication_safe"] is True
    assert manifest["ivf_contract"]["verdict"] == "PASS"
    assert len(manifest["planned_commands"]) == 6  # 2 backends x 3 seeds
    physx_cmd = manifest["planned_commands"][0]["command"]
    assert "env.events.physics_material=null" in physx_cmd
    assert "env.events.add_base_mass=null" in physx_cmd


def test_harness_live_mode_without_isaaclab_reports_compute_blocker(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("ISAACLAB_PATH", raising=False)
    monkeypatch.delenv("ISAACLAB_PYTHON", raising=False)
    rc, manifest = rb.run_benchmark(
        preset="matched_without_dr",
        out_dir=tmp_path / "blocked",
        seeds=[0],
        dry_run=False,
    )
    assert rc == rb.EXIT_UNAVAILABLE
    assert manifest["status"] == "BLOCKED_SIMULATOR_UNAVAILABLE"
    assert "ISAACLAB_PATH" in manifest["blocker"]


def test_automated_report_generator_outputs_provenance_and_confound_banner(tmp_path: Path) -> None:
    out_md = tmp_path / "report.md"
    out_json = tmp_path / "report.json"
    rc = gr.main(["--out-md", str(out_md), "--out-json", str(out_json), "--n-boot", "300"])
    assert rc == 0
    md_text = out_md.read_text(encoding="utf-8")
    data = json.loads(out_json.read_text(encoding="utf-8"))

    assert "CONFOUNDED-HISTORICAL" in md_text
    assert "env.events.add_base_mass" in md_text
    assert "env.events.physics_material" in md_text
    assert data["historical_stock_run"]["provenance_tag"] == "confounded-historical"
    assert data["ivf_trajectory_validation"]["verdict"] == "FAIL"
    assert data["ivf_trajectory_validation"]["seal_verified"] is True
