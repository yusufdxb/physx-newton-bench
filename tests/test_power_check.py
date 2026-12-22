"""The committed power numbers come from the script, and the reading text matches them."""

import json

import pytest

import analyze_matched
import power_check
from config_validator import BENCH_DIR

COMMITTED = json.loads((BENCH_DIR / "results" / "power" / "power_check.json").read_text())


def test_committed_result_is_what_the_script_produces(tmp_path):
    out = tmp_path / "power.json"
    assert power_check.main(["--out-json", str(out)]) == 0
    fresh = json.loads(out.read_text())
    for difference, row in COMMITTED["true_difference"].items():
        assert fresh["true_difference"][difference] == pytest.approx(row, rel=0.02), difference


def test_the_reading_text_is_supported():
    rows = COMMITTED["true_difference"]
    assert rows["2.0"]["share_excluding_zero"] < 0.5  # well under 4: usually missed
    assert 0.7 < rows["4.0"]["share_excluding_zero"] < 0.85 < rows["5.0"]["share_excluding_zero"]
    assert "under about 4" in analyze_matched.READING
    harness = " ".join((BENCH_DIR / "docs" / "HARNESS.md").read_text().replace("\n> ", "\n").split())
    assert analyze_matched.READING in harness


def test_load_limits_reject_one_busy_sample_in_sixteen():
    from machine_load import summarize, violations

    idle = {"other_cpu_share": 0.02, "other_gpu_processes": 0}
    assert any("95th" in v for v in violations(summarize([idle] * 15 + [dict(idle, other_cpu_share=0.9)])))
