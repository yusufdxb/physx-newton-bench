import shutil
from pathlib import Path

import pytest

from config_validator import DEFAULT_PRESET, load_arm, load_yaml

ROOT = Path(__file__).resolve().parents[1]
RESOLVED = ROOT / "configs" / "resolved"


@pytest.fixture
def preset():
    return load_yaml(DEFAULT_PRESET)


@pytest.fixture
def arms():
    """The pair resolved by Isaac Lab for seed 0 with the preset overrides."""
    return load_arm(RESOLVED, "physx"), load_arm(RESOLVED, "newton")


@pytest.fixture
def resolved_copy(tmp_path):
    return Path(shutil.copytree(RESOLVED, tmp_path / "resolved"))
