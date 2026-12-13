"""Shared fixtures: a complete fake MATR data root with three batch files and test rules."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from cycleledger.sources.matr import BATCHES  # noqa: E402

from fake_matr import FakeCell, write_fake_batch  # noqa: E402

POINTS = 50

TEST_COHORT = """\
name: test-cohort
stitch:
  - {target: b1c0, continuation: b2c1, add_len: 8}
exclude:
  b1c2: "test exclusion"
  b3c1: "test exclusion"
end_of_life_threshold_ah: 0.88
official_split:
  primary_batches: [b1, b2]
  secondary_test_batch: b3
  extra_test_position: 83
voltage_grid:
  start_v: 3.5
  stop_v: 2.0
  points: 50
  status: test grid
"""

# Batch layout used by the tests:
#   b1c0  12 cycles, stitched with b2c1 (8 cycles); slow fade, never reaches end of life
#   b1c1  12 cycles, fast fade, crosses 0.88 Ah at 1-based cycle 11
#   b1c2  excluded
#   b2c0  ordinary cell; b2c1 is b1c0's continuation, not a separate cell
#   b3c0  first cycle stored as MATLAB-empty arrays, vectors stored as columns
#   b3c1  excluded
LAYOUT = {
    "b1": [
        FakeCell(12, cycle_life=30),
        FakeCell(12, cycle_life=11, fade_per_cycle=0.02),
        FakeCell(12),
    ],
    "b2": [FakeCell(12), FakeCell(8)],
    "b3": [FakeCell(12, empty_first_cycle=True, column_vectors=True), FakeCell(6)],
}


@pytest.fixture()
def fake_root(tmp_path: Path) -> Path:
    raw = tmp_path / "data" / "raw" / "matr"
    raw.mkdir(parents=True)
    for tag, cells in LAYOUT.items():
        write_fake_batch(raw / BATCHES[tag].filename, cells, points=POINTS)
    return tmp_path / "data"


@pytest.fixture()
def test_cohort(tmp_path: Path) -> Path:
    path = tmp_path / "test_cohort.yaml"
    path.write_text(TEST_COHORT, encoding="utf-8")
    return path


@pytest.fixture()
def no_checksums(tmp_path: Path) -> Path:
    """A checksum file that doesn't exist yet, so fake files aren't compared to real pins."""
    return tmp_path / "checksums" / "matr.sha256"
