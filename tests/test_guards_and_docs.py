import pandas as pd
import pytest

from cycleledger.gridcheck import check_voltage_grid
from cycleledger.paths import PROJECT_ROOT
from cycleledger.provenance import sha256_bytes
from cycleledger.schema import CYCLES, render_markdown, validate_frame
from cycleledger.sources.matr import BATCHES
from cycleledger.splits import LeakageError, assert_disjoint


def test_leakage_guard():
    assert_disjoint(train=["a", "b"], test=["c"])
    with pytest.raises(LeakageError, match="'train' and 'test'"):
        assert_disjoint(train=["a", "b"], test=["b", "c"])


def test_schema_catches_duplicate_keys_and_missing_values():
    frame = pd.DataFrame({c: [None, None] for c in CYCLES.column_names})
    frame["cell_id"] = ["x", "x"]
    frame["cycle_index"] = [0, 0]
    frame["segment"] = [0, 0]
    errors = validate_frame(frame, CYCLES)
    assert any("duplicate primary-key" in e for e in errors)
    frame.loc[1, "cycle_index"] = 1
    frame.loc[0, "segment"] = None
    assert any("segment" in e for e in validate_frame(frame, CYCLES))


def test_sha256_known_value():
    assert sha256_bytes(b"abc").startswith("ba7816bf8f01cfea")


def test_schema_docs_are_up_to_date():
    docs = (PROJECT_ROOT / "docs" / "schema.md").read_text(encoding="utf-8")
    assert docs == render_markdown(), (
        "docs/schema.md is out of date: run `uv run cycleledger schema > docs/schema.md`"
    )


def test_grid_check_finds_the_generating_grid(fake_root):
    path = fake_root / "raw" / "matr" / BATCHES["b1"].filename
    report = check_voltage_grid(path, "b1", positions=[0, 1], cycles=(1, 5), points=50)
    assert report["best_grid"] == "3.5-2.0"
    assert report["n_comparisons"] == 4
