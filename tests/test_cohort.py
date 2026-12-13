import numpy as np

from cycleledger.cohort import (
    SplitRule,
    cycle_life_matlab,
    cycle_life_py,
    load_cohort,
    official_split,
    stitch,
)
from cycleledger.paths import cohort_file
from cycleledger.sources.matr import BATCHES, MatrBatchReader


def test_shipped_cohort_rules_describe_124_cells():
    cfg = load_cohort(cohort_file("matr"))
    assert len(cfg.stitches) == 5
    assert len(cfg.exclusions) == 11
    # 46 + 48 + 46 records; 5 batch-2 records are continuations; 11 cells excluded -> 124.
    assert 46 + 48 + 46 - len(cfg.continuation_keys) - len(cfg.exclusions) == 124
    assert cfg.voltage_grid.points == 1000


def test_paper_split_sizes_are_reproduced():
    # The loaders' order: 41 batch-1 cells, then 43 batch-2 cells, then 40 batch-3 cells.
    keys = [f"b1c{i}" for i in range(41)] + [f"b2c{i}" for i in range(43)]
    keys += [f"b3c{i}" for i in range(40)]
    labels = official_split(keys, SplitRule(("b1", "b2"), "b3", 83))
    counts = {s: list(labels.values()).count(s) for s in ("train", "test1", "test2")}
    assert counts == {"train": 41, "test1": 43, "test2": 40}
    assert labels[keys[83]] == "test1"  # the hardcoded extra test position


def test_matlab_label_reproduces_loader_logic():
    q = np.array([1.0, 0.95, 0.87, 0.90, 0.86])
    assert cycle_life_matlab(q, n_cycles=5, threshold_ah=0.88) == 3.0  # first 1-based dip
    q_alive = np.array([1.0, 0.87, 0.95])  # dips, but last value is above the threshold
    assert cycle_life_matlab(q_alive, n_cycles=3, threshold_ah=0.88) == 4.0  # quirk kept
    assert cycle_life_py(30.0, 8) == 38.0
    assert cycle_life_py(30.0, None) == 30.0


def test_stitch_appends_and_offsets(fake_root):
    raw = fake_root / "raw" / "matr"
    with (
        MatrBatchReader(raw / BATCHES["b1"].filename, "b1") as r1,
        MatrBatchReader(raw / BATCHES["b2"].filename, "b2") as r2,
    ):
        joined = stitch(r1.read_cell(0), r2.read_cell(1))
    assert joined.n_summary_rows == 20
    assert joined.n_cycles == 20
    # Continuation cycle numbers (1..8) are offset by the target's 12 summary rows.
    np.testing.assert_allclose(joined.summary["cycle_number"][12:], np.arange(13, 21))
    assert joined.segment.tolist() == [0] * 12 + [1] * 8
    assert joined.curve_segment == [0] * 12 + [1] * 8
