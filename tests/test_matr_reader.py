import numpy as np
import pytest

from cycleledger.sources.matr import BATCHES, MatrBatchReader, parse_key

from conftest import POINTS
from fake_matr import discharge_curve


def test_reads_cells_policy_and_summary(fake_root):
    path = fake_root / "raw" / "matr" / BATCHES["b1"].filename
    with MatrBatchReader(path, "b1") as reader:
        assert len(reader) == 3
        assert reader.keys() == ["b1c0", "b1c1", "b1c2"]
        cell = reader.read_cell(1)
    assert cell.charge_policy == "3.6C(80%)-3.6C"
    assert cell.cycle_life_raw == 11
    assert cell.n_summary_rows == 12
    assert cell.n_cycles == 12
    np.testing.assert_allclose(cell.summary["cycle_number"], np.arange(1, 13))
    np.testing.assert_allclose(cell.summary["q_discharge_ah"][:2], [1.07, 1.05])


def test_curves_match_the_generating_curve(fake_root):
    path = fake_root / "raw" / "matr" / BATCHES["b1"].filename
    with MatrBatchReader(path, "b1") as reader:
        cell = reader.read_cell(0)
    grid = np.linspace(3.5, 2.0, POINTS)
    np.testing.assert_allclose(
        cell.curves[3]["q_discharge_interp_ah"], discharge_curve(1.07 - 3 * 2e-4, grid)
    )


def test_matlab_empty_arrays_and_column_vectors(fake_root):
    path = fake_root / "raw" / "matr" / BATCHES["b3"].filename
    with MatrBatchReader(path, "b3") as reader:
        cell = reader.read_cell(0, timeseries=True)
    # MATLAB stores an empty array as its dimensions [0, 0]; that must read as empty, not as zeros.
    assert cell.curves[0]["q_discharge_interp_ah"].size == 0
    assert cell.timeseries[0]["voltage_v"].size == 0
    # Column-vector storage reads the same as row-vector storage.
    assert cell.curves[1]["q_discharge_interp_ah"].shape == (POINTS,)


def test_missing_cycle_life_reads_as_nan(fake_root):
    path = fake_root / "raw" / "matr" / BATCHES["b2"].filename
    with MatrBatchReader(path, "b2") as reader:
        assert np.isnan(reader.read_cell(0).cycle_life_raw)


def test_parse_key():
    assert parse_key("b2c15") == ("b2", 15)
    with pytest.raises(ValueError):
        parse_key("x1c2")


def test_reads_channel_barcode_and_stored_grid(tmp_path):
    from fake_matr import FakeCell, write_fake_batch

    path = write_fake_batch(
        tmp_path / "b.mat", [FakeCell(5, channel_id=13, barcode="EL150800460514")], extras=True
    )
    with MatrBatchReader(path, "b1") as reader:
        cell = reader.read_cell(0)
    assert cell.channel_id == "13"
    assert cell.barcode == "EL150800460514"
    np.testing.assert_allclose(cell.vdlin, np.linspace(3.5, 2.0, POINTS))


def test_files_without_the_optional_fields_still_read(fake_root):
    path = fake_root / "raw" / "matr" / BATCHES["b2"].filename
    with MatrBatchReader(path, "b2") as reader:
        cell = reader.read_cell(0)
    assert cell.channel_id is None and cell.barcode is None and cell.vdlin is None
