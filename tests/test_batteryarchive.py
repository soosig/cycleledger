from pathlib import Path

import numpy as np
import pytest

from cycleledger.sources import batteryarchive as ba

from synthetic import snl_frame


def test_parse_name():
    cell = ba.parse_name(Path("x/SNL_18650_LFP_25C_0-100_0.5-1C_a_timeseries.csv"))
    assert cell.name == "SNL_18650_LFP_25C_0-100_0.5-1C_a"
    assert (cell.chemistry, cell.temp_c, cell.soc_window) == ("LFP", 25.0, "0-100")
    assert (cell.charge_c, cell.discharge_c, cell.replicate) == (0.5, 1.0, "a")
    assert cell.condition == "25C_0-100_0.5-1C"
    assert ba.parse_name(Path("notes.csv")) is None


def test_curve_on_grid_is_monotone_zero_above_start_and_undefined_below_end():
    grid = np.linspace(3.5, 2.0, 31)
    voltage = np.linspace(3.3, 2.5, 50) + np.r_[0, 0.004, np.zeros(48)]  # a small upward blip
    capacity = np.linspace(0.0, 0.8, 50)
    curve = ba.curve_on_grid(voltage, capacity, grid)
    assert np.all(curve[grid > 3.3] == 0)
    assert np.all(np.isnan(curve[grid < 2.5]))
    inside = curve[np.isfinite(curve)]
    assert np.all(np.diff(inside) >= 0)


def test_end_of_life_ignores_a_single_low_cycle():
    q = np.r_[np.full(10, 1.0), 0.5, np.full(10, 0.95), np.full(5, 0.87)]
    assert ba.end_of_life(q, 0.88, smoothing=5) == 22
    assert ba.end_of_life(np.full(10, 1.0), 0.88, smoothing=5) is None


def test_streaming_reader_handles_chunk_boundaries(tmp_path):
    path = tmp_path / "SNL_18650_LFP_25C_0-100_0.5-1C_a_timeseries.csv"
    snl_frame(12, 200, 1.0, check_every=5).to_csv(path, index=False)
    whole = list(ba.iter_cycles(path, chunksize=10_000))
    pieces = list(ba.iter_cycles(path, chunksize=7))  # cycles split across many chunks
    assert [c for c, _ in whole] == [c for c, _ in pieces] == list(range(1, 13))
    for (_, a), (_, b) in zip(whole, pieces, strict=True):
        np.testing.assert_array_equal(a["voltage_v"], b["voltage_v"])


def test_a_cycle_split_by_another_is_refused(tmp_path):
    path = tmp_path / "SNL_18650_LFP_25C_0-100_0.5-1C_a_timeseries.csv"
    frame = snl_frame(2, 200, 1.0)  # 55 rows per cycle
    frame = frame.iloc[list(range(0, 30)) + list(range(55, 110)) + list(range(30, 55))]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="not contiguous"):
        list(ba.iter_cycles(path, chunksize=40))


def test_read_cell_finds_sign_regular_cycles_and_capacity(tmp_path):
    path = tmp_path / "SNL_18650_LFP_25C_0-100_0.5-2C_a_timeseries.csv"
    snl_frame(30, 200, 2.0, check_every=10).to_csv(path, index=False)
    cell = ba.parse_name(path)
    read = ba.read_cell(cell, np.linspace(3.5, 2.0, 60))
    assert read.sign == -1.0
    regular = [c for c in read.cycles if ba.is_regular(c, cell, 1.1, 0.15)]
    assert len(read.cycles) == 30 and len(regular) == 27  # cycles 10, 20, 30 are diagnostics
    # the fake discharge starts at 3.45 V, so the capacity above that voltage is not counted
    assert regular[0].q_discharge_ah == pytest.approx(1.07 * (1 - (0.05 / 1.5) ** 0.8), abs=1e-3)
    assert regular[0].discharge_current_a == pytest.approx(2.2)
    assert regular[0].charge_time_min == pytest.approx(14.0)  # 15 samples, 60 s apart
