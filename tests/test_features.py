import numpy as np
import pandas as pd
import pytest
from scipy.stats import kurtosis, skew

from cycleledger.features import (
    CellData,
    cell_features,
    checkpoint_features,
    checkpoints_for,
    delta_q_stats,
    dqdv,
    main_peak,
    needed_curve_cycles,
    pick_cycle,
)
from cycleledger.settings import Checkpoints, EarlyPrediction

EP = EarlyPrediction(cycle_a_index=9, cycle_b_index=99, substitute_within=5)
CP = Checkpoints(start=100, step=50, window=90, max_cycle=2000)
GRID = np.linspace(3.5, 2.0, 200)


def test_delta_q_stats_use_matlab_conventions():
    rng = np.random.default_rng(0)
    d = -np.abs(rng.normal(0.01, 0.005, 500))
    stats = delta_q_stats(d)
    assert stats["log_var_dq"] == pytest.approx(np.log10(np.var(d, ddof=1)))
    assert stats["log_abs_min_dq"] == pytest.approx(np.log10(abs(d.min())))
    assert stats["log_abs_skew_dq"] == pytest.approx(np.log10(abs(skew(d, bias=True))))
    assert stats["log_abs_kurt_dq"] == pytest.approx(np.log10(kurtosis(d, fisher=False, bias=True)))


def test_delta_q_stats_are_missing_without_data():
    assert all(np.isnan(v) for v in delta_q_stats(np.full(5, np.nan)).values())


def test_dqdv_of_a_linear_curve_is_its_slope_and_peak_is_found():
    q = 0.5 * (3.5 - GRID)  # 0.5 Ah per volt
    np.testing.assert_allclose(dqdv(q, GRID), -0.5, atol=1e-9)
    bump = 0.5 * (3.5 - GRID) + 0.2 / (1 + np.exp(-(3.25 - GRID) / 0.01))  # step near 3.25 V
    v, height = main_peak(dqdv(bump, GRID), GRID)
    assert v == pytest.approx(3.25, abs=0.02)
    assert height > 0.5


def test_pick_cycle_never_looks_past_the_prediction_cycle():
    usable = {97, 98, 101}.__contains__
    assert pick_cycle(99, usable, within=5, latest=99) == 98
    assert pick_cycle(99, lambda c: c > 99, within=5, latest=99) is None
    assert pick_cycle(9, lambda c: c == 11, within=5, latest=99) == 11


def test_checkpoints_stop_before_end_of_life():
    assert checkpoints_for(260, 300, CP) == [100, 150, 200, 250]
    assert checkpoints_for(250, 300, CP) == [100, 150, 200]
    assert checkpoints_for(float("nan"), 300, CP) == []
    assert checkpoints_for(900, 160, CP) == [100, 150]  # only cycles that exist
    needed = needed_curve_cycles([100], EP, CP)
    assert {9, 99}.issubset(needed) and min(needed) == 4 and max(needed) == 104


def make_cell(n: int = 160, flagged: set[int] | None = None) -> CellData:
    idx = np.arange(n)
    q = 1.07 - 3e-4 * idx
    summary = pd.DataFrame(
        {
            "q_discharge_ah": q,
            "internal_resistance_ohm": 0.016 + 1e-5 * idx,
            "temp_avg_c": np.full(n, 31.0),
            "charge_time_min": np.full(n, 10.0),
        },
        index=pd.Index(idx, name="cycle_index"),
    )
    summary.loc[0, "charge_time_min"] = 40.0  # the odd first cycle
    curves = {int(c): q[c] * ((3.5 - GRID) / 1.5) ** (0.8 + 1e-3 * c) for c in idx}
    return CellData(summary, curves, GRID, flagged or set())


def test_cell_features_values():
    data = make_cell()
    row = cell_features(data, "none", EP)
    assert (row["cycle_a"], row["cycle_b"]) == (9, 99)
    assert row["qd_cycle2"] == pytest.approx(1.07 - 3e-4)
    assert row["slope_2_100"] == pytest.approx(-3e-4)
    assert row["intercept_2_100"] == pytest.approx(1.07 + 3e-4)  # cycle number 0 = index -1
    assert row["ir_100_minus_2"] == pytest.approx(98 * 1e-5)
    assert row["charge_time_first5"] == pytest.approx((40 + 4 * 10) / 5)
    assert row["temp_mean_2_100"] == pytest.approx(31.0)
    assert np.isfinite(row["log_var_dq"]) and np.isfinite(row["dqdv_peak_v_a"])


def test_exclude_policy_skips_flagged_cycles_without_looking_ahead():
    data = make_cell(flagged={0, 99})
    row = cell_features(data, "exclude", EP)
    assert row["cycle_b"] == 98  # nearest clean cycle at or before 99
    assert row["charge_time_first5"] == pytest.approx(10.0)  # flagged first cycle left out
    strict = cell_features(make_cell(flagged={0, 99}), "none", EP)
    assert strict["cycle_b"] == 99  # 'none' ignores the flags


def test_checkpoint_features_only_use_cycles_up_to_k():
    data = make_cell()
    row = checkpoint_features(data, 150, "none", CP, within=5)
    assert row["qd_k"] == pytest.approx(1.07 - 3e-4 * 149)
    assert row["slope_last10"] == pytest.approx(-3e-4)
    truncated = make_cell()
    truncated.curve_cycles = {c: v for c, v in truncated.curve_cycles.items() if c <= 149}
    again = checkpoint_features(truncated, 150, "none", CP, within=5)
    assert again == pytest.approx(row)  # nothing after cycle 150 was needed
