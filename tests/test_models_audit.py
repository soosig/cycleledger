import numpy as np
import pandas as pd
import pytest

from cycleledger.audit import row_level
from cycleledger.models import FEATURE_SETS, bootstrap_ci, inner_splits, make_model, mape, rmse
from cycleledger.settings import Models
from cycleledger.uncertainty import coverage_summary, cv_plus, gp_intervals

FAST = Models(
    random_seed=0,
    primary_qc_policy="exclude",
    cv_folds=4,
    cv_repeats=2,
    bootstrap_resamples=200,
    random_forest_trees=40,
)


def test_metrics_and_bootstrap():
    observed = np.array([100.0, 200.0, 300.0, 400.0])
    predicted = observed * 1.1
    assert rmse(observed, predicted) == pytest.approx(np.sqrt(np.mean((0.1 * observed) ** 2)))
    assert mape(observed, predicted) == pytest.approx(10.0)
    low, high = bootstrap_ci(observed, predicted, n_resamples=500)
    assert low <= rmse(observed, predicted) <= high


def test_inner_splits_keep_groups_together():
    groups = np.repeat(["a", "b", "c", "d", "e", "f"], 3)
    for train, test in inner_splits(len(groups), groups, seed=0, folds=3):
        assert not set(groups[train]) & set(groups[test])


def test_unknown_model_and_feature_sets():
    with pytest.raises(ValueError):
        make_model("svm")
    assert FEATURE_SETS["variance"] == ("log_var_dq",)
    assert set(FEATURE_SETS["full"]) < set(FEATURE_SETS["full_dqdv"])


def leaky_rows(n_cells: int = 24, per_cell: int = 12, seed: int = 0) -> pd.DataFrame:
    """Rows whose target depends on a cell-specific constant that the features only reveal
    through an identifying signature, so memorising cells pays off only in a leaky split."""
    rng = np.random.default_rng(seed)
    frames = []
    for c in range(n_cells):
        offset = rng.normal(0, 0.25)  # unpredictable from the features
        signature = rng.uniform(-3e-4, -1e-4)  # but every row of the cell carries it
        k = np.arange(per_cell) * 50 + 100
        frames.append(
            pd.DataFrame(
                {
                    "cell_id": f"c{c}",
                    "qc_policy": "exclude",
                    "batch": f"b{c % 3}",
                    "k": k,
                    "log_var_dq_window": rng.normal(-4, 0.01, per_cell),
                    "log_abs_min_dq_window": rng.normal(-2, 0.01, per_cell),
                    "qd_k": 1.05 - 1e-4 * k,
                    "slope_last10": np.full(per_cell, signature),
                    "log10_rul": 3.0 + offset - 0.0005 * k,
                }
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    frame["rul_cycles"] = 10 ** frame["log10_rul"]
    return frame


def test_row_level_audit_detects_leakage():
    result, predictions = row_level(leaky_rows(), "exclude", FAST, log=lambda _: None)
    forest = result["models"]["random_forest"]
    assert forest["random_rows"]["share_of_test_rows_whose_cell_is_in_training"] == 1.0
    assert forest["inflation_ratio"] > 1.3  # memorised cells look better in random splits
    schemes = {p["scheme"].iloc[0] for p in predictions}
    assert schemes == {"random_rows", "grouped_by_cell", "leave_one_batch_out"}


def test_cv_plus_covers_at_the_nominal_rate_on_exchangeable_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 3))
    y = X @ np.array([0.5, -0.2, 0.1]) + rng.normal(0, 0.3, 400)
    res = cv_plus(X[:250], y[:250], X[250:], (0.2,), folds=5, seed=0)
    _, lower, upper = res[0.2]
    covered = np.mean((y[250:] >= lower) & (y[250:] <= upper))
    assert 0.72 <= covered <= 0.92


def test_gp_intervals_are_ordered_and_coverage_summary_counts():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 2))
    y = np.sin(X[:, 0]) + rng.normal(0, 0.1, 60)
    res = gp_intervals(X[:40], y[:40], X[40:], (0.2, 0.1))
    point, lo80, hi80 = res[0.2]
    _, lo90, hi90 = res[0.1]
    assert np.all(lo90 <= lo80) and np.all(lo80 <= point) and np.all(hi80 <= hi90)
    summary = coverage_summary(np.array([1.0, 5.0]), np.array([0.0, 0.0]), np.array([2.0, 2.0]))
    assert summary["coverage"] == 0.5 and summary["median_width"] == 2.0
