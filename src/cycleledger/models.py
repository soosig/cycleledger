"""Models, feature sets and error metrics shared by the audit, uncertainty and the sealed test.

Models predict log10 cycle life (or log10 remaining cycles), as Severson et al. (2019) did;
errors are reported in cycles after transforming back. Every model is a scikit-learn pipeline
whose preprocessing (median imputation, standardisation) is fitted on training rows only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

# Feature sets of Severson et al. (2019), Table 1, plus one that adds dQ/dV peak features.
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "variance": ("log_var_dq",),
    "discharge": (
        "log_abs_min_dq",
        "log_var_dq",
        "log_abs_skew_dq",
        "log_abs_kurt_dq",
        "qd_cycle2",
        "qd_max_minus_cycle2",
    ),
    "full": (
        "log_abs_min_dq",
        "log_var_dq",
        "slope_2_100",
        "intercept_2_100",
        "qd_cycle2",
        "charge_time_first5",
        "temp_mean_2_100",
        "ir_min_2_100",
        "ir_100_minus_2",
    ),
}
FEATURE_SETS["full_dqdv"] = FEATURE_SETS["full"] + ("dqdv_peak_shift_v", "dqdv_peak_height_ratio")
CHECKPOINT_FEATURES: tuple[str, ...] = (
    "k",
    "log_var_dq_window",
    "log_abs_min_dq_window",
    "qd_k",
    "slope_last10",
)
MODELS = ("elastic_net", "random_forest")
L1_RATIOS = (0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0)


def inner_splits(n_rows: int, groups: Sequence | None, seed: int, folds: int = 5):
    """Cross-validation splits for tuning inside a training set; grouped when groups are given."""
    if groups is not None:
        n_groups = len(set(groups))
        splitter = GroupKFold(n_splits=min(folds, n_groups), shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(n_rows), groups=groups))
    return list(KFold(min(folds, n_rows), shuffle=True, random_state=seed).split(np.zeros(n_rows)))


def make_model(
    name: str,
    *,
    seed: int = 0,
    n_trees: int = 300,
    n_rows: int | None = None,
    groups: Sequence | None = None,
) -> Pipeline:
    """A fresh, unfitted pipeline. For the elastic net, `n_rows`/`groups` set its tuning folds."""
    if name == "elastic_net":
        cv = inner_splits(n_rows, groups, seed) if n_rows is not None else 5
        regressor = ElasticNetCV(
            l1_ratio=list(L1_RATIOS), cv=cv, max_iter=50_000, random_state=seed
        )
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), regressor)
    if name == "random_forest":
        regressor = RandomForestRegressor(
            n_estimators=n_trees, min_samples_leaf=2, random_state=seed, n_jobs=-1
        )
        return make_pipeline(SimpleImputer(strategy="median"), regressor)
    raise ValueError(f"Unknown model {name!r}; choose from {', '.join(MODELS)}")


def to_cycles(log10_values: np.ndarray) -> np.ndarray:
    return np.power(10.0, np.asarray(log10_values, dtype=float))


def rmse(observed: np.ndarray, predicted: np.ndarray) -> float:
    observed, predicted = np.asarray(observed, float), np.asarray(predicted, float)
    return float(np.sqrt(np.mean((predicted - observed) ** 2)))


def mae(observed: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(predicted, float) - np.asarray(observed, float))))


def mape(observed: np.ndarray, predicted: np.ndarray) -> float:
    observed, predicted = np.asarray(observed, float), np.asarray(predicted, float)
    return float(np.mean(np.abs(predicted - observed) / observed) * 100)


def bootstrap_ci(
    observed: np.ndarray,
    predicted: np.ndarray,
    metric=rmse,
    *,
    n_resamples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of `metric` over resamples of the test rows."""
    observed, predicted = np.asarray(observed, float), np.asarray(predicted, float)
    n = len(observed)
    if n < 2 or n_resamples < 1:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    values = np.array([metric(observed[i], predicted[i]) for i in idx])
    tail = (1 - level) / 2 * 100
    return float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail))


def summary(observed: np.ndarray, predicted: np.ndarray, *, n_resamples: int, seed: int) -> dict:
    """RMSE (with a bootstrap interval), MAE and MAPE, all in cycles."""
    observed, predicted = np.asarray(observed, float), np.asarray(predicted, float)
    if len(observed) == 0:
        return {"n": 0}
    low, high = bootstrap_ci(observed, predicted, n_resamples=n_resamples, seed=seed)
    return {
        "n": len(observed),
        "rmse": rmse(observed, predicted),
        "rmse_ci95": [low, high],
        "mae": mae(observed, predicted),
        "mape": mape(observed, predicted),
    }
