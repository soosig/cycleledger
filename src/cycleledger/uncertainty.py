"""Prediction intervals for cycle life, and whether they hold up when the data shifts.

Two methods, both fitted on log10 cycle life and turned back into cycles at the end (the
transform is monotone, so an interval's coverage is unchanged by it):
  * CV+ (Barber et al., "Predictive inference with the jackknife+", Ann. Stat. 2021): K
    elastic-net fits, each leaving out one fold; the interval for a new cell combines every
    fold model's prediction with the out-of-fold errors of the cells that model didn't see.
    When training and test cells are exchangeable, coverage is at least 1 - 2*alpha whatever
    the model (minus a small term for K folds), and close to 1 - alpha in practice.
  * A Gaussian process with an RBF kernel plus a white-noise term, whose posterior mean and
    standard deviation give a normal interval. Its coverage depends on the kernel being right.

Coverage is measured where exchangeability holds (random splits of all cohort cells) and where
it doesn't (the paper's test1 and test2, and the sealed external set), to show how much of the
nominal coverage survives a change of batch or lab.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from cycleledger.jsonio import write_json
from cycleledger.ledger import Ledger
from cycleledger.models import FEATURE_SETS, make_model, to_cycles
from cycleledger.paths import processed_dir, results_dir
from cycleledger.provenance import input_ref, record_artifact
from cycleledger.settings import AnalysisConfig, load_analysis
from cycleledger.splits import assert_disjoint

METHODS = ("cv_plus", "gaussian_process")


def cv_plus(
    X: np.ndarray,
    y: np.ndarray,
    X_new: np.ndarray,
    alphas: tuple[float, ...],
    *,
    folds: int = 5,
    seed: int = 0,
) -> dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """CV+ intervals at each miscoverage level: {alpha: (point, lower, upper)} in y's units."""
    n = len(y)
    folds = min(folds, n)
    fold_of = np.empty(n, dtype=int)
    residual = np.empty(n)
    fold_predictions = np.empty((folds, len(X_new)))
    for f, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(X)):
        model = make_model("elastic_net", seed=seed, n_rows=len(tr))
        model.fit(X[tr], y[tr])
        residual[te] = np.abs(y[te] - model.predict(X[te]))
        fold_of[te] = f
        fold_predictions[f] = model.predict(X_new)
    mu = fold_predictions[fold_of]  # (n, n_new): each training cell's out-of-fold model
    low_values = np.sort(mu - residual[:, None], axis=0)
    high_values = np.sort(mu + residual[:, None], axis=0)
    point = fold_predictions.mean(axis=0)
    out = {}
    for alpha in alphas:
        k_high = math.ceil((1 - alpha) * (n + 1))
        k_low = math.floor(alpha * (n + 1))
        upper = high_values[k_high - 1] if k_high <= n else np.full(len(X_new), np.inf)
        lower = low_values[k_low - 1] if k_low >= 1 else np.full(len(X_new), -np.inf)
        out[alpha] = (point, lower, upper)
    return out


def gaussian_process(seed: int = 0) -> Pipeline:
    """GP on standardised features: one shared RBF length scale plus a noise term.

    One length scale for all features (rather than one per feature) and a small floor on the
    noise keep the fit from becoming overconfident with a few dozen training cells.
    """
    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(1.0, (1e-2, 1e2)) + WhiteKernel(
        0.1, (1e-3, 1e1)
    )
    regressor = GaussianProcessRegressor(
        kernel=kernel, normalize_y=True, n_restarts_optimizer=5, random_state=seed
    )
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), regressor)


def gp_intervals(
    X: np.ndarray, y: np.ndarray, X_new: np.ndarray, alphas: tuple[float, ...], *, seed: int = 0
) -> dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    model = gaussian_process(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # expected with few training cells
        model.fit(X, y)
    mean, sd = model.predict(X_new, return_std=True)
    out = {}
    for alpha in alphas:
        z = norm.ppf(1 - alpha / 2)
        out[alpha] = (mean, mean - z * sd, mean + z * sd)
    return out


def intervals(method: str, X, y, X_new, alphas, *, folds: int, seed: int):
    if method == "cv_plus":
        return cv_plus(X, y, X_new, alphas, folds=folds, seed=seed)
    if method == "gaussian_process":
        return gp_intervals(X, y, X_new, alphas, seed=seed)
    raise ValueError(f"Unknown method {method!r}")


def coverage_summary(observed: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict:
    """Share of cells inside their interval, and how wide the intervals are, in cycles."""
    observed = np.asarray(observed, float)
    inside = (observed >= lower) & (observed <= upper)
    width = upper - lower
    finite = np.isfinite(width)
    return {
        "n": int(observed.size),
        "coverage": float(inside.mean()) if observed.size else float("nan"),
        "mean_width": float(width[finite].mean()) if finite.any() else float("inf"),
        "median_width": float(np.median(width[finite])) if finite.any() else float("inf"),
        "share_unbounded": float(1 - finite.mean()) if observed.size else float("nan"),
    }


def interval_rows(
    test: pd.DataFrame, result: dict, observed_col: str, **labels
) -> list[pd.DataFrame]:
    rows = []
    for alpha, (point, lower, upper) in result.items():
        frame = pd.DataFrame(
            {
                "cell_id": test["cell_id"].to_numpy(),
                "observed": test[observed_col].to_numpy(float),
                "predicted": to_cycles(point),
                "lower": to_cycles(lower),
                "upper": to_cycles(upper),
                "alpha": alpha,
            }
        )
        for key, value in labels.items():
            frame[key] = value
        rows.append(frame)
    return rows


@dataclass
class UncertaintyResult:
    json_path: Path
    intervals_path: Path


def run_uncertainty(
    root: Path,
    *,
    version: str,
    analysis: AnalysisConfig | None = None,
    log: Callable[[str], None] = print,
) -> UncertaintyResult:
    analysis = analysis or load_analysis()
    u, m = analysis.uncertainty, analysis.models
    columns = list(FEATURE_SETS[u.feature_set])
    ledger = Ledger(root, version)
    features = ledger.table("matr", "features_cell")
    data = features[
        (features["qc_policy"] == m.primary_qc_policy) & features["log10_label"].notna()
    ].reset_index(drop=True)
    log(f"Uncertainty on {len(data)} cells with the '{u.feature_set}' features")

    def run(train: pd.DataFrame, test: pd.DataFrame, setting: str, repeat: int = 0):
        assert_disjoint(train=train["cell_id"], test=test["cell_id"])
        X, y = train[columns].to_numpy(float), train["log10_label"].to_numpy(float)
        X_new = test[columns].to_numpy(float)
        found = {}
        for method in METHODS:
            res = intervals(
                method, X, y, X_new, u.alphas, folds=u.cv_plus_folds, seed=m.random_seed + repeat
            )
            found[method] = res
            frames.extend(
                interval_rows(
                    test, res, "label_cycles", method=method, setting=setting, repeat=repeat
                )
            )
        return found

    frames: list[pd.DataFrame] = []
    report: dict = {
        "dataset_version": version,
        "feature_set": u.feature_set,
        "features": columns,
        "alphas": list(u.alphas),
        "settings": vars(u),
        "results": {},
    }

    train = data[data["official_split"] == "train"]
    for test_name in ("test1", "test2"):
        test = data[data["official_split"] == test_name]
        if len(train) < 5 or test.empty:
            continue
        found = run(train, test, test_name)
        report["results"][test_name] = {
            method: {
                str(alpha): coverage_summary(test["label_cycles"], to_cycles(lo), to_cycles(hi))
                for alpha, (_, lo, hi) in res.items()
            }
            for method, res in found.items()
        }

    rng = np.random.default_rng(m.random_seed)
    pooled: dict[str, dict[float, list[dict]]] = {
        method: {a: [] for a in u.alphas} for method in METHODS
    }
    n_test = max(1, int(round(u.random_test_fraction * len(data))))
    if len(data) - n_test >= 5:
        for repeat in range(u.random_splits):
            order = rng.permutation(len(data))
            test, train_r = data.iloc[order[:n_test]], data.iloc[order[n_test:]]
            found = run(train_r, test, "random_split", repeat)
            for method, res in found.items():
                for alpha, (_, lo, hi) in res.items():
                    pooled[method][alpha].append(
                        coverage_summary(test["label_cycles"], to_cycles(lo), to_cycles(hi))
                    )
        report["results"]["random_split"] = {
            method: {
                str(alpha): {
                    "n_splits": len(items),
                    "n_per_split": n_test,
                    "coverage": float(np.mean([i["coverage"] for i in items])),
                    "coverage_sd": float(np.std([i["coverage"] for i in items], ddof=1))
                    if len(items) > 1
                    else float("nan"),
                    "median_width": float(np.median([i["median_width"] for i in items])),
                }
                for alpha, items in per_alpha.items()
            }
            for method, per_alpha in pooled.items()
        }

    out = results_dir(root, version)
    out.mkdir(parents=True, exist_ok=True)
    json_path = write_json(out / "uncertainty.json", report)
    intervals_frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    intervals_path = out / "intervals.parquet"
    intervals_frame.to_parquet(intervals_path, index=False)
    inputs = [input_ref(processed_dir("matr", root, version) / "features_cell.parquet", root)]
    params = {"uncertainty": vars(u), "qc_policy": m.primary_qc_policy, "seed": m.random_seed}
    record_artifact(json_path, inputs=inputs, parameters=params, root=root)
    record_artifact(
        intervals_path, inputs=inputs, parameters=params, n_rows=len(intervals_frame), root=root
    )
    for setting, methods in report["results"].items():
        for method, by_alpha in methods.items():
            for alpha, s in by_alpha.items():
                log(
                    f"  {setting:<13} {method:<16} {100 * (1 - float(alpha)):.0f}% interval: "
                    f"coverage {s['coverage']:.2f}"
                )
    return UncertaintyResult(json_path, intervals_path)
