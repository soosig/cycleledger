"""Leakage audit: how much does the way data is split change the error a model reports?

Task A, one row per cell (features_cell), three ways to test the same models:
  * the paper's split: fit on the 41 training cells, test on test1 and test2;
  * repeated random K-fold over cells: every cell is tested once per repeat;
  * leave-one-batch-out: fit on two batches, test on the third.
Cells are separate rows here, so all three are honest; they differ in how far the test cells
are from the training cells, which shows how much a single headline number depends on the split.

Task B, many rows per cell (features_checkpoint): predicting remaining cycles at checkpoints.
  * random K-fold over rows: rows of the same cell land in training and test (leaky by design);
  * K-fold grouped by cell: every cell is entirely in training or entirely in test;
  * leave-one-batch-out.
The ratio of the grouped error to the random-row error is the optimism a row-level split hides.
Every honest split is checked with `assert_disjoint` before a model is fitted.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold

from cycleledger.features import POLICIES
from cycleledger.jsonio import write_json
from cycleledger.ledger import Ledger
from cycleledger.models import (
    CHECKPOINT_FEATURES,
    FEATURE_SETS,
    MODELS,
    make_model,
    rmse,
    summary,
    to_cycles,
)
from cycleledger.paths import processed_dir, results_dir
from cycleledger.provenance import input_ref, record_artifact
from cycleledger.settings import AnalysisConfig, Models, load_analysis
from cycleledger.splits import assert_disjoint

PREDICTION_COLUMNS = [
    "task",
    "scheme",
    "model",
    "feature_set",
    "qc_policy",
    "repeat",
    "test_set",
    "cell_id",
    "k",
    "observed",
    "predicted",
]


def fit_predict(
    model_name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: tuple[str, ...],
    target: str,
    m: Models,
    *,
    group_inner: bool = False,
) -> np.ndarray:
    """Fit on `train`, return predictions for `test` in the target's (log10) units."""
    groups = train["cell_id"].to_numpy() if group_inner else None
    model = make_model(
        model_name,
        seed=m.random_seed,
        n_trees=m.random_forest_trees,
        n_rows=len(train),
        groups=groups,
    )
    model.fit(train[list(features)].to_numpy(float), train[target].to_numpy(float))
    return model.predict(test[list(features)].to_numpy(float))


def _rows(
    frame: pd.DataFrame, predicted_log: np.ndarray, observed_col: str, **labels
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "cell_id": frame["cell_id"].to_numpy(),
            "k": frame["k"].to_numpy() if "k" in frame else np.full(len(frame), np.nan),
            "observed": frame[observed_col].to_numpy(float),
            "predicted": to_cycles(predicted_log),
        }
    )
    for key, value in labels.items():
        out[key] = value
    return out


def _spread(values: list[float]) -> dict:
    arr = np.asarray(values, float)
    return {
        "mean": float(arr.mean()) if arr.size else float("nan"),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else float("nan"),
        "min": float(arr.min()) if arr.size else float("nan"),
        "max": float(arr.max()) if arr.size else float("nan"),
        "n_repeats": int(arr.size),
    }


# -- Task A ---------------------------------------------------------------------------------


def cell_level(
    features: pd.DataFrame, m: Models, log: Callable[[str], None]
) -> tuple[list[dict], list[pd.DataFrame]]:
    labelled = features[features["log10_label"].notna()]
    results, predictions = [], []
    target, observed = "log10_label", "label_cycles"
    for policy in POLICIES:
        data = labelled[labelled["qc_policy"] == policy].reset_index(drop=True)
        for model_name in MODELS:
            for set_name, cols in FEATURE_SETS.items():
                tag = {
                    "task": "cell",
                    "model": model_name,
                    "feature_set": set_name,
                    "qc_policy": policy,
                }
                entry: dict = {"model": model_name, "feature_set": set_name, "qc_policy": policy}

                train = data[data["official_split"] == "train"]
                if len(train) >= 5:
                    paper: dict = {}
                    fitted = fit_predict(model_name, train, train, cols, target, m)
                    paper["train"] = summary(
                        train[observed], to_cycles(fitted), n_resamples=0, seed=m.random_seed
                    )
                    for test_name in ("test1", "test2"):
                        test = data[data["official_split"] == test_name]
                        if test.empty:
                            continue
                        assert_disjoint(train=train["cell_id"], test=test["cell_id"])
                        pred = fit_predict(model_name, train, test, cols, target, m)
                        paper[test_name] = summary(
                            test[observed],
                            to_cycles(pred),
                            n_resamples=m.bootstrap_resamples,
                            seed=m.random_seed,
                        )
                        predictions.append(
                            _rows(
                                test,
                                pred,
                                observed,
                                scheme="paper_split",
                                repeat=0,
                                test_set=test_name,
                                **tag,
                            )
                        )
                    entry["paper_split"] = paper

                n = len(data)
                folds = min(m.cv_folds, n)
                if folds >= 2:
                    splitter = RepeatedKFold(
                        n_splits=folds, n_repeats=m.cv_repeats, random_state=m.random_seed
                    )
                    oof = np.full((m.cv_repeats, n), np.nan)
                    for i, (tr, te) in enumerate(splitter.split(data)):
                        repeat = i // folds
                        assert_disjoint(train=data.loc[tr, "cell_id"], test=data.loc[te, "cell_id"])
                        oof[repeat, te] = fit_predict(
                            model_name, data.loc[tr], data.loc[te], cols, target, m
                        )
                    scores = [rmse(data[observed], to_cycles(row)) for row in oof]
                    entry["random_cell_cv"] = {
                        "rmse": _spread(scores),
                        "mape": _spread(
                            [
                                float(
                                    np.mean(np.abs(to_cycles(r) - data[observed]) / data[observed])
                                    * 100
                                )
                                for r in oof
                            ]
                        ),
                        "folds": folds,
                    }
                    for repeat, row in enumerate(oof):
                        predictions.append(
                            _rows(
                                data,
                                row,
                                observed,
                                scheme="random_cell_cv",
                                repeat=repeat,
                                test_set="cv",
                                **tag,
                            )
                        )

                lobo: dict = {}
                for batch in sorted(data["batch"].unique()):
                    train_b, test_b = data[data["batch"] != batch], data[data["batch"] == batch]
                    if len(train_b) < 5 or test_b.empty:
                        continue
                    assert_disjoint(train=train_b["cell_id"], test=test_b["cell_id"])
                    pred = fit_predict(model_name, train_b, test_b, cols, target, m)
                    lobo[batch] = summary(
                        test_b[observed],
                        to_cycles(pred),
                        n_resamples=m.bootstrap_resamples,
                        seed=m.random_seed,
                    )
                    predictions.append(
                        _rows(
                            test_b,
                            pred,
                            observed,
                            scheme="leave_one_batch_out",
                            repeat=0,
                            test_set=batch,
                            **tag,
                        )
                    )
                if lobo:
                    pooled = pd.concat([p for p in predictions[-len(lobo) :]], ignore_index=True)
                    lobo["pooled"] = summary(
                        pooled["observed"],
                        pooled["predicted"],
                        n_resamples=m.bootstrap_resamples,
                        seed=m.random_seed,
                    )
                entry["leave_one_batch_out"] = lobo
                results.append(entry)
        log(f"  cell-level audit done for QC policy '{policy}'")
    return results, predictions


# -- Task B ---------------------------------------------------------------------------------


def row_level(
    checkpoints: pd.DataFrame, policy: str, m: Models, log: Callable[[str], None]
) -> tuple[dict, list[pd.DataFrame]]:
    data = checkpoints[
        (checkpoints["qc_policy"] == policy) & checkpoints["log10_rul"].notna()
    ].reset_index(drop=True)
    target, observed = "log10_rul", "rul_cycles"
    n, cells = len(data), data["cell_id"].nunique()
    result: dict = {"qc_policy": policy, "n_rows": n, "n_cells": int(cells), "models": {}}
    predictions: list[pd.DataFrame] = []
    folds = min(m.cv_folds, cells)
    if folds < 2:
        return result, predictions
    for model_name in MODELS:
        tag = {"task": "row", "model": model_name, "feature_set": "checkpoint", "qc_policy": policy}
        entry: dict = {}

        # Leaky on purpose: rows are split at random, so cells straddle training and test.
        oof = np.full((m.cv_repeats, n), np.nan)
        shared = []
        for repeat in range(m.cv_repeats):
            splitter = KFold(folds, shuffle=True, random_state=m.random_seed + repeat)
            for tr, te in splitter.split(data):
                seen = set(data.loc[tr, "cell_id"])
                shared.append(np.mean(data.loc[te, "cell_id"].isin(seen)))
                oof[repeat, te] = fit_predict(
                    model_name, data.loc[tr], data.loc[te], CHECKPOINT_FEATURES, target, m
                )
        entry["random_rows"] = {
            "rmse": _spread([rmse(data[observed], to_cycles(r)) for r in oof]),
            "share_of_test_rows_whose_cell_is_in_training": float(np.mean(shared)),
        }
        predictions += [
            _rows(data, r, observed, scheme="random_rows", repeat=i, test_set="cv", **tag)
            for i, r in enumerate(oof)
        ]

        oof = np.full((m.cv_repeats, n), np.nan)
        groups = data["cell_id"].to_numpy()
        for repeat in range(m.cv_repeats):
            splitter = GroupKFold(folds, shuffle=True, random_state=m.random_seed + repeat)
            for tr, te in splitter.split(data, groups=groups):
                assert_disjoint(train=data.loc[tr, "cell_id"], test=data.loc[te, "cell_id"])
                oof[repeat, te] = fit_predict(
                    model_name,
                    data.loc[tr],
                    data.loc[te],
                    CHECKPOINT_FEATURES,
                    target,
                    m,
                    group_inner=True,
                )
        entry["grouped_by_cell"] = {
            "rmse": _spread([rmse(data[observed], to_cycles(r)) for r in oof])
        }
        predictions += [
            _rows(data, r, observed, scheme="grouped_by_cell", repeat=i, test_set="cv", **tag)
            for i, r in enumerate(oof)
        ]

        lobo: dict = {}
        for batch in sorted(data["batch"].unique()):
            train_b, test_b = data[data["batch"] != batch], data[data["batch"] == batch]
            if train_b["cell_id"].nunique() < 5 or test_b.empty:
                continue
            assert_disjoint(train=train_b["cell_id"], test=test_b["cell_id"])
            pred = fit_predict(
                model_name, train_b, test_b, CHECKPOINT_FEATURES, target, m, group_inner=True
            )
            lobo[batch] = summary(
                test_b[observed],
                to_cycles(pred),
                n_resamples=m.bootstrap_resamples,
                seed=m.random_seed,
            )
            predictions.append(
                _rows(
                    test_b,
                    pred,
                    observed,
                    scheme="leave_one_batch_out",
                    repeat=0,
                    test_set=batch,
                    **tag,
                )
            )
        if lobo:
            pooled = pd.concat(predictions[-len(lobo) :], ignore_index=True)
            lobo["pooled"] = summary(
                pooled["observed"],
                pooled["predicted"],
                n_resamples=m.bootstrap_resamples,
                seed=m.random_seed,
            )
        entry["leave_one_batch_out"] = lobo
        honest = entry["grouped_by_cell"]["rmse"]["mean"]
        leaky = entry["random_rows"]["rmse"]["mean"]
        entry["inflation_ratio"] = honest / leaky if leaky else float("nan")
        result["models"][model_name] = entry
        log(
            f"  row-level {model_name}: random rows RMSE {leaky:.0f} vs grouped by cell "
            f"{honest:.0f} cycles (x{entry['inflation_ratio']:.2f})"
        )
    return result, predictions


# -- build step -----------------------------------------------------------------------------


@dataclass
class AuditResult:
    json_path: Path
    predictions_path: Path


def run_audit(
    root: Path,
    *,
    version: str,
    analysis: AnalysisConfig | None = None,
    log: Callable[[str], None] = print,
) -> AuditResult:
    analysis = analysis or load_analysis()
    m = analysis.models
    ledger = Ledger(root, version)
    features = ledger.table("matr", "features_cell")
    checkpoints = ledger.table("matr", "features_checkpoint")
    log(
        f"Leakage audit on {features['cell_id'].nunique()} cells, "
        f"{len(checkpoints)} checkpoint rows"
    )
    cell_results, cell_preds = cell_level(features, m, log)
    row_results, row_preds = row_level(checkpoints, m.primary_qc_policy, m, log)

    out = results_dir(root, version)
    out.mkdir(parents=True, exist_ok=True)
    primary = features[features["qc_policy"] == m.primary_qc_policy]
    report = {
        "dataset_version": version,
        "label": analysis.label,
        "settings": vars(m),
        "feature_sets": {k: list(v) for k, v in FEATURE_SETS.items()},
        "checkpoint_features": list(CHECKPOINT_FEATURES),
        "cells": {
            "n_labelled": int(primary["log10_label"].notna().sum()),
            "by_split": primary["official_split"].value_counts().to_dict(),
            "by_batch": primary["batch"].value_counts().sort_index().to_dict(),
        },
        "cell_level": cell_results,
        "row_level": row_results,
    }
    json_path = write_json(out / "audit.json", report)
    predictions = pd.concat(cell_preds + row_preds, ignore_index=True)[PREDICTION_COLUMNS]
    predictions_path = out / "predictions.parquet"
    predictions.to_parquet(predictions_path, index=False)
    source_dir = processed_dir("matr", root, version)
    inputs = [
        input_ref(source_dir / f"{name}.parquet", root)
        for name in ("features_cell", "features_checkpoint")
    ]
    params = {"models": vars(m), "label": analysis.label}
    record_artifact(json_path, inputs=inputs, parameters=params, root=root)
    record_artifact(
        predictions_path, inputs=inputs, parameters=params, n_rows=len(predictions), root=root
    )
    log(f"  wrote {json_path.name} and {predictions_path.name} to {out}")
    return AuditResult(json_path, predictions_path)
