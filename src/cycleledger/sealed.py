"""The sealed external test: models trained on all MATR cells, scored once on Sandia LFP cells.

The Sandia cells are the same cell model as MATR (A123 APR18650M1A) but were cycled in another
lab under another protocol (0.5C charge, 0.5C-3C discharge, 15-35 degC), so this measures how
far the early-prediction models travel. Nothing about these cells is used to choose features,
models or settings. Opening the set is a deliberate act: it needs --confirm, every opening is
appended to openings.jsonl with the code version, and opening it again needs --reopen, so a
reader can see how many times the "held-out" result was looked at.

Cells that never reached end of life are censored: their life is only known to exceed the cycles
observed. They are not scored for error; instead the report counts predictions that fall below
the observed cycles, which are wrong whatever the true life turns out to be.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from cycleledger import __version__
from cycleledger.jsonio import write_json
from cycleledger.ledger import Ledger
from cycleledger.models import FEATURE_SETS, MODELS, make_model, summary, to_cycles
from cycleledger.paths import processed_dir, results_dir
from cycleledger.provenance import git_state, input_ref, record_artifact
from cycleledger.settings import AnalysisConfig, load_analysis
from cycleledger.splits import assert_disjoint
from cycleledger.uncertainty import METHODS, coverage_summary, intervals

SEALED_SETS = ("variance", "discharge", "full")


class SealedAlreadyOpenedError(RuntimeError):
    """The sealed set was scored before; pass reopen=True to score it again (and say so)."""


def openings(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@dataclass
class SealedResult:
    json_path: Path
    predictions_path: Path
    n_openings: int


def run_sealed(
    root: Path,
    *,
    version: str,
    confirm: bool,
    reopen: bool = False,
    analysis: AnalysisConfig | None = None,
    log: Callable[[str], None] = print,
) -> SealedResult:
    if not confirm:
        raise PermissionError(
            "The sealed test is scored once. Re-run with --confirm when the models are final."
        )
    analysis = analysis or load_analysis()
    m, u = analysis.models, analysis.uncertainty
    source = analysis.sealed.source
    out = results_dir(root, version) / "sealed"
    log_path = out / "openings.jsonl"
    history = openings(log_path)
    if history and not reopen:
        raise SealedAlreadyOpenedError(
            f"The sealed set was already opened {len(history)} time(s), first on "
            f"{history[0]['opened_utc']}. Pass --reopen to score it again; the report will show "
            "every opening."
        )

    ledger = Ledger(root, version)
    matr_features = ledger.table("matr", "features_cell")
    sealed_features = ledger.table(source, "features_cell")
    sealed_cells = ledger.cells(source, in_cohort=True)
    policy = m.primary_qc_policy
    train = matr_features[
        (matr_features["qc_policy"] == policy) & matr_features["log10_label"].notna()
    ].reset_index(drop=True)
    test = sealed_features[sealed_features["qc_policy"] == policy].merge(
        sealed_cells[["cell_id", "n_cycles", "eol_reached"]], on="cell_id"
    )
    assert_disjoint(train=train["cell_id"], sealed=test["cell_id"])
    reached = test["eol_reached"].astype(bool).to_numpy()
    observed_cycles = np.where(reached, test["label_cycles"], test["n_cycles"]).astype(float)
    log(
        f"Opening the sealed set: {len(test)} {source.upper()} cells "
        f"({reached.sum()} reached end of life, {(~reached).sum()} censored); "
        f"models trained on {len(train)} MATR cells"
    )

    report: dict = {
        "dataset_version": version,
        "source": source,
        "qc_policy": policy,
        "n_train_cells": len(train),
        "n_cells": len(test),
        "n_reached_end_of_life": int(reached.sum()),
        "n_censored": int((~reached).sum()),
        "conditions": test["batch"].value_counts().sort_index().to_dict(),
        "point_predictions": [],
        "intervals": {},
    }
    frames = []
    for model_name in MODELS:
        for set_name in SEALED_SETS:
            cols = list(FEATURE_SETS[set_name])
            model = make_model(
                model_name, seed=m.random_seed, n_trees=m.random_forest_trees, n_rows=len(train)
            )
            model.fit(train[cols].to_numpy(float), train["log10_label"].to_numpy(float))
            predicted = to_cycles(model.predict(test[cols].to_numpy(float)))
            entry = {
                "model": model_name,
                "feature_set": set_name,
                "reached_end_of_life": summary(
                    observed_cycles[reached],
                    predicted[reached],
                    n_resamples=m.bootstrap_resamples,
                    seed=m.random_seed,
                ),
                "censored": {
                    "n": int((~reached).sum()),
                    "predicted_below_observed": int(
                        np.sum(predicted[~reached] < observed_cycles[~reached])
                    ),
                },
                "features_imputed_from_training": [c for c in cols if test[c].isna().all()],
            }
            report["point_predictions"].append(entry)
            frames.append(
                pd.DataFrame(
                    {
                        "cell_id": test["cell_id"],
                        "condition": test["batch"],
                        "eol_reached": reached,
                        "observed_cycles": observed_cycles,
                        "predicted": predicted,
                        "model": model_name,
                        "feature_set": set_name,
                        "method": "point",
                        "alpha": np.nan,
                        "lower": np.nan,
                        "upper": np.nan,
                    }
                )
            )

    cols = list(FEATURE_SETS[u.feature_set])
    X, y = train[cols].to_numpy(float), train["log10_label"].to_numpy(float)
    for method in METHODS:
        found = intervals(
            method,
            X,
            y,
            test[cols].to_numpy(float),
            u.alphas,
            folds=u.cv_plus_folds,
            seed=m.random_seed,
        )
        report["intervals"][method] = {}
        for alpha, (point, lower, upper) in found.items():
            lo, hi = to_cycles(lower), to_cycles(upper)
            report["intervals"][method][str(alpha)] = {
                "reached_end_of_life": coverage_summary(
                    observed_cycles[reached], lo[reached], hi[reached]
                ),
                "censored_upper_below_observed": int(
                    np.sum(hi[~reached] < observed_cycles[~reached])
                ),
            }
            frames.append(
                pd.DataFrame(
                    {
                        "cell_id": test["cell_id"],
                        "condition": test["batch"],
                        "eol_reached": reached,
                        "observed_cycles": observed_cycles,
                        "predicted": to_cycles(point),
                        "model": "elastic_net" if method == "cv_plus" else "gaussian_process",
                        "feature_set": u.feature_set,
                        "method": method,
                        "alpha": alpha,
                        "lower": lo,
                        "upper": hi,
                    }
                )
            )

    commit, dirty = git_state()
    opening = {
        "opened_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "tool_version": __version__,
        "git_commit": commit,
        "git_dirty": dirty,
        "dataset_version": version,
        "n_cells": len(test),
    }
    report["openings"] = [*history, opening]
    out.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(opening) + "\n")
    json_path = write_json(out / "sealed.json", report)
    predictions = pd.concat(frames, ignore_index=True)
    predictions_path = out / "sealed_predictions.parquet"
    predictions.to_parquet(predictions_path, index=False)
    inputs = [
        input_ref(processed_dir("matr", root, version) / "features_cell.parquet", root),
        input_ref(processed_dir(source, root, version) / "features_cell.parquet", root),
        input_ref(processed_dir(source, root, version) / "cells.parquet", root),
    ]
    params = {"models": vars(m), "uncertainty": vars(u), "sets": list(SEALED_SETS)}
    record_artifact(json_path, inputs=inputs, parameters=params, root=root)
    record_artifact(
        predictions_path, inputs=inputs, parameters=params, n_rows=len(predictions), root=root
    )
    for entry in report["point_predictions"]:
        r = entry["reached_end_of_life"]
        if r.get("n"):
            log(
                f"  {entry['model']:<14} {entry['feature_set']:<10} RMSE {r['rmse']:.0f} cycles "
                f"(MAPE {r['mape']:.0f}%) on {r['n']} cells"
            )
    return SealedResult(json_path, predictions_path, len(report["openings"]))
