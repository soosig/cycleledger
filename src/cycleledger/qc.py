"""Quality control: flag suspicious cycles without deleting them, and measure the flags.

Each cell's summary series (discharge capacity, internal resistance, temperature, charge time)
is compared with a local trend: a Theil-Sen line (the median of all pairwise slopes) fitted to
the window of cycles around each cycle. Unlike a rolling median, this follows a fading trend
right up to the ends of a series and is not pulled off course by an outlier next door, so the
cycles beside a real anomaly are not flagged with it. The gap from the trend is divided by a
robust spread (1.4826 x the median absolute deviation of all the cell's gaps, with a floor so
perfectly smooth series don't divide by zero); a cycle whose largest such z-score exceeds the
threshold is flagged as an outlier. The first cycle of every test segment is flagged by rule,
because formation and restarts make it unrepresentative. Missing readings are noted but don't
flag a cycle on their own.

OSBAD (github.com/meichinpang/osbad) published expert labels of anomalous cycles for the 46
batch-1 cells. When that file is present, the flags are scored against it. OSBAD's own
train/test division of cells is respected: any threshold tuning uses its train cells only, and
the agreement reported as the result is measured on its test cells.
"""

from __future__ import annotations

import ast
import re
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

from cycleledger.jsonio import write_json
from cycleledger.ledger import Ledger
from cycleledger.paths import processed_dir, raw_dir
from cycleledger.provenance import input_ref, record_artifact
from cycleledger.schema import CYCLE_FLAGS
from cycleledger.settings import AnalysisConfig, QualityControl, load_analysis

# Smallest spread used for each column, in its own unit. Below these, a residual is noise.
FLOORS = {
    "q_discharge_ah": 2e-4,
    "internal_resistance_ohm": 2e-5,
    "temp_avg_c": 0.05,
    "charge_time_min": 0.02,
}
MAD_TO_SD = 1.4826
OSBAD_FILE = "cycling_outlier_inventory_severson.csv"
OSBAD_NAME = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})_.*_CH(?P<channel>\d+)$")
CALIBRATION_THRESHOLDS = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0, 50.0)


def local_trend(values: np.ndarray, window: int) -> np.ndarray:
    """Theil-Sen line through the window centred on each point, evaluated at that point.

    Windows are cut short at the ends of the series (missing values are ignored); where fewer
    than two values are available the rolling median is used instead.
    """
    values = np.asarray(values, dtype=float)
    half = window // 2
    padded = np.concatenate([np.full(half, np.nan), values, np.full(half, np.nan)])
    windows = sliding_window_view(padded, 2 * half + 1)
    x = np.arange(-half, half + 1, dtype=float)
    i, j = np.triu_indices(len(x), k=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-missing windows give NaN
        slope = np.nanmedian((windows[:, j] - windows[:, i]) / (x[j] - x[i]), axis=1)
        level = np.nanmedian(windows - slope[:, None] * x, axis=1)
    fallback = pd.Series(values).rolling(window, center=True, min_periods=1).median().to_numpy()
    return np.where(np.isfinite(level), level, fallback)


def robust_z(values: np.ndarray, window: int, floor: float) -> np.ndarray:
    """Distance of each value from its local trend, in robust standard deviations."""
    values = np.asarray(values, dtype=float)
    residual = values - local_trend(values, window)
    finite = residual[np.isfinite(residual)]
    if finite.size == 0:
        return np.full(len(values), np.nan)
    spread = MAD_TO_SD * float(np.median(np.abs(finite - np.median(finite))))
    return residual / max(spread, floor)


def compute_flags(cycles: pd.DataFrame, cfg: QualityControl) -> pd.DataFrame:
    """One row per cycle with the verdict, the score and every reason (see module docstring)."""
    frames = []
    for cell_id, group in cycles.groupby("cell_id", sort=False):
        group = group.sort_values("cycle_index")
        n = len(group)
        score = np.zeros(n)
        reasons: list[list[str]] = [[] for _ in range(n)]
        outlier = np.zeros(n, dtype=bool)
        for column in cfg.columns:
            values = group[column].to_numpy(dtype=float)
            missing = ~np.isfinite(values)
            if column == "internal_resistance_ohm":
                missing |= values <= 0  # the tester writes 0 when no reading was taken
            for i in np.flatnonzero(missing):
                reasons[i].append(f"missing:{column}")
            if missing.all():
                continue
            z = np.abs(robust_z(np.where(missing, np.nan, values), cfg.window, FLOORS[column]))
            z = np.nan_to_num(z, nan=0.0)
            score = np.maximum(score, z)
            hit = z > cfg.z_threshold
            outlier |= hit
            for i in np.flatnonzero(hit):
                reasons[i].append(f"outlier:{column}")
        segments = group["segment"].to_numpy()
        segment_start = np.r_[True, segments[1:] != segments[:-1]]
        if not cfg.flag_first_cycle:
            segment_start[:] = False
        for i in np.flatnonzero(segment_start):
            reasons[i].append("segment_start")
        frames.append(
            pd.DataFrame(
                {
                    "cell_id": cell_id,
                    "cycle_index": group["cycle_index"].to_numpy(dtype=np.int32),
                    "flagged": outlier | segment_start,
                    "segment_start": segment_start,
                    "score": score,
                    "reasons": [";".join(r) or None for r in reasons],
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=CYCLE_FLAGS.column_names)
    return pd.concat(frames, ignore_index=True)


def predicted_at(flags: pd.DataFrame, threshold: float) -> np.ndarray:
    """Which cycles would be flagged at another z threshold (segment starts always are)."""
    return (flags["score"].to_numpy() > threshold) | flags["segment_start"].to_numpy()


# -- OSBAD labels ---------------------------------------------------------------------------


def load_osbad(path: Path) -> pd.DataFrame:
    """Read OSBAD's label file: one row per cell, a list of anomalous cycles and a split."""
    frame = pd.read_csv(path)
    expected = {"cell_index", "outlier_cycle", "split"}
    if not expected <= set(frame.columns):
        raise ValueError(f"{path.name}: expected columns {sorted(expected)}, got {list(frame)}")
    parsed = []
    for value in frame["outlier_cycle"]:
        items = ast.literal_eval(value) if isinstance(value, str) else []
        parsed.append(sorted({int(c) for c in items}))
    frame["outlier_cycles"] = parsed
    names = frame["cell_index"].astype(str).str.extract(OSBAD_NAME)
    frame["batch"] = names["date"]
    frame["channel"] = names["channel"].astype(float).astype("Int64").astype(str)
    return frame


def _channel(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().upper().removeprefix("CH")
    try:
        return str(int(float(text)))
    except ValueError:
        return text or None


def match_osbad(labels: pd.DataFrame, cells: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Attach our cell_id to each labelled cell by (batch date, tester channel)."""
    lookup = {
        (row.batch, _channel(row.channel_id)): row.cell_id
        for row in cells.itertuples()
        if _channel(row.channel_id) is not None
    }
    labels = labels.copy()
    labels["cell_id"] = [
        lookup.get((b, c)) for b, c in zip(labels["batch"], labels["channel"], strict=True)
    ]
    unmatched = labels.loc[labels["cell_id"].isna(), "cell_index"].tolist()
    return labels.dropna(subset=["cell_id"]).reset_index(drop=True), unmatched


def _confusion(predicted: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    tp = int(np.sum(predicted & actual))
    fp = int(np.sum(predicted & ~actual))
    fn = int(np.sum(~predicted & actual))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = (
        2 * precision * recall / (precision + recall)
        if tp and np.isfinite(precision + recall)
        else 0.0
    )
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def score_flags(
    flags: pd.DataFrame,
    cycles: pd.DataFrame,
    matched: pd.DataFrame,
    threshold: float,
    *,
    cells_subset: Iterable[str] | None = None,
    skip_first_cycle: bool = False,
) -> dict[str, float]:
    """Precision, recall and F1 of our flags against the labels, over original-test cycles.

    Only segment 0 (the batch-1 file) is scored, because that is what OSBAD labelled.
    """
    frame = flags.merge(
        cycles[["cell_id", "cycle_index", "segment"]], on=["cell_id", "cycle_index"]
    )
    frame = frame[frame["segment"] == 0]
    chosen = (
        matched if cells_subset is None else matched[matched["cell_id"].isin(set(cells_subset))]
    )
    frame = frame[frame["cell_id"].isin(set(chosen["cell_id"]))]
    if skip_first_cycle:
        frame = frame[frame["cycle_index"] > 0]
    truth = {(row.cell_id, c) for row in chosen.itertuples() for c in row.outlier_cycles}
    actual = np.array(
        [(c, i) in truth for c, i in zip(frame["cell_id"], frame["cycle_index"], strict=True)]
    )
    result = _confusion(predicted_at(frame, threshold), actual)
    covered = set(zip(frame["cell_id"], frame["cycle_index"], strict=True))
    result["labels_outside_data"] = len(
        {(c, i) for c, i in truth if not (skip_first_cycle and i == 0)} - covered
    )
    result["n_cells"] = int(chosen["cell_id"].nunique())
    result["n_cycles"] = len(frame)
    result["threshold"] = threshold
    return result


def evaluate_against_osbad(
    flags: pd.DataFrame,
    cycles: pd.DataFrame,
    matched: pd.DataFrame,
    configured_threshold: float,
    thresholds: Iterable[float] = CALIBRATION_THRESHOLDS,
) -> dict:
    """Score at the configured threshold, tune a threshold on OSBAD-train cells, test on the rest.

    Cycle 0 is left out of the tuning and of the headline numbers, because both OSBAD and the
    segment-start rule mark it in every cell and it would inflate agreement for free.
    """

    def shifted(offset: int) -> pd.DataFrame:
        moved = matched.copy()
        moved["outlier_cycles"] = [
            [c + offset for c in cycles] for cycles in moved["outlier_cycles"]
        ]
        return moved

    # If OSBAD counted cycles from 1 rather than 0, agreement would peak at an offset of -1.
    alignment = {
        str(offset): score_flags(
            flags, cycles, shifted(offset), configured_threshold, skip_first_cycle=True
        )["f1"]
        for offset in (-1, 0, 1)
    }
    train = matched.loc[matched["split"] == "train", "cell_id"].tolist()
    test = matched.loc[matched["split"] != "train", "cell_id"].tolist()
    curve = [
        score_flags(flags, cycles, matched, t, cells_subset=train, skip_first_cycle=True)
        for t in thresholds
    ]
    best = max(curve, key=lambda r: (np.nan_to_num(r["f1"]), r["threshold"]))
    return {
        "configured_threshold": configured_threshold,
        "all_cells_including_cycle0": score_flags(flags, cycles, matched, configured_threshold),
        "all_cells": score_flags(
            flags, cycles, matched, configured_threshold, skip_first_cycle=True
        ),
        "osbad_test_cells_at_configured": score_flags(
            flags, cycles, matched, configured_threshold, cells_subset=test, skip_first_cycle=True
        ),
        "tuned_threshold": best["threshold"],
        "osbad_train_curve": curve,
        "osbad_test_cells_at_tuned": score_flags(
            flags, cycles, matched, best["threshold"], cells_subset=test, skip_first_cycle=True
        ),
        "n_train_cells": len(train),
        "n_test_cells": len(test),
        "alignment_f1_by_label_offset": alignment,
    }


# -- build step -----------------------------------------------------------------------------


@dataclass
class QCResult:
    flags_path: Path
    report_path: Path
    n_flagged: int
    n_cycles: int
    osbad: dict | None


def run_qc(
    root: Path,
    *,
    source: str = "matr",
    version: str,
    analysis: AnalysisConfig | None = None,
    osbad_path: Path | None = None,
    log: Callable[[str], None] = print,
) -> QCResult:
    """Flag cycles of one processed dataset; score against OSBAD when its labels are present."""
    analysis = analysis or load_analysis()
    cfg = analysis.quality_control
    ledger = Ledger(root, version)
    out = processed_dir(source, root, version)
    cycles = ledger.table(source, "cycles")
    cells = ledger.cells(source)
    log(f"Quality control on {source} v{version}: {len(cycles)} cycles, {len(cells)} cells")
    flags = compute_flags(cycles, cfg)
    flags_path = out / "cycle_flags.parquet"
    pq.write_table(CYCLE_FLAGS.to_arrow(flags), flags_path, compression="zstd")

    reasons = flags["reasons"].dropna().str.split(";").explode()
    by_reason = reasons.value_counts().sort_index().to_dict()
    in_cohort = set(cells.loc[cells["in_cohort"], "cell_id"])
    cohort_flags = flags[flags["cell_id"].isin(in_cohort)]
    report: dict = {
        "source": source,
        "dataset_version": version,
        "settings": {
            "window": cfg.window,
            "z_threshold": cfg.z_threshold,
            "flag_first_cycle": cfg.flag_first_cycle,
            "columns": list(cfg.columns),
            "floors": {c: FLOORS[c] for c in cfg.columns},
        },
        "n_cycles": len(flags),
        "n_flagged": int(flags["flagged"].sum()),
        "n_flagged_outliers": int((flags["flagged"] & ~flags["segment_start"]).sum()),
        "cohort": {
            "n_cycles": len(cohort_flags),
            "n_flagged": int(cohort_flags["flagged"].sum()),
            "cells_with_outliers": int(
                cohort_flags.loc[
                    cohort_flags["flagged"] & ~cohort_flags["segment_start"], "cell_id"
                ].nunique()
            ),
        },
        "by_reason": {k: int(v) for k, v in by_reason.items()},
        "osbad": None,
    }

    inputs = [input_ref(out / "cycles.parquet", root)]
    osbad_path = osbad_path or raw_dir("osbad", root) / OSBAD_FILE
    if source == "matr" and osbad_path.exists():
        labels = load_osbad(osbad_path)
        matched, unmatched = match_osbad(labels, cells)
        if unmatched:
            log(f"  OSBAD: {len(unmatched)} labelled cells could not be matched by channel")
        if len(matched):
            osbad = evaluate_against_osbad(flags, cycles, matched, cfg.z_threshold)
            osbad["n_labelled_cells"] = len(labels)
            osbad["unmatched_cells"] = unmatched
            report["osbad"] = osbad
            inputs.append(input_ref(osbad_path, root))
            test = osbad["osbad_test_cells_at_tuned"]
            log(
                f"  OSBAD agreement on its test cells (cycle 0 excluded, tuned "
                f"z > {osbad['tuned_threshold']:g}): precision {test['precision']:.2f}, "
                f"recall {test['recall']:.2f}, F1 {test['f1']:.2f}"
            )
    elif source == "matr":
        log(
            f"  OSBAD labels not found at {osbad_path}; skipping the agreement check "
            "(`cycleledger download osbad` fetches them)"
        )

    report_path = write_json(out / "qc_report.json", report)
    params = {"quality_control": report["settings"], "dataset_version": version}
    record_artifact(flags_path, inputs=inputs, parameters=params, n_rows=len(flags), root=root)
    record_artifact(report_path, inputs=inputs, parameters=params, root=root)
    log(f"  flagged {report['n_flagged']} of {len(flags)} cycles -> {flags_path.name}")
    return QCResult(flags_path, report_path, report["n_flagged"], len(flags), report["osbad"])
