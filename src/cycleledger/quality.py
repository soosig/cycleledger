"""Quality checks. Problems are flagged with a reason, never silently fixed or deleted.

Severity "error" means the tables are structurally broken (duplicate keys, gaps) and ingest
exits with a failure. Severity "warning" means a value looks physically implausible or two
definitions disagree; the row stays, and the analysis decides what to do with it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from cycleledger.schema import CELLS, CYCLES, validate_frame

# Plausible ranges for the MATR cells (1.1 Ah LFP/graphite, 2.0-3.6 V, 30 degC chamber).
# Values outside are flagged as warnings, not removed.
RANGES: dict[str, tuple[float, float]] = {
    "q_discharge_ah": (0.0, 1.3),
    "q_charge_ah": (0.0, 1.3),
    "internal_resistance_ohm": (0.0, 0.1),
    "temp_avg_c": (10.0, 60.0),
    "temp_min_c": (10.0, 60.0),
    "temp_max_c": (10.0, 60.0),
    "charge_time_min": (0.0, 120.0),
}


@dataclass(frozen=True)
class Issue:
    table: str
    check: str
    severity: str  # "error" or "warning"
    detail: str
    cell_id: str | None = None
    cycle_index: int | None = None


def issues_frame(issues: list[Issue]) -> pd.DataFrame:
    columns = ["table", "check", "severity", "detail", "cell_id", "cycle_index"]
    return pd.DataFrame([asdict(i) for i in issues], columns=columns).astype(
        {"cycle_index": "Int64"}
    )


def check_cells(cells: pd.DataFrame) -> list[Issue]:
    issues = [Issue("cells", "schema", "error", msg) for msg in validate_frame(cells, CELLS)]
    both = cells.dropna(subset=["cycle_life_py", "cycle_life_matlab"])
    for row in both.itertuples():
        gap = abs(row.cycle_life_py - row.cycle_life_matlab)
        if gap > 1:
            issues.append(
                Issue(
                    "cells",
                    "label_definitions_disagree",
                    "warning",
                    f"Python-loader label {row.cycle_life_py:g} vs MATLAB-loader label "
                    f"{row.cycle_life_matlab:g} cycles",
                    cell_id=row.cell_id,
                )
            )
    mismatched = cells[cells["n_cycles"] != cells["n_summary_rows"]]
    for row in mismatched.itertuples():
        issues.append(
            Issue(
                "cells",
                "record_length_mismatch",
                "warning",
                f"{row.n_cycles} per-cycle records but {row.n_summary_rows} summary rows; "
                "cycle_index may not align between the cycles and curves tables",
                cell_id=row.cell_id,
            )
        )
    return issues


def check_cycles(cycles: pd.DataFrame) -> list[Issue]:
    issues = [Issue("cycles", "schema", "error", msg) for msg in validate_frame(cycles, CYCLES)]
    for cell_id, idx in cycles.groupby("cell_id")["cycle_index"]:
        values = np.sort(idx.to_numpy())
        if values.size and not np.array_equal(values, np.arange(values.size)):
            issues.append(
                Issue(
                    "cycles",
                    "cycle_index_gaps",
                    "error",
                    "cycle_index is not 0..n-1",
                    cell_id=str(cell_id),
                )
            )
    # One warning per cell and column (not per row), so a unit mix-up can't produce 100k lines.
    for column, (low, high) in RANGES.items():
        values = cycles[column]
        bad = cycles[(values < low) | (values > high)]
        for cell_id, rows in bad.groupby("cell_id"):
            first = rows.sort_values("cycle_index").iloc[0]
            issues.append(
                Issue(
                    "cycles",
                    f"range_{column}",
                    "warning",
                    f"{len(rows)} rows outside [{low}, {high}]; values "
                    f"{rows[column].min():.4g} to {rows[column].max():.4g}",
                    cell_id=str(cell_id),
                    cycle_index=int(first["cycle_index"]),
                )
            )
    return issues


@dataclass
class CurveStats:
    """Counts gathered while streaming the (large) curves table, one per cell."""

    cell_id: str
    n_records: int = 0
    n_empty: int = 0
    n_wrong_length: int = 0
    n_not_monotonic: int = 0

    def issues(self) -> list[Issue]:
        found = []
        if self.n_wrong_length:
            found.append(
                Issue(
                    "curves",
                    "curve_length",
                    "warning",
                    f"{self.n_wrong_length} of {self.n_records} curves have an "
                    "unexpected number of points (stored as missing)",
                    cell_id=self.cell_id,
                )
            )
        if self.n_not_monotonic:
            found.append(
                Issue(
                    "curves",
                    "qdlin_not_monotonic",
                    "warning",
                    f"{self.n_not_monotonic} of {self.n_records} discharge curves "
                    "decrease somewhere as voltage falls",
                    cell_id=self.cell_id,
                )
            )
        return found


def qdlin_is_monotonic(qdlin: np.ndarray, tolerance_ah: float = 1e-4) -> bool:
    """Discharge capacity must not fall as voltage falls (the grid runs high to low)."""
    finite = qdlin[np.isfinite(qdlin)]
    return finite.size < 2 or bool(np.all(np.diff(finite) >= -tolerance_ah))


def unit_observations(cycles: pd.DataFrame, cells: pd.DataFrame) -> dict[str, float | None]:
    """Facts that settle unit questions on real data (see docs/decisions.md, open questions)."""

    def q(series: pd.Series, p: float) -> float | None:
        clean = series.dropna()
        return float(clean.quantile(p)) if len(clean) else None

    return {
        "charge_time_median": q(cycles["charge_time_min"], 0.5),
        "q_discharge_median_ah": q(cycles["q_discharge_ah"], 0.5),
        "q_discharge_max_ah": q(cycles["q_discharge_ah"], 1.0),
        "internal_resistance_median_ohm": q(cycles["internal_resistance_ohm"], 0.5),
        "temp_avg_median_c": q(cycles["temp_avg_c"], 0.5),
        "cells_total": float(len(cells)),
        "cells_in_cohort": float(cells["in_cohort"].sum()),
    }


def summarize(issues: list[Issue], cells: pd.DataFrame) -> dict:
    by_check = Counter((i.severity, i.check) for i in issues)
    split_counts = cells.loc[cells["in_cohort"], "official_split"].value_counts().to_dict()
    return {
        "errors": sum(n for (sev, _), n in by_check.items() if sev == "error"),
        "warnings": sum(n for (sev, _), n in by_check.items() if sev == "warning"),
        "by_check": {f"{sev}:{check}": n for (sev, check), n in sorted(by_check.items())},
        "cohort_size": int(cells["in_cohort"].sum()),
        "split_counts": {str(k): int(v) for k, v in split_counts.items()},
        "expected_for_real_data": {"cohort_size": 124, "train": 41, "test1": 43, "test2": 40},
    }
