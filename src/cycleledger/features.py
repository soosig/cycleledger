"""Features for lifetime prediction, built only from cycles a prediction is allowed to see.

Cell-level table (features_cell): the early-prediction features of Severson et al. (2019),
computed from the first 100 cycles, plus discharge dQ/dV peak features.
  * dQ(V) = Q_100(V) - Q_10(V), the change in the discharge curve between cycle 10 and 100.
    Variance uses N-1 in the denominator; skewness and kurtosis are the uncorrected (biased)
    estimates, as MATLAB's defaults compute them. All four enter as log10 of absolute values.
  * Capacity-curve, charge-time, temperature and resistance features as in the paper's
    Table 1; the temperature integral is replaced by the mean per-cycle temperature because
    the summary has no within-cycle times (a constant factor that standardisation removes).
  * dQ/dV of each discharge curve is a Savitzky-Golay derivative on the uniform voltage grid,
    computed the same way for every dataset. The main LFP peak is its most negative point.

Row-level table (features_checkpoint): for each checkpoint k = 100, 150, ... below a cell's
life, features from cycles up to k only, and the remaining cycles (life - k) as the target.
Several rows per cell is what makes row-level random splits leak, which the audit measures.

Quality-control policies: "none" uses every cycle; "exclude" skips flagged cycles and, where a
feature needs one specific cycle, takes the nearest clean cycle within a few cycles. A
substitute is never taken from after the prediction cycle, so no feature sees the future.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.signal import savgol_filter
from scipy.stats import kurtosis, skew

from cycleledger.ledger import Ledger
from cycleledger.paths import processed_dir
from cycleledger.provenance import input_ref, record_artifact
from cycleledger.schema import FEATURES_CELL, FEATURES_CHECKPOINT
from cycleledger.settings import AnalysisConfig, Checkpoints, EarlyPrediction, load_analysis

POLICIES = ("none", "exclude")
SUMMARY_COLUMNS = [
    "cycle_index",
    "q_discharge_ah",
    "internal_resistance_ohm",
    "temp_avg_c",
    "charge_time_min",
]
DQ_FEATURES = ("log_var_dq", "log_abs_min_dq", "log_abs_skew_dq", "log_abs_kurt_dq")


def _log10_abs(value: float) -> float:
    value = abs(float(value))
    return float(np.log10(value)) if np.isfinite(value) and value > 0 else float("nan")


def delta_q_stats(delta: np.ndarray) -> dict[str, float]:
    """log10 |variance|, |min|, |skewness| and |kurtosis| of a dQ(V) curve."""
    d = np.asarray(delta, dtype=float)
    d = d[np.isfinite(d)]
    if d.size < 3:
        return dict.fromkeys(DQ_FEATURES, float("nan"))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "log_var_dq": _log10_abs(np.var(d, ddof=1)),
            "log_abs_min_dq": _log10_abs(np.min(d)),
            "log_abs_skew_dq": _log10_abs(skew(d, bias=True)),
            "log_abs_kurt_dq": _log10_abs(kurtosis(d, fisher=False, bias=True)),
        }


def dqdv(q: np.ndarray, voltage: np.ndarray) -> np.ndarray:
    """Smoothed dQ/dV on a uniform grid. Negative for discharge on a high-to-low grid."""
    q = np.asarray(q, dtype=float)
    out = np.full(q.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(q))
    if finite.size < 7:
        return out
    lo, hi = finite[0], finite[-1] + 1  # the curve is defined on one contiguous stretch
    segment = q[lo:hi]
    if not np.all(np.isfinite(segment)):
        segment = pd.Series(segment).interpolate(limit_area="inside").to_numpy()
    step = float(voltage[1] - voltage[0])
    window = max(7, int(round(segment.size / 30)) | 1)
    window = min(window, segment.size if segment.size % 2 else segment.size - 1)
    out[lo:hi] = savgol_filter(segment, window, 3, deriv=1, delta=step)
    return out


def main_peak(curve: np.ndarray, voltage: np.ndarray) -> tuple[float, float]:
    """(voltage, height) of the largest discharge dQ/dV peak; height is positive."""
    if not np.any(np.isfinite(curve)):
        return float("nan"), float("nan")
    i = int(np.nanargmin(curve))
    return float(voltage[i]), float(-curve[i])


def pick_cycle(target: int, usable: Callable[[int], bool], within: int, latest: int) -> int | None:
    """`target` if usable, else the nearest usable cycle within `within`, never after `latest`."""
    if target <= latest and usable(target):
        return target
    for step in range(1, within + 1):
        for candidate in (target - step, target + step):
            if 0 <= candidate <= latest and usable(candidate):
                return candidate
    return None


@dataclass
class CellData:
    """Everything one cell's features are computed from."""

    summary: pd.DataFrame  # indexed by cycle_index
    curve_cycles: dict[int, np.ndarray]  # cycle_index -> Q(V) on the grid
    voltage: np.ndarray
    flagged: set[int]

    def clean_summary(self, policy: str) -> pd.DataFrame:
        if policy == "exclude" and self.flagged:
            frame = self.summary.copy()
            frame.loc[frame.index.isin(list(self.flagged))] = np.nan
            return frame
        return self.summary

    def curve_usable(self, policy: str) -> Callable[[int], bool]:
        def usable(cycle: int) -> bool:
            q = self.curve_cycles.get(cycle)
            if q is None or np.mean(np.isfinite(q)) < 0.5:
                return False
            return not (policy == "exclude" and cycle in self.flagged)

        return usable

    def value_usable(self, column: str, policy: str) -> Callable[[int], bool]:
        frame = self.clean_summary(policy)

        def usable(cycle: int) -> bool:
            if cycle not in frame.index:
                return False
            value = frame.at[cycle, column]
            if column == "internal_resistance_ohm":
                return bool(np.isfinite(value) and value > 0)
            return bool(np.isfinite(value))

        return usable


def _window(policy: str, within: int) -> int:
    return within if policy == "exclude" else 0


def cell_features(data: CellData, policy: str, ep: EarlyPrediction) -> dict[str, float]:
    """The cell-level feature row (see module docstring), using cycles up to cycle_b only."""
    a_target, b_target = ep.cycle_a_index, ep.cycle_b_index
    within = _window(policy, ep.substitute_within)
    usable_curve = data.curve_usable(policy)
    b = pick_cycle(b_target, usable_curve, within, latest=b_target)
    a = pick_cycle(a_target, usable_curve, within, latest=b_target)
    row: dict[str, float] = {"cycle_a": a, "cycle_b": b}
    if a is not None and b is not None and a < b:
        qa, qb = data.curve_cycles[a], data.curve_cycles[b]
        row |= delta_q_stats(qb - qa)
        va, ha = main_peak(dqdv(qa, data.voltage), data.voltage)
        vb, hb = main_peak(dqdv(qb, data.voltage), data.voltage)
        row |= {
            "dqdv_peak_v_a": va,
            "dqdv_peak_v_b": vb,
            "dqdv_peak_shift_v": vb - va,
            "dqdv_peak_height_ratio": hb / ha if ha else float("nan"),
        }

    s = data.clean_summary(policy)
    span = s.loc[(s.index >= 1) & (s.index <= b_target)]  # 1-based cycles 2..100
    q = span["q_discharge_ah"]
    c2 = pick_cycle(1, data.value_usable("q_discharge_ah", policy), within, latest=b_target)
    q2 = float(s.at[c2, "q_discharge_ah"]) if c2 is not None else float("nan")
    row["qd_cycle2"] = q2
    row["qd_max_minus_cycle2"] = float(q.max() - q2) if q.notna().any() else float("nan")
    fit = q.dropna()
    if len(fit) >= 10:
        slope, intercept = np.polyfit(fit.index.to_numpy(dtype=float) + 1, fit.to_numpy(), 1)
        row["slope_2_100"], row["intercept_2_100"] = float(slope), float(intercept)
    first5 = s.loc[s.index < 5, "charge_time_min"]
    row["charge_time_first5"] = float(first5.mean()) if first5.notna().any() else float("nan")
    temp = span["temp_avg_c"]
    row["temp_mean_2_100"] = float(temp.mean()) if temp.notna().any() else float("nan")
    ir = span["internal_resistance_ohm"]
    ir = ir[ir > 0]
    row["ir_min_2_100"] = float(ir.min()) if len(ir) else float("nan")
    usable_ir = data.value_usable("internal_resistance_ohm", policy)
    i2 = pick_cycle(1, usable_ir, within, latest=b_target)
    i100 = pick_cycle(b_target, usable_ir, within, latest=b_target)
    if i2 is not None and i100 is not None and i2 < i100:
        row["ir_100_minus_2"] = float(
            s.at[i100, "internal_resistance_ohm"] - s.at[i2, "internal_resistance_ohm"]
        )
    return row


def checkpoint_features(
    data: CellData, k: int, policy: str, cp: Checkpoints, within: int
) -> dict[str, float]:
    """Features at checkpoint k (k cycles observed, so cycle_index 0..k-1 may be used)."""
    latest = k - 1
    within = _window(policy, within)
    usable_curve = data.curve_usable(policy)
    b = pick_cycle(latest, usable_curve, within, latest=latest)
    a = pick_cycle(latest - cp.window, usable_curve, within, latest=latest)
    row: dict[str, float] = {}
    if a is not None and b is not None and a < b:
        stats = delta_q_stats(data.curve_cycles[b] - data.curve_cycles[a])
        row["log_var_dq_window"] = stats["log_var_dq"]
        row["log_abs_min_dq_window"] = stats["log_abs_min_dq"]
    s = data.clean_summary(policy)
    ck = pick_cycle(latest, data.value_usable("q_discharge_ah", policy), within, latest=latest)
    row["qd_k"] = float(s.at[ck, "q_discharge_ah"]) if ck is not None else float("nan")
    recent = s.loc[(s.index > latest - 10) & (s.index <= latest), "q_discharge_ah"].dropna()
    if len(recent) >= 5:
        row["slope_last10"] = float(np.polyfit(recent.index.to_numpy(dtype=float), recent, 1)[0])
    return row


def checkpoints_for(life: float, n_cycles: int, cp: Checkpoints) -> list[int]:
    """Checkpoints k with data available and life still ahead (remaining cycles > 0)."""
    if not np.isfinite(life):
        return []
    last = min(int(life) - 1, n_cycles, cp.max_cycle)
    return list(range(cp.start, last + 1, cp.step))


def needed_curve_cycles(ks: list[int], ep: EarlyPrediction, cp: Checkpoints) -> list[int]:
    targets = {ep.cycle_a_index, ep.cycle_b_index}
    for k in ks:
        targets |= {k - 1, k - 1 - cp.window}
    pad = ep.substitute_within
    return sorted({t + d for t in targets for d in range(-pad, pad + 1) if t + d >= 0})


@dataclass
class FeatureResult:
    cell_path: Path
    checkpoint_path: Path
    n_cells: int
    n_checkpoint_rows: int


def build_features(
    root: Path,
    *,
    source: str = "matr",
    version: str,
    analysis: AnalysisConfig | None = None,
    log: Callable[[str], None] = print,
) -> FeatureResult:
    """Compute both feature tables for every cohort cell of one processed dataset."""
    analysis = analysis or load_analysis()
    ep, cp = analysis.early_prediction, analysis.checkpoints
    ledger = Ledger(root, version)
    out = processed_dir(source, root, version)
    if not ledger.has(source, "cycle_flags"):
        raise FileNotFoundError("cycle_flags.parquet is missing; run `cycleledger qc` first")
    cells = ledger.cells(source, in_cohort=True)
    cycles = ledger.table(source, "cycles", columns=["cell_id", *SUMMARY_COLUMNS])
    flags = ledger.table(source, "cycle_flags", columns=["cell_id", "cycle_index", "flagged"])
    flagged_by_cell = flags[flags["flagged"]].groupby("cell_id")["cycle_index"].apply(set).to_dict()
    summaries = {cid: g.set_index("cycle_index") for cid, g in cycles.groupby("cell_id")}
    log(f"Features for {len(cells)} cohort cells of {source} v{version}")

    cell_rows, checkpoint_rows = [], []
    for cell in cells.itertuples():
        life = getattr(cell, analysis.label)
        life = float(life) if life is not None and pd.notna(life) else float("nan")
        summary = summaries.get(cell.cell_id)
        if summary is None:
            continue
        summary = summary.drop(columns="cell_id")
        ks = checkpoints_for(life, len(summary), cp)
        cyc, voltage, values = ledger.curve_matrix(
            cell.cell_id, needed_curve_cycles(ks, ep, cp), source=source
        )
        data = CellData(
            summary=summary,
            curve_cycles={int(c): values[i] for i, c in enumerate(cyc)},
            voltage=voltage,
            flagged=flagged_by_cell.get(cell.cell_id, set()),
        )
        for policy in POLICIES:
            row = {
                "cell_id": cell.cell_id,
                "qc_policy": policy,
                "batch": cell.batch,
                "official_split": cell.official_split,
                "label_cycles": life,
                "log10_label": np.log10(life) if life > 0 else float("nan"),
            }
            cell_rows.append(row | cell_features(data, policy, ep))
            for k in ks:
                rul = life - k
                checkpoint_rows.append(
                    {
                        "cell_id": cell.cell_id,
                        "qc_policy": policy,
                        "batch": cell.batch,
                        "k": k,
                        "rul_cycles": rul,
                        "log10_rul": np.log10(rul),
                    }
                    | checkpoint_features(data, k, policy, cp, ep.substitute_within)
                )

    cell_frame = pd.DataFrame(cell_rows).reindex(columns=FEATURES_CELL.column_names)
    checkpoint_frame = pd.DataFrame(checkpoint_rows).reindex(
        columns=FEATURES_CHECKPOINT.column_names
    )
    cell_path = out / "features_cell.parquet"
    checkpoint_path = out / "features_checkpoint.parquet"
    pq.write_table(FEATURES_CELL.to_arrow(cell_frame), cell_path, compression="zstd")
    pq.write_table(
        FEATURES_CHECKPOINT.to_arrow(checkpoint_frame), checkpoint_path, compression="zstd"
    )
    inputs = [
        input_ref(out / f"{name}.parquet", root)
        for name in ("cells", "cycles", "curves", "cycle_flags")
    ]
    params = {
        "label": analysis.label,
        "early_prediction": vars(ep),
        "checkpoints": vars(cp),
        "policies": list(POLICIES),
    }
    record_artifact(cell_path, inputs=inputs, parameters=params, n_rows=len(cell_frame), root=root)
    record_artifact(
        checkpoint_path, inputs=inputs, parameters=params, n_rows=len(checkpoint_frame), root=root
    )
    log(f"  {len(cell_frame)} cell rows, {len(checkpoint_frame)} checkpoint rows")
    return FeatureResult(cell_path, checkpoint_path, len(cells), len(checkpoint_frame))
