"""Cohort rules: which cells are in, how records are stitched, how labels and splits are defined.

The rules live in `configs/matr_cohort.yaml`, transcribed from the authors' loaders with the
commit they came from. The Python and MATLAB loaders encode the cohort and the lifetime label
differently, so both label definitions are computed and kept side by side.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from cycleledger.sources.matr import RawCell


@dataclass(frozen=True)
class Stitch:
    target: str
    continuation: str
    add_len: int
    note: str = ""


@dataclass(frozen=True)
class VoltageGrid:
    start_v: float
    stop_v: float
    points: int
    status: str

    def values(self) -> np.ndarray:
        return np.linspace(self.start_v, self.stop_v, self.points)


@dataclass(frozen=True)
class SplitRule:
    primary_batches: tuple[str, ...]
    secondary_test_batch: str
    extra_test_position: int


@dataclass(frozen=True)
class CohortConfig:
    name: str
    sources: tuple[str, ...]
    stitches: tuple[Stitch, ...]
    exclusions: dict[str, str]
    eol_threshold_ah: float
    split: SplitRule
    voltage_grid: VoltageGrid

    @property
    def continuation_keys(self) -> set[str]:
        return {s.continuation for s in self.stitches}

    def stitch_for(self, key: str) -> Stitch | None:
        return next((s for s in self.stitches if s.target == key), None)


def load_cohort(path: str | Path) -> CohortConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    grid = raw["voltage_grid"]
    split = raw["official_split"]
    return CohortConfig(
        name=raw["name"],
        sources=tuple(raw.get("sources", [])),
        stitches=tuple(
            Stitch(s["target"], s["continuation"], int(s["add_len"]), s.get("note", ""))
            for s in raw.get("stitch", [])
        ),
        exclusions={str(k): str(v) for k, v in (raw.get("exclude") or {}).items()},
        eol_threshold_ah=float(raw["end_of_life_threshold_ah"]),
        split=SplitRule(
            primary_batches=tuple(split["primary_batches"]),
            secondary_test_batch=str(split["secondary_test_batch"]),
            extra_test_position=int(split["extra_test_position"]),
        ),
        voltage_grid=VoltageGrid(
            start_v=float(grid["start_v"]),
            stop_v=float(grid["stop_v"]),
            points=int(grid["points"]),
            status=str(grid["status"]),
        ),
    )


def stitch(target: RawCell, continuation: RawCell) -> RawCell:
    """Append a continuation record to its target cell, as the authors' Python loader does.

    Summary arrays are concatenated; the continuation's cycle numbers are offset by the length
    of the target's summary. Per-cycle records are appended after the target's records.
    """
    offset = target.n_summary_rows
    summary = {}
    for column, values in target.summary.items():
        extra = continuation.summary.get(column, np.full(continuation.n_summary_rows, np.nan))
        if column == "cycle_number":
            extra = extra + offset
        summary[column] = np.concatenate([values, extra])

    def _join(a: list | None, b: list | None) -> list | None:
        return None if a is None and b is None else (a or []) + (b or [])

    n_target = target.n_cycles
    n_cont = continuation.n_cycles
    return RawCell(
        key=target.key,
        position=target.position,
        charge_policy=target.charge_policy,
        cycle_life_raw=target.cycle_life_raw,
        summary=summary,
        curves=_join(target.curves, continuation.curves),
        timeseries=_join(target.timeseries, continuation.timeseries),
        segment=np.concatenate(
            [
                np.zeros(target.n_summary_rows, dtype=np.int16),
                np.ones(continuation.n_summary_rows, dtype=np.int16),
            ]
        ),
        curve_segment=[0] * n_target + [1] * n_cont,
        channel_id=target.channel_id,
        barcode=target.barcode,
        vdlin=target.vdlin,
    )


def cycle_life_py(cycle_life_raw: float, add_len: int | None) -> float:
    """Python loader's label: stored cycle_life, plus the continuation length if stitched."""
    return cycle_life_raw + add_len if add_len is not None else cycle_life_raw


def cycle_life_matlab(q_discharge: np.ndarray, n_cycles: int, threshold_ah: float) -> float:
    """MATLAB loader's label (LoadData.m), reproduced exactly, quirks included.

    If the last discharge capacity is below the threshold, the label is the first 1-based
    cycle below it; otherwise it is n_cycles + 1 (the cell never reached end of life).
    """
    q = np.asarray(q_discharge, dtype=float)
    if q.size and q[-1] < threshold_ah:
        return float(np.flatnonzero(q < threshold_ah)[0] + 1)
    return float(n_cycles + 1)


def official_split(ordered_cohort_keys: list[str], rule: SplitRule) -> dict[str, str]:
    """Reproduce the paper's split from the cohort keys in loader order.

    In 'Load Data.ipynb': test = even positions of batches 1+2 plus position 83,
    train = odd positions up to n-2, secondary test = all of batch 3.
    """
    primary = [k for k in ordered_cohort_keys if k.split("c")[0] in rule.primary_batches]
    secondary = [k for k in ordered_cohort_keys if k.split("c")[0] == rule.secondary_test_batch]
    n = len(primary)
    test1 = set(range(0, n, 2))
    if rule.extra_test_position < n:
        test1.add(rule.extra_test_position)
    train = set(range(1, n - 1, 2)) - test1
    labels: dict[str, str] = {}
    for pos, key in enumerate(primary):
        if pos in test1:
            labels[key] = "test1"
        elif pos in train:
            labels[key] = "train"
    for key in secondary:
        labels[key] = "test2"
    return labels
