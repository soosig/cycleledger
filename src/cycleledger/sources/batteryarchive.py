"""Reader for Battery Archive time-series CSVs (used for the Sandia LFP cells).

Battery Archive publishes each cell as `<cell>_timeseries.csv` with columns such as
Cycle_Index, Test_Time (s), Current (A), Voltage (V), Charge_Capacity (Ah),
Discharge_Capacity (Ah) and Cell_Temperature (C). Cell names encode the test condition:
SNL_18650_LFP_25C_0-100_0.5-1C_a = LFP, 25 degC, 0-100% SOC, 0.5C charge, 1C discharge,
replicate a.

The reader streams the file (they can be large), summarises each cycle and rebuilds the
discharge curve Q(V) on a fixed voltage grid, so the cells land in the same tables as MATR.
Nothing here assumes a sign convention or whether capacity counters reset each cycle:
  * the discharge sign is taken from the current while the discharge counter increases;
  * per-cycle capacity is the range of the counter within the cycle.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = "snl"
NAME = re.compile(
    r"(?P<name>SNL_18650_(?P<chemistry>[A-Z]+)_(?P<temp_c>\d+)C_(?P<soc>\d+-\d+)_"
    r"(?P<charge_c>\d+(?:\.\d+)?)-(?P<discharge_c>\d+(?:\.\d+)?)C_(?P<replicate>[a-z]))"
)
COLUMNS = {
    "Cycle_Index": "cycle",
    "Test_Time (s)": "time_s",
    "Current (A)": "current_a",
    "Voltage (V)": "voltage_v",
    "Charge_Capacity (Ah)": "q_charge_ah",
    "Discharge_Capacity (Ah)": "q_discharge_ah",
    "Cell_Temperature (C)": "temp_c",
}
REQUIRED = ("Cycle_Index", "Test_Time (s)", "Current (A)", "Voltage (V)", "Discharge_Capacity (Ah)")
ACTIVE_CURRENT_A = 0.05  # below this the cell is resting
MIN_DISCHARGE_SAMPLES = 10


@dataclass(frozen=True)
class CellFile:
    name: str
    chemistry: str
    temp_c: float
    soc_window: str
    charge_c: float
    discharge_c: float
    replicate: str
    path: Path

    @property
    def condition(self) -> str:
        return f"{self.temp_c:g}C_{self.soc_window}_{self.charge_c:g}-{self.discharge_c:g}C"


def parse_name(path: Path) -> CellFile | None:
    match = NAME.search(path.name)
    if match is None:
        return None
    g = match.groupdict()
    return CellFile(
        name=g["name"],
        chemistry=g["chemistry"],
        temp_c=float(g["temp_c"]),
        soc_window=g["soc"],
        charge_c=float(g["charge_c"]),
        discharge_c=float(g["discharge_c"]),
        replicate=g["replicate"],
        path=path,
    )


def find_cells(directory: Path, chemistry: str, soc_window: str) -> list[CellFile]:
    """Time-series files in `directory` for one chemistry and state-of-charge window."""
    found = []
    for path in sorted(Path(directory).glob("*timeseries*.csv")):
        cell = parse_name(path)
        if cell and cell.chemistry == chemistry and cell.soc_window == soc_window:
            found.append(cell)
    return found


def iter_cycles(
    path: Path, chunksize: int = 500_000
) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
    """Yield (Cycle_Index, column arrays) for each cycle, in file order, reading in chunks."""
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in REQUIRED if c not in header]
    if missing:
        raise ValueError(f"{path.name}: missing column(s) {missing}; found {list(header)}")
    usecols = [c for c in COLUMNS if c in header]
    finished: set[int] = set()
    carry: pd.DataFrame | None = None

    def emit(frame: pd.DataFrame):
        for cycle, group in frame.groupby("cycle", sort=False):
            cycle = int(cycle)
            if cycle in finished:
                raise ValueError(
                    f"{path.name}: rows of cycle {cycle} are not contiguous; sort the file by "
                    "Test_Time before ingesting"
                )
            finished.add(cycle)
            yield cycle, {col: group[col].to_numpy() for col in group.columns if col != "cycle"}

    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize):
        chunk = chunk.rename(columns=COLUMNS).dropna(subset=["cycle"])
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        if chunk.empty:
            continue
        last = chunk["cycle"].iloc[-1]
        tail = chunk["cycle"] == last
        carry = chunk[tail]
        yield from emit(chunk[~tail])
    if carry is not None and len(carry):
        yield from emit(carry)


def discharge_sign(current: np.ndarray, q_discharge: np.ndarray) -> float | None:
    """Sign of the current while the discharge counter rises (None if it never does)."""
    rising = np.diff(q_discharge, prepend=q_discharge[:1]) > 1e-6
    active = rising & (np.abs(current) > ACTIVE_CURRENT_A)
    if active.sum() < MIN_DISCHARGE_SAMPLES:
        return None
    return float(np.sign(np.median(current[active])))


def curve_on_grid(voltage: np.ndarray, capacity: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Capacity delivered by the time the voltage first fell to each grid value.

    Voltage noise is removed by following the running minimum of the voltage, which with the
    running maximum of capacity gives a monotone curve. Above the first discharge voltage the
    capacity is 0; below the lowest voltage reached it is undefined (NaN).
    """
    if len(voltage) < MIN_DISCHARGE_SAMPLES:
        return np.full(len(grid), np.nan)
    v = np.minimum.accumulate(voltage)
    q = np.maximum.accumulate(capacity - capacity[0])
    x, y = v[::-1], q[::-1]  # increasing voltage for np.interp
    values = np.interp(grid, x, y, left=np.nan, right=0.0)
    values[grid > v[0]] = 0.0
    return values


@dataclass
class CycleSummary:
    cycle: int
    q_discharge_ah: float
    q_charge_ah: float
    discharge_current_a: float
    charge_time_min: float
    temp_avg_c: float
    temp_min_c: float
    temp_max_c: float
    curve: np.ndarray | None = field(default=None, repr=False)


def summarize_cycle(
    cycle: int, data: dict[str, np.ndarray], sign: float, grid: np.ndarray
) -> CycleSummary:
    current, voltage = data["current_a"], data["voltage_v"]
    q_dis = data["q_discharge_ah"]
    active = np.abs(current) > ACTIVE_CURRENT_A
    discharging = active & (np.sign(current) == sign)
    charging = active & (np.sign(current) == -sign)
    time_s = data["time_s"]
    step = np.diff(time_s, prepend=time_s[:1])
    temp = data.get("temp_c")
    q_chg = data.get("q_charge_ah")

    def span(values: np.ndarray | None) -> float:
        if values is None or not np.any(np.isfinite(values)):
            return float("nan")
        return float(np.nanmax(values) - np.nanmin(values))

    def stat(fn, values: np.ndarray | None) -> float:
        if values is None or not np.any(np.isfinite(values)):
            return float("nan")
        return float(fn(values))

    curve = None
    if discharging.sum() >= MIN_DISCHARGE_SAMPLES:
        curve = curve_on_grid(voltage[discharging], q_dis[discharging], grid)
    return CycleSummary(
        cycle=cycle,
        q_discharge_ah=span(q_dis),
        q_charge_ah=span(q_chg),
        discharge_current_a=float(np.median(np.abs(current[discharging])))
        if discharging.any()
        else float("nan"),
        charge_time_min=float(step[charging].sum() / 60.0),
        temp_avg_c=stat(np.nanmean, temp),
        temp_min_c=stat(np.nanmin, temp),
        temp_max_c=stat(np.nanmax, temp),
        curve=curve,
    )


@dataclass
class CellRead:
    """One cell's cycles, all of them (regular and diagnostic), in file order."""

    file: CellFile
    cycles: list[CycleSummary]
    sign: float | None


def read_cell(cell: CellFile, grid: np.ndarray, chunksize: int = 500_000) -> CellRead:
    sign = None
    pending: list[tuple[int, dict[str, np.ndarray]]] = []
    summaries: list[CycleSummary] = []
    for cycle, data in iter_cycles(cell.path, chunksize=chunksize):
        if sign is None:
            sign = discharge_sign(data["current_a"], data["q_discharge_ah"])
            if sign is None:
                pending.append((cycle, data))  # can't tell yet; summarise once the sign is known
                continue
            summaries += [summarize_cycle(c, d, sign, grid) for c, d in pending]
            pending.clear()
        summaries.append(summarize_cycle(cycle, data, sign, grid))
    if sign is None:
        return CellRead(cell, [], None)
    return CellRead(cell, summaries, sign)


def is_regular(summary: CycleSummary, cell: CellFile, nominal_ah: float, tolerance: float) -> bool:
    """A cycle at the cell's nominal discharge rate (diagnostic cycles run at other rates)."""
    target = cell.discharge_c * nominal_ah
    current = summary.discharge_current_a
    return bool(
        np.isfinite(current)
        and abs(current - target) <= tolerance * target
        and summary.curve is not None
    )


def end_of_life(q: np.ndarray, threshold: float, smoothing: int) -> int | None:
    """1-based count of regular cycles until the smoothed capacity first falls below threshold."""
    if len(q) == 0:
        return None
    smooth = pd.Series(q).rolling(smoothing, center=True, min_periods=1).median().to_numpy()
    below = np.flatnonzero(smooth < threshold)
    return int(below[0]) + 1 if below.size else None
