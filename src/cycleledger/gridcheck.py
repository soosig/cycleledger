"""Find out which voltage grid the source used for its interpolated discharge curves.

The authors' figure code reads the grid from a per-cell `Vdlin` field; if the files store it,
this check reports it directly. Independently, it rebuilds Qdlin from the raw voltage and
capacity of a few cycles for each candidate grid and reports which candidate reproduces the
stored curve, so the two answers can confirm each other.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cycleledger.sources.matr import MatrBatchReader

CANDIDATES: tuple[tuple[float, float], ...] = ((3.6, 2.0), (3.5, 2.0))


def rebuild_qdlin(
    current: np.ndarray,
    voltage: np.ndarray,
    q_discharge: np.ndarray,
    grid: np.ndarray,
    discharge_below: float = -0.1,
) -> np.ndarray:
    """Interpolate discharge capacity onto `grid` from the discharge part of one cycle."""
    mask = current < discharge_below
    if mask.sum() < 10:
        return np.full(len(grid), np.nan)
    v_unique, first = np.unique(voltage[mask], return_index=True)
    q_unique = q_discharge[mask][first]
    return np.interp(grid, v_unique, q_unique, left=np.nan, right=np.nan)


def check_voltage_grid(
    mat_path: Path,
    tag: str,
    positions: list[int],
    cycles: tuple[int, ...] = (10, 100),
    points: int = 1000,
    candidates: tuple[tuple[float, float], ...] = CANDIDATES,
) -> dict:
    """Compare stored Qdlin with rebuilt curves for each candidate grid; smaller error wins."""
    comparisons = []
    stored_grids: set[tuple[float, float, int]] = set()
    with MatrBatchReader(mat_path, tag) as reader:
        for position in positions:
            cell = reader.read_cell(position, curves=True, timeseries=True)
            if cell.vdlin is not None and cell.vdlin.size:
                grid = cell.vdlin
                stored_grids.add(
                    (round(float(grid[0]), 4), round(float(grid[-1]), 4), int(grid.size))
                )
            for j in cycles:
                if j >= cell.n_cycles:
                    continue
                stored = cell.curves[j]["q_discharge_interp_ah"]
                series = cell.timeseries[j]
                if len(stored) != points:
                    continue
                row: dict[str, object] = {"cell": cell.key, "cycle_index": j}
                for start, stop in candidates:
                    grid = np.linspace(start, stop, points)
                    rebuilt = rebuild_qdlin(
                        series["current_raw"], series["voltage_v"], series["q_discharge_ah"], grid
                    )
                    both = np.isfinite(rebuilt) & np.isfinite(stored)
                    row[f"{start}-{stop}"] = (
                        float(np.median(np.abs(rebuilt[both] - stored[both])))
                        if both.any()
                        else None
                    )
                comparisons.append(row)
    medians = {}
    for start, stop in candidates:
        name = f"{start}-{stop}"
        errors = [r[name] for r in comparisons if r[name] is not None]
        medians[name] = float(np.median(errors)) if errors else None
    scored = {k: v for k, v in medians.items() if v is not None}
    return {
        "file": Path(mat_path).name,
        "stored_grids": [
            {"start_v": a, "stop_v": b, "points": n} for a, b, n in sorted(stored_grids)
        ],
        "n_comparisons": len(comparisons),
        "median_abs_error_ah": medians,
        "best_grid": min(scored, key=scored.get) if scored else None,
        "comparisons": comparisons,
    }
