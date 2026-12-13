"""Tiny files with the same HDF5 layout as the MATR MATLAB v7.3 batch files.

They reproduce the parts of the real format that are easy to get wrong: struct fields stored
as object references, per-cycle vectors that are rows in some files and columns in others,
MATLAB's encoding of empty arrays, and text stored as UTF-16 code units. The discharge data
is generated from one known curve, so tests can check values exactly.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

GRID_START_V, GRID_STOP_V = 3.5, 2.0
PER_CYCLE_FIELDS = ("I", "Qc", "Qd", "Qdlin", "T", "Tdlin", "V", "discharge_dQdV", "t")


@dataclass
class FakeCell:
    n_cycles: int
    cycle_life: float = float("nan")
    policy: str = "3.6C(80%)-3.6C"
    q0: float = 1.07
    fade_per_cycle: float = 2e-4
    empty_first_cycle: bool = False
    column_vectors: bool = False

    def capacity(self) -> np.ndarray:
        return self.q0 - self.fade_per_cycle * np.arange(self.n_cycles)


def discharge_curve(q_max: float, voltage: np.ndarray) -> np.ndarray:
    """Capacity delivered by the time the cell has discharged down to `voltage`."""
    depth = np.clip((GRID_START_V - voltage) / (GRID_START_V - GRID_STOP_V), 0.0, 1.0)
    return q_max * depth**0.8


def write_fake_batch(
    path: Path, cells: list[FakeCell], points: int = 50, samples: int = 60
) -> Path:
    grid = np.linspace(GRID_START_V, GRID_STOP_V, points)
    names = itertools.count()
    with h5py.File(path, "w") as f:
        refs = f.create_group("#refs#")
        batch = f.create_group("batch")
        top = {
            name: batch.create_dataset(name, (len(cells), 1), dtype=h5py.ref_dtype)
            for name in ("summary", "cycles", "cycle_life", "policy_readable")
        }

        def store(data: np.ndarray | None, *, empty: bool = False, char: bool = False):
            name = f"a{next(names)}"
            if empty:
                ds = refs.create_dataset(name, data=np.array([0, 0], dtype=np.uint64))
                ds.attrs["MATLAB_empty"] = np.uint8(1)
            else:
                ds = refs.create_dataset(name, data=data)
            if char:
                ds.attrs["MATLAB_class"] = np.bytes_("char")
            return ds.ref

        for i, cell in enumerate(cells):
            k = np.arange(cell.n_cycles, dtype=float)
            q = cell.capacity()
            row = lambda v: np.asarray(v, dtype=float).reshape(1, -1)  # noqa: E731
            summary = refs.create_group(f"summary{i}")
            summary.create_dataset("cycle", data=row(k + 1))
            summary.create_dataset("QDischarge", data=row(q))
            summary.create_dataset("QCharge", data=row(q + 0.002))
            summary.create_dataset("IR", data=row(0.016 + 1e-6 * k))
            summary.create_dataset("Tavg", data=row(np.full(cell.n_cycles, 32.0)))
            summary.create_dataset("Tmin", data=row(np.full(cell.n_cycles, 30.0)))
            summary.create_dataset("Tmax", data=row(np.full(cell.n_cycles, 35.0)))
            summary.create_dataset("chargetime", data=row(np.full(cell.n_cycles, 10.0)))
            top["summary"][i, 0] = summary.ref

            cycles = refs.create_group(f"cycles{i}")
            per_cycle = {
                name: cycles.create_dataset(name, (cell.n_cycles, 1), dtype=h5py.ref_dtype)
                for name in PER_CYCLE_FIELDS
            }
            shape = (-1, 1) if cell.column_vectors else (1, -1)
            v_discharge = np.linspace(GRID_START_V, GRID_STOP_V, samples)
            for j in range(cell.n_cycles):
                qdlin = discharge_curve(q[j], grid)
                values = {
                    "Qdlin": qdlin,
                    "Tdlin": np.full(points, 33.0),
                    "discharge_dQdV": np.gradient(qdlin, grid),
                    "t": np.linspace(0.0, 60.0, samples),
                    "I": np.full(samples, -4.0),
                    "V": v_discharge,
                    "Qc": np.zeros(samples),
                    "Qd": discharge_curve(q[j], v_discharge),
                    "T": np.full(samples, 33.0),
                }
                empty = cell.empty_first_cycle and j == 0
                for name in PER_CYCLE_FIELDS:
                    per_cycle[name][j, 0] = (
                        store(None, empty=True) if empty else store(values[name].reshape(shape))
                    )
            top["cycles"][i, 0] = cycles.ref
            top["cycle_life"][i, 0] = store(np.array([[cell.cycle_life]]))
            codes = np.array([ord(c) for c in cell.policy], dtype=np.uint16).reshape(-1, 1)
            top["policy_readable"][i, 0] = store(codes, char=True)
    return path
