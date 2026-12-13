"""Tiny files with the same HDF5 layout as the MATR MATLAB v7.3 batch files.

They reproduce the parts of the real format that are easy to get wrong: struct fields stored
as object references, per-cycle vectors that are rows in some files and columns in others,
MATLAB's encoding of empty arrays, and text stored as UTF-16 code units. The discharge data
is generated from one known curve, so tests can check values exactly.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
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
    # Richer cells for the pipeline tests (defaults keep the original behaviour):
    channel_id: int | None = None
    barcode: str | None = None
    shape_drift: float = 0.0  # change of the curve exponent per cycle
    curve_noise: float = 0.0  # standard deviation of noise added to Qdlin, Ah
    capacity_offsets: dict[int, float] = field(default_factory=dict)  # summary anomalies
    zero_ir_cycles: tuple[int, ...] = ()
    cycle_offset: int = 0  # for a continuation record: cycles already run before it
    seed: int = 0

    knee: float | None = None  # cycle where fade starts to accelerate
    knee_rate: float = 0.0  # Ah per cycle squared after the knee

    def capacity(self) -> np.ndarray:
        k = np.arange(self.n_cycles) + self.cycle_offset
        q = self.q0 - self.fade_per_cycle * np.arange(self.n_cycles)
        if self.knee is not None:
            q = q - self.knee_rate * np.clip(k - self.knee, 0, None) ** 2
        return q

    def exponent(self, j: int) -> float:
        return 0.8 + self.shape_drift * (j + self.cycle_offset)


def discharge_curve(q_max: float, voltage: np.ndarray, exponent: float = 0.8) -> np.ndarray:
    """Capacity delivered by the time the cell has discharged down to `voltage`."""
    depth = np.clip((GRID_START_V - voltage) / (GRID_START_V - GRID_STOP_V), 0.0, 1.0)
    return q_max * depth**exponent


def write_fake_batch(
    path: Path, cells: list[FakeCell], points: int = 50, samples: int = 60, extras: bool = False
) -> Path:
    """Write a batch file; `extras` adds the channel_id, barcode and Vdlin fields."""
    grid = np.linspace(GRID_START_V, GRID_STOP_V, points)
    names = itertools.count()
    with h5py.File(path, "w") as f:
        refs = f.create_group("#refs#")
        batch = f.create_group("batch")
        names_top = ["summary", "cycles", "cycle_life", "policy_readable"]
        if extras:
            names_top += ["channel_id", "barcode", "Vdlin"]
        top = {
            name: batch.create_dataset(name, (len(cells), 1), dtype=h5py.ref_dtype)
            for name in names_top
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
            rng = np.random.default_rng(cell.seed)
            q_summary = q.copy()
            for j, offset in cell.capacity_offsets.items():
                q_summary[j] += offset
            ir = 0.016 + 1e-6 * k
            ir[list(cell.zero_ir_cycles)] = 0.0
            row = lambda v: np.asarray(v, dtype=float).reshape(1, -1)  # noqa: E731
            summary = refs.create_group(f"summary{i}")
            summary.create_dataset("cycle", data=row(k + 1))
            summary.create_dataset("QDischarge", data=row(q_summary))
            summary.create_dataset("QCharge", data=row(q + 0.002))
            summary.create_dataset("IR", data=row(ir))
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
                qdlin = discharge_curve(q[j], grid, cell.exponent(j))
                if cell.curve_noise:
                    qdlin = qdlin + rng.normal(0.0, cell.curve_noise, points)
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
            if extras:
                channel = cell.channel_id if cell.channel_id is not None else i + 1
                top["channel_id"][i, 0] = store(np.array([[float(channel)]]))
                text = cell.barcode or f"EL{150800000 + 100 * i + channel}"
                code = np.array([ord(c) for c in text], dtype=np.uint16).reshape(-1, 1)
                top["barcode"][i, 0] = store(code, char=True)
                top["Vdlin"][i, 0] = store(grid.reshape(-1, 1))
    return path
