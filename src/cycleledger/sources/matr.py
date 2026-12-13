"""Reader for the MIT-Stanford-TRI fast-charging dataset (Severson et al., 2019).

The batch files are MATLAB v7.3 files, which are HDF5 underneath. Each batch holds a struct
array `batch` with one element per cell. Struct fields are stored as datasets of HDF5 object
references, so reading a value means following a reference. The layout below matches the
authors' own loaders (BuildPkl_Batch*.ipynb in github.com/rdbraatz/data-driven-prediction-of-
battery-cycle-life-before-capacity-degradation):

    batch/summary[i]   -> group of per-cycle arrays: cycle, QDischarge, QCharge, IR, Tavg, ...
    batch/cycles[i]    -> group whose fields hold one reference per cycle: I, V, Qc, Qd, T, t,
                          Qdlin, Tdlin, discharge_dQdV
    batch/cycle_life[i], batch/policy_readable[i] -> scalar and text
    batch/channel_id[i], batch/barcode[i], batch/Vdlin[i] -> optional; Vdlin is the voltage
                          grid of the interpolated curves (used as `batch(i).Vdlin` in the
                          authors' Figure4_mac.m)

Two MATLAB storage details are handled here: empty arrays are stored as their dimensions
with a `MATLAB_empty` attribute (so they must not be read as numbers), and text is stored
as UTF-16 code units.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

SOURCE = "matr"
CHEMISTRY = "LFP/graphite"
CELL_MODEL = "A123 APR18650M1A"
NOMINAL_CAPACITY_AH = 1.1


@dataclass(frozen=True)
class BatchFile:
    tag: str
    date: str
    filename: str


BATCHES: dict[str, BatchFile] = {
    "b1": BatchFile("b1", "2017-05-12", "2017-05-12_batchdata_updated_struct_errorcorrect.mat"),
    "b2": BatchFile("b2", "2017-06-30", "2017-06-30_batchdata_updated_struct_errorcorrect.mat"),
    "b3": BatchFile("b3", "2018-04-12", "2018-04-12_batchdata_updated_struct_errorcorrect.mat"),
}

# Source field name -> our column name (see schema.py for units).
SUMMARY_FIELDS: dict[str, str] = {
    "cycle": "cycle_number",
    "QDischarge": "q_discharge_ah",
    "QCharge": "q_charge_ah",
    "IR": "internal_resistance_ohm",
    "Tavg": "temp_avg_c",
    "Tmin": "temp_min_c",
    "Tmax": "temp_max_c",
    "chargetime": "charge_time_min",
}
CURVE_FIELDS: dict[str, str] = {
    "Qdlin": "q_discharge_interp_ah",
    "Tdlin": "temp_interp_c",
    "discharge_dQdV": "dqdv_ah_per_v",
}
TIMESERIES_FIELDS: dict[str, str] = {
    "t": "time_min",
    "I": "current_raw",
    "V": "voltage_v",
    "Qc": "q_charge_ah",
    "Qd": "q_discharge_ah",
    "T": "temp_c",
}


def parse_key(key: str) -> tuple[str, int]:
    """Split an authors' key such as 'b2c15' into ('b2', 15)."""
    tag, _, pos = key.partition("c")
    if tag not in BATCHES or not pos.isdigit():
        raise ValueError(f"not a MATR cell key: {key!r}")
    return tag, int(pos)


@dataclass
class RawCell:
    """One cell as stored in a batch file, with arrays already dereferenced."""

    key: str
    position: int
    charge_policy: str
    cycle_life_raw: float
    summary: dict[str, np.ndarray]
    curves: list[dict[str, np.ndarray]] | None = None
    timeseries: list[dict[str, np.ndarray]] | None = None
    segment: np.ndarray | None = None  # per summary row: 0 original, 1 continuation
    curve_segment: list[int] = field(default_factory=list)  # per cycle record
    channel_id: str | None = None
    barcode: str | None = None
    vdlin: np.ndarray | None = None  # voltage grid of the interpolated curves, if stored

    @property
    def n_summary_rows(self) -> int:
        return max((len(v) for v in self.summary.values()), default=0)

    @property
    def n_cycles(self) -> int:
        records = self.curves if self.curves is not None else self.timeseries
        return len(records) if records is not None else self.n_summary_rows


def _is_empty(obj: h5py.Dataset) -> bool:
    return bool(obj.attrs.get("MATLAB_empty", 0))


def _vector(obj: h5py.Dataset) -> np.ndarray:
    """Read a numeric MATLAB array as a flat float vector (empty arrays become length 0)."""
    if _is_empty(obj):
        return np.empty(0, dtype=np.float64)
    return np.asarray(obj[()], dtype=np.float64).ravel()


def _text(obj: h5py.Dataset) -> str:
    """Read a MATLAB char array (UTF-16 code units) as a Python string."""
    if _is_empty(obj):
        return ""
    codes = np.asarray(obj[()]).ravel()
    if codes.dtype.kind in "ui":
        return "".join(chr(int(c)) for c in codes if c != 0)
    return codes.tobytes().decode("utf-8", errors="replace")


def _scalar(obj: h5py.Dataset) -> float:
    values = _vector(obj)
    return float(values[0]) if values.size else float("nan")


def _label(obj: h5py.Dataset) -> str | None:
    """Read a short identifier that may be stored as text or as a number."""
    if _is_empty(obj):
        return None
    matlab_class = obj.attrs.get("MATLAB_class", b"")
    if isinstance(matlab_class, bytes):
        matlab_class = matlab_class.decode()
    if matlab_class == "char":
        return _text(obj) or None
    values = _vector(obj)
    if not values.size:
        return None
    first = float(values[0])
    return str(int(first)) if first.is_integer() else f"{first:g}"


class MatrBatchReader:
    """Open one batch file and read its cells on demand. Use as a context manager."""

    def __init__(self, path: str | Path, tag: str):
        if tag not in BATCHES:
            raise ValueError(f"unknown batch tag {tag!r}")
        self.path = Path(path)
        self.tag = tag
        self._file = h5py.File(self.path, "r")
        self._batch = self._file["batch"]

    def __enter__(self) -> MatrBatchReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._file.close()

    def __len__(self) -> int:
        return int(self._batch["summary"].shape[0])

    def keys(self) -> list[str]:
        return [f"{self.tag}c{i}" for i in range(len(self))]

    def _deref(self, ref: h5py.Reference) -> h5py.Dataset | h5py.Group:
        return self._file[ref]

    def _field_ref(self, name: str, position: int) -> h5py.Reference:
        return self._batch[name][position, 0]

    def _optional(self, name: str, position: int) -> h5py.Dataset | None:
        if name not in self._batch:
            return None
        return self._deref(self._field_ref(name, position))

    def read_cell(self, position: int, *, curves: bool = True, timeseries: bool = False) -> RawCell:
        key = f"{self.tag}c{position}"
        policy = _text(self._deref(self._field_ref("policy_readable", position)))
        cycle_life = _scalar(self._deref(self._field_ref("cycle_life", position)))

        summary_group = self._deref(self._field_ref("summary", position))
        summary = self._read_summary(summary_group)

        cycles_group = self._deref(self._field_ref("cycles", position))
        curve_records = self._read_per_cycle(cycles_group, CURVE_FIELDS) if curves else None
        series_records = (
            self._read_per_cycle(cycles_group, TIMESERIES_FIELDS) if timeseries else None
        )
        n_records = len(curve_records or series_records or [])
        channel = self._optional("channel_id", position)
        barcode = self._optional("barcode", position)
        vdlin = self._optional("Vdlin", position)
        return RawCell(
            key=key,
            position=position,
            charge_policy=policy,
            cycle_life_raw=cycle_life,
            summary=summary,
            curves=curve_records,
            timeseries=series_records,
            segment=np.zeros(max((len(v) for v in summary.values()), default=0), dtype=np.int16),
            curve_segment=[0] * n_records,
            channel_id=_label(channel) if channel is not None else None,
            barcode=_label(barcode) if barcode is not None else None,
            vdlin=_vector(vdlin) if vdlin is not None else None,
        )

    def _read_summary(self, group: h5py.Group) -> dict[str, np.ndarray]:
        arrays = {
            column: _vector(group[name]) for name, column in SUMMARY_FIELDS.items() if name in group
        }
        length = max((len(v) for v in arrays.values()), default=0)
        # A missing or short field is padded with NaN so every column has the same length;
        # the quality report counts how often that happened.
        for column in SUMMARY_FIELDS.values():
            values = arrays.get(column, np.empty(0))
            if len(values) < length:
                arrays[column] = np.concatenate([values, np.full(length - len(values), np.nan)])
        return arrays

    def _read_per_cycle(
        self, group: h5py.Group, fields: dict[str, str]
    ) -> list[dict[str, np.ndarray]]:
        present = [name for name in fields if name in group]
        if not present:
            return []
        n_cycles = int(group[present[0]].shape[0])
        records = []
        for j in range(n_cycles):
            record = {}
            for name in present:
                record[fields[name]] = _vector(self._deref(group[name][j, 0]))
            records.append(record)
        return records
