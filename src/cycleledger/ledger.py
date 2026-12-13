"""Read access to processed datasets and results, with provenance attached.

Everything that reads processed data (features, models, the REST API and the MCP server) goes
through this class, so each query is written once and every answer can say where it came from.
Parquet files are queried in place with DuckDB; nothing is loaded that a query doesn't need.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from cycleledger import __version__
from cycleledger.paths import data_root, processed_dir, results_dir
from cycleledger.provenance import sidecar_path
from cycleledger.schema import ALL_TABLES, TableSpec

SPECS: dict[str, TableSpec] = {spec.name: spec for spec in ALL_TABLES}
RESULT_FILES = {
    "qc": None,  # lives next to the processed tables; see Ledger.results
    "audit": "audit.json",
    "uncertainty": "uncertainty.json",
    "sealed": "sealed/sealed.json",
}


class DatasetNotFoundError(FileNotFoundError):
    """A processed table or result file that a query needs has not been built yet."""


def default_dataset_version() -> str:
    return __version__.split("+")[0]


def _literal(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """JSON-safe rows: NaN becomes None and numpy scalars become Python scalars."""
    clean = frame.astype(object).where(frame.notna(), None)
    return json.loads(clean.to_json(orient="records", date_format="iso"))


class Ledger:
    """Query one dataset version of every source, plus the results computed from it."""

    def __init__(self, root: str | Path | None = None, version: str | None = None) -> None:
        self.root = data_root(root)
        self.version = version or default_dataset_version()
        self._con = duckdb.connect()
        # One connection must not run two queries at once; the REST API serves requests
        # from several threads, so queries take turns.
        self._lock = threading.Lock()

    # -- locations ---------------------------------------------------------------------------

    def dataset_dir(self, source: str) -> Path:
        return processed_dir(source, self.root, self.version)

    def results_dir(self) -> Path:
        return results_dir(self.root, self.version)

    def path(self, source: str, table: str) -> Path:
        path = self.dataset_dir(source) / f"{table}.parquet"
        if not path.exists():
            raise DatasetNotFoundError(
                f"{path} does not exist. Build it first (`cycleledger run-all` builds everything)."
            )
        return path

    def has(self, source: str, table: str) -> bool:
        return (self.dataset_dir(source) / f"{table}.parquet").exists()

    def datasets(self) -> list[dict[str, Any]]:
        """Every processed dataset under the data root, newest version last."""
        found = []
        for manifest in sorted((self.root / "processed").glob("*/v*/dataset.json")):
            info = json.loads(manifest.read_text(encoding="utf-8"))
            info["path"] = manifest.parent.relative_to(self.root).as_posix()
            found.append(info)
        return found

    # -- generic queries ---------------------------------------------------------------------

    def _check_columns(self, table: str, columns: list[str] | None) -> str:
        if not columns:
            return "*"
        allowed = set(SPECS[table].column_names)
        unknown = [c for c in columns if c not in allowed]
        if unknown:
            raise ValueError(f"Unknown column(s) for {table}: {', '.join(unknown)}")
        return ", ".join(f'"{c}"' for c in columns)

    def table(
        self,
        source: str,
        table: str,
        *,
        where: str | None = None,
        params: list[Any] | None = None,
        columns: list[str] | None = None,
        order_by: str | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Read a processed table. `where` must use `?` placeholders for every value."""
        selected = self._check_columns(table, columns)
        sql = f"SELECT {selected} FROM read_parquet({_literal(self.path(source, table))})"
        if where:
            sql += f" WHERE {where}"
        if order_by:
            sql += f" ORDER BY {order_by}"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        with self._lock:
            return self._con.execute(sql, params or []).df()

    # -- domain queries ----------------------------------------------------------------------

    def cells(
        self, source: str = "matr", *, split: str | None = None, in_cohort: bool | None = None
    ) -> pd.DataFrame:
        clauses, params = [], []
        if split is not None:
            clauses.append("official_split = ?")
            params.append(split)
        if in_cohort is not None:
            clauses.append("in_cohort = ?")
            params.append(in_cohort)
        return self.table(
            source, "cells", where=" AND ".join(clauses) or None, params=params, order_by="cell_id"
        )

    def cell(self, cell_id: str, source: str | None = None) -> dict[str, Any]:
        source = source or source_of(cell_id)
        rows = self.table(source, "cells", where="cell_id = ?", params=[cell_id])
        if rows.empty:
            raise KeyError(f"No cell {cell_id!r} in the {source} dataset v{self.version}")
        return _records(rows)[0]

    def cycles(
        self,
        cell_id: str,
        *,
        start: int | None = None,
        stop: int | None = None,
        columns: list[str] | None = None,
        source: str | None = None,
    ) -> pd.DataFrame:
        source = source or source_of(cell_id)
        clauses, params = ["cell_id = ?"], [cell_id]
        if start is not None:
            clauses.append("cycle_index >= ?")
            params.append(int(start))
        if stop is not None:
            clauses.append("cycle_index < ?")
            params.append(int(stop))
        if columns and "cycle_index" not in columns:
            columns = ["cycle_index", *columns]
        return self.table(
            source,
            "cycles",
            where=" AND ".join(clauses),
            params=params,
            columns=columns,
            order_by="cycle_index",
        )

    def flags(self, cell_id: str, *, source: str | None = None) -> pd.DataFrame:
        source = source or source_of(cell_id)
        return self.table(
            source, "cycle_flags", where="cell_id = ?", params=[cell_id], order_by="cycle_index"
        )

    def curve_matrix(
        self,
        cell_id: str,
        cycle_indices: list[int] | np.ndarray | None = None,
        *,
        column: str = "q_discharge_interp_ah",
        source: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Interpolated curves of one cell as (cycle_index[n], voltage[p], values[n, p]).

        Cycles without a stored curve are left out, so check the returned cycle indices.
        """
        source = source or source_of(cell_id)
        if column not in ("q_discharge_interp_ah", "temp_interp_c", "dqdv_ah_per_v"):
            raise ValueError(f"{column} is not a curve column")
        clauses, params = ["cell_id = ?"], [cell_id]
        if cycle_indices is not None:
            wanted = sorted({int(c) for c in cycle_indices})
            if not wanted:
                return np.empty(0, dtype=int), np.empty(0), np.empty((0, 0))
            clauses.append("list_contains(?, cycle_index)")
            params.append(wanted)
        frame = self.table(
            source,
            "curves",
            where=" AND ".join(clauses),
            params=params,
            columns=["cycle_index", "point", "voltage_v", column],
            order_by="cycle_index, point",
        )
        if frame.empty:
            return np.empty(0, dtype=int), np.empty(0), np.empty((0, 0))
        cycles = frame["cycle_index"].to_numpy()
        found = np.unique(cycles)
        points = len(frame) // len(found)
        values = frame[column].to_numpy(dtype=float).reshape(len(found), points)
        voltage = frame["voltage_v"].to_numpy(dtype=float)[:points]
        return found.astype(int), voltage, values

    # -- provenance and results --------------------------------------------------------------

    def provenance(self, source: str, table: str) -> dict[str, Any]:
        """The provenance record of a processed table (what built it, from which inputs)."""
        path = self.dataset_dir(source) / table
        if path.suffix == "":
            path = path.with_suffix(".parquet")
        side = sidecar_path(path)
        if not side.exists():
            raise DatasetNotFoundError(f"No provenance record for {path.name} (looked for {side})")
        return json.loads(side.read_text(encoding="utf-8"))

    def results(self, name: str) -> dict[str, Any]:
        """A results file by name: qc, audit, uncertainty or sealed."""
        if name == "qc":
            path = self.dataset_dir("matr") / "qc_report.json"
        elif name in RESULT_FILES:
            path = self.results_dir() / RESULT_FILES[name]
        else:
            raise KeyError(f"Unknown result {name!r}; choose from {', '.join(RESULT_FILES)}")
        if not path.exists():
            raise DatasetNotFoundError(f"{path} does not exist yet")
        return json.loads(path.read_text(encoding="utf-8"))

    def answer(self, data: Any, source: str, table: str) -> dict[str, Any]:
        """Wrap query output with the provenance of the table it came from."""
        if isinstance(data, pd.DataFrame):
            data = _records(data)
        try:
            prov = self.provenance(source, table)
            prov = {
                key: prov.get(key)
                for key in ("artifact", "sha256", "created_utc", "tool_version", "git_commit")
            } | {"inputs": [i.get("path") for i in prov.get("inputs", [])]}
        except DatasetNotFoundError:
            prov = None
        return {"data": data, "provenance": prov, "dataset_version": self.version}


def source_of(cell_id: str) -> str:
    """Dataset a cell belongs to, from its id prefix (MATR-b1c0 -> matr)."""
    prefix = cell_id.split("-", 1)[0].lower()
    if prefix not in ("matr", "snl"):
        raise KeyError(f"Cannot tell which dataset {cell_id!r} belongs to")
    return prefix


records = _records
