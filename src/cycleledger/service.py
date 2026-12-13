"""The read-only questions the REST API and the MCP server answer, written once.

Each method returns plain JSON-ready data with the provenance of the table it came from, so a
person calling the API and an AI agent calling a tool get the same answer and the same trail.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cycleledger.features import dqdv, main_peak
from cycleledger.ledger import Ledger, records, source_of

SOURCES = ("matr", "snl")
MAX_ROWS = 5000


class Service:
    def __init__(self, ledger: Ledger) -> None:
        self.ledger = ledger

    def datasets(self) -> dict[str, Any]:
        """Processed datasets available under the data root."""
        return {"data": self.ledger.datasets(), "dataset_version": self.ledger.version}

    def list_cells(
        self, source: str = "matr", split: str | None = None, in_cohort: bool | None = None
    ) -> dict[str, Any]:
        if source not in SOURCES:
            raise ValueError(f"source must be one of {', '.join(SOURCES)}")
        cells = self.ledger.cells(source, split=split, in_cohort=in_cohort)
        keep = [
            "cell_id",
            "batch",
            "charge_policy",
            "n_cycles",
            "cycle_life_py",
            "eol_reached",
            "in_cohort",
            "exclusion_reason",
            "official_split",
        ]
        return self.ledger.answer(cells[keep], source, "cells")

    def get_cell(self, cell_id: str) -> dict[str, Any]:
        source = source_of(cell_id)
        return self.ledger.answer(self.ledger.cell(cell_id), source, "cells")

    def get_cycles(
        self,
        cell_id: str,
        start: int | None = None,
        stop: int | None = None,
        columns: list[str] | None = None,
    ) -> dict[str, Any]:
        source = source_of(cell_id)
        frame = self.ledger.cycles(cell_id, start=start, stop=stop, columns=columns)
        if frame.empty:
            self.ledger.cell(cell_id)  # raises KeyError for an unknown cell
        if len(frame) > MAX_ROWS:
            raise ValueError(
                f"{len(frame)} rows requested; narrow start/stop to {MAX_ROWS} or fewer"
            )
        return self.ledger.answer(frame, source, "cycles")

    def get_curve(self, cell_id: str, cycle_index: int) -> dict[str, Any]:
        """Discharge capacity against voltage for one cycle, with its smoothed dQ/dV."""
        source = source_of(cell_id)
        cycles, voltage, q = self.ledger.curve_matrix(cell_id, [cycle_index])
        if cycles.size == 0:
            raise KeyError(f"No stored curve for {cell_id} cycle_index {cycle_index}")
        curve = dqdv(q[0], voltage)
        peak_v, peak_height = main_peak(curve, voltage)
        data = {
            "cell_id": cell_id,
            "cycle_index": int(cycles[0]),
            "voltage_v": voltage.round(5).tolist(),
            "q_discharge_ah": [None if not np.isfinite(v) else round(float(v), 6) for v in q[0]],
            "dqdv_ah_per_v": [None if not np.isfinite(v) else round(float(v), 5) for v in curve],
            "main_peak": {"voltage_v": peak_v, "height_ah_per_v": peak_height},
        }
        return self.ledger.answer(data, source, "curves")

    def get_flags(self, cell_id: str, only_flagged: bool = True) -> dict[str, Any]:
        source = source_of(cell_id)
        frame = self.ledger.flags(cell_id)
        if only_flagged:
            frame = frame[frame["flagged"]]
        return self.ledger.answer(frame, source, "cycle_flags")

    def get_features(
        self, source: str = "matr", qc_policy: str = "exclude", cell_id: str | None = None
    ) -> dict[str, Any]:
        where, params = "qc_policy = ?", [qc_policy]
        if cell_id:
            where += " AND cell_id = ?"
            params.append(cell_id)
        frame = self.ledger.table(
            source, "features_cell", where=where, params=params, order_by="cell_id"
        )
        return self.ledger.answer(frame, source, "features_cell")

    def get_results(self, name: str) -> dict[str, Any]:
        return {"data": self.ledger.results(name), "dataset_version": self.ledger.version}

    def get_provenance(self, source: str, table: str) -> dict[str, Any]:
        return {
            "data": self.ledger.provenance(source, table),
            "dataset_version": self.ledger.version,
        }


__all__ = ["Service", "records"]
