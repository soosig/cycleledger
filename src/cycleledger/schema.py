"""Table definitions: the single source of truth for names, types, units and keys.

`docs/schema.md` is generated from this module (`cycleledger schema > docs/schema.md`), and a
test fails if the two drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pyarrow as pa

_ARROW_TYPES = {
    "string": pa.string(),
    "bool": pa.bool_(),
    "int16": pa.int16(),
    "int32": pa.int32(),
    "int64": pa.int64(),
    "float32": pa.float32(),
    "float64": pa.float64(),
}


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str
    unit: str
    description: str
    nullable: bool = False


@dataclass(frozen=True)
class TableSpec:
    name: str
    description: str
    primary_key: tuple[str, ...]
    columns: tuple[Column, ...]

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def arrow_schema(self) -> pa.Schema:
        return pa.schema(
            [pa.field(c.name, _ARROW_TYPES[c.dtype], nullable=c.nullable) for c in self.columns]
        )

    def to_arrow(self, frame: pd.DataFrame) -> pa.Table:
        """Order and cast a DataFrame to this table's schema. Raises if a cast is impossible."""
        missing = set(self.column_names) - set(frame.columns)
        if missing:
            raise ValueError(f"{self.name}: missing columns {sorted(missing)}")
        ordered = frame[self.column_names]
        return pa.Table.from_pandas(ordered, schema=self.arrow_schema(), preserve_index=False)


NA = "-"

CELLS = TableSpec(
    name="cells",
    description="One row per physical cell, including cells outside the cohort (flagged, not deleted).",
    primary_key=("cell_id",),
    columns=(
        Column(
            "cell_id",
            "string",
            NA,
            "`<source>-<original_key>`, e.g. MATR-b1c0. Also the key every train/test split groups by.",
        ),
        Column("source", "string", NA, "Dataset the cell comes from, e.g. MATR."),
        Column(
            "batch", "string", NA, "Test batch date from the source file name, e.g. 2017-05-12."
        ),
        Column(
            "original_key",
            "string",
            NA,
            "Key used by the authors' loaders, e.g. b1c0 = batch 1, position 0.",
        ),
        Column("channel_position", "int32", NA, "0-based position of the cell in its batch file."),
        Column("chemistry", "string", NA, "Cathode/anode chemistry."),
        Column("cell_model", "string", NA, "Commercial cell model."),
        Column("nominal_capacity_ah", "float64", "Ah", "Rated capacity."),
        Column(
            "charge_policy",
            "string",
            NA,
            "Charging protocol as written in the source, e.g. 3.6C(80%)-3.6C.",
        ),
        Column("n_cycles", "int32", "cycles", "Number of per-cycle records after stitching."),
        Column(
            "n_summary_rows",
            "int32",
            "rows",
            "Length of the per-cycle summary arrays after stitching.",
        ),
        Column(
            "continuation_key",
            "string",
            NA,
            "Record in a later batch file that continues this cell, e.g. b2c7.",
            nullable=True,
        ),
        Column(
            "cycle_life_raw",
            "float64",
            "cycles",
            "`cycle_life` as stored in the source file.",
            nullable=True,
        ),
        Column(
            "cycle_life_py",
            "float64",
            "cycles",
            "Label as defined by the authors' Python loader: raw value plus the continuation length for stitched cells.",
            nullable=True,
        ),
        Column(
            "cycle_life_matlab",
            "float64",
            "cycles",
            "Label as defined by the authors' MATLAB loader: first 1-based cycle with discharge capacity below the end-of-life threshold, else n_cycles + 1.",
            nullable=True,
        ),
        Column(
            "in_cohort",
            "bool",
            NA,
            "True if the cell is in the 124-cell cohort of Severson et al. (2019).",
        ),
        Column(
            "exclusion_reason",
            "string",
            NA,
            "Why a cell is outside the cohort, with the rule's source.",
            nullable=True,
        ),
        Column(
            "official_split",
            "string",
            NA,
            "train, test1 or test2 in the paper's split; empty outside the cohort.",
            nullable=True,
        ),
        Column("raw_file", "string", NA, "Source file the cell was read from."),
        Column("raw_sha256", "string", NA, "SHA-256 of that source file."),
    ),
)

CYCLES = TableSpec(
    name="cycles",
    description="Per-cycle summary values, one row per entry in the source's summary arrays.",
    primary_key=("cell_id", "cycle_index"),
    columns=(
        Column("cell_id", "string", NA, "Cell this row belongs to."),
        Column(
            "cycle_index", "int32", NA, "0-based position in the cell's stitched summary arrays."
        ),
        Column(
            "cycle_number",
            "float64",
            "cycles",
            "Cycle number as stored; continuation rows are offset as in the Python loader.",
            nullable=True,
        ),
        Column(
            "segment",
            "int16",
            NA,
            "0 = original batch file, 1 = continuation from a later batch file.",
        ),
        Column("q_discharge_ah", "float64", "Ah", "Discharge capacity.", nullable=True),
        Column("q_charge_ah", "float64", "Ah", "Charge capacity.", nullable=True),
        Column("internal_resistance_ohm", "float64", "ohm", "Internal resistance.", nullable=True),
        Column("temp_avg_c", "float64", "degC", "Average cell temperature.", nullable=True),
        Column("temp_min_c", "float64", "degC", "Minimum cell temperature.", nullable=True),
        Column("temp_max_c", "float64", "degC", "Maximum cell temperature.", nullable=True),
        Column(
            "charge_time_min",
            "float64",
            "min (as documented; checked at ingest)",
            "Charge time.",
            nullable=True,
        ),
    ),
)

CURVES = TableSpec(
    name="curves",
    description="Discharge curves interpolated by the source on a fixed voltage grid (Qdlin, Tdlin, dQ/dV).",
    primary_key=("cell_id", "cycle_index", "point"),
    columns=(
        Column("cell_id", "string", NA, "Cell this row belongs to."),
        Column(
            "cycle_index", "int32", NA, "0-based position in the cell's stitched per-cycle records."
        ),
        Column(
            "point", "int16", NA, "0-based index on the voltage grid (configs/matr_cohort.yaml)."
        ),
        Column(
            "voltage_v",
            "float32",
            "V",
            "Grid voltage for this point, from the configured grid (see its verification status).",
        ),
        Column(
            "q_discharge_interp_ah",
            "float32",
            "Ah",
            "Discharge capacity at this voltage (source field Qdlin).",
            nullable=True,
        ),
        Column(
            "temp_interp_c",
            "float32",
            "degC",
            "Temperature at this voltage (source field Tdlin).",
            nullable=True,
        ),
        Column(
            "dqdv_ah_per_v",
            "float32",
            "Ah/V",
            "Discharge dQ/dV (source field discharge_dQdV).",
            nullable=True,
        ),
    ),
)

TIMESERIES = TableSpec(
    name="timeseries",
    description="Raw within-cycle measurements (optional and large; ingest with --with-timeseries).",
    primary_key=("cell_id", "cycle_index", "sample"),
    columns=(
        Column("cell_id", "string", NA, "Cell this row belongs to."),
        Column(
            "cycle_index", "int32", NA, "0-based position in the cell's stitched per-cycle records."
        ),
        Column("sample", "int32", NA, "0-based sample index within the cycle."),
        Column(
            "time_min",
            "float64",
            "min (as documented; checked at ingest)",
            "Time since the start of the cycle (source field t).",
            nullable=True,
        ),
        Column(
            "current_raw",
            "float64",
            "as stored: A or C-rate, checked at ingest",
            "Current (source field I); positive = charge.",
            nullable=True,
        ),
        Column("voltage_v", "float64", "V", "Cell voltage (source field V).", nullable=True),
        Column(
            "q_charge_ah",
            "float64",
            "Ah",
            "Charge capacity so far (source field Qc).",
            nullable=True,
        ),
        Column(
            "q_discharge_ah",
            "float64",
            "Ah",
            "Discharge capacity so far (source field Qd).",
            nullable=True,
        ),
        Column("temp_c", "float64", "degC", "Cell temperature (source field T).", nullable=True),
    ),
)

ALL_TABLES: tuple[TableSpec, ...] = (CELLS, CYCLES, CURVES, TIMESERIES)


def validate_frame(frame: pd.DataFrame, spec: TableSpec) -> list[str]:
    """Structural checks: columns, required values, unique primary key. Returns error messages."""
    errors: list[str] = []
    missing = set(spec.column_names) - set(frame.columns)
    extra = set(frame.columns) - set(spec.column_names)
    if missing:
        errors.append(f"{spec.name}: missing columns {sorted(missing)}")
    if extra:
        errors.append(f"{spec.name}: unexpected columns {sorted(extra)}")
    for col in spec.columns:
        if col.name in frame.columns and not col.nullable and frame[col.name].isna().any():
            n = int(frame[col.name].isna().sum())
            errors.append(f"{spec.name}.{col.name}: {n} missing values in a required column")
    key = [k for k in spec.primary_key if k in frame.columns]
    if len(key) == len(spec.primary_key):
        dupes = int(frame.duplicated(subset=key).sum())
        if dupes:
            errors.append(f"{spec.name}: {dupes} duplicate primary-key rows on {key}")
    return errors


def render_markdown() -> str:
    """Render every table definition as Markdown (the content of docs/schema.md)."""
    lines = [
        "# Data schema",
        "",
        "Generated from `src/cycleledger/schema.py` with `uv run cycleledger schema > docs/schema.md`.",
        "Do not edit by hand; a test checks that this file matches the code.",
        "",
    ]
    for spec in ALL_TABLES:
        lines += [
            f"## `{spec.name}`",
            "",
            spec.description,
            "",
            f"Primary key: {', '.join(f'`{k}`' for k in spec.primary_key)}",
            "",
            "| Column | Type | Unit | Required | Description |",
            "| --- | --- | --- | --- | --- |",
        ]
        for c in spec.columns:
            required = "no" if c.nullable else "yes"
            lines.append(f"| `{c.name}` | {c.dtype} | {c.unit} | {required} | {c.description} |")
        lines.append("")
    return "\n".join(lines)
