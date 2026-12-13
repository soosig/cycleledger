"""Build versioned, validated, provenance-tracked tables from the raw MATR batch files.

Outputs, in <data root>/processed/matr/v<version>/:
    cells.parquet         one row per physical cell, cohort flags and both label definitions
    cycles.parquet        per-cycle summary values
    curves.parquet        interpolated discharge curves (one row group per cell)
    timeseries.parquet    raw within-cycle data (only with --with-timeseries; large)
    issues.parquet        every quality flag, with its reason
    quality_report.json   counts, cohort and split sizes, unit observations
    dataset.json          what this build contains and what it was built from
Each file gets a `.prov.json` sidecar (see provenance.py).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cycleledger import __version__
from cycleledger.cohort import (
    CohortConfig,
    cycle_life_matlab,
    cycle_life_py,
    load_cohort,
    official_split,
    stitch,
)
from cycleledger.download import ChecksumMismatchError, read_checksums, source_files
from cycleledger.paths import checksum_file, cohort_file, processed_dir, raw_dir
from cycleledger.provenance import InputRef, record_artifact, sha256_file
from cycleledger.quality import (
    CurveStats,
    check_cells,
    check_cycles,
    issues_frame,
    qdlin_is_monotonic,
    summarize,
    unit_observations,
)
from cycleledger.schema import CELLS, CURVES, CYCLES, TIMESERIES
from cycleledger.sources import matr
from cycleledger.sources.matr import RawCell


def default_dataset_version() -> str:
    return __version__.split("+")[0]


@dataclass
class IngestResult:
    out_dir: Path
    n_cells: int
    n_in_cohort: int
    n_errors: int
    n_warnings: int
    split_counts: dict[str, int]


def _verify_inputs(
    src_dir: Path, checksums_path: Path, log: Callable[[str], None]
) -> dict[str, InputRef]:
    pinned = read_checksums(checksums_path)
    urls = {f.name: f.url for f in source_files(matr.SOURCE)}
    refs: dict[str, InputRef] = {}
    for tag, batch in matr.BATCHES.items():
        path = src_dir / batch.filename
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run `cycleledger download matr`, or download it from "
                f"data.matr.io and place it in {src_dir}."
            )
        log(f"Hashing {batch.filename} ...")
        digest = sha256_file(path)
        expected = pinned.get(batch.filename)
        if expected and digest != expected:
            raise ChecksumMismatchError(
                f"{batch.filename}: SHA-256 {digest} does not match the pinned {expected}"
            )
        if not expected:
            log(f"  No pinned checksum for {batch.filename}; `cycleledger download matr` pins it.")
        refs[tag] = InputRef(
            path=f"raw/{matr.SOURCE}/{batch.filename}",
            sha256=digest,
            source_url=urls.get(batch.filename),
        )
    return refs


def _cycles_frame(cell: RawCell, cell_id: str) -> pd.DataFrame:
    n = cell.n_summary_rows
    frame = pd.DataFrame({col: cell.summary[col] for col in matr.SUMMARY_FIELDS.values()})
    frame.insert(0, "cell_id", cell_id)
    frame.insert(1, "cycle_index", np.arange(n, dtype=np.int32))
    frame["segment"] = (
        cell.segment if cell.segment is not None else np.zeros(n, dtype=np.int16)
    ).astype(np.int16)
    return frame


def _curves_table(cell: RawCell, cell_id: str, grid: np.ndarray, stats: CurveStats) -> pa.Table:
    points = len(grid)
    fields = list(matr.CURVE_FIELDS.values())
    columns: dict[str, list[np.ndarray]] = {name: [] for name in fields}
    kept: list[int] = []
    for j, record in enumerate(cell.curves or []):
        stats.n_records += 1
        if all(len(record.get(name, ())) == 0 for name in fields):
            stats.n_empty += 1
            continue
        wrong_length = False
        for name in fields:
            values = record.get(name, np.empty(0))
            if len(values) != points:
                wrong_length = wrong_length or len(values) > 0
                values = np.full(points, np.nan)
            columns[name].append(values.astype(np.float32))
        stats.n_wrong_length += int(wrong_length)
        if not qdlin_is_monotonic(columns["q_discharge_interp_ah"][-1]):
            stats.n_not_monotonic += 1
        kept.append(j)
    n = len(kept)
    data = {
        "cell_id": np.full(n * points, cell_id),
        "cycle_index": np.repeat(np.asarray(kept, dtype=np.int32), points),
        "point": np.tile(np.arange(points, dtype=np.int16), n),
        "voltage_v": np.tile(grid.astype(np.float32), n),
    }
    for name in fields:
        data[name] = np.concatenate(columns[name]) if n else np.empty(0, dtype=np.float32)
    return pa.Table.from_pydict(data, schema=CURVES.arrow_schema())


def _timeseries_table(cell: RawCell, cell_id: str) -> pa.Table:
    fields = list(matr.TIMESERIES_FIELDS.values())
    parts: dict[str, list[np.ndarray]] = {name: [] for name in [*fields, "cycle_index", "sample"]}
    for j, record in enumerate(cell.timeseries or []):
        n = max((len(v) for v in record.values()), default=0)
        if n == 0:
            continue
        for name in fields:
            values = record.get(name, np.empty(0))
            if len(values) < n:
                values = np.concatenate([values, np.full(n - len(values), np.nan)])
            parts[name].append(values)
        parts["cycle_index"].append(np.full(n, j, dtype=np.int32))
        parts["sample"].append(np.arange(n, dtype=np.int32))
    n_rows = sum(len(a) for a in parts["sample"])
    data = {"cell_id": np.full(n_rows, cell_id)}
    for name, arrays in parts.items():
        data[name] = np.concatenate(arrays) if arrays else np.empty(0)
    return pa.Table.from_pydict(data, schema=TIMESERIES.arrow_schema())


def _cell_row(
    cell: RawCell,
    cell_id: str,
    tag: str,
    cfg: CohortConfig,
    raw_ref: InputRef,
) -> dict:
    rule = cfg.stitch_for(cell.key)
    reason = cfg.exclusions.get(cell.key)
    return {
        "cell_id": cell_id,
        "source": "MATR",
        "batch": matr.BATCHES[tag].date,
        "original_key": cell.key,
        "channel_position": cell.position,
        "chemistry": matr.CHEMISTRY,
        "cell_model": matr.CELL_MODEL,
        "nominal_capacity_ah": matr.NOMINAL_CAPACITY_AH,
        "charge_policy": cell.charge_policy,
        "n_cycles": cell.n_cycles,
        "n_summary_rows": cell.n_summary_rows,
        "continuation_key": rule.continuation if rule else None,
        "cycle_life_raw": cell.cycle_life_raw,
        "cycle_life_py": cycle_life_py(cell.cycle_life_raw, rule.add_len if rule else None),
        "cycle_life_matlab": cycle_life_matlab(
            cell.summary["q_discharge_ah"], cell.n_cycles, cfg.eol_threshold_ah
        ),
        "in_cohort": reason is None,
        "exclusion_reason": reason,
        "official_split": None,
        "raw_file": matr.BATCHES[tag].filename,
        "raw_sha256": raw_ref.sha256,
    }


def ingest_matr(
    root: Path,
    *,
    version: str | None = None,
    with_timeseries: bool = False,
    cohort_path: Path | None = None,
    checksums_path: Path | None = None,
    log: Callable[[str], None] = print,
) -> IngestResult:
    """Read the three MATR batch files and write the processed tables (see module docstring)."""
    version = version or default_dataset_version()
    cohort_path = Path(cohort_path or cohort_file(matr.SOURCE))
    checksums_path = Path(checksums_path or checksum_file(matr.SOURCE))
    cfg = load_cohort(cohort_path)
    src_dir = raw_dir(matr.SOURCE, root)
    out = processed_dir(matr.SOURCE, root, version)
    out.mkdir(parents=True, exist_ok=True)

    inputs = _verify_inputs(src_dir, checksums_path, log)
    grid = cfg.voltage_grid.values()

    readers = {
        tag: matr.MatrBatchReader(src_dir / batch.filename, tag)
        for tag, batch in matr.BATCHES.items()
    }
    cell_rows: list[dict] = []
    cycle_frames: list[pd.DataFrame] = []
    curve_stats: list[CurveStats] = []
    row_counts = {"curves": 0, "timeseries": 0}
    curves_writer = pq.ParquetWriter(
        out / "curves.parquet", CURVES.arrow_schema(), compression="zstd"
    )
    series_writer = (
        pq.ParquetWriter(out / "timeseries.parquet", TIMESERIES.arrow_schema(), compression="zstd")
        if with_timeseries
        else None
    )
    try:
        for tag, reader in readers.items():
            log(f"Reading batch {tag} ({matr.BATCHES[tag].date}): {len(reader)} records")
            for position in range(len(reader)):
                key = f"{tag}c{position}"
                if key in cfg.continuation_keys:
                    continue  # merged into its target cell below
                cell = reader.read_cell(position, curves=True, timeseries=with_timeseries)
                rule = cfg.stitch_for(key)
                if rule is not None:
                    cont_tag, cont_pos = matr.parse_key(rule.continuation)
                    continuation = readers[cont_tag].read_cell(
                        cont_pos, curves=True, timeseries=with_timeseries
                    )
                    cell = stitch(cell, continuation)
                cell_id = f"MATR-{key}"
                cycle_frames.append(_cycles_frame(cell, cell_id))
                stats = CurveStats(cell_id)
                table = _curves_table(cell, cell_id, grid, stats)
                curves_writer.write_table(table)
                row_counts["curves"] += table.num_rows
                curve_stats.append(stats)
                if series_writer is not None:
                    series = _timeseries_table(cell, cell_id)
                    series_writer.write_table(series)
                    row_counts["timeseries"] += series.num_rows
                cell_rows.append(_cell_row(cell, cell_id, tag, cfg, inputs[tag]))
                note = f", stitched with {rule.continuation}" if rule else ""
                log(f"  {cell_id}: {cell.n_cycles} cycles{note}")
    finally:
        curves_writer.close()
        if series_writer is not None:
            series_writer.close()
        for reader in readers.values():
            reader.close()

    cells = pd.DataFrame(cell_rows)
    ordered = [row["original_key"] for row in cell_rows if row["in_cohort"]]
    labels = official_split(ordered, cfg.split)
    cells["official_split"] = [labels.get(k) for k in cells["original_key"]]
    cycles = pd.concat(cycle_frames, ignore_index=True)

    pq.write_table(CELLS.to_arrow(cells), out / "cells.parquet", compression="zstd")
    pq.write_table(CYCLES.to_arrow(cycles), out / "cycles.parquet", compression="zstd")

    issues = check_cells(cells) + check_cycles(cycles)
    issues += [issue for stats in curve_stats for issue in stats.issues()]
    issues_table = issues_frame(issues)
    issues_table.to_parquet(out / "issues.parquet", index=False)
    summary = summarize(issues, cells)
    report = {
        "dataset": matr.SOURCE,
        "version": version,
        "summary": summary,
        "unit_observations": unit_observations(cycles, cells),
        "voltage_grid": asdict(cfg.voltage_grid),
        "curve_stats": [asdict(s) for s in curve_stats],
    }
    (out / "quality_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    parameters = {
        "dataset_version": version,
        "with_timeseries": with_timeseries,
        "cohort_config": cohort_path.name,
        "cohort_config_sha256": sha256_file(cohort_path),
        "voltage_grid": asdict(cfg.voltage_grid),
    }
    artifacts = [
        (out / "cells.parquet", len(cells)),
        (out / "cycles.parquet", len(cycles)),
        (out / "curves.parquet", row_counts["curves"]),
        (out / "issues.parquet", len(issues_table)),
        (out / "quality_report.json", None),
    ]
    if with_timeseries:
        artifacts.append((out / "timeseries.parquet", row_counts["timeseries"]))
    dataset = {
        "source": matr.SOURCE,
        "dataset_version": version,
        "tool_version": __version__,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "cohort": cfg.name,
        "tables": {path.name: rows for path, rows in artifacts if rows is not None},
        "raw_inputs": [ref.model_dump() for ref in inputs.values()],
    }
    (out / "dataset.json").write_text(json.dumps(dataset, indent=2) + "\n", encoding="utf-8")
    artifacts.append((out / "dataset.json", None))
    for path, rows in artifacts:
        record_artifact(path, inputs=inputs.values(), parameters=parameters, n_rows=rows, root=root)

    log(
        f"Done: {len(cells)} cells ({summary['cohort_size']} in cohort), "
        f"{summary['errors']} errors, {summary['warnings']} warnings -> {out}"
    )
    return IngestResult(
        out_dir=out,
        n_cells=len(cells),
        n_in_cohort=summary["cohort_size"],
        n_errors=summary["errors"],
        n_warnings=summary["warnings"],
        split_counts=summary["split_counts"],
    )
