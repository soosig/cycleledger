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
import yaml

from cycleledger import __version__
from cycleledger.cohort import (
    CohortConfig,
    cycle_life_matlab,
    cycle_life_py,
    load_cohort,
    official_split,
    stitch,
)
from cycleledger.download import (
    ChecksumMismatchError,
    read_checksums,
    source_files,
    write_checksums,
)
from cycleledger.jsonio import write_json
from cycleledger.ledger import default_dataset_version
from cycleledger.paths import checksum_file, cohort_file, processed_dir, raw_dir
from cycleledger.provenance import InputRef, record_artifact, sha256_file
from cycleledger.quality import (
    CurveStats,
    Issue,
    check_cells,
    check_cycles,
    issues_frame,
    qdlin_is_monotonic,
    summarize,
    unit_observations,
)
from cycleledger.schema import CELLS, CURVES, CYCLES, TIMESERIES
from cycleledger.sources import batteryarchive as snl
from cycleledger.sources import matr
from cycleledger.sources.matr import RawCell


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
        "channel_id": cell.channel_id,
        "barcode": cell.barcode,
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
        "eol_reached": bool(
            np.nanmin(cell.summary["q_discharge_ah"], initial=np.inf) < cfg.eol_threshold_ah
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
    grid_use = {"file": 0, "config": 0, "max_abs_deviation_v": 0.0}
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
                # Prefer the grid stored in the file (Vdlin); fall back to the configured one.
                if cell.vdlin is not None and len(cell.vdlin) == len(grid):
                    cell_grid = cell.vdlin
                    grid_use["file"] += 1
                    deviation = float(np.max(np.abs(cell.vdlin - grid)))
                    grid_use["max_abs_deviation_v"] = max(
                        grid_use["max_abs_deviation_v"], deviation
                    )
                else:
                    cell_grid = grid
                    grid_use["config"] += 1
                table = _curves_table(cell, cell_id, cell_grid, stats)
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
    if grid_use["max_abs_deviation_v"] > 1e-3:
        issues.append(
            Issue(
                "curves",
                "voltage_grid_differs_from_config",
                "warning",
                f"the grid stored in the files differs from configs by up to "
                f"{grid_use['max_abs_deviation_v']:.4f} V; the stored grid was used",
            )
        )
    issues_table = issues_frame(issues)
    issues_table.to_parquet(out / "issues.parquet", index=False)
    summary = summarize(issues, cells)
    report = {
        "dataset": matr.SOURCE,
        "version": version,
        "summary": summary,
        "unit_observations": unit_observations(cycles, cells),
        "voltage_grid": asdict(cfg.voltage_grid),
        "voltage_grid_use": grid_use,
        "curve_stats": [asdict(s) for s in curve_stats],
    }
    (out / "quality_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    parameters = {
        "dataset_version": version,
        "with_timeseries": with_timeseries,
        "cohort_config": cohort_path.name,
        "cohort_config_sha256": sha256_file(cohort_path),
        "voltage_grid": asdict(cfg.voltage_grid),
        "voltage_grid_use": grid_use,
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


# -- sealed external set: Sandia LFP cells from Battery Archive ------------------------------


@dataclass(frozen=True)
class SnlCohort:
    name: str
    chemistry: str
    cell_model: str
    soc_window: str
    nominal_capacity_ah: float
    end_of_life_threshold_ah: float
    end_of_life_smoothing: int
    discharge_rate_tolerance: float
    exclusions: dict[str, str]


def load_snl_cohort(path: Path) -> SnlCohort:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return SnlCohort(
        name=raw["name"],
        chemistry=raw["chemistry"],
        cell_model=raw["cell_model"],
        soc_window=str(raw["soc_window"]),
        nominal_capacity_ah=float(raw["nominal_capacity_ah"]),
        end_of_life_threshold_ah=float(raw["end_of_life_threshold_ah"]),
        end_of_life_smoothing=int(raw.get("end_of_life_smoothing", 5)),
        discharge_rate_tolerance=float(raw["discharge_rate_tolerance"]),
        exclusions=dict(raw.get("exclude") or {}),
    )


def ingest_snl(
    root: Path,
    *,
    version: str | None = None,
    cohort_path: Path | None = None,
    grid_cohort_path: Path | None = None,
    checksums_path: Path | None = None,
    log: Callable[[str], None] = print,
) -> IngestResult:
    """Build the sealed-set tables from Battery Archive CSVs in <data root>/raw/snl/.

    Only regular cycles (at the cell's nominal discharge rate) are kept, numbered 0, 1, 2, ...
    in order; the original Cycle_Index is kept as cycle_number. End of life is the first regular
    cycle whose capacity (rolling median) is below the threshold; cells that never get there
    are censored and keep an empty label. Curves use MATR's voltage grid so features match.
    """
    version = version or default_dataset_version()
    cfg = load_snl_cohort(cohort_path or cohort_file(snl.SOURCE))
    grid = load_cohort(grid_cohort_path or cohort_file(matr.SOURCE)).voltage_grid.values()
    checksums_path = Path(checksums_path or checksum_file(snl.SOURCE))
    src_dir = raw_dir(snl.SOURCE, root)
    files = snl.find_cells(src_dir, cfg.chemistry, cfg.soc_window)
    if not files:
        raise FileNotFoundError(
            f"No {cfg.chemistry} {cfg.soc_window} time-series files in {src_dir}. "
            "See `cycleledger download snl` for where to get them."
        )
    out = processed_dir(snl.SOURCE, root, version)
    out.mkdir(parents=True, exist_ok=True)
    pinned = read_checksums(checksums_path)
    newly_pinned = False
    inputs: dict[str, InputRef] = {}
    cell_rows, cycle_frames, issues = [], [], []
    row_counts = {"curves": 0}
    writer = pq.ParquetWriter(out / "curves.parquet", CURVES.arrow_schema(), compression="zstd")
    try:
        for position, file in enumerate(files):
            digest = sha256_file(file.path)
            expected = pinned.get(file.path.name)
            if expected and expected != digest:
                raise ChecksumMismatchError(
                    f"{file.path.name}: SHA-256 {digest} does not match the pinned {expected}"
                )
            if not expected:
                pinned[file.path.name] = digest
                newly_pinned = True
            inputs[file.name] = InputRef(path=f"raw/{snl.SOURCE}/{file.path.name}", sha256=digest)
            log(f"Reading {file.path.name}")
            read = snl.read_cell(file, grid)
            regular = [
                c
                for c in read.cycles
                if snl.is_regular(c, file, cfg.nominal_capacity_ah, cfg.discharge_rate_tolerance)
            ]
            cell_id = f"SNL-{file.name}"
            n = len(regular)
            q = np.array([c.q_discharge_ah for c in regular])
            eol = snl.end_of_life(q, cfg.end_of_life_threshold_ah, cfg.end_of_life_smoothing)
            skipped = len(read.cycles) - n
            if read.sign is None:
                issues.append(
                    Issue("cells", "no_discharge_found", "error", file.path.name, cell_id)
                )
            if skipped:
                issues.append(
                    Issue(
                        "cycles",
                        "non_regular_cycles_skipped",
                        "info",
                        f"{skipped} cycles at other rates or without a full discharge",
                        cell_id,
                    )
                )
            cycle_frames.append(
                pd.DataFrame(
                    {
                        "cell_id": cell_id,
                        "cycle_index": np.arange(n, dtype=np.int32),
                        "cycle_number": [float(c.cycle) for c in regular],
                        "segment": np.zeros(n, dtype=np.int16),
                        "q_discharge_ah": q,
                        "q_charge_ah": [c.q_charge_ah for c in regular],
                        "internal_resistance_ohm": np.full(n, np.nan),
                        "temp_avg_c": [c.temp_avg_c for c in regular],
                        "temp_min_c": [c.temp_min_c for c in regular],
                        "temp_max_c": [c.temp_max_c for c in regular],
                        "charge_time_min": [c.charge_time_min for c in regular],
                    }
                )
            )
            if n:
                points = len(grid)
                table = pa.Table.from_pydict(
                    {
                        "cell_id": np.full(n * points, cell_id),
                        "cycle_index": np.repeat(np.arange(n, dtype=np.int32), points),
                        "point": np.tile(np.arange(points, dtype=np.int16), n),
                        "voltage_v": np.tile(grid.astype(np.float32), n),
                        "q_discharge_interp_ah": np.concatenate([c.curve for c in regular]).astype(
                            np.float32
                        ),
                        "temp_interp_c": np.full(n * points, np.nan, dtype=np.float32),
                        "dqdv_ah_per_v": np.full(n * points, np.nan, dtype=np.float32),
                    },
                    schema=CURVES.arrow_schema(),
                )
                writer.write_table(table)
                row_counts["curves"] += table.num_rows
            reason = cfg.exclusions.get(file.name)
            if reason is None and n < 100:
                reason = f"only {n} regular cycles; early-prediction features need 100"
            cell_rows.append(
                {
                    "cell_id": cell_id,
                    "source": "SNL",
                    "batch": file.condition,
                    "original_key": file.name,
                    "channel_position": position,
                    "channel_id": None,
                    "barcode": None,
                    "chemistry": file.chemistry,
                    "cell_model": cfg.cell_model,
                    "nominal_capacity_ah": cfg.nominal_capacity_ah,
                    "charge_policy": f"{file.charge_c:g}C charge, {file.discharge_c:g}C discharge, "
                    f"{file.temp_c:g} degC, {file.soc_window}% SOC",
                    "n_cycles": n,
                    "n_summary_rows": n,
                    "continuation_key": None,
                    "cycle_life_raw": float("nan"),
                    "cycle_life_py": float(eol) if eol else float("nan"),
                    "cycle_life_matlab": float(eol) if eol else float("nan"),
                    "eol_reached": eol is not None,
                    "in_cohort": reason is None,
                    "exclusion_reason": reason,
                    "official_split": "sealed" if reason is None else None,
                    "raw_file": file.path.name,
                    "raw_sha256": digest,
                }
            )
            status = (
                f"end of life at regular cycle {eol}" if eol else "censored (no end of life yet)"
            )
            log(f"  {cell_id}: {n} regular cycles ({skipped} others skipped), {status}")
    finally:
        writer.close()
    if newly_pinned:
        write_checksums(checksums_path, pinned)
        log(f"Pinned checksums of new files in {checksums_path.name}; commit that file.")

    cells = pd.DataFrame(cell_rows)
    cycles = pd.concat(cycle_frames, ignore_index=True)
    pq.write_table(CELLS.to_arrow(cells), out / "cells.parquet", compression="zstd")
    pq.write_table(CYCLES.to_arrow(cycles), out / "cycles.parquet", compression="zstd")
    issues_table = issues_frame(issues)
    issues_table.to_parquet(out / "issues.parquet", index=False)
    in_cohort = cells[cells["in_cohort"]]
    report = {
        "dataset": snl.SOURCE,
        "version": version,
        "cohort": cfg.name,
        "n_files": len(files),
        "n_in_cohort": len(in_cohort),
        "n_reached_end_of_life": int(in_cohort["eol_reached"].sum()),
        "n_censored": int((~in_cohort["eol_reached"].astype(bool)).sum()),
        "conditions": in_cohort["batch"].value_counts().sort_index().to_dict(),
        "voltage_grid": {"start_v": float(grid[0]), "stop_v": float(grid[-1]), "points": len(grid)},
    }
    write_json(out / "quality_report.json", report)
    parameters = {"dataset_version": version, "cohort": vars(cfg)}
    artifacts = [
        (out / "cells.parquet", len(cells)),
        (out / "cycles.parquet", len(cycles)),
        (out / "curves.parquet", row_counts["curves"]),
        (out / "issues.parquet", len(issues_table)),
        (out / "quality_report.json", None),
    ]
    dataset = {
        "source": snl.SOURCE,
        "dataset_version": version,
        "tool_version": __version__,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "cohort": cfg.name,
        "tables": {path.name: rows for path, rows in artifacts if rows is not None},
        "raw_inputs": [ref.model_dump() for ref in inputs.values()],
    }
    write_json(out / "dataset.json", dataset)
    artifacts.append((out / "dataset.json", None))
    for path, rows in artifacts:
        record_artifact(path, inputs=inputs.values(), parameters=parameters, n_rows=rows, root=root)
    log(
        f"Done: {len(cells)} SNL cells, {report['n_in_cohort']} in the sealed set "
        f"({report['n_reached_end_of_life']} reached end of life) -> {out}"
    )
    return IngestResult(
        out_dir=out,
        n_cells=len(cells),
        n_in_cohort=report["n_in_cohort"],
        n_errors=sum(i.severity == "error" for i in issues),
        n_warnings=sum(i.severity == "warning" for i in issues),
        split_counts={"sealed": report["n_in_cohort"]},
    )
