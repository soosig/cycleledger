"""Command-line interface: `uv run cycleledger <command>` (or `python -m cycleledger`)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

from cycleledger import __version__
from cycleledger.paths import CONFIG_DIR, PROJECT_ROOT, data_root, processed_dir, raw_dir
from cycleledger.provenance import InputRef, record_artifact, sha256_file, verify_tree


def _cmd_download(args: argparse.Namespace) -> int:
    from cycleledger.download import download_source

    root = data_root(args.data_dir)
    results = download_source(args.source, root, batches=args.batch)
    print(f"{len(results)} file(s) ready in {raw_dir(args.source, root)}")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    from cycleledger.ingest import ingest_matr

    result = ingest_matr(
        data_root(args.data_dir),
        version=args.dataset_version,
        with_timeseries=args.with_timeseries,
        cohort_path=args.cohort,
        checksums_path=args.checksums,
    )
    print(json.dumps({"cohort": result.n_in_cohort, "splits": result.split_counts}, indent=2))
    return 1 if result.n_errors else 0


def _cmd_validate(args: argparse.Namespace) -> int:
    import pandas as pd

    from cycleledger.ingest import default_dataset_version
    from cycleledger.quality import check_cells, check_cycles, summarize

    out = processed_dir(
        args.source, data_root(args.data_dir), args.dataset_version or default_dataset_version()
    )
    if not (out / "cells.parquet").exists():
        print(f"No processed tables in {out}. Run `cycleledger ingest {args.source}` first.")
        return 1
    cells = pd.read_parquet(out / "cells.parquet")
    cycles = pd.read_parquet(out / "cycles.parquet")
    issues = check_cells(cells) + check_cycles(cycles)
    summary = summarize(issues, cells)
    tampered = [path for path, ok in verify_tree(out) if not ok]
    print(json.dumps(summary, indent=2))
    for path in tampered:
        print(f"CHANGED SINCE RECORDED: {path}")
    return 1 if summary["errors"] or tampered else 0


def _cmd_verify(args: argparse.Namespace) -> int:
    root = data_root(args.data_dir)
    results = verify_tree(root)
    for path, ok in results:
        print(f"{'ok     ' if ok else 'CHANGED'}  {path.relative_to(root)}")
    if not results:
        print(f"No recorded artifacts under {root}.")
    return 0 if all(ok for _, ok in results) else 1


def _cmd_check_grid(args: argparse.Namespace) -> int:
    from cycleledger.gridcheck import check_voltage_grid
    from cycleledger.ingest import default_dataset_version
    from cycleledger.sources.matr import BATCHES

    root = data_root(args.data_dir)
    mat_path = raw_dir(args.source, root) / BATCHES["b1"].filename
    report = check_voltage_grid(mat_path, "b1", list(range(args.cells)), tuple(args.cycles))
    out = processed_dir(args.source, root, default_dataset_version())
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "grid_check.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    record_artifact(
        report_path,
        inputs=[InputRef(path=mat_path.name, sha256=sha256_file(mat_path))],
        parameters={"cells": args.cells, "cycles": args.cycles},
        root=root,
    )
    print(
        json.dumps(
            {k: report[k] for k in ("n_comparisons", "median_abs_error_ah", "best_grid")}, indent=2
        )
    )
    print(f"Full report: {report_path}")
    return 0


def _cmd_schema(_: argparse.Namespace) -> int:
    from cycleledger.schema import render_markdown

    sys.stdout.write(render_markdown())
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    def v(name: str) -> str:
        try:
            return package_version(name)
        except PackageNotFoundError:
            return "not installed"

    info = {
        "cycleledger": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "project_root": str(PROJECT_ROOT),
        "config_dir": str(CONFIG_DIR),
        "data_root": str(data_root(args.data_dir)),
        "packages": {p: v(p) for p in ("numpy", "pandas", "pyarrow", "h5py", "duckdb", "pydantic")},
    }
    print(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cycleledger",
        description="Provenance-tracked battery data and an honest lifetime-prediction audit.",
    )
    parser.add_argument("--version", action="version", version=f"cycleledger {__version__}")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Data root (default: ./data or $CYCLELEDGER_DATA).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="Download raw files, verify and pin their SHA-256.")
    p.add_argument("source", choices=["matr"])
    p.add_argument(
        "--batch",
        action="append",
        choices=["b1", "b2", "b3"],
        help="Only this batch (repeatable). Default: all.",
    )
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser("ingest", help="Build the processed tables from the raw files.")
    p.add_argument("source", choices=["matr"])
    p.add_argument(
        "--with-timeseries", action="store_true", help="Also write raw within-cycle data (large)."
    )
    p.add_argument(
        "--dataset-version", default=None, help="Output version (default: package version)."
    )
    p.add_argument(
        "--cohort", type=Path, default=None, help="Cohort rules file (default: configs/)."
    )
    p.add_argument("--checksums", type=Path, default=None, help="Pinned checksums file.")
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("validate", help="Re-run quality checks and verify provenance of a build.")
    p.add_argument("source", choices=["matr"])
    p.add_argument("--dataset-version", default=None)
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("verify", help="Recompute the checksum of every recorded artifact.")
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("check-grid", help="Find which voltage grid the source's Qdlin curves use.")
    p.add_argument("source", choices=["matr"])
    p.add_argument("--cells", type=int, default=3, help="How many batch-1 cells to sample.")
    p.add_argument("--cycles", type=int, nargs="+", default=[10, 100])
    p.set_defaults(func=_cmd_check_grid)

    p = sub.add_parser("schema", help="Print the table definitions as Markdown.")
    p.set_defaults(func=_cmd_schema)

    p = sub.add_parser("info", help="Show versions and paths.")
    p.set_defaults(func=_cmd_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
