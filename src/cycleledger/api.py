"""REST API over the processed data and results (read-only). Needs `uv sync --extra serve`.

Run with `cycleledger serve api`, then open http://127.0.0.1:8000/docs for the interactive
documentation. Every response carries the provenance of the table it was read from.
"""

# No `from __future__ import annotations` here: FastAPI reads the route annotations at
# runtime, and they refer to names imported inside create_app.
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from cycleledger import __version__
from cycleledger.ledger import DatasetNotFoundError, Ledger
from cycleledger.service import Service


def create_app(root: str | Path | None = None, version: str | None = None):
    try:
        from fastapi import FastAPI, HTTPException, Query
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise RuntimeError("The REST API needs the 'serve' extra: uv sync --extra serve") from exc

    service = Service(Ledger(root, version))
    app = FastAPI(
        title="cycleledger",
        version=__version__,
        description="Read-only access to versioned battery cycling data, quality flags, "
        "features and model results, each answer with its provenance.",
    )

    def run(fn: Callable[..., Any], *args, **kwargs) -> Any:
        try:
            return fn(*args, **kwargs)
        except (KeyError, DatasetNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "dataset_version": service.ledger.version}

    @app.get("/datasets")
    def datasets() -> dict:
        return run(service.datasets)

    @app.get("/cells")
    def cells(
        source: str = "matr", split: str | None = None, in_cohort: bool | None = None
    ) -> dict:
        return run(service.list_cells, source, split, in_cohort)

    @app.get("/cells/{cell_id}")
    def cell(cell_id: str) -> dict:
        return run(service.get_cell, cell_id)

    @app.get("/cells/{cell_id}/cycles")
    def cycles(
        cell_id: str,
        start: int | None = None,
        stop: int | None = None,
        columns: Annotated[list[str] | None, Query()] = None,
    ) -> dict:
        return run(service.get_cycles, cell_id, start, stop, columns)

    @app.get("/cells/{cell_id}/curves/{cycle_index}")
    def curve(cell_id: str, cycle_index: int) -> dict:
        return run(service.get_curve, cell_id, cycle_index)

    @app.get("/cells/{cell_id}/flags")
    def flags(cell_id: str, only_flagged: bool = True) -> dict:
        return run(service.get_flags, cell_id, only_flagged)

    @app.get("/features")
    def features(
        source: str = "matr", qc_policy: str = "exclude", cell_id: str | None = None
    ) -> dict:
        return run(service.get_features, source, qc_policy, cell_id)

    @app.get("/results/{name}")
    def results(name: str) -> dict:
        return run(service.get_results, name)

    @app.get("/provenance/{source}/{table}")
    def provenance(source: str, table: str) -> dict:
        return run(service.get_provenance, source, table)

    return app
