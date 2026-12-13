"""MCP server: the same read-only questions as the REST API, as tools an AI agent can call.

Run with `cycleledger serve mcp` (stdio transport). Needs `uv sync --extra mcp`. An MCP client
such as Claude Desktop can launch it with a configuration entry like

    {"mcpServers": {"cycleledger": {
        "command": "uv",
        "args": ["run", "--directory", "<path to this repository>", "cycleledger", "serve", "mcp"]
    }}}

All tools only read data; none of them changes files.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from cycleledger.ledger import DatasetNotFoundError, Ledger
from cycleledger.service import Service

INSTRUCTIONS = """\
Battery cycling data (MATR fast-charging LFP cells; Sandia LFP cells as a sealed external set),
with per-cycle quality flags, early-prediction features and model results. Cell ids look like
MATR-b1c0 or SNL-SNL_18650_LFP_25C_0-100_0.5-1C_a. Start with list_cells, then ask for a cell's
cycles, a discharge curve or its quality flags. Every answer includes the provenance of the
table it came from; cite it when you report numbers.
"""


def build_server(root: str | Path | None = None, version: str | None = None):
    try:
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp.types import ToolAnnotations
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise RuntimeError("The MCP server needs the 'mcp' extra: uv sync --extra mcp") from exc

    service = Service(Ledger(root, version))
    server = MCPServer(name="cycleledger", instructions=INSTRUCTIONS)
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    def run(fn: Callable[..., Any], *args, **kwargs) -> Any:
        try:
            return fn(*args, **kwargs)
        except (KeyError, ValueError, DatasetNotFoundError) as exc:
            raise ToolError(str(exc).strip("'\"")) from exc

    @server.tool(annotations=read_only)
    def list_datasets() -> dict:
        """List the processed datasets (source, version, tables) that can be queried."""
        return run(service.datasets)

    @server.tool(annotations=read_only)
    def list_cells(
        source: str = "matr", split: str | None = None, in_cohort: bool | None = None
    ) -> dict:
        """List cells of a dataset ('matr' or 'snl'), optionally only one split
        (train, test1, test2, sealed) or only cells inside/outside the cohort."""
        return run(service.list_cells, source, split, in_cohort)

    @server.tool(annotations=read_only)
    def get_cell(cell_id: str) -> dict:
        """Everything recorded about one cell: test condition, labels, cohort, source file."""
        return run(service.get_cell, cell_id)

    @server.tool(annotations=read_only)
    def get_cycles(
        cell_id: str,
        start: int | None = None,
        stop: int | None = None,
        columns: list[str] | None = None,
    ) -> dict:
        """Per-cycle summary of a cell (capacity, resistance, temperature, charge time) for
        cycle_index in [start, stop). Optionally choose columns."""
        return run(service.get_cycles, cell_id, start, stop, columns)

    @server.tool(annotations=read_only)
    def get_discharge_curve(cell_id: str, cycle_index: int) -> dict:
        """Discharge capacity against voltage for one cycle, its dQ/dV and the main peak."""
        return run(service.get_curve, cell_id, cycle_index)

    @server.tool(annotations=read_only)
    def get_quality_flags(cell_id: str, only_flagged: bool = True) -> dict:
        """Quality-control verdicts for a cell's cycles, with the reason for every flag."""
        return run(service.get_flags, cell_id, only_flagged)

    @server.tool(annotations=read_only)
    def get_features(
        source: str = "matr", qc_policy: str = "exclude", cell_id: str | None = None
    ) -> dict:
        """Early-prediction features (one row per cell) and the cycle-life label."""
        return run(service.get_features, source, qc_policy, cell_id)

    @server.tool(annotations=read_only)
    def get_results(name: str) -> dict:
        """A results file: 'qc' (quality control), 'audit' (leakage audit), 'uncertainty'
        (prediction intervals) or 'sealed' (external test, if it has been opened)."""
        return run(service.get_results, name)

    @server.tool(annotations=read_only)
    def get_provenance(source: str, table: str) -> dict:
        """How a processed table was built: inputs and their SHA-256, parameters, code version."""
        return run(service.get_provenance, source, table)

    return server
