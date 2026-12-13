"""End to end on the synthetic root: raw files -> tables -> QC -> features -> models -> report.

The pipeline runs once per test session; the tests below inspect what it wrote.
"""

import asyncio
import json

import pandas as pd
import pytest

from cycleledger.jsonio import read_json
from cycleledger.ledger import Ledger
from cycleledger.pipeline import run_all
from cycleledger.provenance import read_record, verify_tree
from cycleledger.sealed import SealedAlreadyOpenedError, run_sealed
from cycleledger.settings import load_analysis

from synthetic import build_root

VERSION = "9.9.9"


@pytest.fixture(scope="session")
def rich(tmp_path_factory):
    base = tmp_path_factory.mktemp("rich")
    paths = build_root(base)
    paths["analysis_cfg"] = load_analysis(paths["analysis"])
    run_all(
        paths["root"],
        version=VERSION,
        analysis=paths["analysis_cfg"],
        matr_cohort=paths["matr_cohort"],
        matr_checksums=paths["matr_checksums"],
        snl_cohort=paths["snl_cohort"],
        snl_checksums=paths["snl_checksums"],
        reports_dir=paths["reports"],
        update_readme=False,
        open_sealed=True,
        log=lambda _: None,
    )
    return paths


@pytest.fixture(scope="session")
def ledger(rich):
    return Ledger(rich["root"], VERSION)


def test_every_stage_wrote_its_outputs_with_provenance(rich):
    root = rich["root"]
    matr = root / "processed" / "matr" / f"v{VERSION}"
    snl = root / "processed" / "snl" / f"v{VERSION}"
    results = root / "results" / f"v{VERSION}"
    expected = [
        matr / "cycle_flags.parquet",
        matr / "features_cell.parquet",
        matr / "features_checkpoint.parquet",
        snl / "cells.parquet",
        snl / "features_cell.parquet",
        results / "audit.json",
        results / "predictions.parquet",
        results / "uncertainty.json",
        results / "sealed" / "sealed.json",
    ]
    for path in expected:
        assert path.exists(), path
        assert read_record(path).sha256
    assert all(ok for _, ok in verify_tree(root))
    features = read_record(matr / "features_cell.parquet")
    assert {i.path.rsplit("/", 1)[-1] for i in features.inputs} == {
        "cells.parquet",
        "cycles.parquet",
        "curves.parquet",
        "cycle_flags.parquet",
    }


def test_matr_tables_carry_channel_and_stored_grid(rich, ledger):
    cells = ledger.cells("matr")
    assert cells["channel_id"].notna().all()
    report = read_json(rich["root"] / "processed" / "matr" / f"v{VERSION}" / "quality_report.json")
    assert report["voltage_grid_use"]["config"] == 0  # every cell's grid came from its file
    assert cells["eol_reached"].all()


def test_quality_control_finds_the_injected_dips(rich, ledger):
    qc = ledger.results("qc")
    assert qc["by_reason"]["outlier:q_discharge_ah"] == 20  # 2 dips in each of 10 batch-1 cells
    test = qc["osbad"]["osbad_test_cells_at_tuned"]
    assert test["f1"] == 1.0
    assert qc["osbad"]["unmatched_cells"] == ["2017-05-12_5_4C-50per_3C_CH48"]
    alignment = qc["osbad"]["alignment_f1_by_label_offset"]
    assert alignment["0"] == 1.0 and alignment["-1"] < 1.0 and alignment["1"] < 1.0


def test_features_and_labels(ledger):
    features = ledger.table("matr", "features_cell")
    assert set(features["qc_policy"]) == {"none", "exclude"}
    primary = features[features["qc_policy"] == "exclude"]
    assert len(primary) == 28 and primary["log_var_dq"].notna().all()
    assert (primary["cycle_b"] <= 99).all()  # never a cycle after the prediction point
    corr = primary["log_var_dq"].corr(primary["log10_label"])
    assert corr < -0.5  # the synthetic data are built so that faster curve change = shorter life
    checkpoints = ledger.table("matr", "features_checkpoint")
    assert (checkpoints["rul_cycles"] > 0).all()
    assert checkpoints.groupby("cell_id")["k"].min().eq(100).all()


def test_audit_structure_and_honest_splits(ledger):
    audit = ledger.results("audit")
    assert audit["cells"]["by_split"] == {"test1": 10, "train": 9, "test2": 9}
    entry = next(
        e
        for e in audit["cell_level"]
        if e["model"] == "elastic_net"
        and e["feature_set"] == "discharge"
        and e["qc_policy"] == "exclude"
    )
    assert entry["paper_split"]["test1"]["n"] == 10
    assert set(entry["leave_one_batch_out"]) == {"2017-05-12", "2017-06-30", "2018-04-12", "pooled"}
    rows = audit["row_level"]["models"]["random_forest"]
    assert rows["random_rows"]["share_of_test_rows_whose_cell_is_in_training"] > 0.5
    predictions = pd.read_parquet(ledger.results_dir() / "predictions.parquet")
    grouped = predictions[predictions["scheme"] == "grouped_by_cell"]
    assert grouped.groupby(["model", "repeat"])["cell_id"].count().nunique() == 1


def test_uncertainty_reports_every_setting(ledger):
    unc = ledger.results("uncertainty")
    assert set(unc["results"]) == {"test1", "test2", "random_split"}
    for setting in unc["results"].values():
        assert set(setting) == {"cv_plus", "gaussian_process"}
        assert set(setting["cv_plus"]) == {"0.2", "0.1"}


def test_sealed_set_is_scored_once_unless_reopened(rich, ledger):
    sealed = ledger.results("sealed")
    assert sealed["n_cells"] == 4 and sealed["n_censored"] == 1
    assert len(sealed["openings"]) == 1
    cells = ledger.cells("snl")
    excluded = cells.set_index("original_key").loc["SNL_18650_LFP_15C_0-100_0.5-1C_a"]
    assert not excluded["in_cohort"]
    with pytest.raises(SealedAlreadyOpenedError):
        run_sealed(
            rich["root"],
            version=VERSION,
            confirm=True,
            analysis=rich["analysis_cfg"],
            log=lambda _: None,
        )
    with pytest.raises(PermissionError):
        run_sealed(rich["root"], version=VERSION, confirm=False, analysis=rich["analysis_cfg"])


def test_figures_and_report(rich):
    figures = rich["reports"] / "figures"
    names = {p.stem for p in figures.glob("*.png")}
    assert names == {
        "capacity_fade",
        "delta_q_curves",
        "variance_vs_life",
        "qc_example",
        "leakage_audit",
        "rul_error_by_checkpoint",
        "split_sensitivity",
        "parity",
        "coverage",
    }
    report = (rich["reports"] / "report.md").read_text(encoding="utf-8")
    for heading in (
        "## 1. Data",
        "## 2. Quality control",
        "## 4. Leakage audit",
        "## 5. Uncertainty",
        "## 6. Sealed external test",
        "## 7. Provenance",
    ):
        assert heading in report
    assert "Opened 1 time(s)" in report
    assert "![Leakage audit](figures/leakage_audit.png)" in report
    summary = json.loads((rich["reports"] / "results_summary.json").read_text(encoding="utf-8"))
    assert summary["cohort"]["cells"] == 28


def test_rest_api(rich):
    from fastapi.testclient import TestClient

    from cycleledger.api import create_app

    client = TestClient(create_app(rich["root"], VERSION))
    assert client.get("/health").json()["dataset_version"] == VERSION
    cells = client.get("/cells", params={"split": "test1"}).json()
    assert len(cells["data"]) == 10
    assert cells["provenance"]["artifact"].endswith("cells.parquet")
    curve = client.get("/cells/MATR-b1c1/curves/10").json()["data"]
    assert len(curve["voltage_v"]) == 60 and curve["main_peak"]["voltage_v"] is not None
    cycles = client.get("/cells/MATR-b1c1/cycles", params={"start": 5, "stop": 8}).json()["data"]
    assert [c["cycle_index"] for c in cycles] == [5, 6, 7]
    assert client.get("/cells/MATR-b9c9").status_code == 404
    bad = client.get("/cells/MATR-b1c1/cycles", params={"columns": ["q_discharge_ah; DROP"]})
    assert bad.status_code == 400
    assert client.get("/results/audit").json()["data"]["dataset_version"] == VERSION


def test_mcp_server_tools(rich):
    from mcp.server.mcpserver.exceptions import ToolError

    from cycleledger.mcp_server import build_server

    server = build_server(rich["root"], VERSION)

    async def run():
        tools = {t.name: t for t in await server.list_tools()}
        assert {
            "list_cells",
            "get_cycles",
            "get_discharge_curve",
            "get_quality_flags",
            "get_results",
            "get_provenance",
        } <= set(tools)
        assert tools["list_cells"].annotations.read_only_hint
        result = await server.call_tool("get_quality_flags", {"cell_id": "MATR-b1c2"})
        payload = json.loads(result.content[0].text)
        assert len(payload["data"]) == 3  # two dips and the first cycle
        assert payload["provenance"]["sha256"]
        with pytest.raises(ToolError):
            await server.call_tool("get_cell", {"cell_id": "nope"})

    asyncio.run(run())
