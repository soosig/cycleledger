import json

import duckdb
import pandas as pd
import pytest

from cycleledger.cli import main
from cycleledger.ingest import ingest_matr
from cycleledger.provenance import read_record, verify_tree
from cycleledger.splits import assert_disjoint, official_split_ids


@pytest.fixture()
def built(fake_root, test_cohort, no_checksums):
    result = ingest_matr(
        fake_root,
        version="0.0.0",
        cohort_path=test_cohort,
        checksums_path=no_checksums,
        log=lambda _: None,
    )
    return result


def test_cells_table_flags_instead_of_deleting(built):
    cells = pd.read_parquet(built.out_dir / "cells.parquet").set_index("cell_id")
    # b2c1 is a continuation of b1c0, not a separate cell.
    assert sorted(cells.index) == [
        "MATR-b1c0",
        "MATR-b1c1",
        "MATR-b1c2",
        "MATR-b2c0",
        "MATR-b3c0",
        "MATR-b3c1",
    ]
    assert not cells.loc["MATR-b1c2", "in_cohort"]
    assert cells.loc["MATR-b1c2", "exclusion_reason"] == "test exclusion"
    assert built.n_in_cohort == 4
    assert cells.loc["MATR-b1c0", "continuation_key"] == "b2c1"


def test_labels_and_split(built):
    cells = pd.read_parquet(built.out_dir / "cells.parquet").set_index("cell_id")
    assert cells.loc["MATR-b1c0", "cycle_life_py"] == 38  # 30 stored + 8 continuation cycles
    assert cells.loc["MATR-b1c0", "cycle_life_matlab"] == 21  # never reaches 0.88 Ah: n + 1
    assert cells.loc["MATR-b1c1", "cycle_life_matlab"] == 11
    assert cells["official_split"].dropna().to_dict() == {
        "MATR-b1c0": "test1",
        "MATR-b1c1": "train",
        "MATR-b2c0": "test1",
        "MATR-b3c0": "test2",
    }
    splits = official_split_ids(cells.reset_index())
    assert_disjoint(**splits)


def test_cycles_and_curves(built):
    out = built.out_dir
    cycles = pd.read_parquet(out / "cycles.parquet")
    b1c0 = cycles[cycles.cell_id == "MATR-b1c0"]
    assert b1c0["cycle_index"].tolist() == list(range(20))
    assert b1c0["segment"].tolist() == [0] * 12 + [1] * 8
    con = duckdb.connect()
    per_cell = dict(
        con.execute(
            f"SELECT cell_id, count(*) FROM '{out / 'curves.parquet'}' GROUP BY cell_id"
        ).fetchall()
    )
    assert per_cell["MATR-b1c0"] == 20 * 50
    assert per_cell["MATR-b3c0"] == 11 * 50  # the MATLAB-empty first cycle is skipped
    v_first, v_last = con.execute(
        f"SELECT min(voltage_v), max(voltage_v) FROM '{out / 'curves.parquet'}'"
    ).fetchone()
    assert v_first == pytest.approx(2.0) and v_last == pytest.approx(3.5)


def test_quality_report_flags_disagreeing_labels(built):
    report = json.loads((built.out_dir / "quality_report.json").read_text())
    assert report["summary"]["errors"] == 0
    assert report["summary"]["by_check"]["warning:label_definitions_disagree"] == 1
    empty = {s["cell_id"]: s["n_empty"] for s in report["curve_stats"]}
    assert empty["MATR-b3c0"] == 1


def test_every_output_has_provenance(built, fake_root):
    record = read_record(built.out_dir / "cells.parquet")
    assert record.n_rows == 6
    assert {i.path for i in record.inputs} == {
        "raw/matr/2017-05-12_batchdata_updated_struct_errorcorrect.mat",
        "raw/matr/2017-06-30_batchdata_updated_struct_errorcorrect.mat",
        "raw/matr/2018-04-12_batchdata_updated_struct_errorcorrect.mat",
    }
    assert all(ok for _, ok in verify_tree(built.out_dir))
    # Change one byte and the check must notice.
    target = built.out_dir / "cells.parquet"
    data = bytearray(target.read_bytes())
    data[-10] ^= 0xFF
    target.write_bytes(bytes(data))
    assert not dict(verify_tree(built.out_dir))[target]


def test_cli_end_to_end(fake_root, test_cohort, no_checksums, capsys):
    args = ["--data-dir", str(fake_root)]
    code = main(
        [
            *args,
            "ingest",
            "matr",
            "--dataset-version",
            "0.0.0",
            "--cohort",
            str(test_cohort),
            "--checksums",
            str(no_checksums),
        ]
    )
    assert code == 0
    assert main([*args, "validate", "matr", "--dataset-version", "0.0.0"]) == 0
    assert main([*args, "verify"]) == 0
    capsys.readouterr()


def test_ingest_refuses_a_file_that_does_not_match_its_pin(fake_root, test_cohort, tmp_path):
    from cycleledger.download import ChecksumMismatchError, write_checksums
    from cycleledger.sources.matr import BATCHES

    pins = tmp_path / "pins.sha256"
    write_checksums(pins, {BATCHES["b1"].filename: "0" * 64})
    with pytest.raises(ChecksumMismatchError):
        ingest_matr(
            fake_root,
            version="0.0.0",
            cohort_path=test_cohort,
            checksums_path=pins,
            log=lambda _: None,
        )
