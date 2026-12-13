import numpy as np
import pandas as pd
import pytest

from cycleledger.qc import (
    compute_flags,
    evaluate_against_osbad,
    load_osbad,
    local_trend,
    match_osbad,
    predicted_at,
    robust_z,
    score_flags,
)
from cycleledger.settings import QualityControl

QC = QualityControl(window=11, z_threshold=6.0, flag_first_cycle=True, columns=("q_discharge_ah",))


def cell_cycles(cell_id: str, q: np.ndarray, segment: np.ndarray | None = None) -> pd.DataFrame:
    n = len(q)
    return pd.DataFrame(
        {
            "cell_id": cell_id,
            "cycle_index": np.arange(n),
            "segment": np.zeros(n, dtype=int) if segment is None else segment,
            "q_discharge_ah": q,
        }
    )


def test_local_trend_follows_a_line_to_the_ends_and_ignores_an_outlier():
    q = 1.07 - 2e-3 * np.arange(60)
    q_dip = q.copy()
    q_dip[30] -= 0.05
    np.testing.assert_allclose(local_trend(q_dip, 11), q, atol=1e-12)


def test_robust_z_flags_only_the_dip_even_on_a_steep_fade():
    q = 1.07 - 2e-3 * np.arange(60)
    q[30] -= 0.05
    z = np.abs(robust_z(q, 11, floor=2e-4))
    assert np.argmax(z) == 30
    assert np.sum(z > 6) == 1


def test_flags_keep_every_cycle_and_mark_segment_starts():
    q = 1.07 - 1e-3 * np.arange(40)
    q[12] -= 0.04
    segment = np.r_[np.zeros(25, int), np.ones(15, int)]
    flags = compute_flags(cell_cycles("c1", q, segment), QC)
    assert len(flags) == 40  # flagged, never deleted
    assert flags.loc[flags["flagged"], "cycle_index"].tolist() == [0, 12, 25]
    assert flags.loc[flags["segment_start"], "cycle_index"].tolist() == [0, 25]
    assert flags.loc[12, "reasons"] == "outlier:q_discharge_ah"


def test_missing_values_are_noted_not_flagged():
    q = 1.07 - 1e-3 * np.arange(30)
    q[5] = np.nan
    flags = compute_flags(cell_cycles("c1", q), QC)
    assert flags.loc[5, "reasons"] == "missing:q_discharge_ah"
    assert not flags.loc[5, "flagged"]


def test_threshold_can_be_moved_after_the_fact():
    q = 1.07 - 1e-3 * np.arange(30)
    q[10] -= 0.004  # 20 robust sd with the default floor
    flags = compute_flags(cell_cycles("c1", q), QC)
    assert predicted_at(flags, 6.0)[10]
    assert not predicted_at(flags, 50.0)[10]
    assert predicted_at(flags, 50.0)[0]  # segment start stays flagged


@pytest.fixture()
def osbad_file(tmp_path):
    path = tmp_path / "labels.csv"
    pd.DataFrame(
        {
            "cell_index": ["2017-05-12_5_4C-50per_3C_CH1", "2017-05-12_x_CH2", "2017-05-12_y_CH9"],
            "outlier_cycle": ["[0, 12]", "[0, 7, 20]", "[0]"],
            "anomaly_count": [2, 3, 1],
            "split": ["train", "test", "test"],
        }
    ).to_csv(path, index=False)
    return path


def test_osbad_labels_match_cells_by_date_and_channel(osbad_file):
    labels = load_osbad(osbad_file)
    assert labels["outlier_cycles"].tolist() == [[0, 12], [0, 7, 20], [0]]
    cells = pd.DataFrame(
        {
            "cell_id": ["MATR-b1c0", "MATR-b1c1"],
            "batch": ["2017-05-12"] * 2,
            "channel_id": ["1", "2.0"],
        }
    )
    matched, unmatched = match_osbad(labels, cells)
    assert dict(zip(matched["cell_index"], matched["cell_id"], strict=True)) == {
        "2017-05-12_5_4C-50per_3C_CH1": "MATR-b1c0",
        "2017-05-12_x_CH2": "MATR-b1c1",
    }
    assert unmatched == ["2017-05-12_y_CH9"]


def test_scores_count_hits_and_misses(osbad_file):
    q1 = 1.07 - 1e-3 * np.arange(30)
    q1[12] -= 0.05  # labelled and found
    q1[25] -= 0.05  # found but not labelled
    q2 = 1.07 - 1e-3 * np.arange(30)  # cycles 7 and 20 are labelled but look normal
    cycles = pd.concat([cell_cycles("MATR-b1c0", q1), cell_cycles("MATR-b1c1", q2)])
    flags = compute_flags(cycles, QC)
    cells = pd.DataFrame(
        {
            "cell_id": ["MATR-b1c0", "MATR-b1c1"],
            "batch": ["2017-05-12"] * 2,
            "channel_id": ["1", "2"],
        }
    )
    matched, _ = match_osbad(load_osbad(osbad_file), cells)
    result = score_flags(flags, cycles, matched, 6.0, skip_first_cycle=True)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 2)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(1 / 3)
    with_first = score_flags(flags, cycles, matched, 6.0)
    assert with_first["tp"] == 3  # cycle 0 of both cells counts when it is not skipped

    summary = evaluate_against_osbad(flags, cycles, matched, 6.0)
    assert summary["n_train_cells"] == 1 and summary["n_test_cells"] == 1
    assert summary["osbad_test_cells_at_tuned"]["n_cells"] == 1
