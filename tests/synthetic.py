"""A complete synthetic data root for pipeline tests.

Three MATR-format batches whose cells have a known lifetime signal (short-lived cells change
the shape of their discharge curve faster), injected capacity dips with matching OSBAD-format
labels, and Battery Archive-format Sandia files with diagnostic cycles at another rate. The
numbers are made up and only exercise the code; they say nothing about real batteries.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from cycleledger.sources.matr import BATCHES

from fake_matr import GRID_START_V, FakeCell, discharge_curve, write_fake_batch

POINTS = 60
CELLS_PER_BATCH = 10
STITCH_AT = 120
OSBAD_DATE = "2017-05-12"

ANALYSIS = """\
label: cycle_life_py
early_prediction: {cycle_a_index: 9, cycle_b_index: 99, substitute_within: 5}
checkpoints: {start: 100, step: 50, window: 90, max_cycle: 2000}
quality_control:
  window: 11
  z_threshold: 6.0
  flag_first_cycle: true
  columns: [q_discharge_ah, internal_resistance_ohm, temp_avg_c, charge_time_min]
models:
  random_seed: 0
  primary_qc_policy: exclude
  cv_folds: 4
  cv_repeats: 2
  bootstrap_resamples: 50
  random_forest_trees: 25
uncertainty:
  alphas: [0.2, 0.1]
  cv_plus_folds: 4
  feature_set: discharge
  random_splits: 3
  random_test_fraction: 0.3
sealed: {source: snl}
"""

SNL_COHORT = """\
name: snl-test
chemistry: LFP
cell_model: A123 APR18650M1A
soc_window: "0-100"
nominal_capacity_ah: 1.1
end_of_life_threshold_ah: 0.88
end_of_life_smoothing: 5
discharge_rate_tolerance: 0.15
exclude:
  SNL_18650_LFP_15C_0-100_0.5-1C_a: "test exclusion"
"""


def matr_layout(seed: int = 7) -> tuple[dict[str, list[FakeCell]], dict[int, list[int]], int]:
    """Cells per batch, the dip cycles of each batch-1 position, and the stitch length."""
    rng = np.random.default_rng(seed)
    layout: dict[str, list[FakeCell]] = {}
    dips: dict[int, list[int]] = {}
    for b, tag in enumerate(("b1", "b2", "b3")):
        cells = []
        for i in range(CELLS_PER_BATCH):
            target = np.exp(rng.uniform(np.log(160), np.log(340))) * (1.15 if tag == "b3" else 1)
            q0 = rng.uniform(1.055, 1.085)  # each cell starts a little differently
            fade = rng.uniform(1.0e-4, 2.5e-4)
            knee = target * rng.uniform(0.45, 0.75)  # when fade accelerates varies by cell
            knee_rate = (q0 - fade * target - 0.8795) / (target - knee) ** 2
            probe = FakeCell(
                n_cycles=int(target) + 60,
                q0=q0,
                fade_per_cycle=fade,
                knee=knee,
                knee_rate=knee_rate,
            )
            life = int(np.flatnonzero(probe.capacity() < 0.88)[0]) + 1
            offsets = {}
            if tag == "b1":
                chosen = rng.choice(np.arange(20, min(life - 5, STITCH_AT - 5)), 2, replace=False)
                dips[i] = sorted(int(c) for c in chosen)
                offsets = {c: -0.03 for c in dips[i]}
            cells.append(
                FakeCell(
                    n_cycles=life + 2,
                    cycle_life=life,
                    q0=q0,
                    fade_per_cycle=fade,
                    knee=knee,
                    knee_rate=knee_rate,
                    shape_drift=0.08 / target * rng.uniform(0.8, 1.2),
                    curve_noise=1.5e-4,
                    capacity_offsets=offsets,
                    zero_ir_cycles=(0,),
                    channel_id=i + 1,
                    seed=1000 * b + i,
                )
            )
        layout[tag] = cells
    # b1c0 stops after STITCH_AT cycles and b2c9 carries it on to end of life.
    first = layout["b1"][0]
    life = int(first.cycle_life)
    add_len = life + 2 - STITCH_AT
    layout["b1"][0] = replace(first, n_cycles=STITCH_AT, cycle_life=life - add_len)
    layout["b2"][-1] = replace(
        first,
        n_cycles=add_len,
        cycle_life=float("nan"),
        q0=first.q0 - first.fade_per_cycle * STITCH_AT,
        capacity_offsets={},
        cycle_offset=STITCH_AT,  # the knee term counts cycles from the start of the test
        channel_id=40,
        seed=999,
    )
    return layout, dips, add_len


def matr_cohort(add_len: int) -> str:
    return f"""\
name: rich-test
stitch:
  - {{target: b1c0, continuation: b2c{CELLS_PER_BATCH - 1}, add_len: {add_len}}}
exclude:
  b3c{CELLS_PER_BATCH - 1}: "test exclusion"
end_of_life_threshold_ah: 0.88
official_split:
  primary_batches: [b1, b2]
  secondary_test_batch: b3
  extra_test_position: 83
voltage_grid:
  start_v: 3.5
  stop_v: 2.0
  points: {POINTS}
  status: test grid
"""


def write_osbad(path: Path, dips: dict[int, list[int]]) -> Path:
    rows = []
    for i, cycles in sorted(dips.items()):
        rows.append(
            {
                "cell_index": f"{OSBAD_DATE}_5_4C-50per_3C_CH{i + 1}",
                "outlier_cycle": str([0, *cycles]),
                "anomaly_count": len(cycles) + 1,
                "split": "train" if i < 6 else "test",
            }
        )
    rows.append(  # a labelled cell that matches nothing
        {
            "cell_index": f"{OSBAD_DATE}_5_4C-50per_3C_CH48",
            "outlier_cycle": "[0]",
            "anomaly_count": 1,
            "split": "test",
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def snl_frame(
    n_cycles: int, life: int | None, discharge_c: float, *, check_every: int = 40, seed: int = 0
) -> pd.DataFrame:
    """A Battery Archive-style time series: charge at 0.5C, discharge at the cell's rate, and
    every `check_every`-th cycle a slow diagnostic discharge that is not a regular cycle."""
    rng = np.random.default_rng(seed)
    fade = (1.07 - 0.8795) / (life - 1) if life else 0.0004
    drift = 0.08 / life if life else 0.08 / 600
    parts, time_s, regular = [], 0.0, 0
    for cycle in range(1, n_cycles + 1):
        diagnostic = cycle % check_every == 0
        q = 1.07 - fade * regular
        charge_v = np.linspace(2.9, 3.6, 15)
        discharge_v = np.linspace(3.45, 2.0, 40)
        qd = discharge_curve(q, discharge_v, 0.8 + drift * regular)
        qd = qd - qd[0]
        n = 55
        frame = pd.DataFrame(
            {
                "Date_Time": "2019-01-01 00:00:00",
                "Test_Time (s)": time_s + 60.0 * np.arange(n),
                "Cycle_Index": cycle,
                "Current (A)": np.r_[
                    np.full(15, 0.55), np.full(40, -(0.2 if diagnostic else discharge_c) * 1.1)
                ],
                "Voltage (V)": np.r_[charge_v, discharge_v] + rng.normal(0, 5e-4, n),
                "Charge_Capacity (Ah)": np.r_[np.linspace(0, q, 15), np.full(40, q)],
                "Discharge_Capacity (Ah)": np.r_[np.zeros(15), qd],
                "Environment_Temperature (C)": 25.0,
                "Cell_Temperature (C)": 25.0 + rng.normal(0, 0.1, n),
            }
        )
        parts.append(frame)
        time_s += 60.0 * n
        regular += 0 if diagnostic else 1
    return pd.concat(parts, ignore_index=True)


SNL_FILES = [
    # (name, cycles in the file, life in regular cycles or None if censored, discharge C-rate)
    ("SNL_18650_LFP_25C_0-100_0.5-1C_a", 230, 200, 1.0),
    ("SNL_18650_LFP_25C_0-100_0.5-1C_b", 250, 220, 1.0),
    ("SNL_18650_LFP_35C_0-100_0.5-2C_a", 280, 250, 2.0),
    ("SNL_18650_LFP_25C_0-100_0.5-3C_a", 200, None, 3.0),
    ("SNL_18650_LFP_15C_0-100_0.5-1C_a", 200, 180, 1.0),  # excluded by the test cohort
    ("SNL_18650_LFP_25C_20-80_0.5-1C_a", 120, None, 1.0),  # other SOC window: ignored
    ("SNL_18650_NMC_25C_0-100_0.5-1C_a", 120, None, 1.0),  # other chemistry: ignored
]


def build_root(base: Path) -> dict[str, Path]:
    """Write the whole synthetic root under `base`; return the paths the tests need."""
    root = base / "data"
    layout, dips, add_len = matr_layout()
    matr_raw = root / "raw" / "matr"
    matr_raw.mkdir(parents=True)
    for tag, cells in layout.items():
        write_fake_batch(matr_raw / BATCHES[tag].filename, cells, points=POINTS, extras=True)
    write_osbad(root / "raw" / "osbad" / "cycling_outlier_inventory_severson.csv", dips)
    snl_raw = root / "raw" / "snl"
    snl_raw.mkdir(parents=True)
    for k, (name, n, life, rate) in enumerate(SNL_FILES):
        snl_frame(n, life, rate, seed=k).to_csv(snl_raw / f"{name}_timeseries.csv", index=False)
    configs = base / "configs"
    configs.mkdir()
    (configs / "matr_cohort.yaml").write_text(matr_cohort(add_len), encoding="utf-8")
    (configs / "snl_cohort.yaml").write_text(SNL_COHORT, encoding="utf-8")
    (configs / "analysis.yaml").write_text(ANALYSIS, encoding="utf-8")
    return {
        "root": root,
        "matr_cohort": configs / "matr_cohort.yaml",
        "snl_cohort": configs / "snl_cohort.yaml",
        "analysis": configs / "analysis.yaml",
        "matr_checksums": base / "checksums" / "matr.sha256",
        "snl_checksums": base / "checksums" / "snl.sha256",
        "reports": base / "reports",
        "grid_start": GRID_START_V,
    }
