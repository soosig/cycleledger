# Data schema

Generated from `src/cycleledger/schema.py` with `uv run cycleledger schema > docs/schema.md`.
Do not edit by hand; a test checks that this file matches the code.

## `cells`

One row per physical cell, including cells outside the cohort (flagged, not deleted).

Primary key: `cell_id`

| Column | Type | Unit | Required | Description |
| --- | --- | --- | --- | --- |
| `cell_id` | string | - | yes | `<source>-<original_key>`, e.g. MATR-b1c0. Also the key every train/test split groups by. |
| `source` | string | - | yes | Dataset the cell comes from, e.g. MATR. |
| `batch` | string | - | yes | Test batch date from the source file name, e.g. 2017-05-12. |
| `original_key` | string | - | yes | Key used by the authors' loaders, e.g. b1c0 = batch 1, position 0. |
| `channel_position` | int32 | - | yes | 0-based position of the cell in its batch file. |
| `channel_id` | string | - | no | Tester channel as stored in the source (used to match OSBAD's labels). |
| `barcode` | string | - | no | Cell barcode as stored in the source. |
| `chemistry` | string | - | yes | Cathode/anode chemistry. |
| `cell_model` | string | - | yes | Commercial cell model. |
| `nominal_capacity_ah` | float64 | Ah | yes | Rated capacity. |
| `charge_policy` | string | - | yes | Charging protocol as written in the source, e.g. 3.6C(80%)-3.6C. |
| `n_cycles` | int32 | cycles | yes | Number of per-cycle records after stitching. |
| `n_summary_rows` | int32 | rows | yes | Length of the per-cycle summary arrays after stitching. |
| `continuation_key` | string | - | no | Record in a later batch file that continues this cell, e.g. b2c7. |
| `cycle_life_raw` | float64 | cycles | no | `cycle_life` as stored in the source file. |
| `cycle_life_py` | float64 | cycles | no | Label as defined by the authors' Python loader: raw value plus the continuation length for stitched cells. |
| `cycle_life_matlab` | float64 | cycles | no | Label as defined by the authors' MATLAB loader: first 1-based cycle with discharge capacity below the end-of-life threshold, else n_cycles + 1. |
| `eol_reached` | bool | - | no | True if discharge capacity fell below the end-of-life threshold within the data; False means the life is only known to exceed n_cycles (censored). |
| `in_cohort` | bool | - | yes | True if the cell is in the 124-cell cohort of Severson et al. (2019). |
| `exclusion_reason` | string | - | no | Why a cell is outside the cohort, with the rule's source. |
| `official_split` | string | - | no | train, test1 or test2 in the paper's split, sealed for the external test set; empty outside the cohort. |
| `raw_file` | string | - | yes | Source file the cell was read from. |
| `raw_sha256` | string | - | yes | SHA-256 of that source file. |

## `cycles`

Per-cycle summary values, one row per entry in the source's summary arrays.

Primary key: `cell_id`, `cycle_index`

| Column | Type | Unit | Required | Description |
| --- | --- | --- | --- | --- |
| `cell_id` | string | - | yes | Cell this row belongs to. |
| `cycle_index` | int32 | - | yes | 0-based position in the cell's stitched summary arrays. |
| `cycle_number` | float64 | cycles | no | Cycle number as stored; continuation rows are offset as in the Python loader. |
| `segment` | int16 | - | yes | 0 = original batch file, 1 = continuation from a later batch file. |
| `q_discharge_ah` | float64 | Ah | no | Discharge capacity. |
| `q_charge_ah` | float64 | Ah | no | Charge capacity. |
| `internal_resistance_ohm` | float64 | ohm | no | Internal resistance. |
| `temp_avg_c` | float64 | degC | no | Average cell temperature. |
| `temp_min_c` | float64 | degC | no | Minimum cell temperature. |
| `temp_max_c` | float64 | degC | no | Maximum cell temperature. |
| `charge_time_min` | float64 | min (as documented; checked at ingest) | no | Charge time. |

## `curves`

Discharge curves interpolated by the source on a fixed voltage grid (Qdlin, Tdlin, dQ/dV).

Primary key: `cell_id`, `cycle_index`, `point`

| Column | Type | Unit | Required | Description |
| --- | --- | --- | --- | --- |
| `cell_id` | string | - | yes | Cell this row belongs to. |
| `cycle_index` | int32 | - | yes | 0-based position in the cell's stitched per-cycle records. |
| `point` | int16 | - | yes | 0-based index on the voltage grid (configs/matr_cohort.yaml). |
| `voltage_v` | float32 | V | yes | Grid voltage for this point, from the configured grid (see its verification status). |
| `q_discharge_interp_ah` | float32 | Ah | no | Discharge capacity at this voltage (source field Qdlin). |
| `temp_interp_c` | float32 | degC | no | Temperature at this voltage (source field Tdlin). |
| `dqdv_ah_per_v` | float32 | Ah/V | no | Discharge dQ/dV (source field discharge_dQdV). |

## `timeseries`

Raw within-cycle measurements (optional and large; ingest with --with-timeseries).

Primary key: `cell_id`, `cycle_index`, `sample`

| Column | Type | Unit | Required | Description |
| --- | --- | --- | --- | --- |
| `cell_id` | string | - | yes | Cell this row belongs to. |
| `cycle_index` | int32 | - | yes | 0-based position in the cell's stitched per-cycle records. |
| `sample` | int32 | - | yes | 0-based sample index within the cycle. |
| `time_min` | float64 | min (as documented; checked at ingest) | no | Time since the start of the cycle (source field t). |
| `current_raw` | float64 | as stored: A or C-rate, checked at ingest | no | Current (source field I); positive = charge. |
| `voltage_v` | float64 | V | no | Cell voltage (source field V). |
| `q_charge_ah` | float64 | Ah | no | Charge capacity so far (source field Qc). |
| `q_discharge_ah` | float64 | Ah | no | Discharge capacity so far (source field Qd). |
| `temp_c` | float64 | degC | no | Cell temperature (source field T). |

## `cycle_flags`

Quality-control verdict for every cycle; flagged cycles stay in the data with their reasons.

Primary key: `cell_id`, `cycle_index`

| Column | Type | Unit | Required | Description |
| --- | --- | --- | --- | --- |
| `cell_id` | string | - | yes | Cell this row belongs to. |
| `cycle_index` | int32 | - | yes | Same index as in the cycles table. |
| `flagged` | bool | - | yes | True if the cycle is an outlier in any checked column or starts a test segment. |
| `segment_start` | bool | - | yes | True for the first cycle of each test segment (the first cycle and, for stitched cells, the first cycle after the restart). |
| `score` | float64 | - | yes | Largest absolute robust z-score across the checked columns (0 when no column could be scored). |
| `reasons` | string | - | no | Every rule that fired, separated by semicolons. |

## `features_cell`

Early-prediction features, one row per cell (Severson et al.'s three models plus dQ/dV peak features).

Primary key: `cell_id`, `qc_policy`

| Column | Type | Unit | Required | Description |
| --- | --- | --- | --- | --- |
| `cell_id` | string | - | yes | Cell this row belongs to. |
| `qc_policy` | string | - | yes | none = all cycles; exclude = flagged cycles skipped or replaced by the nearest clean cycle. |
| `batch` | string | - | yes | Batch the cell was tested in. |
| `official_split` | string | - | no | train, test1, test2 or sealed. |
| `label_cycles` | float64 | cycles | no | Cycle life used as the target (definition set in configs/analysis.yaml). |
| `log10_label` | float64 | log10 cycles | no | log10 of label_cycles. |
| `cycle_a` | int32 | - | no | cycle_index actually used for the early cycle (10 by default, 1-based). |
| `cycle_b` | int32 | - | no | cycle_index actually used for the later cycle (100 by default, 1-based). |
| `log_var_dq` | float64 | log10 Ah^2 | no | log10 of the variance of dQ(V) = Q_b(V) - Q_a(V) (variance model). |
| `log_abs_min_dq` | float64 | log10 Ah | no | log10 of |min dQ(V)|. |
| `log_abs_skew_dq` | float64 | log10 | no | log10 of |skewness of dQ(V)|. |
| `log_abs_kurt_dq` | float64 | log10 | no | log10 of |kurtosis of dQ(V)| (Pearson, as MATLAB computes it). |
| `qd_cycle2` | float64 | Ah | no | Discharge capacity at cycle 2. |
| `qd_max_minus_cycle2` | float64 | Ah | no | Max discharge capacity over cycles 2-100 minus cycle 2. |
| `slope_2_100` | float64 | Ah/cycle | no | Slope of a linear fit to discharge capacity over cycles 2-100. |
| `intercept_2_100` | float64 | Ah | no | Intercept of that fit (capacity extrapolated to cycle 0). |
| `charge_time_first5` | float64 | min | no | Mean charge time over cycles 1-5. |
| `temp_mean_2_100` | float64 | degC | no | Mean of the per-cycle average temperature over cycles 2-100 (stands in for the paper's time integral, which needs within-cycle times). |
| `ir_min_2_100` | float64 | ohm | no | Minimum positive internal resistance over cycles 2-100. |
| `ir_100_minus_2` | float64 | ohm | no | Internal resistance at cycle 100 minus cycle 2. |
| `dqdv_peak_v_a` | float64 | V | no | Voltage of the main discharge dQ/dV peak at cycle a. |
| `dqdv_peak_v_b` | float64 | V | no | Voltage of the main discharge dQ/dV peak at cycle b. |
| `dqdv_peak_shift_v` | float64 | V | no | Peak voltage at cycle b minus cycle a. |
| `dqdv_peak_height_ratio` | float64 | - | no | Peak height at cycle b divided by cycle a. |

## `features_checkpoint`

Row-level task: features at checkpoint cycle k, one row per (cell, k); target is remaining cycles.

Primary key: `cell_id`, `qc_policy`, `k`

| Column | Type | Unit | Required | Description |
| --- | --- | --- | --- | --- |
| `cell_id` | string | - | yes | Cell this row belongs to; also the group for honest splits. |
| `qc_policy` | string | - | yes | none or exclude, as in features_cell. |
| `batch` | string | - | yes | Batch the cell was tested in. |
| `k` | int32 | cycles | yes | Checkpoint: number of cycles observed so far; features use only cycles 1..k. |
| `log_var_dq_window` | float64 | log10 Ah^2 | no | log10 variance of Q(V) at cycle k minus Q(V) at cycle k - window. |
| `log_abs_min_dq_window` | float64 | log10 Ah | no | log10 of |min| of the same difference. |
| `qd_k` | float64 | Ah | no | Discharge capacity at cycle k. |
| `slope_last10` | float64 | Ah/cycle | no | Slope of discharge capacity over the 10 cycles ending at k. |
| `rul_cycles` | float64 | cycles | yes | Remaining cycles: label minus k. |
| `log10_rul` | float64 | log10 cycles | yes | log10 of rul_cycles. |
