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
| `in_cohort` | bool | - | yes | True if the cell is in the 124-cell cohort of Severson et al. (2019). |
| `exclusion_reason` | string | - | no | Why a cell is outside the cohort, with the rule's source. |
| `official_split` | string | - | no | train, test1 or test2 in the paper's split; empty outside the cohort. |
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
