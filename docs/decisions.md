# Decision log

A running record of design decisions and the reasons for them, newest last. Open questions
sit at the end; when one is settled, move it up as a decision with the evidence.

## D1 · 2026-12-12 · The cell is the unit of everything

Every table carries `cell_id` (for example `MATR-b1c0`), and every split is a split of cells.
Cycles from one cell never appear on both sides of a split; `splits.assert_disjoint` enforces
this. Rows from the same cell are not independent, so splitting rows would leak the cell's
identity into the test set.

## D2 · 2026-12-12 · Raw files are immutable and pinned

Downloads are checked against SHA-256 checksums in `configs/checksums/`, pinned on the first
download and then committed. Ingest refuses a raw file that does not match its pin. If a
source file changed silently, every downstream number would change without a trace.

## D3 · 2026-12-12 · Every output has a provenance sidecar

`<file>.prov.json` records the input checksums, the code version (git commit, and whether the
working tree had uncommitted changes), the command, its parameters and the row count.
`cycleledger verify` recomputes every checksum. Any figure must trace back to raw files: a
mass balance for data.

## D4 · 2026-12-12 · Flag, don't delete

Excluded cells stay in `cells` with `in_cohort = false` and the reason. Quality problems go to
`issues.parquet` with a severity and a reason. Deleting hides decisions; flags let each
analysis include or exclude rows by a visible rule.

## D5 · 2026-12-12 · Cohort rules come from the authors' loaders, both versions kept

`configs/matr_cohort.yaml` records the stitching of continuation records, the exclusions, the
end-of-life threshold and the paper's split, citing the loader files and commit. The Python
notebook and the MATLAB script define the batch-3 exclusions and the lifetime label
differently, so both labels (`cycle_life_py`, `cycle_life_matlab`) are computed and the
quality report counts the cells where they disagree. "The 124-cell dataset" is a set of
choices, and making them explicit is part of the audit.

## D6 · 2026-12-12 · Columnar files queried with SQL

Tables are Parquet (zstd) and are queried with DuckDB. Interpolated curves are stored as
float32 in one file with one row group per cell. The curves table runs to roughly 10^8 rows;
this keeps it workable on a laptop and lets a query read only the cells it needs.

## D7 · 2026-12-12 · Raw within-cycle data is optional

`--with-timeseries` writes the raw series; default builds skip it. The ΔQ(V) feature uses the
source's interpolated curves, while the raw series is large and only needed for checks such
as the voltage-grid check, which reads the raw file directly.

## D8 · 2026-12-13 · Quality control compares each cycle with a local Theil-Sen trend

The first version compared each value with a rolling median. Tests on synthetic fading cells
showed two false-flag patterns: cycles at the ends of a series (where the window is cut short
and the median lags the trend) and the cycles just after a real dip (where the dip drags the
median). A Theil-Sen line fitted to each window (the median of all pairwise slopes) follows
a fading trend to the ends and ignores a single outlier, and both patterns disappeared. The
spread is 1.4826 x the median absolute deviation of the cell's residuals, with a floor per
column so smooth series don't divide by zero; the threshold is 6. The first cycle of each
test segment is flagged by rule. Missing readings (including a resistance of 0, which the
tester writes when it took no reading) are noted but don't flag a cycle.

## D9 · 2026-12-13 · Agreement with OSBAD is measured on cells OSBAD held out

OSBAD labels anomalous cycles for the 46 batch-1 cells and divides them into train and test.
Any tuning of the z threshold uses OSBAD's train cells; the headline agreement is on its test
cells. Cycle 0 is left out of the headline numbers because both OSBAD and the segment-start
rule mark it in every cell. The configured threshold, not the tuned one, is used downstream,
so the features don't depend on the labels; the report shows what tuning would change. Cells
are matched by batch date and tester channel, and the match rate is reported.

## D10 · 2026-12-13 · Feature conventions

- ΔQ(V) is Q at cycle 100 minus Q at cycle 10 (0-based indices 99 and 9, as in the authors'
  `cycles(100)` and `cycles(10)`). Variance uses N-1; skewness and kurtosis use MATLAB's
  default biased estimates; all enter as log10 of absolute values.
- Capacity-fade, charge-time, temperature and resistance features follow Table 1 of the
  paper. The temperature integral needs within-cycle times, which the summary doesn't have,
  so the mean per-cycle temperature over cycles 2-100 stands in for it (a constant factor
  when no cycles are missing, removed by standardisation).
- dQ/dV is computed here, not taken from the source, with the same Savitzky-Golay derivative
  for every dataset, so MATR and Sandia features are comparable.
- With QC policy "exclude", a flagged cycle that a feature needs is replaced by the nearest
  clean cycle within 5, but never by a cycle after the prediction point (cycle 100, or k for
  checkpoint features). Both policies are computed and compared.

## D11 · 2026-12-13 · The audit has two tasks, because leakage needs repeated rows

With one row per cell (cycle life from the first 100 cycles), random splits of rows are
splits of cells and cannot leak identity; there the question is how much the error depends
on which cells are tested (paper split, random cell folds, held-out batch). Leakage through
repeated rows appears in the remaining-life task, where each cell contributes one row per
checkpoint (k = 100, 150, ...). That task is scored with random row folds (leaky by design),
folds grouped by cell, and held-out batches. Models predict log10 of the target; errors are
reported in cycles. Hyperparameters are tuned by inner cross-validation inside each training
set, grouped by cell wherever the outer split is.

## D12 · 2026-12-13 · CV+ rather than split conformal; a deliberately plain GP

With 41 training cells, a split-conformal calibration set would take cells away from
training. CV+ (the K-fold form of the jackknife+) uses every cell for both fitting and
calibration. The Gaussian process uses one RBF length scale on standardised features and a
noise floor: with a few dozen cells, a length scale per feature let the fit become
overconfident in tests. Coverage is reported for exchangeable test cells (random splits),
for the paper's test sets and for the sealed set, because the conformal guarantee only holds
in the first case.

## D13 · 2026-12-13 · The sealed test: same cell, different lab, opened once

The Sandia LFP cells are the same model as MATR (A123 APR18650M1A, 1.1 Ah) but were charged
at 0.5C and discharged at 0.5C-3C at 15-35 °C, so they test transfer across protocols. Only
cells cycled over the full 0-100% window reach 2.0 V and fit MATR's voltage grid. Only
regular cycles (median discharge current within 15% of the rate in the cell's name) are
kept; diagnostic cycles are counted and left out. End of life is the first regular cycle
whose 5-cycle rolling median capacity is below 0.88 Ah; cells that never reach it are
censored and are checked only for predictions below the cycles already observed. The set is
scored only with `--confirm`; every opening is appended to `openings.jsonl` with the git
commit, and a second opening needs `--reopen` and shows in the report. Three cells that
BatteryML's preprocessing drops are excluded with that reason recorded.

## D14 · 2026-12-13 · One query layer; the API and MCP server only read

`Ledger` (DuckDB over the Parquet files) is the only code that reads processed data, and
`Service` holds the questions the REST API and the MCP server answer, so both give the same
answer with the same provenance. Neither can change a file. Column names from callers are
checked against the schema and values are passed as query parameters, never pasted into SQL.

## D15 · 2026-12-13 · Figures and report are generated, never edited

Every figure is drawn from processed tables or results files and gets its own provenance
record. The report and the results block of this README are rewritten from the results
files by `cycleledger report`, so text and numbers cannot drift apart. Figures follow one
visual system: at most three categorical colours in a fixed order (checked for colour-vision
deficiency), one blue ramp for cycle life, red only for quality-control flags, one y-axis per
chart. The tests use synthetic files with made-up numbers; their outputs are written to
temporary folders and never committed.

## Open questions (settle on the real files, then record the evidence here)

1. **Voltage grid of the interpolated curves.** The authors' figure code reads a per-cell
   `Vdlin`; ingest uses it when the files store it and warns if it differs from the
   configured 3.5 V to 2.0 V (`voltage_grid_use` in the quality report). Run
   `uv run cycleledger check-grid matr`, which reports the stored grid and which candidate
   reproduces the curves from the raw data, and record the result.
2. **Units of time and current.** The time field `t` may be minutes or seconds, and the current
   `I` may be amperes or C-rate. Check `unit_observations` in `quality_report.json` and a few
   raw cycles (a 4C discharge of a 1.1 Ah cell is 4.4 A).
3. **Do the two loaders' batch-3 exclusions agree?** The MATLAB script drops cells whose last
   discharge capacity is above 0.885 Ah plus three by position; the Python notebook hardcodes
   six keys. Compare both on the real cells table.
4. **How many cells have disagreeing labels, and why?** See
   `label_definitions_disagree` in the quality report.
5. **Does `channel_id` in the .mat files equal OSBAD's `CH` number?** `unmatched_cells` in
   `qc_report.json` should be empty if it does.
6. **Do OSBAD's cycle numbers count from 0, like `cycle_index`?** The QC report scores the
   labels shifted by -1, 0 and +1; agreement should peak at 0.
7. **Battery Archive columns and conventions on the real Sandia files.** The reader checks for
   the required columns and infers the current sign; confirm that the skipped non-regular
   cycles look like diagnostic cycles, and how many cells reach end of life (Sandia's reports
   noted many LFP cells still above 80%).
