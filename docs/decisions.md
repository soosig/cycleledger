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

## Open questions (settle on the real files, then record the evidence here)

1. **Voltage grid of the interpolated curves.** 3.5 V to 2.0 V is assumed. Run
   `uv run cycleledger check-grid matr` and record which candidate wins and by how much.
2. **Units of time and current.** The time field `t` may be minutes or seconds, and the current
   `I` may be amperes or C-rate. Check `unit_observations` in `quality_report.json` and a few
   raw cycles (a 4C discharge of a 1.1 Ah cell is 4.4 A).
3. **Do the two loaders' batch-3 exclusions agree?** The MATLAB script drops cells whose last
   discharge capacity is above 0.885 Ah plus three by position; the Python notebook hardcodes
   six keys. Compare both on the real cells table.
4. **How many cells have disagreeing labels, and why?** See
   `label_definitions_disagree` in the quality report.
