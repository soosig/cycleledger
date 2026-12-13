# Data card: MATR fast-charging dataset, batches 1 to 3

| Field | Value |
| --- | --- |
| Source | [data.matr.io](https://data.matr.io/1/) (Toyota Research Institute with MIT and Stanford) |
| Paper | Severson, Attia et al., *Nature Energy* 4, 383–391 (2019), [doi:10.1038/s41560-019-0356-8](https://doi.org/10.1038/s41560-019-0356-8) |
| License | Confirm the terms on data.matr.io. This repository does not redistribute the data. |
| Cells | Commercial A123 APR18650M1A, LFP/graphite, 1.1 Ah nominal |
| Test conditions | 30 °C chamber, 2.0–3.6 V window, fast-charging policies from 3.6C to 6C |
| Batches | 2017-05-12, 2017-06-30, 2018-04-12 (46, 48 and 46 records expected; confirmed at ingest) |
| Cohort | 124 cells after merging 5 continuation records and excluding 11 cells (`configs/matr_cohort.yaml`) |
| Paper's split | train 41, test1 43, test2 40 |

## Known issues recorded by the authors' loaders

- Five batch-1 cells kept cycling during the batch-2 run; their batch-2 records are merged.
- Five batch-1 cells did not reach 80% capacity; the MATLAB script calls their removal optional.
- One batch-3 channel had a data-collection problem; five more batch-3 cells are called noisy.
- The Python and MATLAB loaders define the batch-3 exclusions and the lifetime label differently.
- The [OSBAD project](https://osbad.readthedocs.io/en/stable/severson.html) reports anomalous
  cycles in the raw data and labels every cycle of 46 cells.

## Processing in this repository

`uv run cycleledger ingest matr` writes the tables described in `docs/schema.md` to
`data/processed/matr/v<version>/`, each with a provenance sidecar. Nothing is deleted:
excluded cells and suspicious values are flagged with a reason. `cycleledger qc` adds
per-cycle flags (`cycle_flags.parquet`) and `cycleledger features` the feature tables.

## Fill in after the first real ingest

- [ ] Raw checksums pinned and committed (`configs/checksums/matr.sha256`)
- [ ] Record counts per batch and cohort size (expected 124)
- [ ] Split sizes (expected 41 / 43 / 40)
- [ ] Voltage grid: stored `Vdlin` used for every cell? (`voltage_grid_use`), `check-grid` result
- [ ] `channel_id` matches OSBAD's channel numbers (`unmatched_cells` empty)
- [ ] Units of time and current
- [ ] Number of cells where the two label definitions disagree, with examples
