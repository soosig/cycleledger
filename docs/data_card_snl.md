# Data card: Sandia (SNL) LFP cells, the sealed external test set

| Field | Value |
| --- | --- |
| Source | [Battery Archive](https://www.batteryarchive.org), Sandia National Laboratories study |
| Paper | Preger et al., *J. Electrochem. Soc.* 167, 120532 (2020), [doi:10.1149/1945-7111/abae37](https://doi.org/10.1149/1945-7111/abae37) |
| License | Confirm the terms on batteryarchive.org. This repository does not redistribute the data. |
| Cells | A123 APR18650M1A, LFP/graphite, 1.1 Ah: the same model as MATR |
| Protocol | 0.5C constant-current charge; 0.5C, 1C, 2C or 3C discharge; 15, 25 or 35 °C; state-of-charge windows 0-100%, 20-80% and 40-60% |
| Used here | LFP cells cycled over 0-100% only (the others never reach 2.0 V, so their curves don't fit MATR's voltage grid) |
| Rules | `configs/snl_cohort.yaml` |
| Role | Sealed external test: scored once, after all modelling choices are fixed |

## Why this set

Same cell model, different lab, charger, temperatures and much slower charging than MATR's
3.6C-6C fast charging. It asks whether the early-prediction features travel across protocols,
which a split of MATR cells cannot.

## How it is processed

`uv run cycleledger ingest snl` (or `run-all`) reads each `*_timeseries.csv`:

- the discharge sign is inferred from the data, and per-cycle capacity is the range of the
  capacity counter within the cycle, so no sign or counter-reset convention is assumed;
- only regular cycles are kept: those whose median discharge current is within 15% of the
  rate in the cell's name. Diagnostic cycles at other rates are counted and left out;
- the discharge curve of each regular cycle is rebuilt on MATR's voltage grid (capacity
  delivered by the time the voltage first falls to each grid value);
- end of life is the first regular cycle whose 5-cycle rolling median capacity is below
  0.88 Ah; cells that never get there are censored;
- internal resistance is not in these files, so resistance features are missing and are
  imputed from the training cells; the report lists which features were imputed.

## Fill in after the first real ingest

- [ ] File list and checksums pinned (`configs/checksums/snl.sha256`)
- [ ] Number of cells, how many reached end of life, how many are censored
- [ ] Share of cycles skipped as non-regular, and whether they look like diagnostic cycles
