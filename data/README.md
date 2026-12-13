# Data folder (not tracked in git)

```
data/
  raw/matr/            untouched downloads; never edited by hand or by code
  raw/osbad/           OSBAD's anomaly labels for batch 1
  raw/snl/             Sandia time-series CSVs, downloaded by hand (see `cycleledger download snl`)
  processed/<source>/v0.2.0/
                       tables, quality flags and features, each with a .prov.json sidecar
  results/v0.2.0/      audit, uncertainty and (once opened) sealed-test results
```

Everything here can be rebuilt from the raw files with `uv run cycleledger run-all`. To keep
the data on another drive, set the `CYCLELEDGER_DATA` environment variable or pass
`--data-dir`.
