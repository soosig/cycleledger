# Data folder (not tracked in git)

```
data/
  raw/matr/          untouched downloads; never edited by hand or by code
  processed/matr/v0.1.0/
                     tables built by `cycleledger ingest matr`, each with a .prov.json sidecar
```

Everything here can be rebuilt: `uv run cycleledger download matr`, then
`uv run cycleledger ingest matr`. To keep the data on another drive, set the
`CYCLELEDGER_DATA` environment variable or pass `--data-dir`.
