# cycleledger

<!-- After the first push to GitHub, add the CI badge:
![CI](https://github.com/<your-username>/cycleledger/actions/workflows/ci.yml/badge.svg) -->

**Research question.** How much of the reported accuracy of early battery cycle-life
prediction survives honest evaluation: splits by cell and by batch, a dataset never seen
during development, calibrated uncertainty, and anomalous cycles flagged?

**Status (v0.1, December 2026): the data layer.** Raw files from the MIT–Stanford–TRI
fast-charging dataset are downloaded against pinned checksums and turned into validated,
provenance-tracked tables. Modelling starts in January; see the roadmap below.

## What is here

- **A data platform, not a folder of notebooks.** Every table has a documented schema
  ([docs/schema.md](docs/schema.md)) with units and keys. Every output file carries a
  provenance record: the checksums of the raw files it came from, the code version and the
  parameters. One command re-verifies all of it.
- **The cohort, made explicit.** "The 124-cell dataset" is a set of choices in the authors'
  loaders: which records to merge, which cells to drop, how to define the lifetime label.
  They are transcribed with their sources in [configs/matr_cohort.yaml](configs/matr_cohort.yaml).
  The Python and MATLAB loaders make some of these choices differently; both versions are
  kept and compared.
- **Flags instead of deletions.** Excluded cells and implausible values stay in the tables
  with a reason, so every analysis states its own inclusion rule.
- **Tests on synthetic files with the real layout**, including MATLAB's quirks (references,
  empty arrays, UTF-16 text), plus a guard that fails if any cell lands in two splits.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                               # locked environment
uv run cycleledger download matr      # three .mat files from data.matr.io; pins checksums on first run
uv run cycleledger ingest matr        # builds data/processed/matr/v0.1.0/
uv run cycleledger validate matr      # quality checks and provenance verification
uv run cycleledger check-grid matr    # which voltage grid the source's curves use
uv run pytest                         # tests (no data download needed)
```

If the download is slow or blocked, fetch the three files from the links in
[configs/sources.yaml](configs/sources.yaml), put them in `data/raw/matr/`, and run
`ingest`. The data can live on another drive: set `CYCLELEDGER_DATA` or pass `--data-dir`.

Processed tables are ordinary Parquet files, so any tool can read them. For example, with
DuckDB:

```sql
SELECT official_split, count(*) AS cells
FROM 'data/processed/matr/v0.1.0/cells.parquet'
WHERE in_cohort
GROUP BY official_split;
```

## Layout

```
configs/      source links, pinned checksums, cohort rules (tracked)
data/         raw downloads and processed tables (not tracked; rebuilt by commands above)
docs/         schema, decision log, data card
src/cycleledger/
  sources/matr.py   reader for the MATLAB v7.3 batch files
  cohort.py         stitching, exclusions, both label definitions, the paper's split
  ingest.py         raw files -> validated Parquet tables with provenance
  quality.py        checks that flag problems with a reason
  provenance.py     checksums and provenance records
  download.py       resumable, checksummed downloads
  gridcheck.py      finds the voltage grid of the interpolated curves
  splits.py         leakage guard
tests/        synthetic MATR-format files and the test suite
```

## Data and licenses

- MATR fast-charging dataset: Severson, Attia et al., *Nature Energy* (2019),
  [doi:10.1038/s41560-019-0356-8](https://doi.org/10.1038/s41560-019-0356-8), from
  [data.matr.io](https://data.matr.io/1/). Not redistributed here; see
  [docs/data_card_matr.md](docs/data_card_matr.md).
- Code: MIT license.

## Roadmap

- [x] v0.1 Data layer: download, schema, provenance, cohort rules, quality report
- [ ] Quality control: anomaly flags scored against the OSBAD cycle labels
- [ ] Features: ΔQ(V) and incremental-capacity (dQ/dV) peaks
- [ ] Leakage audit of the elastic-net baseline across four split strategies
- [ ] Uncertainty: conformal intervals and a Gaussian process, with coverage
- [ ] Sealed test on a dataset from another lab and chemistry
- [ ] Read-only API and MCP server for agent access
- [ ] v1.0: technical report, release and DOI

Design decisions and open questions: [docs/decisions.md](docs/decisions.md).

## How AI tools were used

The initial scaffolding and code were drafted with Claude (Anthropic), then reviewed, run and
tested by the author. Design decisions and their reasons are recorded in
[docs/decisions.md](docs/decisions.md).

## Citation

See [CITATION.cff](CITATION.cff).
