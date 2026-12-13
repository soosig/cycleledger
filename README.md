# cycleledger

[![CI](https://github.com/soosig/cycleledger/actions/workflows/ci.yml/badge.svg)](https://github.com/soosig/cycleledger/actions/workflows/ci.yml)

**Research question.** How much of the reported accuracy of early battery cycle-life
prediction survives honest evaluation: splits by cell and by batch, a dataset never seen
during development, calibrated uncertainty, and anomalous cycles flagged?

**Status (v0.2, December 2026): the full pipeline is built and tested.** Every stage below
runs from raw files to a generated report and is tested end to end on synthetic files with
the real file layouts. The results appear in [reports/report.md](reports/report.md) once
the pipeline has been run on the real data; no number in this repository comes from the
synthetic test files.

```
raw files ──► ingest ──► quality control ──► features ──► leakage audit ──► figures + report
(checksums)  (schema,    (flags + OSBAD       (ΔQ(V),     uncertainty
              provenance)  agreement)          dQ/dV)      sealed external test (once)
                         every stage writes Parquet/JSON + a provenance record
                         read-only REST API and MCP server on top
```

## What is here

- **A data platform, not a folder of notebooks.** Every table has a documented schema
  ([docs/schema.md](docs/schema.md)) with units and keys. Every output file, figures
  included, carries a provenance record: the checksums of its inputs, the code version and
  the parameters. `cycleledger verify` re-checks all of it.
- **The cohort, made explicit.** "The 124-cell dataset" is a set of choices in the authors'
  loaders: which records to merge, which cells to drop, how to define the lifetime label.
  They are transcribed with their sources in [configs/matr_cohort.yaml](configs/matr_cohort.yaml);
  where the Python and MATLAB loaders disagree, both versions are kept and compared.
- **Quality control that flags, never deletes,** scored against the expert anomaly labels
  of the [OSBAD](https://github.com/meichinpang/osbad) project, respecting OSBAD's own
  train/test division of cells.
- **Early-prediction features** of Severson et al. (2019) from the first 100 cycles, plus
  dQ/dV peak features, computed with and without the flagged cycles. No feature ever uses a
  cycle after the prediction point.
- **A leakage audit.** The same models are scored under the paper's split, random splits of
  cells, held-out batches, and (for the remaining-life task) random splits of rows, which
  put the same cell on both sides. The gap between the last two is the optimism a row-level
  split hides.
- **Uncertainty that is checked, not assumed:** CV+ conformal intervals and a Gaussian
  process, with coverage measured where test cells resemble training cells and where they
  don't.
- **A sealed external test:** Sandia's cells of the same model (A123 APR18650M1A) cycled in
  another lab under another protocol. It is scored once, on request, and every opening is
  logged with the code version.
- **Data access for people and agents:** a read-only REST API and an MCP server answer the
  same questions, each answer with the provenance of the table it came from.

## Results

<!-- results:start -->
Not computed yet: run the pipeline on the real data (see Reproduce). This block and
[reports/report.md](reports/report.md) are rewritten from the results files by
`cycleledger report`.
<!-- results:end -->

## Reproduce

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # locked environment (includes the API and MCP extras)
uv run cycleledger download matr         # three .mat files from data.matr.io; pins checksums
uv run cycleledger download osbad        # OSBAD's anomaly labels at a pinned commit
uv run cycleledger download snl          # prints where to get the Sandia files by hand
uv run cycleledger run-all               # ingest → QC → features → audit → uncertainty → figures → report
uv run cycleledger sealed --confirm      # once, when the models are final; then `report` again
uv run pytest                            # tests (no download needed)
```

`run-all --from features` restarts from a later stage. If a download is slow or blocked,
fetch the files from the links in [configs/sources.yaml](configs/sources.yaml) and put them
in `data/raw/<source>/`. The data can live on another drive: set `CYCLELEDGER_DATA` or pass
`--data-dir`. Every setting used by the analysis is in [configs/analysis.yaml](configs/analysis.yaml).

### Query the data

Processed tables are ordinary Parquet files, so any tool can read them. With DuckDB:

```sql
SELECT official_split, count(*) AS cells
FROM 'data/processed/matr/v0.2.0/cells.parquet'
WHERE in_cohort
GROUP BY official_split;
```

Or serve them:

```bash
uv run cycleledger serve api             # REST API; documentation at http://127.0.0.1:8000/docs
uv run cycleledger serve mcp             # MCP server (stdio) for AI agents
```

An MCP client such as Claude Desktop can start the server with this entry in its
configuration:

```json
{"mcpServers": {"cycleledger": {
  "command": "uv",
  "args": ["run", "--directory", "<path to this repository>", "cycleledger", "serve", "mcp"]
}}}
```

## Layout

```
configs/      sources, pinned checksums, cohort rules, analysis settings (tracked)
data/         raw downloads, processed tables and results (not tracked; rebuilt by run-all)
docs/         schema, decision log, data cards
reports/      generated report and figures (tracked; written only by the pipeline)
src/cycleledger/
  sources/        readers: MATR MATLAB v7.3 files, Battery Archive CSVs
  cohort.py       stitching, exclusions, both label definitions, the paper's split
  ingest.py       raw files -> validated Parquet tables with provenance
  qc.py           cycle flags and agreement with OSBAD's labels
  features.py     early-prediction and checkpoint features
  models.py       models, feature sets, metrics
  audit.py        baselines and the leakage audit
  uncertainty.py  CV+ conformal and Gaussian-process intervals
  sealed.py       the one-shot external test
  ledger.py       query layer (DuckDB) used by everything that reads data
  api.py, mcp_server.py, service.py   read-only access for people and agents
  figures.py, report.py, pipeline.py  figures, report, one-command rebuild
tests/        synthetic files in the real layouts, and the test suite
```

## Data and licenses

- MATR fast-charging dataset: Severson, Attia et al., *Nature Energy* (2019),
  [doi:10.1038/s41560-019-0356-8](https://doi.org/10.1038/s41560-019-0356-8), from
  [data.matr.io](https://data.matr.io/1/). See [docs/data_card_matr.md](docs/data_card_matr.md).
- Sandia LFP cells: Preger et al., *J. Electrochem. Soc.* (2020),
  [doi:10.1149/1945-7111/abae37](https://doi.org/10.1149/1945-7111/abae37), via
  [Battery Archive](https://www.batteryarchive.org). See [docs/data_card_snl.md](docs/data_card_snl.md).
- OSBAD anomaly labels (Apache-2.0): see [docs/data_card_osbad.md](docs/data_card_osbad.md).
- None of the data is redistributed here. Code: MIT license.

## Roadmap

- [x] v0.1 Data layer: download, schema, provenance, cohort rules, quality report
- [x] Quality control: anomaly flags scored against the OSBAD cycle labels
- [x] Features: ΔQ(V) and incremental-capacity (dQ/dV) peaks
- [x] Leakage audit of the elastic-net and random-forest baselines across split strategies
- [x] Uncertainty: CV+ conformal intervals and a Gaussian process, with coverage
- [x] Sealed test on cells of the same model from another lab and protocol
- [x] Read-only REST API and MCP server
- [x] One-command rebuild, figures and a generated report
- [ ] Run on the real data; settle the open questions in [docs/decisions.md](docs/decisions.md)
- [ ] v1.0: technical report, release and DOI

## How AI tools were used

The initial scaffolding and code were drafted with Claude (Anthropic), then reviewed, run and
tested by the author. Design decisions and their reasons are recorded in
[docs/decisions.md](docs/decisions.md).

## Citation

See [CITATION.cff](CITATION.cff).
