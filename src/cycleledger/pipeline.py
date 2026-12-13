"""One command from raw files to report: `cycleledger run-all`.

Stages run in order and each writes its own outputs with provenance, so a run can restart from
any stage (`--from features`) without redoing the slow ones. The sealed external set is built
when its files are present, but only scored when asked (`--open-sealed`), because scoring it
is meant to happen once.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from cycleledger.paths import REPORTS_DIR, raw_dir
from cycleledger.settings import AnalysisConfig, load_analysis
from cycleledger.sources import batteryarchive

STAGES = (
    "ingest",
    "qc",
    "features",
    "sealed-data",
    "audit",
    "uncertainty",
    "sealed",
    "figures",
    "report",
)


def run_all(
    root: Path,
    *,
    version: str,
    start: str = "ingest",
    open_sealed: bool = False,
    reopen_sealed: bool = False,
    reports_dir: Path = REPORTS_DIR,
    update_readme: bool = True,
    analysis: AnalysisConfig | None = None,
    log: Callable[[str], None] = print,
    matr_cohort: Path | None = None,
    matr_checksums: Path | None = None,
    snl_cohort: Path | None = None,
    snl_checksums: Path | None = None,
) -> None:
    from cycleledger.audit import run_audit
    from cycleledger.features import build_features
    from cycleledger.figures import make_figures
    from cycleledger.ingest import ingest_matr, ingest_snl
    from cycleledger.qc import run_qc
    from cycleledger.report import build_report
    from cycleledger.sealed import run_sealed
    from cycleledger.uncertainty import run_uncertainty

    if start not in STAGES:
        raise ValueError(f"--from must be one of {', '.join(STAGES)}")
    analysis = analysis or load_analysis()
    todo = STAGES[STAGES.index(start) :]
    sealed_source = analysis.sealed.source

    def banner(name: str) -> None:
        log(f"\n== {name} ==")

    if "ingest" in todo:
        banner("ingest")
        result = ingest_matr(
            root, version=version, cohort_path=matr_cohort, checksums_path=matr_checksums, log=log
        )
        if result.n_errors:
            raise RuntimeError(f"Ingest reported {result.n_errors} errors; see issues.parquet")
    if "qc" in todo:
        banner("quality control")
        run_qc(root, source="matr", version=version, analysis=analysis, log=log)
    if "features" in todo:
        banner("features")
        build_features(root, source="matr", version=version, analysis=analysis, log=log)
    if "sealed-data" in todo:
        banner("sealed set: build (not scored)")
        cohort_path = snl_cohort
        files = list(raw_dir(sealed_source, root).glob("*timeseries*.csv"))
        if files:
            ingest_snl(
                root,
                version=version,
                cohort_path=cohort_path,
                grid_cohort_path=matr_cohort,
                checksums_path=snl_checksums,
                log=log,
            )
            run_qc(root, source=sealed_source, version=version, analysis=analysis, log=log)
            build_features(root, source=sealed_source, version=version, analysis=analysis, log=log)
        else:
            log(f"No {batteryarchive.SOURCE} files in {raw_dir(sealed_source, root)}; skipping.")
    if "audit" in todo:
        banner("leakage audit")
        run_audit(root, version=version, analysis=analysis, log=log)
    if "uncertainty" in todo:
        banner("uncertainty")
        run_uncertainty(root, version=version, analysis=analysis, log=log)
    if "sealed" in todo and open_sealed:
        banner("sealed set: score")
        run_sealed(
            root, version=version, confirm=True, reopen=reopen_sealed, analysis=analysis, log=log
        )
    if "figures" in todo:
        banner("figures")
        make_figures(
            root, version=version, out_dir=reports_dir / "figures", analysis=analysis, log=log
        )
    if "report" in todo:
        banner("report")
        from cycleledger.paths import PROJECT_ROOT

        build_report(
            root,
            version=version,
            reports_dir=reports_dir,
            analysis=analysis,
            update_readme=PROJECT_ROOT / "README.md" if update_readme else None,
            log=log,
        )
