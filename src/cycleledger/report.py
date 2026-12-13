"""Write reports/report.md (and a short block in README.md) from the results files.

Every number in the report is read from a results file produced by the pipeline; nothing is
typed in by hand, so the report is always in step with the data and code that produced it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cycleledger import __version__
from cycleledger.jsonio import read_json, write_json
from cycleledger.paths import CONFIG_DIR, PROJECT_ROOT, REPORTS_DIR, processed_dir, results_dir
from cycleledger.provenance import git_state, sha256_file
from cycleledger.settings import AnalysisConfig, load_analysis

README_START, README_END = "<!-- results:start -->", "<!-- results:end -->"
SET_NAMES = {
    "variance": "Variance",
    "discharge": "Discharge",
    "full": "Full",
    "full_dqdv": "Full + dQ/dV",
}
MODEL_NAMES = {"elastic_net": "Elastic net", "random_forest": "Random forest"}
SETTING_NAMES = {
    "random_split": "Random cell splits (exchangeable)",
    "test1": "Paper test 1",
    "test2": "Paper test 2 (batch 3)",
    "sealed": "Sealed Sandia cells",
}


def fmt(value: Any, digits: int = 0, suffix: str = "") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return f"{value:,.{digits}f}{suffix}"


def ci(entry: dict) -> str:
    low, high = (entry.get("rmse_ci95") or [None, None])[:2]
    if low is None or high is None:
        return fmt(entry.get("rmse"))
    return f"{fmt(entry.get('rmse'))} ({fmt(low)}–{fmt(high)})"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _load(path: Path) -> dict | None:
    return read_json(path) if path.exists() else None


def _figure(fig_dir: Path, name: str, alt: str, report_dir: Path) -> str:
    path = fig_dir / f"{name}.png"
    if not path.exists():
        return ""
    rel = (
        path.relative_to(report_dir).as_posix()
        if path.is_relative_to(report_dir)
        else path.as_posix()
    )
    return f"\n![{alt}]({rel})\n"


def build_report(
    root: Path,
    *,
    version: str,
    reports_dir: Path = REPORTS_DIR,
    analysis: AnalysisConfig | None = None,
    update_readme: Path | None = PROJECT_ROOT / "README.md",
    log: Callable[[str], None] = print,
) -> Path:
    analysis = analysis or load_analysis()
    policy = analysis.models.primary_qc_policy
    data_dir = processed_dir("matr", root, version)
    res = results_dir(root, version)
    fig_dir = reports_dir / "figures"
    quality = _load(data_dir / "quality_report.json")
    dataset = _load(data_dir / "dataset.json")
    qc = _load(data_dir / "qc_report.json")
    audit = _load(res / "audit.json")
    unc = _load(res / "uncertainty.json")
    sealed = _load(res / "sealed" / "sealed.json")
    snl_quality = _load(
        processed_dir(analysis.sealed.source, root, version) / "quality_report.json"
    )
    if quality is None:
        raise FileNotFoundError(
            f"{data_dir / 'quality_report.json'} not found; run the pipeline first"
        )

    commit, dirty = git_state()
    summary: dict[str, Any] = {"dataset_version": version, "tool_version": __version__}
    out: list[str] = [
        f"# cycleledger report: dataset v{version}",
        "",
        f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} by cycleledger {__version__}"
        + (f" at commit `{commit[:12]}`" if commit else "")
        + (" with uncommitted changes" if dirty else "")
        + ". Every number here is read from the files the pipeline wrote; rebuild with "
        "`cycleledger run-all`.",
        "",
    ]

    # 1. Data -------------------------------------------------------------------------------
    s = quality["summary"]
    expected = s.get("expected_for_real_data", {})
    out += [
        "## 1. Data",
        "",
        f"MATR batches 1-3 were read into {s.get('cohort_size')} cohort cells "
        f"(the paper used {expected.get('cohort_size', 124)}), split "
        + ", ".join(f"{k} {v}" for k, v in sorted(s.get("split_counts", {}).items()))
        + f". Ingest raised {s.get('errors')} errors and {s.get('warnings')} warnings "
        "(details in `issues.parquet`).",
        "",
    ]
    grid_use = quality.get("voltage_grid_use")
    if grid_use:
        out += [
            f"Interpolated curves: the voltage grid stored in the files was used for "
            f"{grid_use.get('file', 0)} cells and the configured grid for "
            f"{grid_use.get('config', 0)}; "
            f"largest difference between the two {fmt(grid_use.get('max_abs_deviation_v'), 4)} V.",
            "",
        ]
    summary["cohort"] = {"cells": s.get("cohort_size"), "splits": s.get("split_counts")}
    out.append(
        _figure(fig_dir, "capacity_fade", "Discharge capacity against cycle number", reports_dir)
    )

    # 2. Quality control ----------------------------------------------------------------------
    if qc:
        out += [
            "## 2. Quality control",
            "",
            f"{qc['n_flagged']:,} of {qc['n_cycles']:,} cycles are flagged "
            f"({qc['n_flagged_outliers']:,} as outliers, the rest as segment starts). "
            f"Rule: rolling median over {qc['settings']['window']} cycles, robust z-score above "
            f"{qc['settings']['z_threshold']:g}. Flagged cycles stay in the data.",
            "",
            table(["Reason", "Cycles"], [[k, f"{v:,}"] for k, v in qc["by_reason"].items()]),
            "",
        ]
        osbad = qc.get("osbad")
        if osbad:
            rows = []
            for label, key in [
                ("All labelled cells, configured threshold", "all_cells"),
                ("OSBAD test cells, configured threshold", "osbad_test_cells_at_configured"),
                (
                    "OSBAD test cells, threshold tuned on OSBAD train cells "
                    f"(z > {osbad['tuned_threshold']:g})",
                    "osbad_test_cells_at_tuned",
                ),
            ]:
                r = osbad[key]
                rows.append(
                    [
                        label,
                        str(r["n_cells"]),
                        fmt(r["precision"], 2),
                        fmt(r["recall"], 2),
                        fmt(r["f1"], 2),
                    ]
                )
            out += [
                "Agreement with OSBAD's expert anomaly labels for batch 1 (cycle 0 left out, "
                "because both sides mark it in every cell):",
                "",
                table(["Comparison", "Cells", "Precision", "Recall", "F1"], rows),
                "",
            ]
            align = osbad.get("alignment_f1_by_label_offset")
            if align:
                out += [
                    "Label alignment check (F1 with OSBAD's cycle numbers shifted by -1 / 0 / +1; "
                    "the best should be at 0 if both count cycles from zero): "
                    + " / ".join(fmt(align.get(k), 2) for k in ("-1", "0", "1"))
                    + ".",
                    "",
                ]
            summary["qc_osbad_test_f1"] = osbad["osbad_test_cells_at_tuned"]["f1"]
        else:
            out += ["OSBAD labels were not available, so agreement was not measured.", ""]
        out.append(_figure(fig_dir, "qc_example", "Quality control on one cell", reports_dir))

    # 3. Baselines --------------------------------------------------------------------------------
    if audit:
        cell = [e for e in audit["cell_level"] if e["qc_policy"] == policy]
        rows = []
        for e in cell:
            paper = e.get("paper_split", {})
            rows.append(
                [
                    MODEL_NAMES[e["model"]],
                    SET_NAMES[e["feature_set"]],
                    fmt(paper.get("train", {}).get("rmse")),
                    ci(paper.get("test1", {})),
                    fmt(paper.get("test1", {}).get("mape"), 1, "%"),
                    ci(paper.get("test2", {})),
                    fmt(paper.get("test2", {}).get("mape"), 1, "%"),
                ]
            )
        out += [
            "## 3. Early prediction from the first 100 cycles (the paper's split)",
            "",
            f"Models fitted on the training cells, errors in cycles with 95% bootstrap intervals "
            f"over test cells; quality-control policy '{policy}'. Severson et al. (2019) report "
            "the "
            "same three feature sets in their Table 1.",
            "",
            table(
                [
                    "Model",
                    "Features",
                    "Train RMSE",
                    "Test 1 RMSE",
                    "Test 1 MAPE",
                    "Test 2 RMSE",
                    "Test 2 MAPE",
                ],
                rows,
            ),
            "",
        ]
        out.append(
            _figure(fig_dir, "variance_vs_life", "Variance feature against cycle life", reports_dir)
        )
        out.append(_figure(fig_dir, "delta_q_curves", "Change in discharge curve", reports_dir))
        out.append(_figure(fig_dir, "parity", "Predicted against observed cycle life", reports_dir))

        qc_rows = []
        for e in audit["cell_level"]:
            if e["model"] == "elastic_net" and e["feature_set"] in ("full", "discharge"):
                paper = e.get("paper_split", {})
                qc_rows.append(
                    [
                        SET_NAMES[e["feature_set"]],
                        e["qc_policy"],
                        fmt(paper.get("test1", {}).get("rmse")),
                        fmt(paper.get("test2", {}).get("rmse")),
                    ]
                )
        if qc_rows:
            out += [
                "Effect of quality control on the same models (elastic net):",
                "",
                table(["Features", "QC policy", "Test 1 RMSE", "Test 2 RMSE"], sorted(qc_rows)),
                "",
            ]

        # 4. Leakage audit --------------------------------------------------------------------
        out += ["## 4. Leakage audit", ""]
        row = audit["row_level"]
        if row.get("models"):
            rows = []
            for model, e in row["models"].items():
                rr, gg = e["random_rows"]["rmse"], e["grouped_by_cell"]["rmse"]
                rows.append(
                    [
                        MODEL_NAMES[model],
                        f"{fmt(rr['mean'])} ± {fmt(rr['sd'])}",
                        f"{fmt(gg['mean'])} ± {fmt(gg['sd'])}",
                        fmt(e.get("leave_one_batch_out", {}).get("pooled", {}).get("rmse")),
                        fmt(e["inflation_ratio"], 2, "×"),
                        fmt(
                            100 * e["random_rows"]["share_of_test_rows_whose_cell_is_in_training"],
                            0,
                            "%",
                        ),
                    ]
                )
            out += [
                f"Predicting remaining cycles at checkpoints ({row['n_rows']:,} rows from "
                f"{row['n_cells']} cells). Random row splits put rows of the same cell on both "
                "sides; grouping by cell does not. RMSE in cycles, mean ± sd over repeats.",
                "",
                table(
                    [
                        "Model",
                        "Random rows",
                        "Grouped by cell",
                        "Held-out batch",
                        "Inflation",
                        "Test rows whose cell was in training",
                    ],
                    rows,
                ),
                "",
            ]
            summary["row_level_inflation"] = {
                m: e["inflation_ratio"] for m, e in row["models"].items()
            }
            out.append(_figure(fig_dir, "leakage_audit", "Leakage audit", reports_dir))
            out.append(
                _figure(fig_dir, "rul_error_by_checkpoint", "Error by checkpoint", reports_dir)
            )
        rows = []
        for e in cell:
            if e["model"] != "elastic_net":
                continue
            rcv = e.get("random_cell_cv", {}).get("rmse", {})
            lobo = e.get("leave_one_batch_out", {})
            rows.append(
                [
                    SET_NAMES[e["feature_set"]],
                    fmt(e.get("paper_split", {}).get("test1", {}).get("rmse")),
                    fmt(e.get("paper_split", {}).get("test2", {}).get("rmse")),
                    f"{fmt(rcv.get('mean'))} ± {fmt(rcv.get('sd'))}",
                    ", ".join(
                        f"{b}: {fmt(v.get('rmse'))}" for b, v in lobo.items() if b != "pooled"
                    ),
                ]
            )
        out += [
            "Cell-level split sensitivity (elastic net, RMSE in cycles):",
            "",
            table(
                ["Features", "Paper test 1", "Paper test 2", "Random cell CV", "Held-out batch"],
                rows,
            ),
            "",
        ]
        out.append(_figure(fig_dir, "split_sensitivity", "Split sensitivity", reports_dir))

    # 5. Uncertainty ----------------------------------------------------------------------------
    if unc:
        rows = []
        for setting, methods in unc["results"].items():
            for method, by_alpha in methods.items():
                for alpha, r in by_alpha.items():
                    rows.append(
                        [
                            SETTING_NAMES.get(setting, setting),
                            "CV+ conformal" if method == "cv_plus" else "Gaussian process",
                            fmt(100 * (1 - float(alpha)), 0, "%"),
                            fmt(r["coverage"], 2),
                            fmt(r.get("median_width")),
                        ]
                    )
        out += [
            "## 5. Uncertainty",
            "",
            f"Prediction intervals for cycle life from the '{unc['feature_set']}' features. "
            "Coverage is the share of cells whose true life falls inside the interval; it should "
            "match the nominal level when test cells resemble the training cells.",
            "",
            table(["Test setting", "Method", "Nominal", "Coverage", "Median width (cycles)"], rows),
            "",
        ]
        out.append(_figure(fig_dir, "coverage", "Interval coverage", reports_dir))

    # 6. Sealed --------------------------------------------------------------------------------
    out += ["## 6. Sealed external test (Sandia LFP cells)", ""]
    if sealed:
        n_open = len(sealed.get("openings", []))
        rows = []
        for e in sealed["point_predictions"]:
            r = e["reached_end_of_life"]
            rows.append(
                [
                    MODEL_NAMES[e["model"]],
                    SET_NAMES[e["feature_set"]],
                    str(r.get("n", 0)),
                    ci(r) if r.get("n") else "–",
                    fmt(r.get("mape"), 1, "%"),
                    f"{e['censored']['predicted_below_observed']} of {e['censored']['n']}",
                ]
            )
        out += [
            f"Opened {n_open} time(s); first on {sealed['openings'][0]['opened_utc']}. "
            f"{sealed['n_cells']} cells ({sealed['n_reached_end_of_life']} reached end of life, "
            f"{sealed['n_censored']} censored), models trained on all {sealed['n_train_cells']} "
            "labelled MATR cells.",
            "",
            table(
                [
                    "Model",
                    "Features",
                    "Cells",
                    "RMSE (95% CI)",
                    "MAPE",
                    "Censored cells predicted below cycles already seen",
                ],
                rows,
            ),
            "",
        ]
        summary["sealed_openings"] = n_open
    elif snl_quality:
        out += [
            f"Built ({snl_quality['n_in_cohort']} cells, "
            f"{snl_quality['n_reached_end_of_life']} reached end of life) but not opened. Run "
            "`cycleledger sealed --confirm` once the models are final.",
            "",
        ]
    else:
        out += ["Not built: the Sandia files are not in `data/raw/snl/` yet.", ""]

    # 7. Provenance ----------------------------------------------------------------------------
    out += ["## 7. Provenance", "", "Raw inputs:", ""]
    raw_rows = [[r["path"], f"`{r['sha256']}`"] for r in (dataset or {}).get("raw_inputs", [])]
    out += [table(["File", "SHA-256"], raw_rows) if raw_rows else "(none recorded)", ""]
    config_rows = [[p.name, f"`{sha256_file(p)}`"] for p in sorted(CONFIG_DIR.glob("*.yaml"))]
    out += ["Configuration used:", "", table(["File", "SHA-256"], config_rows), ""]
    out += [
        "Each processed table, results file and figure has a `.prov.json` record naming the "
        "inputs (by SHA-256), parameters and code version that produced it; "
        "`cycleledger verify` re-checks every file against its record.",
        "",
    ]

    text = "\n".join(line for line in out if line is not None)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / "report.md"
    path.write_text(text, encoding="utf-8")
    write_json(reports_dir / "results_summary.json", summary)
    log(f"Report -> {path}")
    if update_readme is not None and update_readme.exists():
        _update_readme(update_readme, summary, audit, policy)
    return path


def _update_readme(readme: Path, summary: dict, audit: dict | None, policy: str) -> None:
    text = readme.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        return
    lines = [README_START, ""]
    cohort = summary.get("cohort", {})
    lines.append(f"- Cohort: {cohort.get('cells')} cells, splits {cohort.get('splits')}.")
    if audit:
        for e in audit["cell_level"]:
            if (
                e["model"] == "elastic_net"
                and e["feature_set"] == "discharge"
                and e["qc_policy"] == policy
            ):
                p = e.get("paper_split", {})
                lines.append(
                    f"- Discharge model (elastic net), RMSE on paper test 1 / test 2: "
                    f"{fmt(p.get('test1', {}).get('rmse'))} / "
                    f"{fmt(p.get('test2', {}).get('rmse'))} cycles."
                )
        for model, ratio in summary.get("row_level_inflation", {}).items():
            lines.append(
                f"- Leakage audit, {MODEL_NAMES[model].lower()}: grouped-by-cell error is "
                f"{fmt(ratio, 2)}× the random-row error."
            )
    if "qc_osbad_test_f1" in summary:
        lines.append(
            "- Quality-control flags against OSBAD labels (held-out cells): "
            f"F1 {fmt(summary['qc_osbad_test_f1'], 2)}."
        )
    lines += ["", "Full report: [reports/report.md](reports/report.md)", "", README_END]
    start, end = text.index(README_START), text.index(README_END) + len(README_END)
    readme.write_text(text[:start] + "\n".join(lines) + text[end:], encoding="utf-8")
