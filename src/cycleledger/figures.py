"""Figures for the report, drawn only from processed data and results files.

Visual rules (kept in one place so every figure reads the same way):
  * categorical colours in a fixed order (blue, orange, aqua), never more than three per chart,
    checked for colour-vision deficiency; identity is also carried by a legend or labels;
  * magnitude (cycle life) on one light-to-dark blue ramp with a colour bar;
  * the "critical" red is used only for quality-control flags, always with a marker and a label;
  * one y-axis per chart, recessive grid and axes, text in neutral inks.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

from cycleledger.jsonio import read_json  # noqa: E402
from cycleledger.ledger import DatasetNotFoundError, Ledger  # noqa: E402
from cycleledger.paths import REPORTS_DIR, processed_dir, results_dir  # noqa: E402
from cycleledger.provenance import input_ref, record_artifact  # noqa: E402
from cycleledger.settings import AnalysisConfig, load_analysis  # noqa: E402

INK, INK_2 = "#191919", "#666666"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
CATEGORICAL = ("#257de0", "#f47230", "#00b894")
CRITICAL = "#dc3c3d"
RAMP = LinearSegmentedColormap.from_list(
    "life",
    [
        "#84b9f3",
        "#6aabf1",
        "#519ced",
        "#338ced",
        "#257de0",
        "#2370cd",
        "#1b64be",
        "#1757ac",
        "#0f4a96",
        "#0e3d7e",
    ],
)
STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "legend.frameon": False,
    "legend.labelcolor": INK_2,
    "legend.title_fontsize": 9,
    "font.size": 9.5,
    "lines.linewidth": 2.0,
}
SCHEME_LABELS = {
    "random_rows": "Random rows (cells on both sides)",
    "grouped_by_cell": "Grouped by cell",
    "leave_one_batch_out": "Held-out batch",
}
SETTING_LABELS = {
    "random_split": "Random cell splits",
    "test1": "Paper test 1",
    "test2": "Paper test 2",
    "sealed": "Sealed (Sandia)",
}


NICE = (50, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000, 7000, 10000)


def _plain_log(axis, low: float, high: float) -> None:
    """Log axis with plain-number ticks (150, 200, 300 rather than 2x10^2)."""
    ticks = [v for v in NICE if low <= v <= high]
    if len(ticks) >= 2:
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        axis.set_minor_formatter(NullFormatter())


def _end_labels(ax, items: list[tuple[str, float, float]], gap: float = 0.07) -> None:
    """Name each line at its right end, nudging labels apart so they never overlap."""
    low, high = ax.get_ylim()
    step = gap * (high - low)
    placed: list[float] = []
    for text, x, y in sorted(items, key=lambda item: item[2]):
        target = y if not placed else max(y, placed[-1] + step)
        placed.append(target)
        ax.annotate(
            text,
            (x, target),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK_2,
            fontsize=8,
            annotation_clip=False,
        )


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def _life_colorbar(fig, ax, norm) -> None:
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=RAMP), ax=ax, pad=0.02)
    bar.set_label("Cycle life (cycles)", color=INK_2)
    bar.outline.set_edgecolor(AXIS)
    bar.ax.tick_params(colors=AXIS, labelcolor=INK_2, which="both")
    _plain_log(bar.ax.yaxis, norm.vmin, norm.vmax)


def capacity_fade(cycles: pd.DataFrame, lives: pd.Series, path: Path) -> Path:
    """Discharge capacity against cycle number, one line per cell, coloured by cycle life."""
    norm = LogNorm(vmin=lives.min(), vmax=lives.max())
    values = cycles["q_discharge_ah"].to_numpy(float)
    low, high = np.nanpercentile(values, [0.5, 99.8])
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for cell_id in lives.sort_values(ascending=False).index:
            c = cycles[cycles["cell_id"] == cell_id]
            ax.plot(
                c["cycle_index"] + 1, c["q_discharge_ah"], lw=0.8, color=RAMP(norm(lives[cell_id]))
            )
        ax.set_ylim(low - 0.01, high + 0.01)
        ax.set_xlabel("Cycle number")
        ax.set_ylabel("Discharge capacity (Ah)")
        ax.set_title(f"Discharge capacity of the {len(lives)} cohort cells")
        _life_colorbar(fig, ax, norm)
        return _save(fig, path)


def delta_q_curves(curves: list[tuple[np.ndarray, np.ndarray, float]], path: Path) -> Path:
    """dQ(V) = Q_100(V) - Q_10(V) for every cell, coloured by cycle life (cf. paper Fig. 2a)."""
    lives = np.array([life for _, _, life in curves])
    norm = LogNorm(vmin=lives.min(), vmax=lives.max())
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for voltage, dq, life in sorted(curves, key=lambda c: -c[2]):
            ax.plot(voltage, dq, lw=0.8, color=RAMP(norm(life)))
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_xlabel("Voltage (V)")
        ax.set_ylabel("Q$_{100}$(V) − Q$_{10}$(V)  (Ah)")
        ax.set_title("Change in the discharge curve between cycle 10 and 100")
        _life_colorbar(fig, ax, norm)
        return _save(fig, path)


def variance_vs_life(features: pd.DataFrame, path: Path) -> Path:
    """log10 var(dQ) against cycle life, by batch (cf. the paper's Fig. 2b)."""
    data = features.dropna(subset=["log_var_dq", "label_cycles"])
    r = np.corrcoef(data["log_var_dq"], np.log10(data["label_cycles"]))[0, 1]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        batches = sorted(data.groupby("batch"))
        if len(batches) > len(CATEGORICAL):
            raise ValueError("More than three batches in one chart; draw small multiples instead")
        for colour, (batch, group) in zip(CATEGORICAL, batches, strict=False):
            ax.scatter(
                group["log_var_dq"],
                group["label_cycles"],
                s=40,
                color=colour,
                edgecolor=SURFACE,
                linewidth=0.8,
                label=batch,
                zorder=3,
            )
        ax.set_yscale("log")
        _plain_log(ax.yaxis, *ax.get_ylim())
        ax.set_xlabel("log$_{10}$ var(ΔQ$_{100-10}$(V))")
        ax.set_ylabel("Cycle life (cycles)")
        ax.set_title("The variance feature against cycle life")
        ax.text(
            0.98,
            0.96,
            f"Pearson r (log life) = {r:.2f}, n = {len(data)}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color=INK_2,
        )
        ax.legend(title="Batch", loc="lower left").get_title().set_color(INK_2)
        return _save(fig, path)


def qc_example(cycles: pd.DataFrame, flags: pd.DataFrame, cell_id: str, path: Path) -> Path:
    """One cell's capacity trace with the cycles quality control flagged."""
    c = cycles.sort_values("cycle_index")
    f = flags.set_index("cycle_index")
    outliers = f.index[f["flagged"] & ~f["segment_start"]]
    starts = f.index[f["segment_start"]]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ax.plot(
            c["cycle_index"] + 1,
            c["q_discharge_ah"],
            color=CATEGORICAL[0],
            lw=1.4,
            label="Discharge capacity",
            zorder=2,
        )
        q = c.set_index("cycle_index")["q_discharge_ah"]
        ax.scatter(
            np.asarray(outliers) + 1,
            q.reindex(outliers),
            marker="X",
            s=60,
            color=CRITICAL,
            edgecolor=SURFACE,
            linewidth=0.8,
            zorder=4,
            label=f"Flagged outlier ({len(outliers)})",
        )
        ax.scatter(
            np.asarray(starts) + 1,
            q.reindex(starts),
            marker="o",
            s=50,
            facecolor=SURFACE,
            edgecolor=INK_2,
            linewidth=1.2,
            zorder=4,
            label="Segment start (flagged by rule)",
        )
        finite = q.replace([np.inf, -np.inf], np.nan).dropna()
        low, high = np.percentile(finite, [0.5, 99.5])
        ax.set_ylim(low - 0.02, high + 0.02)
        ax.set_xlabel("Cycle number")
        ax.set_ylabel("Discharge capacity (Ah)")
        ax.set_title(f"Quality control on {cell_id}")
        ax.legend(loc="lower left")
        return _save(fig, path)


def leakage_bars(row_level: dict, path: Path) -> Path:
    """Error on remaining cycles under three ways of splitting checkpoint rows."""
    models = list(row_level["models"])
    schemes = ["random_rows", "grouped_by_cell", "leave_one_batch_out"]
    height = 0.26
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 1.2 + 1.3 * len(models)))
        for s, (scheme, colour) in enumerate(zip(schemes, CATEGORICAL, strict=True)):
            values = []
            for model in models:
                entry = row_level["models"][model].get(scheme, {})
                if scheme == "leave_one_batch_out":
                    values.append(entry.get("pooled", {}).get("rmse", np.nan))
                else:
                    values.append(entry.get("rmse", {}).get("mean", np.nan))
            y = np.arange(len(models)) - (s - 1) * height
            bars = ax.barh(
                y, values, height=height * 0.92, color=colour, label=SCHEME_LABELS[scheme]
            )
            ax.bar_label(
                bars,
                labels=[f"{v:.0f}" if np.isfinite(v) else "" for v in values],
                padding=3,
                color=INK,
                fontsize=8.5,
            )
        ax.set_yticks(np.arange(len(models)), [m.replace("_", " ") for m in models])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("RMSE of remaining cycles (cycles); lower looks better")
        ax.set_title("Same model, same data: the split decides the reported error")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=8.5)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
        return _save(fig, path)


def rul_error_by_checkpoint(predictions: pd.DataFrame, path: Path) -> Path:
    """RMSE of remaining cycles at each checkpoint, random rows against grouped by cell."""
    rows = predictions[
        (predictions["task"] == "row")
        & predictions["scheme"].isin(["random_rows", "grouped_by_cell"])
    ]
    models = sorted(rows["model"].unique())
    markers = {"random_rows": "o", "grouped_by_cell": "s"}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1,
            len(models),
            figsize=(4.6 * len(models), 3.8),
            squeeze=False,
            sharey=True,
            gridspec_kw={"wspace": 0.45},
        )
        for ax, model in zip(axes[0], models, strict=True):
            sub = rows[rows["model"] == model]
            ends = []
            for colour, scheme in zip(
                CATEGORICAL, ["random_rows", "grouped_by_cell"], strict=False
            ):
                s = sub[sub["scheme"] == scheme]
                err = s.groupby("k").apply(
                    lambda g: float(np.sqrt(np.mean((g["predicted"] - g["observed"]) ** 2))),
                    include_groups=False,
                )
                ax.plot(
                    err.index,
                    err.values,
                    color=colour,
                    marker=markers[scheme],
                    ms=5,
                    label=SCHEME_LABELS[scheme],
                )
                if len(err):
                    ends.append(
                        (SCHEME_LABELS[scheme].split(" (")[0], err.index[-1], err.values[-1])
                    )
            ax.set_ylim(bottom=0)
            _end_labels(ax, ends)
            ax.set_title(model.replace("_", " "))
            ax.set_xlabel("Checkpoint k (cycles observed)")
        axes[0][0].set_ylabel("RMSE of remaining cycles (cycles)")
        fig.legend(
            *axes[0][0].get_legend_handles_labels(),
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=2,
            fontsize=8.5,
        )
        return _save(fig, path)


def split_sensitivity(cell_level: list[dict], model: str, policy: str, path: Path) -> Path:
    """RMSE of cycle life for the three Severson feature sets under each evaluation."""
    sets = ["variance", "discharge", "full"]
    entries = {
        e["feature_set"]: e for e in cell_level if e["model"] == model and e["qc_policy"] == policy
    }
    rows: list[tuple[str, str]] = [
        ("paper_split", "test1"),
        ("paper_split", "test2"),
        ("random_cell_cv", ""),
    ]
    batches = sorted(
        {b for e in entries.values() for b in e.get("leave_one_batch_out", {}) if b != "pooled"}
    )
    rows += [("leave_one_batch_out", b) for b in batches]
    labels = ["Paper split: test 1", "Paper split: test 2", "Random cell CV (mean)"] + [
        f"Held-out batch {b}" for b in batches
    ]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.42 * len(rows)))
        for s, (name, colour) in enumerate(zip(sets, CATEGORICAL, strict=True)):
            e = entries.get(name, {})
            xs = []
            for scheme, key in rows:
                if scheme == "random_cell_cv":
                    xs.append(e.get(scheme, {}).get("rmse", {}).get("mean", np.nan))
                else:
                    xs.append(e.get(scheme, {}).get(key, {}).get("rmse", np.nan))
            y = np.arange(len(rows)) + (s - 1) * 0.22
            ax.scatter(
                xs,
                y,
                s=42,
                color=colour,
                edgecolor=SURFACE,
                linewidth=0.8,
                label=f"{name} model",
                zorder=3,
            )
        ax.set_yticks(np.arange(len(rows)), labels)
        ax.invert_yaxis()
        ax.set_xlim(left=0)
        ax.set_xlabel("RMSE of cycle life (cycles)")
        ax.set_title(f"How much the evaluation changes the error ({model.replace('_', ' ')})")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8.5)
        return _save(fig, path)


def parity(predictions: pd.DataFrame, path: Path, sealed: pd.DataFrame | None = None) -> Path:
    """Predicted against observed cycle life on the paper's test sets (and the sealed set)."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.6, 5.0))
        groups = [
            (SETTING_LABELS[t], predictions[predictions["test_set"] == t])
            for t in ("test1", "test2")
        ]
        if sealed is not None and len(sealed):
            groups.append(("Sealed Sandia cells that reached end of life", sealed))
        everything = pd.concat([g for _, g in groups])
        low = 0.8 * min(everything["observed"].min(), everything["predicted"].min())
        high = 1.25 * max(everything["observed"].max(), everything["predicted"].max())
        ax.plot([low, high], [low, high], color=INK_2, lw=1, ls="--", zorder=1)
        for colour, (label, g) in zip(CATEGORICAL, groups, strict=False):
            ax.scatter(
                g["observed"],
                g["predicted"],
                s=40,
                color=colour,
                edgecolor=SURFACE,
                linewidth=0.8,
                label=f"{label} (n = {len(g)})",
                zorder=3,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        _plain_log(ax.xaxis, low, high)
        _plain_log(ax.yaxis, low, high)
        ax.set_xlabel("Observed cycle life (cycles)")
        ax.set_ylabel("Predicted cycle life (cycles)")
        ax.set_title("Predicted against observed")
        ax.legend(loc="upper left", fontsize=8.5)
        return _save(fig, path)


def coverage(results: dict, path: Path, alphas: list[float]) -> Path:
    """Empirical against nominal coverage of the two interval methods, by test setting."""
    settings = [s for s in ("random_split", "test1", "test2", "sealed") if s in results]
    methods = ["cv_plus", "gaussian_process"]
    names = {"cv_plus": "CV+ conformal (elastic net)", "gaussian_process": "Gaussian process"}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1,
            len(alphas),
            figsize=(3.8 * len(alphas), 0.9 + 0.5 * len(settings)),
            squeeze=False,
            sharey=True,
        )
        for ax, alpha in zip(axes[0], alphas, strict=True):
            nominal = 1 - alpha
            ax.axvline(nominal, color=INK_2, lw=1, ls="--", zorder=1)
            ax.text(nominal, -0.75, "nominal", color=INK_2, ha="center", va="bottom", fontsize=8)
            for m, (method, colour) in enumerate(zip(methods, CATEGORICAL, strict=False)):
                xs = [
                    results[s].get(method, {}).get(str(alpha), {}).get("coverage", np.nan)
                    for s in settings
                ]
                y = np.arange(len(settings)) + (m - 0.5) * 0.25
                ax.scatter(
                    xs,
                    y,
                    s=42,
                    color=colour,
                    edgecolor=SURFACE,
                    linewidth=0.8,
                    label=names[method],
                    zorder=3,
                )
            ax.set_xlim(0, 1.02)
            ax.set_title(f"{nominal:.0%} intervals")
            ax.set_xlabel("Share of cells inside their interval")
        axes[0][0].set_yticks(np.arange(len(settings)), [SETTING_LABELS[s] for s in settings])
        axes[0][0].set_ylim(len(settings) - 0.4, -0.9)
        axes[0][-1].legend(loc="lower left", fontsize=8)
        return _save(fig, path)


def make_figures(
    root: Path,
    *,
    version: str,
    out_dir: Path = REPORTS_DIR / "figures",
    analysis: AnalysisConfig | None = None,
    log: Callable[[str], None] = print,
) -> list[Path]:
    """Draw every figure whose inputs exist; record the provenance of each image."""
    analysis = analysis or load_analysis()
    policy = analysis.models.primary_qc_policy
    ledger = Ledger(root, version)
    data_dir = processed_dir("matr", root, version)
    res_dir = results_dir(root, version)
    made: list[Path] = []

    def done(path: Path, inputs: list[Path]) -> None:
        record_artifact(
            path,
            inputs=[input_ref(p, root) for p in inputs],
            parameters={"figure": path.stem},
            root=None,
        )
        made.append(path)
        log(f"  {path.name}")

    log(f"Figures -> {out_dir}")
    try:
        cells = ledger.cells("matr", in_cohort=True)
        cycles = ledger.table(
            "matr", "cycles", columns=["cell_id", "cycle_index", "q_discharge_ah"]
        )
        cycles = cycles[cycles["cell_id"].isin(set(cells["cell_id"]))]
        lives = cells.set_index("cell_id")[analysis.label].dropna()
        done(
            capacity_fade(cycles, lives, out_dir / "capacity_fade.png"),
            [data_dir / "cells.parquet", data_dir / "cycles.parquet"],
        )
    except DatasetNotFoundError as exc:
        log(f"  skipped data figures: {exc}")
        return made

    if ledger.has("matr", "features_cell"):
        features = ledger.table("matr", "features_cell", where="qc_policy = ?", params=[policy])
        curves = []
        for row in features.dropna(subset=["cycle_a", "cycle_b", "label_cycles"]).itertuples():
            cyc, voltage, q = ledger.curve_matrix(row.cell_id, [int(row.cycle_a), int(row.cycle_b)])
            if len(cyc) == 2:
                curves.append((voltage, q[1] - q[0], float(row.label_cycles)))
        if curves:
            done(
                delta_q_curves(curves, out_dir / "delta_q_curves.png"),
                [data_dir / "features_cell.parquet", data_dir / "curves.parquet"],
            )
        done(
            variance_vs_life(features, out_dir / "variance_vs_life.png"),
            [data_dir / "features_cell.parquet"],
        )

    if ledger.has("matr", "cycle_flags"):
        flags = ledger.table("matr", "cycle_flags")
        cohort_flags = flags[flags["cell_id"].isin(set(cells["cell_id"]))]
        counts = cohort_flags[cohort_flags["flagged"] & ~cohort_flags["segment_start"]][
            "cell_id"
        ].value_counts()
        if len(counts):
            cell_id = counts.index[0]
            done(
                qc_example(
                    ledger.cycles(cell_id),
                    ledger.flags(cell_id),
                    cell_id,
                    out_dir / "qc_example.png",
                ),
                [data_dir / "cycles.parquet", data_dir / "cycle_flags.parquet"],
            )

    audit_path = res_dir / "audit.json"
    if audit_path.exists():
        audit = read_json(audit_path)
        predictions = pd.read_parquet(res_dir / "predictions.parquet")
        if audit["row_level"].get("models"):
            done(leakage_bars(audit["row_level"], out_dir / "leakage_audit.png"), [audit_path])
            done(
                rul_error_by_checkpoint(predictions, out_dir / "rul_error_by_checkpoint.png"),
                [res_dir / "predictions.parquet"],
            )
        done(
            split_sensitivity(
                audit["cell_level"], "elastic_net", policy, out_dir / "split_sensitivity.png"
            ),
            [audit_path],
        )
        paper = predictions[
            (predictions["task"] == "cell")
            & (predictions["scheme"] == "paper_split")
            & (predictions["model"] == "elastic_net")
            & (predictions["feature_set"] == "discharge")
            & (predictions["qc_policy"] == policy)
        ]
        sealed_path = res_dir / "sealed" / "sealed_predictions.parquet"
        sealed = None
        if sealed_path.exists():
            s = pd.read_parquet(sealed_path)
            sealed = s[
                (s["method"] == "point")
                & (s["model"] == "elastic_net")
                & (s["feature_set"] == "discharge")
                & s["eol_reached"]
            ].rename(columns={"observed_cycles": "observed"})
        if len(paper):
            done(parity(paper, out_dir / "parity.png", sealed), [res_dir / "predictions.parquet"])

    unc_path = res_dir / "uncertainty.json"
    if unc_path.exists():
        unc = read_json(unc_path)
        results = dict(unc["results"])
        sealed_json = res_dir / "sealed" / "sealed.json"
        if sealed_json.exists():
            intervals = read_json(sealed_json)["intervals"]
            results["sealed"] = {
                method: {a: v["reached_end_of_life"] for a, v in by_alpha.items()}
                for method, by_alpha in intervals.items()
            }
        if results:
            done(coverage(results, out_dir / "coverage.png", unc["alphas"]), [unc_path])
    return made
