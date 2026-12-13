"""Typed access to configs/analysis.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from cycleledger.paths import CONFIG_DIR

ANALYSIS_FILE = CONFIG_DIR / "analysis.yaml"


@dataclass(frozen=True)
class EarlyPrediction:
    cycle_a_index: int = 9
    cycle_b_index: int = 99
    substitute_within: int = 5


@dataclass(frozen=True)
class Checkpoints:
    start: int = 100
    step: int = 50
    window: int = 90
    max_cycle: int = 2000


@dataclass(frozen=True)
class QualityControl:
    window: int = 11
    z_threshold: float = 6.0
    flag_first_cycle: bool = True
    columns: tuple[str, ...] = (
        "q_discharge_ah",
        "internal_resistance_ohm",
        "temp_avg_c",
        "charge_time_min",
    )


@dataclass(frozen=True)
class Models:
    random_seed: int = 0
    primary_qc_policy: str = "exclude"
    cv_folds: int = 5
    cv_repeats: int = 5
    bootstrap_resamples: int = 1000
    random_forest_trees: int = 300


@dataclass(frozen=True)
class Uncertainty:
    alphas: tuple[float, ...] = (0.2, 0.1)
    cv_plus_folds: int = 5
    feature_set: str = "discharge"
    random_splits: int = 20
    random_test_fraction: float = 0.3


@dataclass(frozen=True)
class Sealed:
    source: str = "snl"


@dataclass(frozen=True)
class AnalysisConfig:
    label: str = "cycle_life_py"
    early_prediction: EarlyPrediction = field(default_factory=EarlyPrediction)
    checkpoints: Checkpoints = field(default_factory=Checkpoints)
    quality_control: QualityControl = field(default_factory=QualityControl)
    models: Models = field(default_factory=Models)
    uncertainty: Uncertainty = field(default_factory=Uncertainty)
    sealed: Sealed = field(default_factory=Sealed)


def _section(cls, raw: dict | None):
    raw = dict(raw or {})
    for key, value in raw.items():
        if isinstance(value, list):
            raw[key] = tuple(value)
    return cls(**raw)


def load_analysis(path: str | Path = ANALYSIS_FILE) -> AnalysisConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return AnalysisConfig(
        label=raw.get("label", "cycle_life_py"),
        early_prediction=_section(EarlyPrediction, raw.get("early_prediction")),
        checkpoints=_section(Checkpoints, raw.get("checkpoints")),
        quality_control=_section(QualityControl, raw.get("quality_control")),
        models=_section(Models, raw.get("models")),
        uncertainty=_section(Uncertainty, raw.get("uncertainty")),
        sealed=_section(Sealed, raw.get("sealed")),
    )
