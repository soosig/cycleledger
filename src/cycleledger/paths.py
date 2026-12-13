"""Where things live.

Configuration (source manifests, cohort rules, pinned checksums) is tracked in git under
`configs/`. Data is never tracked: raw downloads and processed tables live under a data root,
which defaults to `data/` in the project and can be moved with the CYCLELEDGER_DATA
environment variable or the `--data-dir` option (useful when the data sits on another drive).
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
SOURCES_FILE = CONFIG_DIR / "sources.yaml"
CHECKSUM_DIR = CONFIG_DIR / "checksums"
# Generated report and figures; tracked in git so results can be read without running anything.
REPORTS_DIR = PROJECT_ROOT / "reports"


def data_root(override: str | Path | None = None) -> Path:
    """Return the data root: the explicit override, else $CYCLELEDGER_DATA, else ./data."""
    if override is not None:
        return Path(override).expanduser().resolve()
    env = os.environ.get("CYCLELEDGER_DATA")
    if env:
        return Path(env).expanduser().resolve()
    return (PROJECT_ROOT / "data").resolve()


def raw_dir(source: str, root: Path) -> Path:
    """Folder for untouched downloads of one source. Nothing in it is ever edited."""
    return root / "raw" / source


def processed_dir(source: str, root: Path, version: str) -> Path:
    """Folder for one versioned build of processed tables."""
    return root / "processed" / source / f"v{version}"


def checksum_file(source: str) -> Path:
    """Pinned SHA-256 checksums of a source's raw files (tracked in git)."""
    return CHECKSUM_DIR / f"{source}.sha256"


def cohort_file(source: str) -> Path:
    """Cohort rules for a source (tracked in git)."""
    return CONFIG_DIR / f"{source}_cohort.yaml"


def results_dir(root: Path, version: str) -> Path:
    """Folder for model, audit and uncertainty results computed from one dataset version."""
    return root / "results" / f"v{version}"
