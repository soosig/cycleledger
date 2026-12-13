"""Provenance: a mass balance for data.

Every file this project writes gets a sidecar `<file>.prov.json` that records what went in
(input files and their SHA-256 checksums), what produced it (tool version, git commit, the
command and its parameters) and when. Any figure can then be traced back to raw files, and
`verify_tree` proves that nothing changed after it was recorded.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from cycleledger import __version__
from cycleledger.paths import PROJECT_ROOT

SIDECAR_SUFFIX = ".prov.json"
_CHUNK = 1 << 20  # read 1 MiB at a time so multi-GB files never sit in memory


def sha256_file(path: str | Path) -> str:
    """Return the hex SHA-256 of a file, streamed in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class InputRef(BaseModel):
    """One input that an artifact was derived from."""

    path: str
    sha256: str
    source_url: str | None = None


class ProvenanceRecord(BaseModel):
    """What an artifact is, what it came from and what produced it."""

    artifact: str
    sha256: str
    n_rows: int | None = None
    created_utc: str
    tool: str = "cycleledger"
    tool_version: str
    git_commit: str | None = None
    git_dirty: bool | None = None
    command: list[str]
    parameters: dict[str, Any] = Field(default_factory=dict)
    inputs: list[InputRef] = Field(default_factory=list)


def git_state(repo: Path = PROJECT_ROOT) -> tuple[str | None, bool | None]:
    """Return (commit hash, has uncommitted changes), or (None, None) outside a git repo."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit or None, bool(status)


def sidecar_path(artifact: Path) -> Path:
    return artifact.with_name(artifact.name + SIDECAR_SUFFIX)


def _relative(path: Path, root: Path | None) -> str:
    path = Path(path).resolve()
    if root is not None:
        try:
            return path.relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    return path.name


def _command() -> list[str]:
    # Keep the program name only, so local folder names don't end up in shared records.
    return [Path(sys.argv[0]).name, *sys.argv[1:]] if sys.argv else []


def record_artifact(
    artifact: Path,
    *,
    inputs: Iterable[InputRef] = (),
    parameters: dict[str, Any] | None = None,
    n_rows: int | None = None,
    root: Path | None = None,
) -> ProvenanceRecord:
    """Hash `artifact`, write its sidecar and return the record."""
    commit, dirty = git_state()
    record = ProvenanceRecord(
        artifact=_relative(artifact, root),
        sha256=sha256_file(artifact),
        n_rows=n_rows,
        created_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        tool_version=__version__,
        git_commit=commit,
        git_dirty=dirty,
        command=_command(),
        parameters=parameters or {},
        inputs=list(inputs),
    )
    sidecar_path(artifact).write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return record


def read_record(artifact: Path) -> ProvenanceRecord:
    return ProvenanceRecord.model_validate_json(sidecar_path(artifact).read_text(encoding="utf-8"))


def verify_artifact(artifact: Path) -> bool:
    """True if the file still has the checksum recorded in its sidecar."""
    return sha256_file(artifact) == read_record(artifact).sha256


def verify_tree(root: Path) -> list[tuple[Path, bool]]:
    """Check every artifact under `root` that has a sidecar. Returns (artifact, ok) pairs."""
    results = []
    for side in sorted(Path(root).rglob(f"*{SIDECAR_SUFFIX}")):
        artifact = side.with_name(side.name[: -len(SIDECAR_SUFFIX)])
        ok = artifact.exists() and verify_artifact(artifact)
        results.append((artifact, ok))
    return results


def input_ref(path: Path, root: Path | None = None, source_url: str | None = None) -> InputRef:
    """Reference to an input file, by the checksum recorded when it was built.

    Re-hashing multi-gigabyte inputs at every step would be slow, so the recorded checksum is
    used when a sidecar exists; `cycleledger verify` checks files against their records.
    """
    path = Path(path)
    digest = read_record(path).sha256 if sidecar_path(path).exists() else sha256_file(path)
    return InputRef(path=_relative(path, root), sha256=digest, source_url=source_url)
