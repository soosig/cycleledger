"""Download raw files with resume support and SHA-256 verification.

The first verified download of each file pins its checksum in configs/checksums/<source>.sha256
(commit that file). Every later download, and every ingest, is checked against it, so a
corrupted or silently changed file is caught instead of flowing into results.
"""

from __future__ import annotations

import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from cycleledger import __version__
from cycleledger.paths import SOURCES_FILE, checksum_file, raw_dir
from cycleledger.provenance import InputRef, record_artifact, sha256_file

_CHUNK = 1 << 20


class ChecksumMismatchError(RuntimeError):
    """A file's SHA-256 differs from the pinned value."""


@dataclass(frozen=True)
class SourceFile:
    name: str
    url: str
    batch: str


def load_sources(path: Path = SOURCES_FILE) -> dict[str, dict]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def source_files(source: str, path: Path = SOURCES_FILE) -> list[SourceFile]:
    spec = load_sources(path)[source]
    return [SourceFile(f["name"], f["url"], f.get("batch", "all")) for f in spec.get("files", [])]


def manual_instructions(source: str, path: Path = SOURCES_FILE) -> str | None:
    """Instructions for sources that have to be downloaded by hand, else None."""
    return load_sources(path)[source].get("manual")


def read_checksums(path: Path) -> dict[str, str]:
    """Parse a `sha256sum`-style file: '<hex>  <filename>' per line."""
    if not path.exists():
        return {}
    pinned = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            digest, name = line.split(maxsplit=1)
            pinned[name.strip().lstrip("*")] = digest.lower()
    return pinned


def write_checksums(path: Path, pinned: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{digest}  {name}" for name, digest in sorted(pinned.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _report(done: int, total: int | None, name: str, log: Callable[[str], None]) -> None:
    if total:
        log(f"  {name}: {done / 2**20:,.0f} / {total / 2**20:,.0f} MiB ({100 * done / total:.0f}%)")
    else:
        log(f"  {name}: {done / 2**20:,.0f} MiB")


def download_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    log: Callable[[str], None] = print,
    timeout: float = 60.0,
) -> str:
    """Stream `url` to `dest`, resuming a partial `.part` file when the server allows it.

    Returns the SHA-256 of the finished file. Raises ChecksumMismatchError (leaving the
    download as `<dest>.part`) if it differs from `expected_sha256`.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    start = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": f"cycleledger/{__version__}"}
    if start:
        headers["Range"] = f"bytes={start}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        resumed = start > 0 and getattr(response, "status", 200) == 206
        if start and not resumed:
            log(f"  {dest.name}: server ignored the resume request; starting over")
            start = 0
        length = response.headers.get("Content-Length")
        total = int(length) + start if length else None
        done, next_report = start, 0.0
        with open(part, "ab" if resumed else "wb") as fh:
            while block := response.read(_CHUNK):
                fh.write(block)
                done += len(block)
                if total and done / total >= next_report:
                    _report(done, total, dest.name, log)
                    next_report += 0.1
    digest = sha256_file(part)
    if expected_sha256 and digest != expected_sha256:
        raise ChecksumMismatchError(
            f"{dest.name}: SHA-256 {digest} does not match the pinned {expected_sha256}. "
            f"The download was kept as {part.name}; delete it and try again."
        )
    part.replace(dest)
    return digest


def download_source(
    source: str,
    root: Path,
    *,
    batches: list[str] | None = None,
    sources_path: Path = SOURCES_FILE,
    checksums_path: Path | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, str]:
    """Download every file of `source` (or only `batches`), verify, pin and record provenance."""
    checksums_path = checksums_path or checksum_file(source)
    pinned = read_checksums(checksums_path)
    target_dir = raw_dir(source, root)
    results: dict[str, str] = {}
    for item in source_files(source, sources_path):
        if batches and item.batch not in batches:
            continue
        dest = target_dir / item.name
        expected = pinned.get(item.name)
        if dest.exists():
            log(f"{item.name}: already present, verifying checksum")
            digest = sha256_file(dest)
            if expected and digest != expected:
                raise ChecksumMismatchError(
                    f"{item.name}: on-disk SHA-256 {digest} does not match pinned {expected}"
                )
        else:
            log(f"{item.name}: downloading from {item.url}")
            digest = download_file(item.url, dest, expected_sha256=expected, log=log)
        if not expected:
            pinned[item.name] = digest
            write_checksums(checksums_path, pinned)
            log(f"{item.name}: pinned SHA-256 {digest[:12]}... in {checksums_path.name}")
        record_artifact(
            dest,
            inputs=[InputRef(path=item.url, sha256=digest, source_url=item.url)],
            parameters={"source": source, "batch": item.batch},
            root=root,
        )
        results[item.name] = digest
    return results
