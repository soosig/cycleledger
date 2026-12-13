import functools
import http.server
import threading

import pytest
import yaml

from cycleledger.download import (
    ChecksumMismatchError,
    download_file,
    download_source,
    read_checksums,
)
from cycleledger.provenance import sha256_bytes


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):  # keep test output clean
        pass


@pytest.fixture()
def server(tmp_path, monkeypatch):
    # Make sure a proxy configured in the environment doesn't intercept local requests.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    site = tmp_path / "site"
    site.mkdir()
    payload = bytes(range(256)) * 8192  # 2 MiB
    (site / "file.mat").write_bytes(payload)
    handler = functools.partial(_QuietHandler, directory=str(site))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/file.mat", payload
    httpd.shutdown()


def test_download_and_checksum(server, tmp_path):
    url, payload = server
    dest = tmp_path / "out" / "file.mat"
    digest = download_file(url, dest, log=lambda _: None)
    assert digest == sha256_bytes(payload)
    assert dest.read_bytes() == payload


def test_mismatch_keeps_partial_file(server, tmp_path):
    url, _ = server
    dest = tmp_path / "out" / "file.mat"
    with pytest.raises(ChecksumMismatchError):
        download_file(url, dest, expected_sha256="0" * 64, log=lambda _: None)
    assert not dest.exists()
    assert (dest.parent / "file.mat.part").exists()


def test_restart_when_server_ignores_resume(server, tmp_path):
    url, payload = server
    dest = tmp_path / "out" / "file.mat"
    dest.parent.mkdir(parents=True)
    (dest.parent / "file.mat.part").write_bytes(b"garbage from an earlier attempt")
    digest = download_file(url, dest, log=lambda _: None)
    assert digest == sha256_bytes(payload)


def test_download_source_pins_then_verifies(server, tmp_path):
    url, payload = server
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        yaml.safe_dump({"demo": {"files": [{"name": "file.mat", "batch": "b1", "url": url}]}})
    )
    pins = tmp_path / "pins" / "demo.sha256"
    root = tmp_path / "data"
    download_source("demo", root, sources_path=sources, checksums_path=pins, log=lambda _: None)
    assert read_checksums(pins) == {"file.mat": sha256_bytes(payload)}
    # Second run verifies the existing file against the pin instead of downloading again.
    download_source("demo", root, sources_path=sources, checksums_path=pins, log=lambda _: None)
    (root / "raw" / "demo" / "file.mat").write_bytes(b"tampered")
    with pytest.raises(ChecksumMismatchError):
        download_source("demo", root, sources_path=sources, checksums_path=pins, log=lambda _: None)
