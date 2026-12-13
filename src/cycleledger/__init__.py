"""cycleledger: provenance-tracked battery data and an honest audit of lifetime prediction."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("cycleledger")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
