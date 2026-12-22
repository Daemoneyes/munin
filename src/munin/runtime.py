"""Production runtime factory for Munin."""

from __future__ import annotations

from pathlib import Path

from munin.contracts import MuninRuntimeProtocol
from munin.store import SqliteMuninRuntime


def create_runtime(data_dir: Path | None = None) -> MuninRuntimeProtocol:
    """Construct the active SQLite FTS5 Munin runtime."""
    return SqliteMuninRuntime(data_dir=data_dir)
