"""Shared pytest fixtures for Munin verifiers."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from munin.contracts import MuninRuntimeProtocol
from munin.runtime import create_runtime


@pytest.fixture
def runtime(tmp_path: Path) -> Iterator[MuninRuntimeProtocol]:
    """Return the active production runtime via factory with deterministic cleanup."""
    rt = create_runtime(tmp_path)
    try:
        yield rt
    finally:
        rt.close()
