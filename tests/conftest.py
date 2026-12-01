"""Shared fixtures."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pytest  # noqa: E402

from e2e_phy.models.runtime import AutoencoderRuntime  # noqa: E402
from helpers import build_antipodal_runtime  # noqa: E402


@pytest.fixture(scope="session")
def antipodal_runtime() -> AutoencoderRuntime:
    return build_antipodal_runtime()


@pytest.fixture()
def bundle_dir(tmp_path, antipodal_runtime) -> Path:
    return antipodal_runtime.save(tmp_path / "bundle")
