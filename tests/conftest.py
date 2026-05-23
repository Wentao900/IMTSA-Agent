"""Pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def project_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    from experiments.data.fixtures import write_fixture_parquets

    write_fixture_parquets(root)
    return root


@pytest.fixture
def synthetic_df():
    from experiments.data.fixtures import build_synthetic_panel

    return build_synthetic_panel()
