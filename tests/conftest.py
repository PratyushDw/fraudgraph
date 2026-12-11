import os
import shutil
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DEMO_DIR = os.path.join(REPO, "data", "demo_sample")


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch):
    """Every test runs as a fresh, credential-free machine: no GCP or Gemini settings."""
    for key in list(os.environ):
        if key.startswith(("FRAUDGRAPH_", "GOOGLE_")) or key in ("GEMINI_API_KEY",):
            monkeypatch.delenv(key, raising=False)
    from app.storage import reset_backend
    reset_backend()
    yield
    reset_backend()


@pytest.fixture
def demo_copy(tmp_path, monkeypatch):
    """A writable copy of the Demo Sample's pipeline tables, selected as the DuckDB data
    dir. Its case_files / analyst_decisions start empty (the committed live-run rows are
    tested in test_committed_outputs.py)."""
    target = tmp_path / "demo_sample"
    shutil.copytree(DEMO_DIR, target, ignore=shutil.ignore_patterns(
        "case_files.parquet", "analyst_decisions.parquet", "live_run"))
    monkeypatch.setenv("FRAUDGRAPH_DATA_DIR", str(target))
    return target
