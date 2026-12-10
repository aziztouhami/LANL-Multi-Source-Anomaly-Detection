"""Shared test settings: tests that need the built data/ folder skip cleanly when it is absent."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HAVE_DATA = (ROOT / "data" / "windows" / "index.parquet").exists()
requires_data = pytest.mark.skipif(not HAVE_DATA, reason="requires data/ (build it with scripts/run_pipeline.py)")
