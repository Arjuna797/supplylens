import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def model(tmp_path_factory):
    """Small deterministic dataset generated into a temp folder."""
    from src.data.generator import generate, save
    from src.data.loader import build_model, read_tables
    d = tmp_path_factory.mktemp("raw")
    save(generate("2026-06-30", seed=7), d)
    return build_model(read_tables(d))
