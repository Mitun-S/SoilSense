"""Shared fixtures: a small synthetic twin, cleaned once per test session."""
from __future__ import annotations

import pandas as pd
import pytest

from soilsense import clean, synthetic


@pytest.fixture(scope="session")
def twin():
    splits, truth, hidden = synthetic.generate(n_consumers=120, seed=7, return_consumers=True)
    return {"splits": splits, "truth": truth, "hidden": hidden}


@pytest.fixture(scope="session")
def cleaned(twin):
    return {s: clean.run(d, lag_days=0) for s, d in twin["splits"].items()}


@pytest.fixture(scope="session")
def all_rows(twin) -> pd.DataFrame:
    return pd.concat(twin["splits"].values(), ignore_index=True)
