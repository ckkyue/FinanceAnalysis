# tests/conftest.py — Shared fixtures
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

@pytest.fixture
def sample_price_df():
    """A 252-day fake price DataFrame for indicator testing."""
    idx = pd.date_range("2025-01-01", periods=252, freq="B")
    rng = pd.DataFrame({
        "Open":  100 + np.arange(252) * 0.1,
        "High":  100 + np.arange(252) * 0.2 + 2,
        "Low":   100 + np.arange(252) * 0.2 - 2,
        "Close": 100 + np.arange(252) * 0.1,
        "Volume": 1000000,
    }, index=idx)
    rng["Close"] = rng["Close"].astype(float)
    return rng