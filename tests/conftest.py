import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tsbench.jena import DATE_TIME_KEY, FEATURE_KEYS  # noqa: E402


def synthetic_jena(n=6000, seed=0):
    """A Jena-shaped dataframe (same columns) with smooth random signals."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    data = {DATE_TIME_KEY: pd.date_range("2009-01-01 00:10", periods=n, freq="10min").strftime("%d.%m.%Y %H:%M:%S")}
    for i, key in enumerate(FEATURE_KEYS):
        data[key] = 10 * np.sin(2 * np.pi * t / 144 + i) + np.cumsum(rng.normal(0, 0.05, n)) + i
    return pd.DataFrame(data)


@pytest.fixture
def jena_df():
    return synthetic_jena()
