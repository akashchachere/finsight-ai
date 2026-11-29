import numpy as np
import pandas as pd
import pytest


def make_prices(n=900, seed=0, symbol="TEST.NS"):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.012, n)
    close = 100 * np.cumprod(1 + ret)
    spread = np.abs(rng.normal(0.006, 0.002, n))
    return pd.DataFrame({
        "symbol": symbol,
        "trade_date": pd.bdate_range("2020-01-01", periods=n),
        "open": close * (1 + rng.normal(0, 0.003, n)),
        "high": close * (1 + spread), "low": close * (1 - spread),
        "close": close, "adj_close": close,
        "volume": rng.integers(800_000, 1_200_000, n).astype(float),
    })


@pytest.fixture
def prices():
    return make_prices()
