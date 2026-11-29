import numpy as np

from ml.features import FEATURES, TARGETS, build_features


def test_no_lookahead_in_features(prices):
    """Features at row t must not change when future rows are removed."""
    full = build_features(prices)
    for cut in (300, 500, 700):
        part = build_features(prices.iloc[:cut])
        a = full.loc[cut - 1, FEATURES].astype(float).values
        b = part.loc[cut - 1, FEATURES].astype(float).values
        assert np.allclose(a, b, equal_nan=True), f"leakage at row {cut - 1}"


def test_targets_are_forward_looking(prices):
    f = build_features(prices)
    t = 400
    expected = prices["adj_close"].iloc[t + 1] / prices["adj_close"].iloc[t] - 1
    assert np.isclose(f.loc[t, "target_ret"], expected)
    assert not set(TARGETS) & set(FEATURES)


def test_rsi_bounds(prices):
    r = build_features(prices)["rsi_14"].dropna()
    assert r.between(0, 100).all()
