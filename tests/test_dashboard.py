from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashboards import charts
from dashboards import portfolio as pf
from tests.conftest import make_prices

APP = Path(__file__).resolve().parent.parent / "dashboards" / "streamlit_app.py"


# ---------------------------------------------------------------- portfolio
def _frames(n=300):
    return {s: make_prices(n, seed=i, symbol=s) for i, s in enumerate(["A", "B", "C"])}


def test_clean_holdings_merges_duplicates_and_drops_invalid():
    raw = pd.DataFrame({"symbol": ["a", "A", "B", None, "C"],
                        "shares": [10, 10, 5, 3, 0], "avg_cost": [100, 120, 50, 10, 10]})
    h = pf.clean_holdings(raw)
    assert set(h["symbol"]) == {"A", "B"}
    a = h[h["symbol"] == "A"].iloc[0]
    assert a["shares"] == 20 and np.isclose(a["avg_cost"], 110)


def test_holdings_weights_sum_to_one():
    h = pd.DataFrame({"symbol": ["A", "B"], "shares": [10, 20], "avg_cost": [100, 50]})
    t = pf.holdings_table(h, {"A": 110, "B": 40})
    assert np.isclose(t["weight"].sum(), 1.0)
    assert np.isclose(t.loc[0, "pnl"], 100) and np.isclose(t.loc[1, "pnl"], -200)


def test_portfolio_metrics_and_diversification():
    rets = pf.build_returns(_frames())
    m = pf.portfolio_metrics(rets, pd.Series({"A": 1, "B": 1, "C": 1}))
    assert np.isclose(m["weights"].sum(), 1.0)
    assert m["ann_vol"] > 0 and m["max_drawdown"] <= 0
    assert m["diversification_ratio"] > 1.0          # independent assets diversify
    assert m["corr"].shape == (3, 3)


def test_single_asset_portfolio_matches_asset_volatility():
    rets = pf.build_returns({"A": make_prices(300, seed=1, symbol="A")})
    m = pf.portfolio_metrics(rets, pd.Series({"A": 5}))
    assert np.isclose(m["ann_vol"], rets["A"].std(ddof=1) * np.sqrt(252))
    assert np.isclose(m["diversification_ratio"], 1.0)


def test_too_little_data_raises():
    rets = pf.build_returns({"A": make_prices(15, symbol="A")})
    with pytest.raises(ValueError):
        pf.portfolio_metrics(rets, pd.Series({"A": 1}))


# ------------------------------------------------------------------- charts
def test_price_chart_builds_with_anomaly_markers():
    p = make_prices(120)
    ana = pd.DataFrame({"trade_date": p["trade_date"], "ma_50": p["close"].rolling(50).mean(),
                        "ma_200": np.nan})
    an = pd.DataFrame({"trade_date": [p["trade_date"].iloc[60]], "reason": ["volume_spike"]})
    fig = charts.price_chart(p, ana, an, "t")
    names = [t.name for t in fig.data]
    assert "Price" in names and "MA 50" in names and "Anomaly" in names and "MA 200" not in names


def test_forecast_chart_variants():
    h = pd.DataFrame({"trade_date": pd.bdate_range("2023-01-01", periods=100),
                      "pred": np.random.default_rng(0).uniform(0, 1, 100),
                      "actual": np.random.default_rng(1).integers(0, 2, 100)})
    assert len(charts.forecast_chart(h, "xgb_direction").data) == 1
    assert len(charts.forecast_chart(h, "xgb_return").data) == 2


def test_gauge_and_heatmap():
    assert charts.prob_gauge(0.62).data[0].value == pytest.approx(62.0)
    corr = pd.DataFrame(np.eye(2), columns=["A", "B"], index=["A", "B"])
    assert charts.corr_heatmap(corr).data[0].zmin == -1


# --------------------------------------------------------------- app smoke
def test_app_shows_friendly_error_when_api_down(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from dashboards import api_client
    monkeypatch.setattr(api_client, "API_URL", "http://127.0.0.1:1")
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    assert any("Cannot reach the API" in e.value for e in at.error)
