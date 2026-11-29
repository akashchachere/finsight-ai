import pandas as pd

from ml.anomaly import detect_anomalies
from ml.features import build_features
from ml.train import make_splits, train_symbol
from tests.conftest import make_prices


def test_splits_are_chronological_with_gap():
    for tr, te in make_splits(900, gap=5):
        assert tr.max() + 5 < te.min()
        assert tr.max() < te.min()


def test_train_pipeline_runs_and_reports_baselines(prices):
    res = train_symbol(build_features(prices))
    m = res["direction"]["metrics"]
    for k in ("accuracy", "baseline_majority_acc", "baseline_momentum_acc", "roc_auc", "backtest"):
        assert k in m
    assert 0 <= res["direction"]["prob_up"] <= 1
    assert res["volatility"]["pred"] > 0
    # OOF predictions strictly come after the first training window
    first_oof = pd.Timestamp(res["direction"]["oof"]["trade_date"].min())
    assert first_oof > pd.Timestamp(res["train_start"]) + pd.Timedelta(days=100)
    assert "rmse_improvement_pct" in res["return"]["metrics"]


def test_anomaly_detection_flags_injected_shock():
    df = make_prices(700, seed=3)
    i = 500
    for c in ("open", "high", "low", "close", "adj_close"):
        df.loc[i:, c] *= 0.82            # -18% crash...
    df.loc[i, "volume"] *= 8             # ...on 8x volume
    out = detect_anomalies(build_features(df), contamination=0.02)
    crash_date = df.loc[i, "trade_date"].date()
    row = out[out["trade_date"] == crash_date].iloc[0]
    assert bool(row["is_anomaly"])
