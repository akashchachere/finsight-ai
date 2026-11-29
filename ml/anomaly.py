"""Unsupervised anomaly detection with Isolation Forest (per symbol).

Fitted on the symbol's full history, so flagged days are 'unusual relative to that
stock's own behaviour' (descriptive/monitoring use, not a forecast)."""
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

ANOM_FEATURES = ["r1", "gap", "range_pct", "volume_ratio", "vol_ratio", "ret_5"]
REASONS = {
    "r1": ("large_up_move", "large_down_move"),
    "gap": ("gap_up", "gap_down"),
    "range_pct": ("wide_intraday_range", "wide_intraday_range"),
    "volume_ratio": ("volume_spike", "volume_drought"),
    "vol_ratio": ("volatility_jump", "volatility_drop"),
    "ret_5": ("sharp_5d_rally", "sharp_5d_selloff"),
}


def detect_anomalies(feats: pd.DataFrame, contamination: float = 0.02) -> pd.DataFrame:
    X = feats.dropna(subset=ANOM_FEATURES)
    Z = pd.DataFrame(RobustScaler().fit_transform(X[ANOM_FEATURES]), index=X.index, columns=ANOM_FEATURES)
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=42, n_jobs=2).fit(Z)
    score = -iso.score_samples(Z)           # higher = more anomalous
    flagged = iso.predict(Z) == -1

    top = Z.abs().idxmax(axis=1)
    reason = [REASONS[c][0 if Z.loc[i, c] >= 0 else 1] for i, c in top.items()]
    out = pd.DataFrame({
        "symbol": X["symbol"].values,
        "trade_date": X["trade_date"].dt.date.values,
        "anomaly_score": score,
        "is_anomaly": flagged,
        "reason": reason,
    })
    return out
