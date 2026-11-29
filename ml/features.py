"""Feature engineering. Every feature at row t uses data up to and including t only.
Targets look forward (shift(-k)) and are NEVER used as features."""
import numpy as np
import pandas as pd

FEATURES = [
    "r1", "ret_2", "ret_5", "ret_10", "ret_21",
    "r1_lag1", "r1_lag2", "r1_lag3", "r1_lag4", "r1_lag5",
    "sma10_ratio", "sma20_ratio", "sma50_ratio",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "vol_5", "vol_10", "vol_20", "vol_ratio",
    "volume_ratio", "range_pct", "close_pos", "bb_pct", "gap", "dow",
]
TARGETS = ["target_ret", "target_up", "target_vol"]
VOL_HORIZON = 5


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up, down = delta.clip(lower=0), -delta.clip(upper=0)
    avg_up = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_down = down.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    out = 100 - 100 / (1 + avg_up / avg_down.replace(0, np.nan))
    return out.where(avg_down != 0, 100.0)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: trade_date, open, high, low, close, adj_close, volume (one symbol)."""
    d = df.sort_values("trade_date").reset_index(drop=True).copy()
    c = d["adj_close"].astype(float)
    adj_factor = c / d["close"].astype(float)
    open_adj = d["open"].astype(float) * adj_factor

    f = pd.DataFrame({"trade_date": pd.to_datetime(d["trade_date"]), "adj_close": c})
    f["r1"] = c.pct_change()
    for k in (2, 5, 10, 21):
        f[f"ret_{k}"] = c.pct_change(k)
    for lag in range(1, 6):
        f[f"r1_lag{lag}"] = f["r1"].shift(lag)

    for w in (10, 20, 50):
        f[f"sma{w}_ratio"] = c / c.rolling(w).mean() - 1

    f["rsi_14"] = rsi(c, 14)
    macd_line = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd"] = macd_line / c
    f["macd_signal"] = f["macd"].ewm(span=9, adjust=False).mean()
    f["macd_hist"] = f["macd"] - f["macd_signal"]

    for w in (5, 10, 20):
        f[f"vol_{w}"] = f["r1"].rolling(w).std()
    f["vol_ratio"] = f["vol_5"] / f["vol_20"].replace(0, np.nan)

    vol = d["volume"].astype(float).replace(0, np.nan)
    f["volume_ratio"] = np.log(vol / vol.rolling(20).mean())

    hi, lo, cl = d["high"].astype(float), d["low"].astype(float), d["close"].astype(float)
    f["range_pct"] = (hi - lo) / cl
    f["close_pos"] = (cl - lo) / (hi - lo).replace(0, np.nan)
    f["bb_pct"] = (c - c.rolling(20).mean()) / (2 * c.rolling(20).std())
    f["gap"] = open_adj / c.shift(1) - 1
    f["dow"] = f["trade_date"].dt.weekday

    # ---- targets (look-ahead on purpose; never used as inputs) ----
    f["target_ret"] = c.shift(-1) / c - 1
    f["target_up"] = (f["target_ret"] > 0).astype(float).where(f["target_ret"].notna())
    f["target_vol"] = f["r1"].rolling(VOL_HORIZON).std().shift(-VOL_HORIZON) * np.sqrt(252)

    f = f.replace([np.inf, -np.inf], np.nan)
    f.insert(0, "symbol", d["symbol"].iloc[0] if "symbol" in d.columns else None)
    return f
