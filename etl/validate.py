"""Validate & transform: null / duplicate / negative / logic checks + outlier flags."""
import pandas as pd


def validate(df: pd.DataFrame, key: str, outlier_threshold: float = 0.20):
    """Returns (clean_df, rejected_df). rejected_df has a `reason` column."""
    if df is None or df.empty:
        return pd.DataFrame(), pd.DataFrame()

    df = df.copy()
    price_cols = [c for c in ["open", "high", "low", "close"] if c in df.columns]
    for c in price_cols + ["volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    checks = {
        "null_price": df[price_cols].isna().any(axis=1),
        "null_volume": df["volume"].isna(),
        "non_positive_price": (df[price_cols] <= 0).any(axis=1),
        "negative_volume": df["volume"] < 0,
        "high_lt_low": df["high"] < df["low"],
        # keep the last occurrence, reject earlier duplicates
        "duplicate": df.duplicated(subset=["symbol", key], keep="last"),
    }
    reason = pd.Series("", index=df.index)
    for name, mask in checks.items():
        mask = mask.fillna(False)
        reason = reason.where(~mask, reason + (reason.where(reason == "", ",") + name))

    bad = reason != ""
    rejected = df[bad].copy()
    rejected["reason"] = reason[bad]
    clean = df[~bad].sort_values(["symbol", key]).reset_index(drop=True)

    if key == "trade_date" and not clean.empty:
        ret = clean.groupby("symbol")["close"].pct_change()
        clean["is_outlier"] = (ret.abs() > outlier_threshold).fillna(False)

    clean["volume"] = clean["volume"].astype("int64")
    return clean, rejected
