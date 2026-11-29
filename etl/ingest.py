"""Extract: pull market data from Yahoo Finance via yfinance."""
import logging

import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)

RENAME = {
    "Open": "open", "High": "high", "Low": "low", "Close": "close",
    "Adj Close": "adj_close", "Volume": "volume",
}


def _normalize(df: pd.DataFrame, symbol: str, key: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.reset_index()
    df = df.rename(columns={df.columns[0]: key}).rename(columns=RENAME)
    if key == "trade_date":
        df[key] = pd.to_datetime(df[key]).dt.date
    else:
        df[key] = pd.to_datetime(df[key], utc=True)
    df.insert(0, "symbol", symbol)
    keep = ["symbol", key, "open", "high", "low", "close"]
    if key == "trade_date":
        keep.append("adj_close")
    keep.append("volume")
    return df[[c for c in keep if c in df.columns]]


def fetch_daily(symbol: str, period: str = "5y") -> pd.DataFrame:
    raw = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=False)
    return _normalize(raw, symbol, "trade_date")


def fetch_intraday(symbol: str, interval: str = "5m", period: str = "5d") -> pd.DataFrame:
    raw = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=False)
    return _normalize(raw, symbol, "ts")


def fetch_metadata(symbol: str) -> dict:
    meta = {"symbol": symbol, "name": symbol, "exchange": None, "sector": None, "currency": None}
    try:
        info = yf.Ticker(symbol).info
        meta.update(
            name=info.get("longName") or symbol,
            exchange=info.get("exchange"),
            sector=info.get("sector"),
            currency=info.get("currency"),
        )
    except Exception as exc:  # metadata is best-effort
        log.warning("metadata fetch failed for %s: %s", symbol, exc)
    return meta
