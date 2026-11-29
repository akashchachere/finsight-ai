"""Load: idempotent upserts into PostgreSQL."""
import json

import pandas as pd
from sqlalchemy import text

from .db import engine


def _records(df: pd.DataFrame):
    return df.astype(object).where(df.notna(), None).to_dict("records")


def upsert_stock(meta: dict):
    sql = text("""
        INSERT INTO stocks (symbol, name, exchange, sector, currency)
        VALUES (:symbol, :name, :exchange, :sector, :currency)
        ON CONFLICT (symbol) DO UPDATE SET
            name = EXCLUDED.name, exchange = EXCLUDED.exchange,
            sector = EXCLUDED.sector, currency = EXCLUDED.currency
    """)
    with engine.begin() as conn:
        conn.execute(sql, meta)


def ensure_stock(symbol: str):
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO stocks (symbol, name) VALUES (:s, :s) ON CONFLICT DO NOTHING"),
                     {"s": symbol})


def upsert_daily(df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    sql = text("""
        INSERT INTO daily_prices
            (symbol, trade_date, open, high, low, close, adj_close, volume, is_outlier)
        VALUES (:symbol, :trade_date, :open, :high, :low, :close, :adj_close, :volume, :is_outlier)
        ON CONFLICT (symbol, trade_date) DO UPDATE SET
            open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
            close = EXCLUDED.close, adj_close = EXCLUDED.adj_close,
            volume = EXCLUDED.volume, is_outlier = EXCLUDED.is_outlier, loaded_at = now()
    """)
    with engine.begin() as conn:
        conn.execute(sql, _records(df))
    return len(df)


def upsert_intraday(df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    sql = text("""
        INSERT INTO intraday_prices (symbol, ts, open, high, low, close, volume)
        VALUES (:symbol, :ts, :open, :high, :low, :close, :volume)
        ON CONFLICT (symbol, ts) DO UPDATE SET
            open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
            close = EXCLUDED.close, volume = EXCLUDED.volume, loaded_at = now()
    """)
    with engine.begin() as conn:
        conn.execute(sql, _records(df))
    return len(df)


def save_rejected(rejected: pd.DataFrame, source: str, key: str):
    if rejected is None or rejected.empty:
        return
    rows = [
        {
            "symbol": r["symbol"], "source": source, "row_key": str(r[key]),
            "reason": r["reason"],
            "raw": json.dumps({k: (None if pd.isna(v) else str(v)) for k, v in r.items()}),
        }
        for r in rejected.to_dict("records")
    ]
    sql = text("""
        INSERT INTO rejected_rows (symbol, source, row_key, reason, raw)
        VALUES (:symbol, :source, :row_key, :reason, CAST(:raw AS JSONB))
    """)
    with engine.begin() as conn:
        conn.execute(sql, rows)


def log_run(mode, symbol, started_at, fetched, loaded, rejected, status, message=None):
    sql = text("""
        INSERT INTO etl_logs (mode, symbol, started_at, rows_fetched, rows_loaded,
                              rows_rejected, status, message)
        VALUES (:mode, :symbol, :started_at, :fetched, :loaded, :rejected, :status, :message)
    """)
    with engine.begin() as conn:
        conn.execute(sql, dict(mode=mode, symbol=symbol, started_at=started_at,
                               fetched=fetched, loaded=loaded, rejected=rejected,
                               status=status, message=message))
