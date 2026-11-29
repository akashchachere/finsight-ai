from fastapi import HTTPException
from sqlalchemy import text

from etl.db import engine


def get_conn():
    with engine.connect() as conn:
        yield conn


def fetch_all(conn, sql: str, **params) -> list[dict]:
    return [dict(r) for r in conn.execute(text(sql), params).mappings().all()]


def fetch_one(conn, sql: str, **params) -> dict | None:
    row = conn.execute(text(sql), params).mappings().first()
    return dict(row) if row else None


def require_symbol(conn, symbol: str) -> str:
    """Normalise the symbol and 404 if we do not track it."""
    symbol = symbol.upper().strip()
    if not fetch_one(conn, "SELECT 1 AS ok FROM stocks WHERE symbol = :s", s=symbol):
        raise HTTPException(status_code=404, detail=f"Unknown symbol '{symbol}'")
    return symbol
