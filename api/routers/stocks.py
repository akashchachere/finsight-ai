from datetime import date
from enum import Enum

from fastapi import APIRouter, Depends, HTTPException, Query

from ..deps import fetch_all, fetch_one, get_conn, require_symbol
from ..schemas import AnalyticsResponse, PricePoint, Quote, StockSummary

router = APIRouter(prefix="/stocks", tags=["stocks"])


class SortBy(str, Enum):  # values are real column names of mv_stock_summary (whitelist)
    ret_1w = "ret_1w"
    ret_1m = "ret_1m"
    ret_3m = "ret_3m"
    vol_30d = "vol_30d"
    ann_volatility = "ann_volatility"
    sharpe_rf0 = "sharpe_rf0"
    max_drawdown = "max_drawdown"
    last_close = "last_close"
    symbol = "symbol"


@router.get("", response_model=list[StockSummary])
def list_stocks(
    sector: str | None = Query(None, description="Exact sector name"),
    sort_by: SortBy = SortBy.ret_1m,
    desc: bool = True,
    limit: int = Query(50, ge=1, le=500),
    conn=Depends(get_conn),
):
    where = "WHERE sector = :sector" if sector else ""
    direction = "DESC" if desc else "ASC"
    sql = f"SELECT * FROM mv_stock_summary {where} ORDER BY {sort_by.value} {direction} NULLS LAST LIMIT :limit"
    return fetch_all(conn, sql, sector=sector, limit=limit) if sector else fetch_all(conn, sql, limit=limit)


@router.get("/{symbol}", response_model=StockSummary)
def get_stock(symbol: str, conn=Depends(get_conn)):
    symbol = require_symbol(conn, symbol)
    row = fetch_one(conn, "SELECT * FROM mv_stock_summary WHERE symbol = :s", s=symbol)
    if not row:
        raise HTTPException(404, f"No summary for '{symbol}' yet (run the ETL and `python -m etl.apply_sql`)")
    return row


@router.get("/{symbol}/prices", response_model=list[PricePoint])
def get_prices(
    symbol: str,
    start: date | None = None,
    end: date | None = None,
    limit: int = Query(500, ge=1, le=5000, description="Most recent N rows within the range"),
    conn=Depends(get_conn),
):
    symbol = require_symbol(conn, symbol)
    rows = fetch_all(conn, """
        SELECT trade_date, open, high, low, close, adj_close, volume, is_outlier
        FROM daily_prices
        WHERE symbol = :s
          AND (CAST(:start AS date) IS NULL OR trade_date >= :start)
          AND (CAST(:end   AS date) IS NULL OR trade_date <= :end)
        ORDER BY trade_date DESC LIMIT :limit
    """, s=symbol, start=start, end=end, limit=limit)
    return rows[::-1]  # ascending for charts


@router.get("/{symbol}/analytics", response_model=AnalyticsResponse)
def get_analytics(
    symbol: str,
    days: int = Query(250, ge=5, le=5000, description="Number of most recent trading days"),
    conn=Depends(get_conn),
):
    symbol = require_symbol(conn, symbol)
    series = fetch_all(conn, """
        SELECT trade_date, close, daily_return, ma_7, ma_30, ma_50, ma_200,
               vol_30d, drawdown, volume_ratio
        FROM v_price_metrics WHERE symbol = :s
        ORDER BY trade_date DESC LIMIT :days
    """, s=symbol, days=days)[::-1]
    summary = fetch_one(conn, "SELECT * FROM mv_stock_summary WHERE symbol = :s", s=symbol)
    return {"symbol": symbol, "summary": summary, "series": series}


@router.get("/{symbol}/quote", response_model=Quote)
def get_quote(symbol: str, conn=Depends(get_conn)):
    """Latest near-real-time (5m candle) quote with intraday VWAP."""
    symbol = require_symbol(conn, symbol)
    row = fetch_one(conn, """
        SELECT q.symbol, q.last_ts, q.last_price, q.last_volume, q.prev_close, q.change_pct,
               v.vwap, v.day_high, v.day_low
        FROM v_latest_quote q
        LEFT JOIN v_intraday_vwap v
          ON v.symbol = q.symbol
         AND v.session_date = (q.last_ts AT TIME ZONE 'Asia/Kolkata')::date
        WHERE q.symbol = :s
    """, s=symbol)
    if not row:
        raise HTTPException(404, f"No intraday data for '{symbol}' yet (run `python -m etl.run_etl --mode intraday`)")
    return row
