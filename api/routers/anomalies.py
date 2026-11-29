from datetime import date

from fastapi import APIRouter, Depends, Query

from ..deps import fetch_all, get_conn
from ..schemas import AnomalyOut

router = APIRouter(prefix="/anomalies", tags=["anomalies"])


@router.get("", response_model=list[AnomalyOut])
def list_anomalies(
    symbol: str | None = None,
    since: date | None = None,
    limit: int = Query(100, ge=1, le=1000),
    conn=Depends(get_conn),
):
    """Days flagged by the Isolation Forest, newest first."""
    return fetch_all(conn, """
        SELECT a.symbol, a.trade_date, a.anomaly_score, a.reason,
               r.close, r.daily_return, r.volume
        FROM anomalies a
        LEFT JOIN v_daily_returns r ON r.symbol = a.symbol AND r.trade_date = a.trade_date
        WHERE (CAST(:symbol AS text) IS NULL OR a.symbol = :symbol)
          AND (CAST(:since  AS date) IS NULL OR a.trade_date >= :since)
        ORDER BY a.trade_date DESC, a.anomaly_score DESC
        LIMIT :limit
    """, symbol=symbol.upper() if symbol else None, since=since, limit=limit)
