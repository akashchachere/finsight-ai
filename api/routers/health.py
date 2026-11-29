from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from etl.db import engine

from ..schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health():
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            daily = conn.execute(text("SELECT MAX(trade_date) FROM daily_prices")).scalar()
            intraday = conn.execute(text("SELECT MAX(ts) FROM intraday_prices")).scalar()
            etl = conn.execute(text("SELECT status, finished_at FROM etl_logs ORDER BY id DESC LIMIT 1")).first()
        return HealthResponse(status="ok", database=True, latest_daily_date=daily,
                              latest_intraday_ts=intraday,
                              last_etl_status=etl[0] if etl else None,
                              last_etl_at=etl[1] if etl else None)
    except Exception:
        return JSONResponse(status_code=503, content={"status": "unhealthy", "database": False})
