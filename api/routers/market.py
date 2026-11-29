from fastapi import APIRouter, Depends

from ..deps import fetch_all, fetch_one, get_conn
from ..schemas import MarketOverview

router = APIRouter(prefix="/market", tags=["market"])

COLS = "symbol, name, last_close, ret_1m, vol_30d"


@router.get("/overview", response_model=MarketOverview)
def overview(conn=Depends(get_conn)):
    agg = fetch_one(conn, """
        SELECT MAX(as_of) AS as_of, COUNT(*) AS n_stocks,
               AVG(ret_1m) AS avg_ret_1m, AVG(vol_30d) AS avg_vol_30d
        FROM mv_stock_summary
    """)
    def top(order: str):  # `order` comes from the three constants below, never from user input
        return fetch_all(
            conn, f"SELECT {COLS} FROM mv_stock_summary WHERE {order.split()[0]} IS NOT NULL ORDER BY {order} LIMIT 5")

    return {**agg,
            "top_gainers": top("ret_1m DESC"),
            "top_losers": top("ret_1m ASC"),
            "most_volatile": top("vol_30d DESC")}
