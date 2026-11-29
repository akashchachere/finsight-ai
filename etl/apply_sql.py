"""Apply SQL views and refresh the materialized summary.

    python -m etl.apply_sql            # create/replace views + refresh
    python -m etl.apply_sql --refresh  # only refresh mv_stock_summary
"""
import argparse
import logging
from pathlib import Path

from .db import engine

log = logging.getLogger("apply_sql")
VIEWS_SQL = Path(__file__).resolve().parent.parent / "sql" / "views.sql"


def apply_views():
    conn = engine.raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(VIEWS_SQL.read_text())
        conn.commit()
        log.info("views applied")
    finally:
        conn.close()


def refresh_summary():
    conn = engine.raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("REFRESH MATERIALIZED VIEW mv_stock_summary")
        conn.commit()
        log.info("mv_stock_summary refreshed")
    finally:
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    if not args.refresh:
        apply_views()
    refresh_summary()
