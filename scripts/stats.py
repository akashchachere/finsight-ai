"""Print real numbers for your README / resume.   python -m scripts.stats"""
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from etl.db import engine

QUERIES = [
    ("Stocks tracked", "SELECT COUNT(*) FROM stocks"),
    ("Daily price rows", "SELECT COUNT(*) FROM daily_prices"),
    ("Daily range", "SELECT MIN(trade_date)::text || ' -> ' || MAX(trade_date)::text FROM daily_prices"),
    ("Intraday (5m) rows", "SELECT COUNT(*) FROM intraday_prices"),
    ("Rejected rows (validation)", "SELECT COUNT(*) FROM rejected_rows"),
    ("ETL runs (success/failed)", "SELECT COUNT(*) FILTER (WHERE status='success') || ' / ' || "
                                  "COUNT(*) FILTER (WHERE status='failed') FROM etl_logs"),
    ("SQL views", "SELECT COUNT(*) FROM information_schema.views WHERE table_schema='public' AND table_name LIKE 'v\\_%'"),
    ("Models trained", "SELECT COUNT(*) FROM model_runs"),
    ("Out-of-sample predictions", "SELECT COUNT(*) FROM oof_predictions"),
    ("Anomalies flagged", "SELECT COUNT(*) FROM anomalies"),
    ("Documents ingested", "SELECT COUNT(*) FROM documents"),
    ("Chunks embedded", "SELECT COUNT(*) FROM doc_chunks"),
]

if __name__ == "__main__":
    with engine.connect() as c:
        for label, sql in QUERIES:
            try:
                print(f"{label:<30} {c.execute(text(sql)).scalar()}")
            except SQLAlchemyError:
                c.rollback()
                print(f"{label:<30} n/a (table missing)")
