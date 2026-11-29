"""Create everything in an empty database (idempotent).

    python -m etl.init_db
Order: base schema -> SQL views -> ML tables -> RAG (pgvector) tables.
(`docker compose up` already applies schema + views on first start.)
"""
import logging
from pathlib import Path

from . import apply_sql
from .db import engine

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"
log = logging.getLogger("init_db")


def _run_file(path: Path):
    conn = engine.raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(path.read_text())
        conn.commit()
    finally:
        conn.close()


def init_db():
    _run_file(SQL_DIR / "schema.sql")
    log.info("base schema ok")
    apply_sql.apply_views()
    from ml import store as ml_store  # imported lazily: keeps the API image free of ML deps
    ml_store.ensure_tables()
    log.info("ML tables ok")
    from rag import store as rag_store
    rag_store.ensure_tables()
    log.info("RAG tables ok")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    init_db()
    log.info("database ready")
