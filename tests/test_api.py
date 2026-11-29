"""API tests.
* DB-free tests always run.
* Integration tests need a populated DB (run ETL + apply_sql + ml.run_ml); otherwise they are skipped.
"""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from api.main import app
from api.routers import health as health_router
from etl.db import engine

client = TestClient(app)


# ---------------------------------------------------------------- DB-free
def test_ask_returns_answer_and_sources(monkeypatch):
    from api.routers import ask as ask_router
    monkeypatch.setattr(ask_router, "answer_question", lambda q, s=None: {
        "answer": "Margin was 21.4% [D1].", "sources": ["D1: Demo call, p.1"],
        "used_structured_data": False, "documents_used": 1})
    r = client.post("/ask", json={"question": "What was the margin?", "symbol": "DEMO.NS"})
    assert r.status_code == 200 and r.json()["sources"] == ["D1: Demo call, p.1"]


def test_ask_maps_provider_failure_to_503(monkeypatch):
    from api.routers import ask as ask_router
    from rag.providers import RagError

    def boom(q, s=None):
        raise RagError("Cannot reach Ollama")
    monkeypatch.setattr(ask_router, "answer_question", boom)
    r = client.post("/ask", json={"question": "anything here"})
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]


def test_ask_validates_input():
    assert client.post("/ask", json={"question": "x"}).status_code == 422


def test_health_reports_unhealthy_when_db_down(monkeypatch):
    bad = create_engine("postgresql+psycopg2://u:p@127.0.0.1:1/none", connect_args={"connect_timeout": 1})
    monkeypatch.setattr(health_router, "engine", bad)
    r = client.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "unhealthy"


# ------------------------------------------------------------ integration
def _db_ready():
    try:
        with engine.connect() as c:
            return (c.execute(text("SELECT COUNT(*) FROM mv_stock_summary")).scalar() > 0
                    and c.execute(text("SELECT COUNT(*) FROM predictions")).scalar() > 0)
    except Exception:
        return False


needs_db = pytest.mark.skipif(not _db_ready(), reason="populated DB not available")


@pytest.fixture
def symbol():
    with engine.connect() as c:
        return c.execute(text("SELECT symbol FROM mv_stock_summary ORDER BY symbol LIMIT 1")).scalar()


@needs_db
def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["database"] is True


@needs_db
def test_list_stocks_sorted_desc():
    r = client.get("/stocks", params={"sort_by": "ret_1m", "desc": True})
    vals = [s["ret_1m"] for s in r.json() if s["ret_1m"] is not None]
    assert r.status_code == 200 and vals == sorted(vals, reverse=True)


@needs_db
def test_invalid_sort_is_rejected():
    assert client.get("/stocks", params={"sort_by": "id; DROP TABLE stocks"}).status_code == 422


@needs_db
def test_unknown_symbol_404():
    assert client.get("/stocks/NOPE.XX").status_code == 404
    assert client.get("/predict/NOPE.XX").status_code == 404


@needs_db
def test_symbol_is_case_insensitive(symbol):
    assert client.get(f"/stocks/{symbol.lower()}").json()["symbol"] == symbol


@needs_db
def test_prices_limit_and_order(symbol):
    rows = client.get(f"/stocks/{symbol}/prices", params={"limit": 20}).json()
    dates = [r["trade_date"] for r in rows]
    assert len(rows) == 20 and dates == sorted(dates)


@needs_db
def test_analytics_has_indicators(symbol):
    body = client.get(f"/stocks/{symbol}/analytics", params={"days": 60}).json()
    assert len(body["series"]) == 60 and body["summary"]["symbol"] == symbol
    assert any(p["ma_50"] is not None for p in body["series"])


@needs_db
def test_predict_includes_baselines(symbol):
    body = client.get(f"/predict/{symbol}").json()
    assert 0 <= body["direction"]["prob_up"] <= 1
    assert body["direction"]["baseline_majority_acc"] is not None
    assert body["volatility"]["predicted_vol_5d_annualised"] > 0
    assert "Not investment advice" in body["disclaimer"]


@needs_db
def test_prediction_history(symbol):
    rows = client.get(f"/predict/{symbol}/history", params={"model": "xgb_return", "limit": 30}).json()
    assert 0 < len(rows) <= 30 and {"pred", "actual"} <= set(rows[0])


@needs_db
def test_anomalies_filter(symbol):
    rows = client.get("/anomalies", params={"symbol": symbol, "limit": 5}).json()
    assert len(rows) <= 5 and all(r["symbol"] == symbol for r in rows)


@needs_db
def test_market_overview():
    body = client.get("/market/overview").json()
    assert body["n_stocks"] >= 1 and len(body["top_gainers"]) >= 1
