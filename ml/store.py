"""DB I/O for the ML layer."""
import json
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from etl.db import engine

ML_SCHEMA = Path(__file__).resolve().parent.parent / "sql" / "ml_schema.sql"
NUM = ["open", "high", "low", "close", "adj_close", "volume"]


def ensure_tables():
    conn = engine.raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(ML_SCHEMA.read_text())
        conn.commit()
    finally:
        conn.close()


def list_symbols():
    q = "SELECT symbol FROM daily_prices GROUP BY symbol HAVING COUNT(*) > 0 ORDER BY symbol"
    return pd.read_sql(q, engine)["symbol"].tolist()


def load_prices(symbol: str) -> pd.DataFrame:
    q = text("SELECT symbol, trade_date, open, high, low, close, adj_close, volume "
             "FROM daily_prices WHERE symbol = :s ORDER BY trade_date")
    df = pd.read_sql(q, engine, params={"s": symbol})
    for c in NUM:
        df[c] = pd.to_numeric(df[c]).astype(float)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


def save_run(symbol, model_name, train_start, train_end, n, metrics, params) -> int:
    q = text("""INSERT INTO model_runs (symbol, model_name, train_start, train_end, n_samples, metrics, params)
                VALUES (:symbol, :model_name, :ts, :te, :n, CAST(:metrics AS JSONB), CAST(:params AS JSONB))
                RETURNING id""")
    with engine.begin() as conn:
        return conn.execute(q, dict(symbol=symbol, model_name=model_name, ts=train_start, te=train_end,
                                    n=n, metrics=json.dumps(metrics, default=str),
                                    params=json.dumps(params, default=str))).scalar()


def save_prediction(symbol, as_of, model_name, horizon, value, prob_up, run_id):
    q = text("""INSERT INTO predictions (symbol, as_of_date, model_name, horizon_days, pred_value, pred_prob_up, run_id)
                VALUES (:symbol, :as_of, :m, :h, :v, :p, :run)
                ON CONFLICT (symbol, as_of_date, model_name) DO UPDATE SET
                    pred_value = EXCLUDED.pred_value, pred_prob_up = EXCLUDED.pred_prob_up,
                    run_id = EXCLUDED.run_id, created_at = now()""")
    with engine.begin() as conn:
        conn.execute(q, dict(symbol=symbol, as_of=as_of, m=model_name, h=horizon, v=value, p=prob_up, run=run_id))


def save_oof(symbol: str, model_name: str, oof: pd.DataFrame):
    rows = [dict(s=symbol, d=pd.Timestamp(r.trade_date).date(), m=model_name, p=float(r.pred), a=float(r.actual))
            for r in oof.itertuples()]
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM oof_predictions WHERE symbol=:s AND model_name=:m"), dict(s=symbol, m=model_name))
        conn.execute(text("INSERT INTO oof_predictions (symbol, trade_date, model_name, pred, actual) "
                          "VALUES (:s, :d, :m, :p, :a) ON CONFLICT DO NOTHING"), rows)


def save_anomalies(symbol: str, anomalies: pd.DataFrame):
    flagged = anomalies[anomalies["is_anomaly"]]
    rows = [dict(s=symbol, d=r.trade_date, sc=float(r.anomaly_score), r=r.reason) for r in flagged.itertuples()]
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM anomalies WHERE symbol=:s"), dict(s=symbol))
        if rows:
            conn.execute(text("INSERT INTO anomalies (symbol, trade_date, anomaly_score, reason) "
                              "VALUES (:s, :d, :sc, :r)"), rows)
    return len(rows)
