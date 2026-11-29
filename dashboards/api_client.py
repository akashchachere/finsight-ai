"""Thin client for the FinSight API (the dashboard never talks to the DB directly)."""
import os

import pandas as pd
import requests

API_URL = os.getenv("FINSIGHT_API_URL", "http://localhost:8000").rstrip("/")


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def _request(method: str, path: str, *, params=None, json=None, timeout=20):
    try:
        r = requests.request(method, f"{API_URL}{path}", params=params, json=json, timeout=timeout)
    except requests.RequestException as exc:
        raise ApiError(0, f"API not reachable at {API_URL} ({exc.__class__.__name__})") from exc
    if not r.ok:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise ApiError(r.status_code, str(detail))
    return r.json()


def _df(rows, date_cols=("trade_date", "as_of")) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in date_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def health() -> dict:
    return _request("GET", "/health")


def stocks(sector=None, sort_by="ret_1m", desc=True, limit=500) -> pd.DataFrame:
    return _df(_request("GET", "/stocks", params={"sector": sector, "sort_by": sort_by, "desc": desc, "limit": limit}))


def overview() -> dict:
    return _request("GET", "/market/overview")


def prices(symbol: str, limit=500) -> pd.DataFrame:
    return _df(_request("GET", f"/stocks/{symbol}/prices", params={"limit": limit}))


def analytics(symbol: str, days=250):
    body = _request("GET", f"/stocks/{symbol}/analytics", params={"days": days})
    return body["summary"], _df(body["series"])


def quote(symbol: str) -> dict:
    return _request("GET", f"/stocks/{symbol}/quote")


def predict(symbol: str) -> dict:
    return _request("GET", f"/predict/{symbol}")


def prediction_history(symbol: str, model="xgb_return", limit=500) -> pd.DataFrame:
    return _df(_request("GET", f"/predict/{symbol}/history", params={"model": model, "limit": limit}))


def anomalies(symbol=None, since=None, limit=100) -> pd.DataFrame:
    return _df(_request("GET", "/anomalies", params={"symbol": symbol, "since": since, "limit": limit}))


def ask(question: str, symbol=None) -> dict:
    return _request("POST", "/ask", json={"question": question, "symbol": symbol}, timeout=90)
