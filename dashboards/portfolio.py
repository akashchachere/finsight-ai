"""Portfolio analytics (pure pandas/numpy)."""
import numpy as np
import pandas as pd

TD = 252


def clean_holdings(df: pd.DataFrame) -> pd.DataFrame:
    h = df.copy()
    h["symbol"] = h["symbol"].astype(str).str.upper().str.strip()
    h["shares"] = pd.to_numeric(h["shares"], errors="coerce")
    h["avg_cost"] = pd.to_numeric(h["avg_cost"], errors="coerce")
    h = h[h["symbol"].ne("") & h["symbol"].ne("NAN") & (h["shares"] > 0) & (h["avg_cost"] > 0)]
    if h.empty:
        return h
    h["cost"] = h["shares"] * h["avg_cost"]
    g = h.groupby("symbol", as_index=False).agg(shares=("shares", "sum"), cost=("cost", "sum"))
    g["avg_cost"] = g["cost"] / g["shares"]
    return g[["symbol", "shares", "avg_cost"]]


def holdings_table(h: pd.DataFrame, last_prices: dict) -> pd.DataFrame:
    t = h.copy()
    t["last_price"] = t["symbol"].map(last_prices)
    t["value"] = t["shares"] * t["last_price"]
    t["cost"] = t["shares"] * t["avg_cost"]
    t["pnl"] = t["value"] - t["cost"]
    t["pnl_pct"] = t["pnl"] / t["cost"]
    t["weight"] = t["value"] / t["value"].sum()
    return t


def build_returns(price_frames: dict) -> pd.DataFrame:
    px = pd.concat({s: d.set_index("trade_date")["adj_close"] for s, d in price_frames.items()}, axis=1).dropna()
    return px.pct_change().dropna()


def portfolio_metrics(returns: pd.DataFrame, weights: pd.Series) -> dict:
    if len(returns) < 20:
        raise ValueError("Need at least 20 overlapping trading days")
    w = weights.reindex(returns.columns).fillna(0.0)
    w = w / w.sum()
    pr = returns @ w
    cum = (1 + pr).cumprod()
    vol = pr.std(ddof=1) * np.sqrt(TD)
    indiv = returns.std(ddof=1) * np.sqrt(TD)
    return {
        "series": pr,
        "cum": cum,
        "ann_return": pr.mean() * TD,
        "ann_vol": vol,
        "sharpe": (pr.mean() * TD) / vol if vol > 0 else None,
        "max_drawdown": (cum / cum.cummax() - 1).min(),
        "var_95_1d": -pr.quantile(0.05),
        "diversification_ratio": (w * indiv).sum() / vol if vol > 0 else None,
        "corr": returns.corr(),
        "weights": w,
    }
