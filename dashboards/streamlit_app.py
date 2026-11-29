"""FinSight AI dashboard.   Run: streamlit run dashboards/streamlit_app.py   (API must be running)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import streamlit as st

from dashboards import api_client as api
from dashboards import charts
from dashboards import portfolio as pf

st.set_page_config(page_title="FinSight AI", page_icon="📈", layout="wide")

TTL = 60


# ----------------------------------------------------------------- helpers
def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def pct(x, d=1, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x * 100:+.{d}f}%" if sign else f"{x * 100:.{d}f}%"


def num(x, d=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}"


@st.cache_data(ttl=TTL, show_spinner=False)
def c_stocks():
    return api.stocks(limit=500)


@st.cache_data(ttl=TTL, show_spinner=False)
def c_overview():
    return api.overview()


@st.cache_data(ttl=TTL, show_spinner=False)
def c_prices(symbol, limit):
    return api.prices(symbol, limit)


@st.cache_data(ttl=TTL, show_spinner=False)
def c_analytics(symbol, days):
    return api.analytics(symbol, days)


@st.cache_data(ttl=TTL, show_spinner=False)
def c_anomalies(symbol, limit):
    return api.anomalies(symbol=symbol, limit=limit)


@st.cache_data(ttl=TTL, show_spinner=False)
def c_predict(symbol):
    return api.predict(symbol)


@st.cache_data(ttl=TTL, show_spinner=False)
def c_pred_hist(symbol, model):
    return api.prediction_history(symbol, model, 600)


# ------------------------------------------------------------------ pages
def page_overview():
    st.header("Market overview")
    ov, df = c_overview(), c_stocks()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Stocks tracked", ov["n_stocks"])
    k2.metric("Avg 1M return", pct(ov["avg_ret_1m"]))
    k3.metric("Avg 30d volatility", pct(ov["avg_vol_30d"], sign=False))
    k4.metric("Data as of", str(ov["as_of"] or "—"))

    def mover(items):
        d = pd.DataFrame(items)
        if d.empty:
            return d
        return pd.DataFrame({"Symbol": d["symbol"], "Close": d["last_close"],
                             "1M %": d["ret_1m"] * 100, "Vol 30d %": d["vol_30d"] * 100})

    cfg = {"Close": st.column_config.NumberColumn(format="%.2f"),
           "1M %": st.column_config.NumberColumn(format="%.1f"),
           "Vol 30d %": st.column_config.NumberColumn(format="%.1f")}
    c1, c2, c3 = st.columns(3)
    for col, title, key in ((c1, "🟢 Top gainers (1M)", "top_gainers"),
                            (c2, "🔴 Top losers (1M)", "top_losers"),
                            (c3, "🌊 Most volatile", "most_volatile")):
        with col:
            st.subheader(title)
            show_df(mover(ov[key]), column_config=cfg)

    left, right = st.columns(2)
    with left:
        show(charts.risk_return_scatter(df))
    with right:
        show(charts.returns_bar(df))

    st.subheader("Screener")
    f1, f2 = st.columns(2)
    sectors = sorted(df["sector"].dropna().unique()) if "sector" in df else []
    chosen = f1.multiselect("Sector", sectors)
    sort_col = f2.selectbox("Sort by", ["ret_1m", "ret_3m", "ret_1w", "vol_30d", "sharpe_rf0", "max_drawdown"])
    d = df[df["sector"].isin(chosen)] if chosen else df
    d = d.sort_values(sort_col, ascending=False, na_position="last")
    out = d[["symbol", "name", "sector", "last_close", "ret_1w", "ret_1m", "ret_3m",
             "vol_30d", "sharpe_rf0", "max_drawdown", "current_drawdown"]].copy()
    for c in ("ret_1w", "ret_1m", "ret_3m", "vol_30d", "max_drawdown", "current_drawdown"):
        out[c] = out[c] * 100
    pcfg = {c: st.column_config.NumberColumn(c.replace("_", " ") + " %", format="%.1f")
            for c in ("ret_1w", "ret_1m", "ret_3m", "vol_30d", "max_drawdown", "current_drawdown")}
    pcfg["sharpe_rf0"] = st.column_config.NumberColumn("sharpe (rf=0)", format="%.2f")
    show_df(out, column_config=pcfg)

    st.subheader("Latest anomalies")
    an = c_anomalies(None, 15)
    if an.empty:
        st.caption("No anomalies stored yet. Run `python -m ml.run_ml`.")
    else:
        show_df(an[["trade_date", "symbol", "reason", "anomaly_score", "daily_return", "volume"]]
                .assign(trade_date=lambda x: x["trade_date"].dt.date,
                        daily_return=lambda x: x["daily_return"] * 100),
                column_config={"daily_return": st.column_config.NumberColumn("return %", format="%.2f"),
                               "anomaly_score": st.column_config.NumberColumn(format="%.3f")})


def page_stock():
    st.header("Stock explorer")
    df = c_stocks()
    c1, c2 = st.columns([2, 3])
    sym = c1.selectbox("Stock", df["symbol"].tolist())
    days = c2.slider("Trading days", 60, 1000, 250, step=10)

    summary, ana = c_analytics(sym, days)
    prices = c_prices(sym, days)
    an = c_anomalies(sym, 300)
    if not an.empty and not prices.empty:
        an = an[an["trade_date"] >= prices["trade_date"].min()]

    st.subheader(f"{summary['name'] or sym}  ·  {sym}")
    k = st.columns(6)
    k[0].metric("Last close", num(summary["last_close"]), pct(summary["daily_return"], 2))
    k[1].metric("1M return", pct(summary["ret_1m"]))
    k[2].metric("3M return", pct(summary["ret_3m"]))
    k[3].metric("30d volatility", pct(summary["vol_30d"], sign=False))
    k[4].metric("Max drawdown", pct(summary["max_drawdown"], sign=False))
    k[5].metric("Sharpe (rf=0)", num(summary["sharpe_rf0"]))

    with st.expander("Live quote (5-minute candles)"):
        try:
            q = api.quote(sym)
            a, b, c = st.columns(3)
            a.metric("Last price", num(q["last_price"]), pct(q["change_pct"], 2))
            b.metric("VWAP", num(q["vwap"]))
            c.metric("Day range", f"{num(q['day_low'])} – {num(q['day_high'])}")
            st.caption(f"Last candle: {q['last_ts']}")
        except api.ApiError as e:
            st.info(e.detail)

    t1, t2, t3 = st.tabs(["Price & signals", "Volatility & drawdown", "Data"])
    with t1:
        show(charts.price_chart(prices, ana, an, f"{sym}: price, MA50/200, anomalies"))
        if not an.empty:
            st.caption("Purple markers = days flagged by the Isolation Forest (hover for the reason).")
    with t2:
        show(charts.volatility_chart(ana))
    with t3:
        show_df(prices.sort_values("trade_date", ascending=False).assign(
            trade_date=lambda x: x["trade_date"].dt.date))
        st.download_button("Download CSV", prices.to_csv(index=False), file_name=f"{sym}_prices.csv")


def page_forecast():
    st.header("Forecasts")
    st.caption("Walk-forward, out-of-sample results. Always compare with the naive baselines.")
    sym = st.selectbox("Stock", c_stocks()["symbol"].tolist())
    try:
        p = c_predict(sym)
    except api.ApiError as e:
        st.info(e.detail)
        return

    st.caption(f"Forecast as of {p['as_of_date']}")
    d, r, v = p.get("direction"), p.get("next_day_return"), p.get("volatility")
    g, mid, right = st.columns([1.1, 1, 1])
    with g:
        if d:
            show(charts.prob_gauge(d["prob_up"]))
    with mid:
        st.subheader("Direction")
        if d:
            st.metric("Signal", d["signal"].upper())
            acc, base = d["model_accuracy"], max(d["baseline_majority_acc"] or 0, d["baseline_momentum_acc"] or 0)
            if acc is not None and acc > base + 0.02:
                st.success(f"Out-of-sample accuracy {acc:.1%} beats the best baseline ({base:.1%}).")
            else:
                st.warning(f"Accuracy {num((acc or 0) * 100, 1)}% vs best baseline {num(base * 100, 1)}%: "
                           "no meaningful edge. Treat the signal as noise.")
    with right:
        st.subheader("Next-day return")
        if r:
            st.metric("Forecast", pct(r["predicted_return"], 2))
            st.caption(f"RMSE vs predict-0 baseline: {num(r['rmse_improvement_pct'], 1)}% "
                       f"(negative = worse than baseline). Sign hit-rate {num((r['directional_accuracy'] or 0) * 100, 1)}%.")

    st.subheader("5-day volatility")
    if v:
        a, b, c = st.columns(3)
        a.metric("Forecast (annualised)", pct(v["predicted_vol_5d_annualised"], sign=False))
        b.metric("Current 30d volatility", pct(v["current_vol_30d"], sign=False))
        c.metric("Improvement vs naive", f"{num(v['rmse_improvement_pct'], 1)}%",
                 help=f"Baseline: realised volatility ({v['baseline']})")

    st.subheader("Forecast vs actual (out-of-sample)")
    model = st.selectbox("Model", ["xgb_return", "xgb_direction", "xgb_volatility"])
    hist = c_pred_hist(sym, model)
    if hist.empty:
        st.caption("No history stored.")
    else:
        show(charts.forecast_chart(hist, model))
    st.caption(p["disclaimer"])


def page_portfolio():
    st.header("Portfolio")
    df = c_stocks()
    symbols = df["symbol"].tolist()
    last = dict(zip(df["symbol"], df["last_close"], strict=True))

    if "holdings" not in st.session_state:
        top = symbols[:4]
        st.session_state.holdings = pd.DataFrame({
            "symbol": top, "shares": [10.0] * len(top), "avg_cost": [round(float(last[s]), 2) for s in top]})
    st.caption("Sample portfolio. Edit shares / average cost or add rows.")
    edited = st.data_editor(
        st.session_state.holdings, num_rows="dynamic", key="holdings_editor",
        column_config={"symbol": st.column_config.SelectboxColumn("symbol", options=symbols, required=True),
                       "shares": st.column_config.NumberColumn(min_value=0.0, format="%.2f"),
                       "avg_cost": st.column_config.NumberColumn("avg cost", min_value=0.0, format="%.2f")})
    lookback = st.slider("Risk lookback (trading days)", 120, 1000, 500, step=20)

    h = pf.clean_holdings(edited)
    h = h[h["symbol"].isin(symbols)]
    if h.empty:
        st.info("Add at least one holding with shares > 0 and average cost > 0.")
        return
    t = pf.holdings_table(h, last)

    total_value, total_cost = t["value"].sum(), t["cost"].sum()
    k = st.columns(3)
    k[0].metric("Market value", f"{total_value:,.0f}")
    k[1].metric("Invested", f"{total_cost:,.0f}")
    k[2].metric("Unrealised P&L", f"{total_value - total_cost:,.0f}", pct((total_value - total_cost) / total_cost, 1))

    show_df(t[["symbol", "shares", "avg_cost", "last_price", "value", "pnl", "pnl_pct", "weight"]].assign(
        pnl_pct=lambda x: x["pnl_pct"] * 100, weight=lambda x: x["weight"] * 100),
        column_config={"pnl_pct": st.column_config.NumberColumn("P&L %", format="%.1f"),
                       "weight": st.column_config.NumberColumn("weight %", format="%.1f"),
                       "value": st.column_config.NumberColumn(format="%.0f"),
                       "pnl": st.column_config.NumberColumn(format="%.0f")})

    left, right = st.columns(2)
    with left:
        show(charts.allocation_chart(t))

    frames = {s: c_prices(s, lookback) for s in t["symbol"]}
    try:
        m = pf.portfolio_metrics(pf.build_returns(frames), t.set_index("symbol")["weight"])
    except ValueError as e:
        with right:
            st.info(str(e))
        return
    with right:
        show(charts.equity_chart(m["cum"]))

    r = st.columns(5)
    r[0].metric("Ann. volatility", pct(m["ann_vol"], sign=False))
    r[1].metric("Sharpe (rf=0)", num(m["sharpe"]))
    r[2].metric("Max drawdown", pct(m["max_drawdown"], sign=False))
    r[3].metric("1-day VaR 95%", pct(m["var_95_1d"], 2, sign=False))
    r[4].metric("Diversification ratio", num(m["diversification_ratio"]),
                help="Weighted avg single-stock volatility / portfolio volatility. Higher = better diversified.")
    if len(t) > 1:
        show(charts.corr_heatmap(m["corr"]))
    st.caption("Risk figures use adjusted closes and today's weights held constant over the lookback "
               "(not your actual historical performance).")


def page_analyst():
    st.header("AI Financial Analyst")
    st.caption("Ask about volatility, trends, forecasts or what management said (RAG over filings + live data).")
    focus = st.selectbox("Focus stock (optional)", ["(none)"] + c_stocks()["symbol"].tolist())
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    q = st.chat_input("e.g. How volatile is TCS and what did management say about demand?")
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        try:
            res = api.ask(q, None if focus == "(none)" else focus)
            reply = res["answer"]
            if res.get("sources"):
                reply += "\n\n**Sources**\n" + "\n".join(f"- {s}" for s in res["sources"])
            if res.get("used_structured_data"):
                reply += "\n\n_Includes live market data from the FinSight database._"
        except api.ApiError as e:
            reply = f"Could not get an answer: {e.detail}"
        st.session_state.chat.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)


PAGES = {"Market overview": page_overview, "Stock explorer": page_stock, "Forecasts": page_forecast,
         "Portfolio": page_portfolio, "AI analyst": page_analyst}

# ------------------------------------------------------------------- shell
st.sidebar.title("📈 FinSight AI")
page = st.sidebar.radio("Navigate", list(PAGES))

try:
    hl = api.health()
except api.ApiError as e:
    st.error(f"Cannot reach the API: {e.detail}")
    st.info("Start it with `uvicorn api.main:app` (or `docker compose up -d`) and refresh.")
    st.stop()

st.sidebar.caption(f"Daily data: {hl.get('latest_daily_date') or '—'}")
st.sidebar.caption(f"Intraday: {hl.get('latest_intraday_ts') or '—'}")
st.sidebar.caption(f"Last ETL: {hl.get('last_etl_status') or '—'}")
if st.sidebar.button("🔄 Refresh data"):
    st.cache_data.clear()
    st.rerun()

try:
    if c_stocks().empty:
        st.warning("No stocks yet. Run the ETL (`python -m etl.run_etl --mode backfill`).")
        st.stop()
    PAGES[page]()
except api.ApiError as e:
    st.error(e.detail)
