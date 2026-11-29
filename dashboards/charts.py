"""Plotly figure builders (pure functions: DataFrame in, Figure out)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

UP, DOWN, BLUE, ORANGE, PURPLE, GREY = "#2E7D32", "#C62828", "#1976D2", "#F57C00", "#7B1FA2", "#9E9E9E"
BASE = dict(template="plotly_white", margin=dict(l=10, r=10, t=50, b=10),
            legend=dict(orientation="h", y=1.08, x=0))


def _weekends(fig):
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


def price_chart(prices: pd.DataFrame, analytics: pd.DataFrame, anomalies: pd.DataFrame | None, title: str):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(
        x=prices["trade_date"], open=prices["open"], high=prices["high"], low=prices["low"], close=prices["close"],
        increasing_line_color=UP, decreasing_line_color=DOWN, name="Price"), row=1, col=1)

    for col, color, name in (("ma_50", BLUE, "MA 50"), ("ma_200", ORANGE, "MA 200")):
        if col in analytics and analytics[col].notna().any():
            fig.add_trace(go.Scatter(x=analytics["trade_date"], y=analytics[col], name=name,
                                     line=dict(color=color, width=1.5)), row=1, col=1)

    if anomalies is not None and not anomalies.empty:
        a = anomalies.merge(prices[["trade_date", "high"]], on="trade_date")
        if not a.empty:
            fig.add_trace(go.Scatter(
                x=a["trade_date"], y=a["high"] * 1.01, mode="markers", name="Anomaly",
                marker=dict(symbol="triangle-down", size=11, color=PURPLE),
                text=a["reason"], hovertemplate="%{x|%d %b %Y}<br>%{text}<extra>anomaly</extra>"), row=1, col=1)

    colors = np.where(prices["close"] >= prices["open"], UP, DOWN)
    fig.add_trace(go.Bar(x=prices["trade_date"], y=prices["volume"], marker_color=colors,
                         name="Volume", showlegend=False), row=2, col=1)
    fig.update_layout(title=title, height=620, xaxis_rangeslider_visible=False, **BASE)
    return _weekends(fig)


def volatility_chart(analytics: pd.DataFrame, title: str = "Volatility & drawdown"):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5], vertical_spacing=0.08,
                        subplot_titles=("30-day annualised volatility (%)", "Drawdown from peak (%)"))
    fig.add_trace(go.Scatter(x=analytics["trade_date"], y=analytics["vol_30d"] * 100, name="Volatility",
                             line=dict(color=ORANGE)), row=1, col=1)
    fig.add_trace(go.Scatter(x=analytics["trade_date"], y=analytics["drawdown"] * 100, name="Drawdown",
                             fill="tozeroy", line=dict(color=DOWN)), row=2, col=1)
    fig.update_layout(title=title, height=520, showlegend=False, **{k: v for k, v in BASE.items() if k != "legend"})
    return _weekends(fig)


def risk_return_scatter(df: pd.DataFrame):
    d = df.dropna(subset=["ann_volatility", "ann_return"])
    fig = go.Figure(go.Scatter(
        x=d["ann_volatility"] * 100, y=d["ann_return"] * 100, mode="markers+text", text=d["symbol"],
        textposition="top center", marker=dict(size=12, color=d["sharpe_rf0"], colorscale="RdYlGn",
                                               showscale=True, colorbar=dict(title="Sharpe")),
        hovertemplate="%{text}<br>vol %{x:.1f}%<br>return %{y:.1f}%<extra></extra>"))
    fig.add_hline(y=0, line_dash="dot", line_color=GREY)
    fig.update_layout(title="Risk vs return (annualised)", xaxis_title="Volatility (%)",
                      yaxis_title="Return (%)", height=460, **{k: v for k, v in BASE.items() if k != "legend"})
    return fig


def returns_bar(df: pd.DataFrame, col: str = "ret_1m", title: str = "1-month return (%)"):
    d = df.dropna(subset=[col]).sort_values(col)
    fig = go.Figure(go.Bar(x=d[col] * 100, y=d["symbol"], orientation="h",
                           marker_color=np.where(d[col] >= 0, UP, DOWN)))
    fig.update_layout(title=title, height=max(300, 26 * len(d) + 80),
                      **{k: v for k, v in BASE.items() if k != "legend"})
    return fig


def prob_gauge(prob_up: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob_up * 100, number=dict(suffix="%"),
        title=dict(text="P(next-day up)"),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=BLUE),
                   steps=[dict(range=[0, 45], color="#FFCDD2"), dict(range=[45, 55], color="#EEEEEE"),
                          dict(range=[55, 100], color="#C8E6C9")],
                   threshold=dict(line=dict(color="black", width=3), value=50))))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def forecast_chart(hist: pd.DataFrame, model: str, window: int = 60):
    fig = go.Figure()
    if model == "xgb_direction":
        hit = ((hist["pred"] > 0.5) == (hist["actual"] == 1)).astype(float)
        roll = hit.rolling(window, min_periods=window // 2).mean() * 100
        fig.add_trace(go.Scatter(x=hist["trade_date"], y=roll, name=f"Rolling {window}d accuracy",
                                 line=dict(color=BLUE)))
        fig.add_hline(y=50, line_dash="dash", line_color=GREY, annotation_text="coin flip")
        fig.update_layout(title="Direction model: rolling out-of-sample accuracy (%)")
    else:
        label = "Next-day return (%)" if model == "xgb_return" else "5-day forward volatility (%)"
        fig.add_trace(go.Scatter(x=hist["trade_date"], y=hist["actual"] * 100, name="Actual",
                                 line=dict(color=GREY, width=1)))
        fig.add_trace(go.Scatter(x=hist["trade_date"], y=hist["pred"] * 100, name="Forecast (out-of-sample)",
                                 line=dict(color=BLUE, width=1.5)))
        fig.update_layout(title=f"Forecast vs actual: {label}")
    fig.update_layout(height=380, **BASE)
    return fig


def allocation_chart(holdings: pd.DataFrame):
    fig = go.Figure(go.Pie(labels=holdings["symbol"], values=holdings["value"], hole=0.45))
    fig.update_layout(title="Allocation by market value", height=360, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def corr_heatmap(corr: pd.DataFrame):
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                               colorscale="RdBu_r", text=np.round(corr.values, 2), texttemplate="%{text}"))
    fig.update_layout(title="Return correlation", height=380, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def equity_chart(cum: pd.Series):
    fig = go.Figure(go.Scatter(x=cum.index, y=cum.values, name="Portfolio", line=dict(color=BLUE)))
    fig.add_hline(y=1, line_dash="dot", line_color=GREY)
    fig.update_layout(title="Growth of 1.00 (constant current weights)", height=360, **BASE)
    return fig
