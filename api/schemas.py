from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field


class StockSummary(BaseModel):
    symbol: str
    name: str | None = None
    sector: str | None = None
    as_of: date | None = None
    last_close: float | None = None
    last_volume: int | None = None
    daily_return: float | None = None
    ret_1w: float | None = None
    ret_1m: float | None = None
    ret_3m: float | None = None
    rank_1m: int | None = None
    ma_30: float | None = None
    ma_50: float | None = None
    ma_200: float | None = None
    vol_30d: float | None = None
    current_drawdown: float | None = None
    high_52w: float | None = None
    low_52w: float | None = None
    avg_volume_1y: float | None = None
    ann_return: float | None = None
    ann_volatility: float | None = None
    sharpe_rf0: float | None = Field(None, description="Sharpe ratio with risk-free rate = 0")
    max_drawdown: float | None = None


class PricePoint(BaseModel):
    trade_date: date
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    adj_close: float | None = None
    volume: int | None = None
    is_outlier: bool = False


class AnalyticsPoint(BaseModel):
    trade_date: date
    close: float | None = None
    daily_return: float | None = None
    ma_7: float | None = None
    ma_30: float | None = None
    ma_50: float | None = None
    ma_200: float | None = None
    vol_30d: float | None = None
    drawdown: float | None = None
    volume_ratio: float | None = None


class AnalyticsResponse(BaseModel):
    symbol: str
    summary: StockSummary | None = None
    series: list[AnalyticsPoint]


class Quote(BaseModel):
    symbol: str
    last_ts: datetime
    last_price: float | None = None
    last_volume: int | None = None
    prev_close: float | None = None
    change_pct: float | None = None
    vwap: float | None = None
    day_high: float | None = None
    day_low: float | None = None


class DirectionForecast(BaseModel):
    prob_up: float
    signal: Literal["up", "down", "neutral"]
    model_accuracy: float | None = None
    baseline_majority_acc: float | None = None
    baseline_momentum_acc: float | None = None
    roc_auc: float | None = None


class ReturnForecast(BaseModel):
    predicted_return: float
    rmse: float | None = None
    baseline_rmse: float | None = None
    rmse_improvement_pct: float | None = None
    directional_accuracy: float | None = None
    ic_spearman: float | None = None


class VolatilityForecast(BaseModel):
    predicted_vol_5d_annualised: float
    current_vol_30d: float | None = None
    rmse: float | None = None
    baseline: str | None = None
    baseline_rmse: float | None = None
    rmse_improvement_pct: float | None = None


class PredictionResponse(BaseModel):
    symbol: str
    as_of_date: date
    direction: DirectionForecast | None = None
    next_day_return: ReturnForecast | None = None
    volatility: VolatilityForecast | None = None
    disclaimer: str = ("Statistical model output for educational purposes, based on walk-forward "
                       "validation. Not investment advice; daily direction is close to a coin flip.")


class OOFPoint(BaseModel):
    trade_date: date
    pred: float | None = None
    actual: float | None = None


class AnomalyOut(BaseModel):
    symbol: str
    trade_date: date
    anomaly_score: float
    reason: str | None = None
    close: float | None = None
    daily_return: float | None = None
    volume: int | None = None


class MoverItem(BaseModel):
    symbol: str
    name: str | None = None
    last_close: float | None = None
    ret_1m: float | None = None
    vol_30d: float | None = None


class MarketOverview(BaseModel):
    as_of: date | None
    n_stocks: int
    avg_ret_1m: float | None
    avg_vol_30d: float | None
    top_gainers: list[MoverItem]
    top_losers: list[MoverItem]
    most_volatile: list[MoverItem]


class HealthResponse(BaseModel):
    status: Literal["ok", "unhealthy"]
    database: bool
    latest_daily_date: date | None = None
    latest_intraday_ts: datetime | None = None
    last_etl_status: str | None = None
    last_etl_at: datetime | None = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    symbol: str | None = Field(None, description="Optional ticker to focus the answer on")


class AskResponse(BaseModel):
    answer: str
    sources: list[str] = []
    used_structured_data: bool = False
    documents_used: int = 0
