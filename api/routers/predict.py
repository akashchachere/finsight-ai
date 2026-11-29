from enum import Enum

from fastapi import APIRouter, Depends, HTTPException, Query

from ..deps import fetch_all, fetch_one, get_conn, require_symbol
from ..schemas import DirectionForecast, OOFPoint, PredictionResponse, ReturnForecast, VolatilityForecast

router = APIRouter(prefix="/predict", tags=["predictions"])


class ModelName(str, Enum):
    direction = "xgb_direction"
    ret = "xgb_return"
    volatility = "xgb_volatility"


def _signal(p: float) -> str:
    return "up" if p >= 0.55 else "down" if p <= 0.45 else "neutral"


@router.get("/{symbol}", response_model=PredictionResponse)
def predict(symbol: str, conn=Depends(get_conn)):
    """Latest stored forecasts plus the model's walk-forward (out-of-sample) track record."""
    symbol = require_symbol(conn, symbol)
    preds = {r["model_name"]: r for r in fetch_all(
        conn, "SELECT * FROM v_latest_predictions WHERE symbol = :s", s=symbol)}
    if not preds:
        raise HTTPException(404, f"No predictions for '{symbol}' yet (run `python -m ml.run_ml`)")
    score = {r["model_name"]: (r["metrics"] or {}) for r in fetch_all(
        conn, "SELECT model_name, metrics FROM v_model_scorecard WHERE symbol = :s", s=symbol)}
    cur_vol = fetch_one(conn, "SELECT vol_30d FROM mv_stock_summary WHERE symbol = :s", s=symbol)

    out = {"symbol": symbol, "as_of_date": max(p["as_of_date"] for p in preds.values())}

    if (p := preds.get("xgb_direction")) is not None:
        m = score.get("xgb_direction", {})
        out["direction"] = DirectionForecast(
            prob_up=p["pred_prob_up"], signal=_signal(p["pred_prob_up"]),
            model_accuracy=m.get("accuracy"), baseline_majority_acc=m.get("baseline_majority_acc"),
            baseline_momentum_acc=m.get("baseline_momentum_acc"), roc_auc=m.get("roc_auc"))
    if (p := preds.get("xgb_return")) is not None:
        m = score.get("xgb_return", {})
        out["next_day_return"] = ReturnForecast(
            predicted_return=p["pred_value"], rmse=m.get("rmse"), baseline_rmse=m.get("baseline_rmse"),
            rmse_improvement_pct=m.get("rmse_improvement_pct"),
            directional_accuracy=m.get("directional_accuracy"), ic_spearman=m.get("ic_spearman"))
    if (p := preds.get("xgb_volatility")) is not None:
        m = score.get("xgb_volatility", {})
        out["volatility"] = VolatilityForecast(
            predicted_vol_5d_annualised=p["pred_value"],
            current_vol_30d=float(cur_vol["vol_30d"]) if cur_vol and cur_vol["vol_30d"] is not None else None,
            rmse=m.get("rmse"), baseline=m.get("baseline"), baseline_rmse=m.get("baseline_rmse"),
            rmse_improvement_pct=m.get("rmse_improvement_pct"))
    return PredictionResponse(**out)


@router.get("/{symbol}/history", response_model=list[OOFPoint])
def prediction_history(
    symbol: str,
    model: ModelName = ModelName.ret,
    limit: int = Query(250, ge=1, le=5000),
    conn=Depends(get_conn),
):
    """Out-of-sample forecast vs actual (for 'forecast vs actual' charts)."""
    symbol = require_symbol(conn, symbol)
    rows = fetch_all(conn, """
        SELECT trade_date, pred, actual FROM oof_predictions
        WHERE symbol = :s AND model_name = :m
        ORDER BY trade_date DESC LIMIT :limit
    """, s=symbol, m=model.value, limit=limit)
    return rows[::-1]
