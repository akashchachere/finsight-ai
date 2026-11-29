"""Structured context from the analytics layer (SQL views + ML outputs) for the analyst."""
import re

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from etl.db import engine

SUFFIXES = r"\b(limited|ltd|inc|corp|corporation|company|co|plc)\b\.?"


def detect_symbols(question: str, known: list[dict], max_symbols: int = 3) -> list[str]:
    """known: [{'symbol': 'TCS.NS', 'name': 'Tata Consultancy Services Limited'}, ...]"""
    q = question.lower()
    found = []
    for s in known:
        root = s["symbol"].split(".")[0].lower()
        name = re.sub(SUFFIXES, "", (s.get("name") or "").lower()).strip(" .,")
        if re.search(rf"\b{re.escape(root)}\b", q) or (len(name) > 3 and name in q):
            found.append(s["symbol"])
    return found[:max_symbols]


def known_stocks() -> list[dict]:
    try:
        with engine.connect() as c:
            return [dict(r) for r in c.execute(text("SELECT symbol, name FROM stocks")).mappings().all()]
    except SQLAlchemyError:
        return []


def _p(x, d=1, sign=False):
    return "n/a" if x is None else (f"{x * 100:+.{d}f}%" if sign else f"{x * 100:.{d}f}%")


def build_data_context(symbols: list[str]) -> str:
    """Compact, numbers-only text block. Empty string if nothing is available."""
    blocks = []
    try:
        with engine.connect() as c:
            for s in symbols:
                row = c.execute(text("SELECT * FROM mv_stock_summary WHERE symbol = :s"), {"s": s}).mappings().first()
                if not row:
                    continue
                lines = [f"{s} ({row['name']}), sector {row['sector'] or 'n/a'}, as of {row['as_of']}:",
                         f"- Last close {float(row['last_close']):,.2f}; returns 1W {_p(row['ret_1w'], sign=True)}, "
                         f"1M {_p(row['ret_1m'], sign=True)}, 3M {_p(row['ret_3m'], sign=True)}",
                         f"- 30-day annualised volatility {_p(row['vol_30d'])}; full-history volatility "
                         f"{_p(row['ann_volatility'])}; max drawdown {_p(row['max_drawdown'])}; "
                         f"current drawdown {_p(row['current_drawdown'])}; Sharpe(rf=0) "
                         f"{'n/a' if row['sharpe_rf0'] is None else round(row['sharpe_rf0'], 2)}",
                         f"- 52-week range {float(row['low_52w']):,.2f} to {float(row['high_52w']):,.2f}"
                         if row["low_52w"] is not None else "- 52-week range n/a"]
                preds = {r["model_name"]: r for r in c.execute(
                    text("SELECT * FROM v_latest_predictions WHERE symbol = :s"), {"s": s}).mappings()}
                score = {r["model_name"]: (r["metrics"] or {}) for r in c.execute(
                    text("SELECT model_name, metrics FROM v_model_scorecard WHERE symbol = :s"), {"s": s}).mappings()}
                if "xgb_direction" in preds:
                    m = score.get("xgb_direction", {})
                    base = max(m.get("baseline_majority_acc") or 0, m.get("baseline_momentum_acc") or 0)
                    lines.append(f"- ML forecast (as of {preds['xgb_direction']['as_of_date']}): P(next-day up) "
                                 f"{_p(preds['xgb_direction']['pred_prob_up'], 0)}; model out-of-sample accuracy "
                                 f"{_p(m.get('accuracy'))} vs best naive baseline {_p(base)} "
                                 "(daily direction is near a coin flip)")
                if "xgb_volatility" in preds:
                    lines.append(f"- 5-day volatility forecast {_p(preds['xgb_volatility']['pred_value'])} annualised")
                an = c.execute(text("SELECT trade_date, reason FROM anomalies WHERE symbol = :s "
                                    "ORDER BY trade_date DESC LIMIT 5"), {"s": s}).mappings().all()
                if an:
                    lines.append("- Recent anomalous days: " + "; ".join(f"{a['trade_date']} ({a['reason']})" for a in an))
                blocks.append("\n".join(lines))
    except SQLAlchemyError:
        return ""
    return "\n\n".join(blocks)
