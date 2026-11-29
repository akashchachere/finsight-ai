"""ML entrypoint.

    python -m ml.run_ml --task all        # train forecasts + anomaly detection
    python -m ml.run_ml --task train
    python -m ml.run_ml --task anomaly
    python -m ml.run_ml --symbols TCS.NS INFY.NS
"""
import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from . import store, train
from .anomaly import detect_anomalies
from .features import VOL_HORIZON, build_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ml")
ROOT = Path(__file__).resolve().parent.parent
MODELS, REPORTS = ROOT / "models", ROOT / "reports"


def run_train(symbol: str, feats: pd.DataFrame) -> dict:
    res = train.train_symbol(feats)
    common = dict(symbol=symbol, train_start=res["train_start"], train_end=res["train_end"], n=res["n_samples"])
    summary = {"symbol": symbol, "as_of": str(res["as_of"])}

    for key, name, horizon in [("direction", "xgb_direction", 1), ("return", "xgb_return", 1),
                               ("volatility", "xgb_volatility", VOL_HORIZON)]:
        part = res[key]
        run_id = store.save_run(model_name=name, metrics=part["metrics"], params=train.XGB_PARAMS, **common)
        store.save_prediction(symbol, res["as_of"], name, horizon,
                              part.get("pred"), part.get("prob_up"), run_id)
        store.save_oof(symbol, name, part["oof"])
        joblib.dump(part["model"], MODELS / f"{symbol}_{name}.joblib")
        summary[name] = part["metrics"]

    summary["prob_up"], summary["pred_return"], summary["pred_vol"] = (
        res["direction"]["prob_up"], res["return"]["pred"], res["volatility"]["pred"])
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["all", "train", "anomaly"], default="all")
    ap.add_argument("--symbols", nargs="*")
    args = ap.parse_args()

    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    store.ensure_tables()
    symbols = args.symbols or store.list_symbols()
    report, rows = [], []

    for sym in symbols:
        try:
            feats = build_features(store.load_prices(sym))
            if args.task in ("all", "train"):
                s = run_train(sym, feats)
                report.append(s)
                d, r, v = s["xgb_direction"], s["xgb_return"], s["xgb_volatility"]
                rows.append({
                    "symbol": sym,
                    "dir_acc": d["accuracy"], "base_major": d["baseline_majority_acc"],
                    "base_mom": d["baseline_momentum_acc"], "auc": d["roc_auc"],
                    "ret_rmse_vs_zero_%": r["rmse_improvement_pct"], "ic": r["ic_spearman"],
                    "vol_rmse_vs_naive_%": v["rmse_improvement_pct"],
                    "bt_sharpe": d["backtest"]["strategy"]["sharpe"],
                    "bh_sharpe": d["backtest"]["buy_and_hold"]["sharpe"],
                    "prob_up": s["prob_up"],
                })
            if args.task in ("all", "anomaly"):
                n = store.save_anomalies(sym, detect_anomalies(feats))
                log.info("%s: %d anomalous days flagged", sym, n)
        except Exception:
            log.exception("ML failed for %s", sym)

    if report:
        (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
        table = pd.DataFrame(rows).round(3)
        table.to_csv(REPORTS / "metrics_summary.csv", index=False)
        print("\n" + table.to_string(index=False))
        print("\nNOTE: metrics are walk-forward out-of-sample. Compare dir_acc with base_major/base_mom.")


if __name__ == "__main__":
    main()
