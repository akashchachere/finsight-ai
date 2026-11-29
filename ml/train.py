"""Walk-forward training/evaluation with honest baselines.

* No random splits: TimeSeriesSplit with a `gap` so overlapping targets cannot leak.
* Metrics come from out-of-fold (OOF) predictions only.
* Every model is compared with a naive baseline.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier, XGBRegressor

from .features import FEATURES, VOL_HORIZON

XGB_PARAMS = dict(
    n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=5, reg_lambda=5.0,
    random_state=42, n_jobs=2, tree_method="hist",
)
COST = 0.001  # 10 bps per position change in the sanity-check backtest
MIN_ROWS = 400


def make_splits(n: int, n_splits: int = 5, gap: int = VOL_HORIZON):
    if n < 500:
        n_splits = 3
    return list(TimeSeriesSplit(n_splits=n_splits, gap=gap).split(np.arange(n)))


def _f(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


# ---------------------------------------------------------------- direction
def cv_direction(ds: pd.DataFrame):
    X, y = ds[FEATURES].values, ds["target_up"].astype(int).values
    parts = []
    for tr, te in make_splits(len(ds)):
        if len(set(y[tr])) < 2:
            continue
        m = XGBClassifier(**XGB_PARAMS, eval_metric="logloss").fit(X[tr], y[tr])
        parts.append(pd.DataFrame({
            "trade_date": ds["trade_date"].values[te],
            "pred": m.predict_proba(X[te])[:, 1],
            "actual": y[te],
            "ret": ds["target_ret"].values[te],
            "majority": int(y[tr].mean() > 0.5),          # baseline 1: train-majority class
            "momentum": (ds["r1"].values[te] > 0).astype(int),  # baseline 2: repeat yesterday's sign
        }))
    oof = pd.concat(parts, ignore_index=True)
    hit = ((oof["pred"] > 0.5).astype(int) == oof["actual"])
    metrics = {
        "n_oof": int(len(oof)),
        "accuracy": _f(hit.mean()),
        "baseline_majority_acc": _f((oof["majority"] == oof["actual"]).mean()),
        "baseline_momentum_acc": _f((oof["momentum"] == oof["actual"]).mean()),
        "roc_auc": _f(roc_auc_score(oof["actual"], oof["pred"])) if oof["actual"].nunique() == 2 else None,
        "brier": _f(((oof["pred"] - oof["actual"]) ** 2).mean()),
    }
    metrics["backtest"] = backtest(oof)
    return oof, metrics


def backtest(oof: pd.DataFrame, cost: float = COST) -> dict:
    """Long-or-flat sanity check on OOF predictions (not trading advice)."""
    pos = (oof["pred"] > 0.5).astype(float).values
    turnover = np.abs(np.diff(pos, prepend=0.0))
    strat = pos * oof["ret"].values - cost * turnover
    bh = oof["ret"].values

    def stats(r):
        eq = np.cumprod(1 + r)
        dd = (eq / np.maximum.accumulate(eq) - 1).min()
        sd = r.std(ddof=1)
        return {"total_return": _f(eq[-1] - 1),
                "sharpe": _f(r.mean() / sd * np.sqrt(252)) if sd > 0 else None,
                "max_drawdown": _f(dd)}
    return {"strategy": stats(strat), "buy_and_hold": stats(bh),
            "exposure": _f(pos.mean()), "cost_bps": cost * 1e4}


# --------------------------------------------------------------- regression
def cv_regressor(ds: pd.DataFrame, target: str, baselines: dict):
    X, y = ds[FEATURES].values, ds[target].values
    parts = []
    for tr, te in make_splits(len(ds)):
        m = XGBRegressor(**XGB_PARAMS).fit(X[tr], y[tr])
        row = {"trade_date": ds["trade_date"].values[te], "pred": m.predict(X[te]), "actual": y[te]}
        for name, series in baselines.items():
            row[f"base_{name}"] = series[te]
        parts.append(pd.DataFrame(row))
    oof = pd.concat(parts, ignore_index=True)
    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def mae(a, b):
        return float(np.mean(np.abs(a - b)))

    base_scores = {n: rmse(oof["actual"], oof[f"base_{n}"]) for n in baselines}
    best = min(base_scores, key=base_scores.get)
    metrics = {
        "n_oof": int(len(oof)),
        "rmse": rmse(oof["actual"], oof["pred"]),
        "mae": mae(oof["actual"], oof["pred"]),
        "baseline": best,
        "baseline_rmse": base_scores[best],
        "baseline_mae": mae(oof["actual"], oof[f"base_{best}"]),
        "rmse_improvement_pct": _f((1 - rmse(oof["actual"], oof["pred"]) / base_scores[best]) * 100),
        "ic_spearman": _f(spearmanr(oof["pred"], oof["actual"])[0]),
    }
    if target == "target_ret":
        metrics["directional_accuracy"] = _f((np.sign(oof["pred"]) == np.sign(oof["actual"])).mean())
    return oof, metrics


# ----------------------------------------------------------------- orchestrate
def train_symbol(feats: pd.DataFrame) -> dict:
    """Evaluate with walk-forward CV, then fit final models on all labelled data."""
    ds = feats.dropna(subset=FEATURES + ["target_ret", "target_vol"]).reset_index(drop=True)
    if len(ds) < MIN_ROWS:
        raise ValueError(f"not enough rows ({len(ds)} < {MIN_ROWS})")
    latest = feats.dropna(subset=FEATURES).iloc[[-1]]
    ann = np.sqrt(252)

    oof_dir, m_dir = cv_direction(ds)
    oof_ret, m_ret = cv_regressor(ds, "target_ret", {"zero": np.zeros(len(ds))})
    oof_vol, m_vol = cv_regressor(ds, "target_vol",
                                  {"rv5": (ds["vol_5"] * ann).values, "rv20": (ds["vol_20"] * ann).values})

    X = ds[FEATURES].values
    clf = XGBClassifier(**XGB_PARAMS, eval_metric="logloss").fit(X, ds["target_up"].astype(int).values)
    reg_ret = XGBRegressor(**XGB_PARAMS).fit(X, ds["target_ret"].values)
    reg_vol = XGBRegressor(**XGB_PARAMS).fit(X, ds["target_vol"].values)
    xl = latest[FEATURES].values

    imp = sorted(zip(FEATURES, clf.feature_importances_, strict=True), key=lambda t: -t[1])[:5]
    m_dir["top_features"] = [(n, _f(v)) for n, v in imp]

    return {
        "as_of": latest["trade_date"].iloc[0].date(),
        "train_start": ds["trade_date"].iloc[0].date(),
        "train_end": ds["trade_date"].iloc[-1].date(),
        "n_samples": int(len(ds)),
        "direction": {"metrics": m_dir, "oof": oof_dir, "prob_up": float(clf.predict_proba(xl)[0, 1]), "model": clf},
        "return": {"metrics": m_ret, "oof": oof_ret, "pred": float(reg_ret.predict(xl)[0]), "model": reg_ret},
        "volatility": {"metrics": m_vol, "oof": oof_vol, "pred": float(reg_vol.predict(xl)[0]), "model": reg_vol},
    }
