"""Seed SYNTHETIC market data so the whole stack runs offline (demos, CI, screenshots).

    python -m etl.init_db && python -m scripts.seed_demo_data [--symbols 8] [--no-ml]

The prices are simulated random walks with volatility clustering and a few injected shocks.
They are NOT real. Because they are random, ML models are *expected* to show no edge.
"""
import argparse
import subprocess
import sys

import numpy as np
import pandas as pd

from etl import apply_sql, load, validate
from etl.config import OUTLIER_RETURN_THRESHOLD

UNIVERSE = [  # fictional tickers (SYN*) on purpose, so nobody mistakes them for real stocks
    ("SYNIT1.NS", "Synthetic Software One", "Information Technology", 0.10, 0.22),
    ("SYNIT2.NS", "Synthetic Software Two", "Information Technology", 0.12, 0.26),
    ("SYNBK1.NS", "Synthetic Bank One", "Financials", 0.09, 0.24),
    ("SYNBK2.NS", "Synthetic Bank Two", "Financials", 0.07, 0.28),
    ("SYNEN1.NS", "Synthetic Energy One", "Energy", 0.06, 0.30),
    ("SYNFM1.NS", "Synthetic Consumer One", "Consumer Staples", 0.08, 0.18),
    ("SYNAU1.NS", "Synthetic Auto One", "Consumer Discretionary", 0.11, 0.32),
    ("SYNPH1.NS", "Synthetic Pharma One", "Health Care", 0.09, 0.23),
]
YEARS, TD = 5, 252


def simulate(rng, n_days, mu, ann_vol, start_price=100.0):
    base = ann_vol / np.sqrt(TD)
    sigma, rets = base, np.empty(n_days)
    for t in range(n_days):                       # volatility clustering
        r = rng.normal(mu / TD, sigma)
        rets[t] = r
        sigma = float(np.clip(0.94 * sigma + 0.06 * abs(r) * 1.25 + 0.0005 * base, 0.4 * base, 4 * base))
    shocks = rng.choice(np.arange(60, n_days - 5), size=3, replace=False)
    for s in shocks:
        rets[s] = rng.choice([-1, 1]) * rng.uniform(0.07, 0.12)
    closes = start_price * np.cumprod(1 + rets)
    return closes, rets, set(shocks.tolist())


def make_daily(rng, symbol, mu, vol, dates):
    close, rets, shocks = simulate(rng, len(dates), mu, vol)
    prev = np.r_[close[0] / (1 + rets[0]), close[:-1]]
    open_ = prev * (1 + rng.normal(0, 0.003, len(dates)))
    hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0.004, 0.003, len(dates))))
    lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0.004, 0.003, len(dates))))
    vol_mult = 1 + 8 * np.abs(rets) / (vol / np.sqrt(TD))
    volume = (rng.lognormal(np.log(2_000_000), 0.25, len(dates)) * np.clip(vol_mult / 3, 0.6, 6)).astype("int64")
    for s in shocks:
        volume[s] *= 5
    return pd.DataFrame({"symbol": symbol, "trade_date": dates.date, "open": open_, "high": hi, "low": lo,
                         "close": close, "adj_close": close, "volume": volume})


def make_intraday(rng, symbol, last_close, day):
    ts = pd.date_range(f"{day} 09:15", periods=75, freq="5min", tz="Asia/Kolkata").tz_convert("UTC")
    path = last_close * np.cumprod(1 + rng.normal(0, 0.0012, len(ts)))
    open_ = np.r_[last_close, path[:-1]]
    return pd.DataFrame({"symbol": symbol, "ts": ts, "open": open_,
                         "high": np.maximum(open_, path) * 1.0004, "low": np.minimum(open_, path) * 0.9996,
                         "close": path, "volume": rng.integers(20_000, 90_000, len(ts)).astype("int64")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=int, default=len(UNIVERSE))
    ap.add_argument("--no-ml", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=YEARS * TD)
    print("Seeding SYNTHETIC data (random walks, not real prices)...")
    for sym, name, sector, mu, vol in UNIVERSE[: args.symbols]:
        load.upsert_stock({"symbol": sym, "name": name, "exchange": "SYN", "sector": sector, "currency": "INR"})
        daily = make_daily(rng, sym, mu, vol, dates)
        clean, _ = validate.validate(daily, "trade_date", OUTLIER_RETURN_THRESHOLD)
        n = load.upsert_daily(clean)
        intr, _ = validate.validate(make_intraday(rng, sym, float(daily["close"].iloc[-1]), dates[-1].date()), "ts")
        load.upsert_intraday(intr)
        print(f"  {sym:<10} {n} daily rows + {len(intr)} intraday candles")

    apply_sql.apply_views()
    apply_sql.refresh_summary()
    if not args.no_ml:
        print("Training models (a few seconds per symbol)...")
        subprocess.run([sys.executable, "-m", "ml.run_ml", "--task", "all"], check=True,
                       stdout=subprocess.DEVNULL)
    print("done. Start the API (`make api`) and dashboard (`make dashboard`).")


if __name__ == "__main__":
    main()
