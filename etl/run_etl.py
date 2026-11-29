"""ETL entrypoint.

Usage:
    python -m etl.run_etl --mode backfill    # metadata + N years daily + recent intraday
    python -m etl.run_etl --mode daily       # refresh last month of daily candles
    python -m etl.run_etl --mode intraday    # near real-time 5m candles
"""
import argparse
import logging
from datetime import datetime, timezone

from . import config, ingest, load, validate

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("etl")


def _daily(symbol: str, period: str):
    df = ingest.fetch_daily(symbol, period)
    clean, rejected = validate.validate(df, "trade_date", config.OUTLIER_RETURN_THRESHOLD)
    loaded = load.upsert_daily(clean)
    load.save_rejected(rejected, "daily", "trade_date")
    return len(df), loaded, len(rejected)


def _intraday(symbol: str):
    df = ingest.fetch_intraday(symbol, config.INTRADAY_INTERVAL)
    clean, rejected = validate.validate(df, "ts")
    loaded = load.upsert_intraday(clean)
    load.save_rejected(rejected, "intraday", "ts")
    return len(df), loaded, len(rejected)


def process_symbol(symbol: str, mode: str):
    started = datetime.now(timezone.utc)
    totals = [0, 0, 0]
    try:
        if mode == "backfill":
            load.upsert_stock(ingest.fetch_metadata(symbol))
        else:
            load.ensure_stock(symbol)

        steps = []
        if mode == "backfill":
            steps = [lambda: _daily(symbol, config.DAILY_PERIOD), lambda: _intraday(symbol)]
        elif mode == "daily":
            steps = [lambda: _daily(symbol, "1mo")]
        elif mode == "intraday":
            steps = [lambda: _intraday(symbol)]

        for step in steps:
            fetched, loaded, rejected = step()
            totals[0] += fetched
            totals[1] += loaded
            totals[2] += rejected

        load.log_run(mode, symbol, started, *totals, "success")
        log.info("%s [%s] fetched=%d loaded=%d rejected=%d", symbol, mode, *totals)
    except Exception as exc:
        log.exception("ETL failed for %s", symbol)
        load.log_run(mode, symbol, started, *totals, "failed", str(exc)[:500])


def run(mode: str):
    for sym in config.SYMBOLS:
        process_symbol(sym, mode)
    if mode in ("backfill", "daily"):
        try:
            from . import apply_sql
            if mode == "backfill":
                apply_sql.apply_views()
            apply_sql.refresh_summary()
        except Exception:
            log.exception("view refresh failed (run `python -m etl.apply_sql` manually)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["backfill", "daily", "intraday"], required=True)
    run(p.parse_args().mode)
