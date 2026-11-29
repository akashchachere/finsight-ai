-- =====================================================================
-- FinSight AI - Phase 2: SQL analytics layer
-- Dashboards (Streamlit / Power BI), the API and ML features read from
-- these views instead of re-implementing the logic.
-- Safe to re-run (CREATE OR REPLACE / IF NOT EXISTS).
-- =====================================================================

-- 1. Daily & log returns (LAG) -----------------------------------------
-- adj_close is used so splits/dividends do not create fake returns.
CREATE OR REPLACE VIEW v_daily_returns AS
SELECT
    symbol,
    trade_date,
    open, high, low, close, adj_close, volume, is_outlier,
    adj_close / NULLIF(LAG(adj_close) OVER w, 0) - 1       AS daily_return,
    LN(adj_close / NULLIF(LAG(adj_close) OVER w, 0))        AS log_return
FROM daily_prices
WINDOW w AS (PARTITION BY symbol ORDER BY trade_date);


-- 2. Core metrics: moving averages, rolling volatility, drawdown, volume spike
-- A moving average / volatility is NULL until the full window is available.
CREATE OR REPLACE VIEW v_price_metrics AS
SELECT
    r.*,
    CASE WHEN COUNT(*) OVER w7   = 7   THEN AVG(r.close) OVER w7   END AS ma_7,
    CASE WHEN COUNT(*) OVER w30  = 30  THEN AVG(r.close) OVER w30  END AS ma_30,
    CASE WHEN COUNT(*) OVER w50  = 50  THEN AVG(r.close) OVER w50  END AS ma_50,
    CASE WHEN COUNT(*) OVER w200 = 200 THEN AVG(r.close) OVER w200 END AS ma_200,

    -- annualised rolling volatility (252 trading days)
    CASE WHEN COUNT(r.daily_return) OVER w30 >= 20
         THEN STDDEV_SAMP(r.daily_return) OVER w30 * SQRT(252) END     AS vol_30d,

    -- drawdown from running peak
    MAX(r.close) OVER wrun                                             AS running_max,
    r.close / NULLIF(MAX(r.close) OVER wrun, 0) - 1                    AS drawdown,

    -- volume vs previous 20-day average (>2 = spike)
    r.volume / NULLIF(AVG(r.volume) OVER wprev20, 0)                   AS volume_ratio
FROM v_daily_returns r
WINDOW
    w7     AS (PARTITION BY r.symbol ORDER BY r.trade_date ROWS BETWEEN 6   PRECEDING AND CURRENT ROW),
    w30    AS (PARTITION BY r.symbol ORDER BY r.trade_date ROWS BETWEEN 29  PRECEDING AND CURRENT ROW),
    w50    AS (PARTITION BY r.symbol ORDER BY r.trade_date ROWS BETWEEN 49  PRECEDING AND CURRENT ROW),
    w200   AS (PARTITION BY r.symbol ORDER BY r.trade_date ROWS BETWEEN 199 PRECEDING AND CURRENT ROW),
    wrun   AS (PARTITION BY r.symbol ORDER BY r.trade_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
    wprev20 AS (PARTITION BY r.symbol ORDER BY r.trade_date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING);


-- 3. Period returns + cross-sectional ranking (RANK per date) -----------
-- 5 / 21 / 63 trading days ~ 1 week / 1 month / 3 months
CREATE OR REPLACE VIEW v_returns_rank AS
WITH base AS (
    SELECT
        symbol, trade_date, close,
        close / NULLIF(LAG(close, 5)  OVER w, 0) - 1 AS ret_1w,
        close / NULLIF(LAG(close, 21) OVER w, 0) - 1 AS ret_1m,
        close / NULLIF(LAG(close, 63) OVER w, 0) - 1 AS ret_3m
    FROM daily_prices
    WINDOW w AS (PARTITION BY symbol ORDER BY trade_date)
)
SELECT
    *,
    RANK() OVER (PARTITION BY trade_date ORDER BY ret_1m DESC NULLS LAST) AS rank_1m,
    RANK() OVER (PARTITION BY trade_date ORDER BY ret_3m DESC NULLS LAST) AS rank_3m
FROM base;


-- 4. Month-end returns ---------------------------------------------------
CREATE OR REPLACE VIEW v_monthly_returns AS
WITH month_end AS (
    SELECT DISTINCT ON (symbol, date_trunc('month', trade_date))
        symbol,
        date_trunc('month', trade_date)::date AS month,
        adj_close
    FROM daily_prices
    ORDER BY symbol, date_trunc('month', trade_date), trade_date DESC
)
SELECT
    symbol, month,
    adj_close / NULLIF(LAG(adj_close) OVER (PARTITION BY symbol ORDER BY month), 0) - 1 AS monthly_return
FROM month_end;


-- 5. Trading signals: 50/200 DMA crossover + volume spikes ---------------
CREATE OR REPLACE VIEW v_ma_crossovers AS
WITH x AS (
    SELECT
        symbol, trade_date, close, ma_50, ma_200,
        (ma_50 > ma_200)                                              AS above_now,
        LAG(ma_50 > ma_200) OVER (PARTITION BY symbol ORDER BY trade_date) AS above_prev
    FROM v_price_metrics
    WHERE ma_50 IS NOT NULL AND ma_200 IS NOT NULL
)
SELECT symbol, trade_date, close, ma_50, ma_200,
       CASE WHEN above_now THEN 'golden_cross' ELSE 'death_cross' END AS signal
FROM x
WHERE above_prev IS NOT NULL AND above_now <> above_prev;

CREATE OR REPLACE VIEW v_volume_spikes AS
SELECT symbol, trade_date, close, daily_return, volume, volume_ratio
FROM v_price_metrics
WHERE volume_ratio > 2;


-- 6. Near real-time views (intraday) -------------------------------------
-- NOTE: session date uses Asia/Kolkata (NSE). Change the zone for US stocks.
CREATE OR REPLACE VIEW v_latest_quote AS
SELECT DISTINCT ON (i.symbol)
    i.symbol,
    i.ts                                         AS last_ts,
    i.close                                      AS last_price,
    i.volume                                     AS last_volume,
    d.close                                      AS prev_close,
    i.close / NULLIF(d.close, 0) - 1             AS change_pct
FROM intraday_prices i
LEFT JOIN LATERAL (
    SELECT close FROM daily_prices dp
    WHERE dp.symbol = i.symbol
      AND dp.trade_date < (i.ts AT TIME ZONE 'Asia/Kolkata')::date
    ORDER BY dp.trade_date DESC
    LIMIT 1
) d ON TRUE
ORDER BY i.symbol, i.ts DESC;

CREATE OR REPLACE VIEW v_intraday_vwap AS
SELECT
    symbol,
    (ts AT TIME ZONE 'Asia/Kolkata')::date                          AS session_date,
    SUM(((high + low + close) / 3) * volume) / NULLIF(SUM(volume), 0) AS vwap,
    MAX(high)                                                       AS day_high,
    MIN(low)                                                        AS day_low,
    SUM(volume)                                                     AS total_volume
FROM intraday_prices
GROUP BY symbol, (ts AT TIME ZONE 'Asia/Kolkata')::date;


-- 7. Materialized summary: one row per stock (fast for dashboards) -------
-- Refresh after each daily ETL: REFRESH MATERIALIZED VIEW CONCURRENTLY mv_stock_summary;
DROP MATERIALIZED VIEW IF EXISTS mv_stock_summary;
CREATE MATERIALIZED VIEW mv_stock_summary AS
WITH latest_metrics AS (
    SELECT DISTINCT ON (symbol)
        symbol, trade_date AS as_of, close, volume, daily_return,
        ma_30, ma_50, ma_200, vol_30d, drawdown
    FROM v_price_metrics
    ORDER BY symbol, trade_date DESC
),
latest_rank AS (
    SELECT DISTINCT ON (symbol)
        symbol, ret_1w, ret_1m, ret_3m, rank_1m
    FROM v_returns_rank
    ORDER BY symbol, trade_date DESC
),
year_range AS (
    SELECT symbol,
           MAX(high)   AS high_52w,
           MIN(low)    AS low_52w,
           AVG(volume) AS avg_volume_1y
    FROM daily_prices
    WHERE trade_date >= (SELECT MAX(trade_date) FROM daily_prices) - INTERVAL '365 days'
    GROUP BY symbol
),
risk AS (
    SELECT symbol,
           AVG(daily_return) * 252                       AS ann_return,
           STDDEV_SAMP(daily_return) * SQRT(252)         AS ann_volatility,
           (AVG(daily_return) * 252) /
               NULLIF(STDDEV_SAMP(daily_return) * SQRT(252), 0) AS sharpe_rf0,
           MIN(dd.drawdown)                              AS max_drawdown
    FROM (SELECT symbol, daily_return, drawdown FROM v_price_metrics) dd
    GROUP BY symbol
)
SELECT
    s.symbol, s.name, s.sector,
    m.as_of, m.close AS last_close, m.volume AS last_volume, m.daily_return,
    r.ret_1w, r.ret_1m, r.ret_3m, r.rank_1m,
    m.ma_30, m.ma_50, m.ma_200,
    m.vol_30d, m.drawdown AS current_drawdown,
    y.high_52w, y.low_52w, y.avg_volume_1y,
    k.ann_return, k.ann_volatility, k.sharpe_rf0, k.max_drawdown
FROM stocks s
JOIN latest_metrics m USING (symbol)
LEFT JOIN latest_rank r USING (symbol)
LEFT JOIN year_range y USING (symbol)
LEFT JOIN risk k USING (symbol);

CREATE UNIQUE INDEX idx_mv_stock_summary_symbol ON mv_stock_summary (symbol);
