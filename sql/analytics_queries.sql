-- Ad-hoc analytics (run in psql / DBeaver / pgAdmin). Good for README screenshots.

-- Q1. Top 5 gainers & losers over the last month (latest date)
WITH latest AS (SELECT MAX(trade_date) AS d FROM v_returns_rank)
SELECT symbol, ROUND((ret_1m * 100)::numeric, 2) AS ret_1m_pct, rank_1m
FROM v_returns_rank, latest
WHERE trade_date = latest.d AND ret_1m IS NOT NULL
ORDER BY rank_1m
LIMIT 5;

-- Q2. Risk/return table
SELECT symbol,
       ROUND((ann_return * 100)::numeric, 1)     AS ann_return_pct,
       ROUND((ann_volatility * 100)::numeric, 1) AS ann_vol_pct,
       ROUND(sharpe_rf0::numeric, 2)             AS sharpe,
       ROUND((max_drawdown * 100)::numeric, 1)   AS max_dd_pct
FROM mv_stock_summary
ORDER BY sharpe_rf0 DESC NULLS LAST;

-- Q3. Correlation of daily returns between stocks (last 1 year)
SELECT a.symbol AS stock_a, b.symbol AS stock_b,
       ROUND(CORR(a.daily_return, b.daily_return)::numeric, 3) AS correlation,
       COUNT(*) AS n_days
FROM v_daily_returns a
JOIN v_daily_returns b
  ON a.trade_date = b.trade_date AND a.symbol < b.symbol
WHERE a.trade_date >= CURRENT_DATE - INTERVAL '1 year'
GROUP BY a.symbol, b.symbol
HAVING COUNT(*) > 100
ORDER BY correlation DESC;

-- Q4. Most volatile stocks right now vs their own 1-year average (volatility regime)
WITH cur AS (
    SELECT DISTINCT ON (symbol) symbol, vol_30d
    FROM v_price_metrics WHERE vol_30d IS NOT NULL
    ORDER BY symbol, trade_date DESC
), avg1y AS (
    SELECT symbol, AVG(vol_30d) AS avg_vol
    FROM v_price_metrics
    WHERE trade_date >= CURRENT_DATE - INTERVAL '1 year'
    GROUP BY symbol
)
SELECT c.symbol,
       ROUND((c.vol_30d * 100)::numeric, 1) AS vol_now_pct,
       ROUND((a.avg_vol * 100)::numeric, 1) AS vol_1y_avg_pct,
       ROUND((c.vol_30d / NULLIF(a.avg_vol, 0))::numeric, 2) AS ratio
FROM cur c JOIN avg1y a USING (symbol)
ORDER BY ratio DESC;

-- Q5. Best and worst single days per stock
SELECT symbol,
       (ARRAY_AGG(trade_date ORDER BY daily_return DESC))[1] AS best_day,
       ROUND((MAX(daily_return) * 100)::numeric, 2)          AS best_pct,
       (ARRAY_AGG(trade_date ORDER BY daily_return ASC))[1]  AS worst_day,
       ROUND((MIN(daily_return) * 100)::numeric, 2)          AS worst_pct
FROM v_daily_returns
WHERE daily_return IS NOT NULL
GROUP BY symbol;

-- Q6. Seasonality: average return by calendar month
SELECT EXTRACT(MONTH FROM month)::int AS month_no,
       ROUND((AVG(monthly_return) * 100)::numeric, 2) AS avg_return_pct
FROM v_monthly_returns
WHERE monthly_return IS NOT NULL
GROUP BY 1 ORDER BY 1;

-- Q7. Sector comparison
SELECT sector,
       COUNT(*) AS n_stocks,
       ROUND((AVG(ret_3m) * 100)::numeric, 2)        AS avg_3m_return_pct,
       ROUND((AVG(ann_volatility) * 100)::numeric, 1) AS avg_vol_pct
FROM mv_stock_summary
GROUP BY sector ORDER BY avg_3m_return_pct DESC;

-- Q8. Recent crossover signals and volume spikes
SELECT * FROM v_ma_crossovers ORDER BY trade_date DESC LIMIT 10;
SELECT * FROM v_volume_spikes ORDER BY trade_date DESC LIMIT 10;

-- Q9. Live board (intraday)
SELECT q.symbol, q.last_ts, q.last_price,
       ROUND((q.change_pct * 100)::numeric, 2) AS change_pct,
       ROUND(v.vwap::numeric, 2) AS vwap
FROM v_latest_quote q
LEFT JOIN v_intraday_vwap v
  ON v.symbol = q.symbol AND v.session_date = (q.last_ts AT TIME ZONE 'Asia/Kolkata')::date
ORDER BY change_pct DESC;
