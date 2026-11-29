# FinSight AI: Power BI report

Power BI Desktop is Windows-only and `.pbix` files are binary, so this folder gives you everything
to build the report in ~1 hour and a spec to follow. Commit your finished `FinSight.pbix`
(or at least screenshots) next to this file.

## 1. Connect to PostgreSQL
1. `docker compose up -d` and make sure the ETL, `python -m etl.apply_sql` and `python -m ml.run_ml` have run.
2. Power BI Desktop > **Get data > PostgreSQL database** > Server `localhost:5432`, Database `finsight`,
   **Import** mode. Credentials: Database > user `finsight` / password `finsight`.
3. Select the objects listed in `connection.pq` (views, not raw tables, so all the SQL logic is reused) and rename them as shown.
4. Home > **Transform data**: confirm types (dates = Date, ratios = Decimal).
5. Apply the theme: View > Themes > Browse for themes > `finsight_theme.json`.

> Why views? The heavy lifting (LAG, rolling volatility, drawdown, ranking) already lives in SQL
> (Phase 2). Power BI only visualises it; DAX stays small and fast.

## 2. Model
```
Stocks[symbol] 1 ──* PriceMetrics[symbol]        DimDate[Date] 1 ──* PriceMetrics[trade_date]
Stocks[symbol] 1 ──1 StockSummary[symbol]
Stocks[symbol] 1 ──* Anomalies / LatestPredictions / OOFPredictions / ReturnsRank / MonthlyReturns [symbol]
```
Single-direction filters from `Stocks` and `DimDate`. Create `DimDate` and the measures from `measures.dax`.

## 3. Page 1: Market overview
| Visual | Fields |
|---|---|
| 4 KPI cards | `Stocks Tracked`, `Avg 1M Return (all stocks)`, `Avg Volatility (all stocks)`, `Subtitle` |
| Bar chart (sorted) | Axis `StockSummary[symbol]`, Value `StockSummary[ret_1m]`; conditional colour: green >= 0, red < 0 |
| Scatter | X `ann_volatility`, Y `ann_return`, Details `symbol`, Colour `sharpe_rf0` (diverging) |
| Table (screener) | symbol, name, sector, last_close, ret_1w/1m/3m, vol_30d, sharpe_rf0; data bars on ret_1m |
| Matrix: monthly returns heatmap | Rows `symbol`, Columns `month` (Month), Values `monthly_return`; conditional background colours |
| Slicers | Sector, Date range (`DimDate[Date]`) |

## 4. Page 2: Volatility & risk
| Visual | Fields |
|---|---|
| Slicer | single-select `Stocks[symbol]` |
| KPI cards | `Annualised Volatility`, `Current Vol 30d`, `Max Drawdown`, `Current Drawdown`, `Sharpe (rf=0)`, `Volume Spike Days` |
| Line chart | Axis `DimDate[Date]`, Values `PriceMetrics[vol_30d]` |
| Area chart | `PriceMetrics[drawdown]` over date (red) |
| Line chart (price) | `close`, `ma_50`, `ma_200` |
| Table | recent `Crossovers` (golden/death cross) and `Anomalies` (date, reason, score) |

## 5. Page 3 (optional): Model scorecard
Cards for `Direction Accuracy`, `Naive Baseline Accuracy`, `Edge vs Baseline (pp)`;
line chart of `OOFPredictions` pred vs actual for `xgb_return`; table from `LatestPredictions`.
Add a text box: *"Out-of-sample, walk-forward. Not investment advice."*

## 6. Refresh
Desktop: Home > Refresh. Publishing + scheduled refresh to the Power BI Service needs an
**on-premises data gateway** because the DB is local. For a demo, record a short GIF/video instead.

## 7. Portfolio checklist
- [ ] 2-3 screenshots in `docs/` and linked from the main README
- [ ] `FinSight.pbix` committed (use Git LFS if > 50 MB) or exported PDF of the report
- [ ] Mention in the resume bullet: "Power BI dashboards on PostgreSQL views (DAX measures, drill-through)"
