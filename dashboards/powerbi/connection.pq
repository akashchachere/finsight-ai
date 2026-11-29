// Power BI: Get Data > Blank Query > Advanced Editor > paste one block per table.
// Requires the Npgsql provider (installed by the Power BI PostgreSQL connector prompt).
// Use Import mode (fast, works offline). Change host/port/db if needed.

// ---- PriceMetrics  (rename the query to: PriceMetrics) ----
let
    Source = PostgreSQL.Database("localhost:5432", "finsight"),
    Data   = Source{[Schema = "public", Item = "v_price_metrics"]}[Data],
    Typed  = Table.TransformColumnTypes(Data, {
        {"trade_date", type date}, {"close", type number}, {"daily_return", type number},
        {"ma_7", type number}, {"ma_30", type number}, {"ma_50", type number}, {"ma_200", type number},
        {"vol_30d", type number}, {"drawdown", type number}, {"volume_ratio", type number}})
in
    Typed

// Repeat the first two lines for each of these (Schema "public"):
//   mv_stock_summary   -> StockSummary
//   v_returns_rank     -> ReturnsRank
//   v_monthly_returns  -> MonthlyReturns
//   v_ma_crossovers    -> Crossovers
//   v_latest_quote     -> LatestQuote
//   v_latest_predictions -> LatestPredictions
//   oof_predictions    -> OOFPredictions
//   anomalies          -> Anomalies
//   stocks             -> Stocks
