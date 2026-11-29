# Detailed notes, phase by phase

> Reference material for each build phase (ETL, SQL, ML, API, dashboards, RAG). The project overview is in the root README.

---
# FinSight AI - Phase 1: Setup + ETL

## Run
```bash
cp .env.example .env
docker compose up -d                 # PostgreSQL + pgvector, schema auto-created
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m etl.run_etl --mode backfill   # 5y daily + recent 5m candles
python -m etl.scheduler                 # near real-time polling (keep running)
pytest -q
```

## Check data
```bash
docker exec -it finsight_db psql -U finsight -d finsight -c "SELECT symbol, count(*), min(trade_date), max(trade_date) FROM daily_prices GROUP BY 1;"
docker exec -it finsight_db psql -U finsight -d finsight -c "SELECT * FROM etl_logs ORDER BY id DESC LIMIT 10;"
```

## Notes
- Validation: nulls, duplicates, non-positive price, negative volume, high<low -> rows go to `rejected_rows`; >20% 1-day moves are flagged `is_outlier` (kept).
- Upserts are idempotent, so re-running ETL is safe.
- yfinance intraday data is delayed/limited, so call it "near real-time", not "real-time".

---
# Phase 2: SQL analytics

```bash
python -m etl.apply_sql      # create views + refresh (also runs automatically after backfill/daily ETL)
docker exec -i finsight_db psql -U finsight -d finsight < sql/analytics_queries.sql
```

| Object | What it gives |
|---|---|
| `v_daily_returns` | daily + log returns via `LAG` |
| `v_price_metrics` | MA 7/30/50/200, 30d annualised volatility, drawdown, volume ratio |
| `v_returns_rank` | 1w/1m/3m returns + `RANK()` per date |
| `v_monthly_returns` | month-end returns (seasonality) |
| `v_ma_crossovers`, `v_volume_spikes` | golden/death cross, volume spike signals |
| `v_latest_quote`, `v_intraday_vwap` | live board from 5m candles |
| `mv_stock_summary` | one row per stock: returns, 52w range, Sharpe (rf=0), max drawdown |

---
# Phase 3: Machine learning

```bash
pip install -r requirements.txt
python -m ml.run_ml --task all          # train + store forecasts + detect anomalies
python -m ml.run_ml --symbols TCS.NS    # single stock
pytest -q                               # includes a look-ahead (data leakage) test
```

**Models (per stock)**
| Model | Target | Baseline it must beat |
|---|---|---|
| `xgb_direction` | next-day up/down | train-majority class, "repeat yesterday's sign" |
| `xgb_return` | next-day return | predicting 0 |
| `xgb_volatility` | next-5-day realised vol (annualised) | past 5d / 20d realised vol |
| Isolation Forest | anomalous days (gap, volume spike, range, vol jump) | - |

**Methodology**
- 27 features: lagged returns, SMA ratios, RSI(14), MACD, rolling volatility, volume ratio, range, gap, Bollinger %B.
- Walk-forward `TimeSeriesSplit` with a 5-day gap (no random split); metrics only from out-of-fold predictions.
- A unit test proves features at day *t* use only data up to *t*.
- A long-or-flat backtest with 10 bps costs is a sanity check, not a trading strategy.
- Outputs go to `predictions`, `oof_predictions` (forecast-vs-actual charts), `anomalies`, `model_runs` (metrics JSONB).

**Limitations (be upfront in the README/interview)**
Daily stock direction is close to a coin flip; expect accuracy near 50-53% and AUC near 0.5. Volatility is the most predictable target. Past performance on a backtest does not imply future returns.

---
# Phase 4: FastAPI

```bash
uvicorn api.main:app --reload            # http://localhost:8000/docs  (Swagger UI)
docker compose up -d --build             # db + api together
pytest -q tests/test_api.py
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | DB connectivity, latest data timestamps, last ETL status (503 if DB down) |
| `GET /stocks?sector=&sort_by=&desc=&limit=` | Screener from `mv_stock_summary` |
| `GET /stocks/{symbol}` | Summary: returns, 52w range, Sharpe, drawdown |
| `GET /stocks/{symbol}/prices?start=&end=&limit=` | OHLCV history |
| `GET /stocks/{symbol}/analytics?days=` | MA 7/30/50/200, volatility, drawdown, volume ratio |
| `GET /stocks/{symbol}/quote` | Near real-time price + VWAP (5m candles) |
| `GET /market/overview` | Top gainers/losers, most volatile |
| `GET /predict/{symbol}` | Latest forecasts + out-of-sample accuracy vs baselines |
| `GET /predict/{symbol}/history?model=` | Forecast vs actual (walk-forward) |
| `GET /anomalies?symbol=&since=` | Isolation-Forest flagged days with reasons |
| `POST /ask` | Placeholder (501) until the RAG analyst in Phase 6 |

```bash
curl localhost:8000/predict/TCS.NS
curl "localhost:8000/stocks?sort_by=sharpe_rf0&limit=5"
```

Design notes: parameterised SQL only; sort columns come from an enum whitelist (no SQL injection);
missing views return a helpful 503; the API image contains only `api/` + `etl/` (no ML libraries).

---
# Phase 5: Dashboards

```bash
# API must be running (uvicorn api.main:app) or use docker compose
streamlit run dashboards/streamlit_app.py       # http://localhost:8501
docker compose up -d --build                    # db + api + dashboard (8501)
pytest -q tests/test_dashboard.py
```

**Streamlit pages** (data comes only through the REST API):
| Page | Highlights |
|---|---|
| Market overview | KPIs, gainers/losers/most volatile, risk-return scatter, screener, latest anomalies |
| Stock explorer | Candlestick + MA50/200 + volume, anomaly markers, volatility & drawdown, live 5m quote + VWAP, CSV download |
| Forecasts | Probability gauge, return & volatility forecasts, out-of-sample scorecard vs baselines, forecast-vs-actual chart |
| Portfolio | Editable holdings, P&L, allocation, volatility, Sharpe, max drawdown, 1-day VaR, correlation heatmap |
| AI analyst | Chat box wired to `POST /ask` (answers once Phase 6 is added) |

**Power BI**: see `dashboards/powerbi/` (connection queries, DAX measures, theme, page-by-page spec).

Notes: the dashboard warns when a model does *not* beat its naive baseline; portfolio risk uses today's
weights held constant over the lookback (stated on the page); cached API calls refresh every 60 s.

---
# Phase 6: RAG Financial Analyst

```bash
# 1) pick a provider (see .env.example). Default = local Ollama, free:
ollama pull nomic-embed-text && ollama pull llama3.1:8b
# 2) ingest filings (PDF/TXT). Folder name = ticker.
python -m rag.ingest data/docs --doc-type annual_report
python -m rag.ingest --list
# 3) ask
python -m rag.ask "What did management say about margins?" --symbol TCS.NS
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question":"How volatile is TCS and what did management say about demand?"}'
# 4) evaluate retrieval
python -m rag.eval data/eval_questions.jsonl
```

**Pipeline**: PDF -> page-aware text -> sentence-based chunks (~600 tokens, ~80 overlap, page numbers kept)
-> embeddings -> `doc_chunks.embedding vector(768)` (HNSW, cosine) + generated `tsvector` (GIN)
-> **hybrid retrieval** (vector + keyword, Reciprocal Rank Fusion) -> prompt with numbered passages
**plus live SQL/ML data** (`mv_stock_summary`, forecasts, anomalies) -> LLM -> cited answer (`[D1]`, `[DATA]`).

| Design choice | Why |
|---|---|
| Provider-agnostic (`ollama` / `openai` / `anthropic` / `none`) over plain HTTP | swap models by env var, no SDK lock-in |
| Hybrid search + RRF | pure embeddings miss exact numbers/names; keywords catch them |
| SQL data injected as `[DATA]` | answers like "how volatile is X *and* what did management say" mix both worlds |
| Citation validation | only `[Dn]` that map to retrieved passages are returned as sources |
| Prompt-injection guard | document text is declared untrusted data; tested |
| sha256 de-duplication | re-running ingest is idempotent |
| `LLM_PROVIDER=none` | extractive mode: returns best passages, no generation (offline demo) |

**Limitations to mention honestly**: token counts are word-based approximations; scanned PDFs need OCR;
changing the embedding model/dimension requires re-ingesting; small local LLMs can paraphrase numbers
imprecisely, so the answer is always shown with its sources; not investment advice.
`data/sample_docs/DEMO.NS` is a *fictional* transcript for testing the pipeline only.
