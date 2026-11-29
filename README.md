<img width="1500" height="1000" alt="synthetic_5_ai_analyst" src="https://github.com/user-attachments/assets/6a3eb5b0-45dc-4711-ae2c-dcf4bb6adaf3" /># FinSight AI: Near-Real-Time Financial Analytics & AI Platform

[![CI](https://github.com/<akashchachere>/finsight-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/<YOUR-USER>/finsight-ai/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green)

End-to-end analytics platform for equities: **ETL → PostgreSQL analytics → ML forecasting & anomaly detection → REST API → dashboards → RAG financial analyst**.
It ingests market data on a schedule, computes risk/return analytics in SQL, trains walk-forward-validated models,
and answers questions by combining filing excerpts (pgvector) with live database numbers.

> **Honesty note.** Data comes from Yahoo Finance (delayed, 5-minute polling = *near*-real-time). Daily price direction is
> close to unpredictable; every model here is reported **out-of-sample against naive baselines**, and the UI warns when a
> model has no edge. Nothing in this repository is investment advice.

<!-- Add your screenshots, then uncomment:
| Market overview | Stock explorer |
|---|---|
| ![overview](docs/screenshots/overview.png) | ![explorer](docs/screenshots/explorer.png) |
| Forecasts | AI analyst |
| ![forecasts](docs/screenshots/forecasts.png) | ![analyst](docs/screenshots/analyst.png) |
-->

## Architecture

```mermaid
flowchart LR
    YF["Yahoo Finance"] --> ETL["ETL<br/>validate + upsert"] --> PG[("PostgreSQL<br/>+ pgvector")]
    PG --> SQL["SQL views<br/>CTEs, window functions"]
    SQL --> ML["ML<br/>XGBoost, Isolation Forest"] --> PG
    DOCS["Filings (PDF)"] --> RAG["Chunk, embed,<br/>hybrid retrieval"] --> PG
    SQL --> API["FastAPI"]
    PG --> API
    API <--> LLM["LLM<br/>Ollama / OpenAI / Anthropic"]
    API --> ST["Streamlit"]
    PG --> PBI["Power BI"]
```
Full diagrams, data model and design decisions: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Features
| Layer | What it does |
|---|---|
| **ETL** | yfinance ingestion (5y daily + 5-min candles), validation (nulls, duplicates, non-positive prices, `high<low`), outlier flags, rejected-row quarantine, idempotent upserts, run logging, APScheduler polling in NSE hours |
| **SQL analytics** | Returns (`LAG`), MA 7/30/50/200, rolling volatility, drawdown, cross-sectional `RANK`, MA crossovers, volume spikes, correlation self-join, VWAP, materialized summary |
| **ML** | 27 leakage-safe features; XGBoost for direction, next-day return and 5-day volatility; Isolation Forest anomalies with reasons; walk-forward CV + baselines + sanity backtest |
| **API** | 11 FastAPI endpoints (screener, analytics, quotes, forecasts, anomalies, `/ask`), Pydantic schemas, parameterised SQL, health check |
| **Dashboards** | Streamlit (overview, explorer with candlesticks, forecasts, portfolio risk, AI chat) and a Power BI spec with DAX measures |
| **RAG analyst** | PDF → chunks → embeddings → pgvector (HNSW) + full-text, RRF fusion, live SQL context, cited answers, injection guard, provider-agnostic LLM |
| **Engineering** | 49 tests (incl. leakage and DB/pgvector integration), ruff, GitHub Actions with a pgvector service, Docker Compose, Makefile |

## Quickstart

**A. Try it in 2 minutes, no internet or API keys (synthetic data)**
```bash
pip install -r requirements.txt
docker compose up -d db          # PostgreSQL + pgvector
cp .env.example .env
make demo                        # schema + SYNTHETIC prices + views + ML
make api                         # terminal 2 -> http://localhost:8000/docs
make dashboard                   # terminal 3 -> http://localhost:8501
```

**B. Real market data**
```bash
make init && make backfill       # edit SYMBOLS in .env first (NSE: RELIANCE.NS, TCS.NS, ...)
make ml
make scheduler                   # near-real-time polling (leave running)
```

**C. RAG analyst** (free, local; or set `LLM_PROVIDER=openai|anthropic` in `.env`)
```bash
ollama pull nomic-embed-text && ollama pull llama3.1:8b
# put PDFs in data/docs/<SYMBOL>/ e.g. data/docs/TCS.NS/annual_report_2024.pdf
make ingest
python -m rag.ask "What did management say about margins?" --symbol TCS.NS
```

**D. Everything in Docker**: `make docker-up` (db + api + dashboard on :8000 / :8501).

`make help` lists all commands. On Windows without `make`, run the underlying commands from the Makefile (use WSL or Git Bash).

## API at a glance
`GET /health` · `/stocks` · `/stocks/{symbol}` · `/stocks/{symbol}/prices` · `/stocks/{symbol}/analytics` · `/stocks/{symbol}/quote` ·
`/market/overview` · `/predict/{symbol}` · `/predict/{symbol}/history` · `/anomalies` · `POST /ask`

## Project layout
```
etl/         ingestion, validation, loading, scheduler, init_db
sql/         schema, analytics views, ML schema, ad-hoc analytics queries
ml/          features, walk-forward training, anomaly detection, persistence
rag/         loader, chunker, providers, pgvector store, hybrid retriever, analyst
api/         FastAPI app, routers, Pydantic schemas
dashboards/  Streamlit app + Power BI kit (DAX, theme, spec)
scripts/     seed_demo_data, stats, benchmark_api
tests/       unit + integration tests
docs/        architecture, resume mapping, per-phase notes, screenshots
```

## Methodology & limitations
- **No look-ahead**: features at day *t* use data ≤ *t*; targets use `shift(-k)`; a unit test enforces it. Splits are walk-forward with a gap.
- **Baselines first**: majority-class and "yesterday's sign" for direction, zero for returns, realised volatility for volatility forecasts.
- **Expect modest results**: ~50-53% direction accuracy on real data. Volatility is the forecastable part.
- Demo data (`make demo`, `data/sample_docs/DEMO.NS`) is **synthetic/fictional**, for testing only.
- Token counts are word-based approximations; scanned PDFs need OCR; changing the embedding model needs a re-ingest.

## Testing & quality
```bash
make test      # pytest: unit + integration (DB/pgvector tests auto-skip if unavailable)
make lint      # ruff
make bench     # API latency p50/p95
make stats     # rows, date ranges, models, chunks
```
## Output 
<img width="1500" height="2100" alt="synthetic_1_market_overview" src="https://github.com/user-attachments/assets/362d48df-a425-4587-b4ae-558fa62e186a" />
<img width="1500" height="1700" alt="synthetic_2_stock_explorer" src="https://github.com/user-attachments/assets/bc3cad04-0e4c-4767-8570-49acf0588505" />
<img width="1500" height="1700" alt="synthetic_3_forecasts" src="https://github.com/user-attachments/assets/61a69c27-51b1-4d67-a93b-73329da790d4" />
<img width="1500" height="2200" alt="synthetic_4_portfolio" src="https://github.com/user-attachments/assets/e8950828-4913-4ce5-9166-9132b2c36a49" />
<img width="1500" height="1000" alt="synthetic_5_ai_analyst" src="https://github.com/user-attachments/assets/f4d10348-bfe5-4edd-824e-7af99c8a033c" />


## Docs
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/DETAILS.md`](docs/DETAILS.md) (phase-by-phase notes) ·
[`docs/RESUME_MAPPING.md`](docs/RESUME_MAPPING.md) (bullet → evidence, interview prep) · [`dashboards/powerbi/README.md`](dashboards/powerbi/README.md)

## License
MIT. Market data © its providers; use per their terms.
