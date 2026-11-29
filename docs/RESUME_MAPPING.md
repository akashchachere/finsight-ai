# Resume ↔ repository mapping

Use this to make sure **every claim on your resume has proof in the repo**, and to prepare for interview questions.

## 0. Wording fixes (recommended)
| Current wording | Safer wording | Why |
|---|---|---|
| "Real-Time Financial Analytics" | "**Near-Real-Time** ..." | Data is polled every 5 min from Yahoo Finance; interviewers will ask |
| "stock price forecasting" | "next-day **return / direction** forecasting" | The models predict returns, not price levels |
| "Power BI dashboards" | keep **only if you build and commit the report** | The repo ships DAX, theme and a spec; the `.pbix` is yours to create |

## 1. Bullet → evidence

| # | Resume bullet | Where it lives | How to demo | Proof to commit |
|---|---|---|---|---|
| 1 | AI-powered platform: stock trends, prices, volumes, financial performance (Python, PostgreSQL) | `etl/`, `sql/schema.sql`, `sql/views.sql` | `make demo` or `make backfill`, then `make stats` | README + stats output |
| 2 | Automated ETL: ingestion, cleaning, validation, transformation, DB management | `etl/ingest.py`, `validate.py`, `load.py`, `scheduler.py`, `init_db.py`; tables `etl_logs`, `rejected_rows` | `make scheduler`; query `etl_logs` | `tests/test_validate.py`, a screenshot of `etl_logs` |
| 3 | Advanced SQL (joins, CTEs, window functions): performance, volatility, trends | `sql/views.sql` (LAG, rolling STDDEV, running MAX, RANK, DISTINCT ON, LATERAL), `sql/analytics_queries.sql` (self-join correlation, CTEs) | `psql -f sql/analytics_queries.sql` | screenshot of 2-3 query results |
| 4 | Power BI + Streamlit dashboards: KPIs, portfolio, market movements | `dashboards/streamlit_app.py`, `dashboards/powerbi/` | `make dashboard` | 3-4 screenshots in `docs/screenshots/`; **your** `FinSight.pbix` or PDF export |
| 5 | XGBoost + scikit-learn: forecasting, volatility, anomaly detection | `ml/features.py`, `train.py`, `anomaly.py` | `make ml`; open `reports/metrics_summary.csv` | `tests/test_features.py` (leakage test), metrics table in README |
| 6 | RAG AI analyst: LLMs, embeddings, pgvector, context-aware insights | `rag/` (chunker, providers, store, retriever, analyst) | `make ingest` then `python -m rag.ask "..."` | retrieval eval on real filings, 2-3 Q&A screenshots |
| 7 | FastAPI REST APIs connecting processing, ML, AI, dashboards | `api/` | `make api` -> http://localhost:8000/docs | Swagger screenshot, `make bench` table |

## 2. Resume bullets with numbers (fill the brackets from `make stats` / `make bench`)
Only claim what your own run shows; replace every `[ ]`.

- Engineered an ETL pipeline (Python, Pandas, PostgreSQL) ingesting **[N]** NSE stocks (**[Y]** years of daily data + 5-minute candles via scheduled polling) with null/duplicate/outlier validation, idempotent upserts and run logging.
- Wrote **[K]** SQL views using CTEs, window functions and LATERAL joins (rolling volatility, drawdown, MA crossovers, cross-sectional ranks) that feed the API, Streamlit and Power BI.
- Built walk-forward-validated XGBoost models (direction, next-day return, 5-day volatility) and an Isolation Forest anomaly detector; benchmarked against naive baselines (**[X]**% RMSE improvement on volatility; direction accuracy **[A]**% vs **[B]**% baseline).
- Developed a RAG financial analyst (pgvector hybrid vector + full-text retrieval, RRF, cited answers) over **[D]** filings / **[C]** chunks; retrieval hit@5 **[H]**% on **[Q]** labelled questions.
- Exposed **[E]** FastAPI endpoints (p95 latency **[L]** ms) consumed by a Streamlit dashboard and Power BI; CI with pytest ([T] tests) and pgvector service container.

## 3. Interview prep (short answers)
1. **How did you prevent data leakage?** Features use only data up to day *t*; targets use `shift(-k)`. A unit test recomputes features on truncated history and asserts identical values. Splits are walk-forward with a gap equal to the target horizon.
2. **Why do your models barely beat baselines?** Daily returns are close to a random walk. I report out-of-sample metrics against naive baselines; volatility is the one target with a real signal because it clusters.
3. **Why XGBoost?** Tabular data, small sample, non-linear interactions, strong regularisation options. I would try a linear/ridge baseline and a GARCH model for volatility next.
4. **Why walk-forward and not k-fold?** Shuffled folds let the model train on the future. `TimeSeriesSplit` preserves order.
5. **Why pgvector instead of a vector DB?** Data already lives in Postgres: one system, transactional ingestion, SQL filters (by symbol) and joins with market data. HNSW index gives fast approximate search at this scale.
6. **What is hybrid retrieval / RRF?** Run vector and keyword search separately, then merge rankings with `sum(1/(k+rank))`. It catches exact figures and names that embeddings blur.
7. **How do you reduce hallucinations?** Answer-only-from-context rules, numbered sources, citation validation (invalid `[Dn]` are dropped), `[DATA]` for numbers from SQL, "I don't know" when nothing is retrieved, and no LLM call without context.
8. **How is prompt injection handled?** Retrieved text is declared untrusted data inside the user message and the system prompt says to ignore instructions in it; there is a test. It is mitigation, not a guarantee.
9. **How would you scale this?** Partition `daily_prices` by date, move scheduling to Airflow/Prefect, stream intraday data (Kafka) instead of polling, cache API responses (Redis), batch embeddings.
10. **What would you improve?** Transaction-cost-aware backtests with a proper strategy layer, drift monitoring of models, more data sources (fundamentals), OCR for scanned filings, auth/rate-limiting on the API.

## 4. Pre-flight checklist before you share the link
- [ ] Ran on **real** data (`make backfill`), not only `make demo` (synthetic)
- [ ] Ingested ≥ 3 real filings; wrote ≥ 20 questions in `data/eval_questions.jsonl`; recorded hit@k
- [ ] 4+ screenshots in `docs/screenshots/` and linked in the README
- [ ] Power BI report built (or the Power BI bullet removed)
- [ ] Replaced `<YOUR NAME>` in `LICENSE` and the CI badge URL in the README
- [ ] CI is green on GitHub (Actions tab)
- [ ] 60-90 s demo video or GIF linked at the top of the README
- [ ] No API keys or copyrighted PDFs committed (`git status`, `.gitignore`)
- [ ] You can explain every file you list; run the project from a clean clone once
