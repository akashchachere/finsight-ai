# Architecture

## System overview

```mermaid
flowchart LR
    YF["Yahoo Finance<br/>(yfinance)"] --> E1
    subgraph ETL["ETL: Python + Pandas + APScheduler"]
        E1["Extract<br/>daily + 5-min candles"] --> E2["Validate<br/>nulls, dupes, outliers"] --> E3["Idempotent<br/>upsert"]
    end
    E3 --> PG
    subgraph DB["PostgreSQL + pgvector"]
        PG[("Prices<br/>etl_logs")]
        VW["SQL views<br/>CTEs + window functions"]
        PRED[("Predictions<br/>anomalies")]
        VEC[("doc_chunks<br/>vector + tsvector")]
        PG --> VW
    end
    VW --> ML
    subgraph MLG["ML: scikit-learn + XGBoost"]
        ML["Features, walk-forward CV<br/>XGBoost, Isolation Forest"]
    end
    ML --> PRED
    DOCS["Filings and transcripts<br/>(PDF, TXT)"] --> CH["Chunk + embed"] --> VEC
    VEC --> RET["Hybrid retrieval<br/>vector + full-text, RRF"]
    VW --> API
    PRED --> API
    RET --> API
    API["FastAPI<br/>REST + /ask"] <--> LLM["LLM<br/>Ollama / OpenAI / Anthropic"]
    API --> ST["Streamlit dashboard"]
    DB --> PBI["Power BI"]
```

## Data model

```mermaid
erDiagram
    stocks ||--o{ daily_prices : has
    stocks ||--o{ intraday_prices : has
    stocks ||--o{ predictions : "forecast for"
    stocks ||--o{ oof_predictions : "backtest of"
    stocks ||--o{ anomalies : "flagged in"
    model_runs ||--o{ predictions : produced
    documents ||--o{ doc_chunks : "split into"
    stocks {
        text symbol PK
        text name
        text sector
    }
    daily_prices {
        text symbol PK
        date trade_date PK
        numeric close
        numeric adj_close
        bigint volume
        boolean is_outlier
    }
    intraday_prices {
        text symbol PK
        timestamptz ts PK
        numeric close
    }
    model_runs {
        bigint id PK
        text model_name
        jsonb metrics
    }
    predictions {
        text symbol PK
        date as_of_date PK
        text model_name PK
        float pred_value
        float pred_prob_up
    }
    oof_predictions {
        text symbol PK
        date trade_date PK
        text model_name PK
        float pred
        float actual
    }
    anomalies {
        text symbol PK
        date trade_date PK
        float anomaly_score
        text reason
    }
    documents {
        bigint id PK
        text symbol
        text sha256
    }
    doc_chunks {
        bigint id PK
        bigint document_id FK
        vector embedding
        tsvector tsv
    }
```
`etl_logs` and `rejected_rows` record every ETL run and every row that failed validation. `documents.symbol`
is intentionally not a foreign key, so general market documents can be ingested too.

## Request flow for `POST /ask`

1. Detect stocks mentioned in the question (or use the `symbol` field).
2. Pull live context from SQL (`mv_stock_summary`, latest forecasts + their out-of-sample scorecard, recent anomalies) -> `[DATA]`.
3. Embed the question; run **vector** search (pgvector, cosine) and **full-text** search (`tsvector`); fuse with Reciprocal Rank Fusion -> `[D1..Dk]`.
4. Prompt the LLM with the numbered passages + `[DATA]`; rules: answer only from context, cite every claim, treat context as untrusted.
5. Keep only citations that map to real retrieved passages; return `answer`, `sources`, flags.

## Key design decisions

| Decision | Reason | Trade-off |
|---|---|---|
| Analytics logic lives in SQL views | One definition reused by API, Streamlit and Power BI | Logic is in SQL, not Python unit tests |
| Materialized `mv_stock_summary` | Dashboard queries are O(stocks), not O(prices) | Needs a refresh after each ETL run (automated) |
| Idempotent upserts + sha256 doc hashes | Safe re-runs, no duplicates | Slightly slower inserts |
| Walk-forward CV with a gap + leakage unit test | Random splits leak the future into the past | Fewer training rows in early folds |
| Every model compared with a naive baseline | A model that cannot beat "predict 0" is worthless | Honest results look unimpressive |
| Dashboard talks only to the API | Clean layering, one place for validation | One extra network hop |
| Provider-agnostic LLM/embeddings over plain HTTP | Swap Ollama/OpenAI/Anthropic with an env var | No streaming/tool-use conveniences of SDKs |
| Hybrid retrieval (vector + keyword) | Embeddings miss exact numbers and names | Two queries per question |

## Known limitations
- Yahoo Finance data is delayed and rate-limited: this is **near-real-time** (5-minute polling), not tick data.
- Daily stock direction is close to unpredictable; expect ~50-53% accuracy. Volatility is the most forecastable target.
- Token counts in chunking are word-based approximations. Scanned PDFs need OCR before ingestion.
- Changing the embedding model/dimension requires re-ingesting documents.
- Portfolio risk uses current weights held constant over the lookback.
