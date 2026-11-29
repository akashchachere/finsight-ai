CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS stocks (
    symbol     TEXT PRIMARY KEY,
    name       TEXT,
    exchange   TEXT,
    sector     TEXT,
    currency   TEXT,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS daily_prices (
    symbol     TEXT NOT NULL REFERENCES stocks(symbol),
    trade_date DATE NOT NULL,
    open       NUMERIC(14,4),
    high       NUMERIC(14,4),
    low        NUMERIC(14,4),
    close      NUMERIC(14,4),
    adj_close  NUMERIC(14,4),
    volume     BIGINT,
    is_outlier BOOLEAN DEFAULT FALSE,
    loaded_at  TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (symbol, trade_date)
);
CREATE INDEX IF NOT EXISTS idx_daily_date ON daily_prices (trade_date);

-- near real-time candles (5m)
CREATE TABLE IF NOT EXISTS intraday_prices (
    symbol    TEXT NOT NULL REFERENCES stocks(symbol),
    ts        TIMESTAMPTZ NOT NULL,
    open      NUMERIC(14,4),
    high      NUMERIC(14,4),
    low       NUMERIC(14,4),
    close     NUMERIC(14,4),
    volume    BIGINT,
    loaded_at TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (symbol, ts)
);

CREATE TABLE IF NOT EXISTS rejected_rows (
    id          BIGSERIAL PRIMARY KEY,
    symbol      TEXT,
    source      TEXT,
    row_key     TEXT,
    reason      TEXT,
    raw         JSONB,
    rejected_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS etl_logs (
    id            BIGSERIAL PRIMARY KEY,
    mode          TEXT,
    symbol        TEXT,
    started_at    TIMESTAMPTZ,
    finished_at   TIMESTAMPTZ DEFAULT now(),
    rows_fetched  INT DEFAULT 0,
    rows_loaded   INT DEFAULT 0,
    rows_rejected INT DEFAULT 0,
    status        TEXT,
    message       TEXT
);
