-- Phase 3: ML outputs (idempotent)
CREATE TABLE IF NOT EXISTS model_runs (
    id          BIGSERIAL PRIMARY KEY,
    symbol      TEXT NOT NULL,
    model_name  TEXT NOT NULL,           -- xgb_direction / xgb_return / xgb_volatility / iso_forest
    trained_at  TIMESTAMPTZ DEFAULT now(),
    train_start DATE,
    train_end   DATE,
    n_samples   INT,
    metrics     JSONB,
    params      JSONB
);

-- latest forecast per symbol/model
CREATE TABLE IF NOT EXISTS predictions (
    symbol        TEXT NOT NULL,
    as_of_date    DATE NOT NULL,
    model_name    TEXT NOT NULL,
    horizon_days  INT,
    pred_value    DOUBLE PRECISION,      -- next-day return OR 5d forward annualised volatility
    pred_prob_up  DOUBLE PRECISION,      -- direction model only
    run_id        BIGINT REFERENCES model_runs(id),
    created_at    TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (symbol, as_of_date, model_name)
);

-- out-of-sample (walk-forward) predictions: powers "forecast vs actual" charts
CREATE TABLE IF NOT EXISTS oof_predictions (
    symbol     TEXT NOT NULL,
    trade_date DATE NOT NULL,
    model_name TEXT NOT NULL,
    pred       DOUBLE PRECISION,
    actual     DOUBLE PRECISION,
    PRIMARY KEY (symbol, trade_date, model_name)
);

CREATE TABLE IF NOT EXISTS anomalies (
    symbol        TEXT NOT NULL,
    trade_date    DATE NOT NULL,
    anomaly_score DOUBLE PRECISION,
    reason        TEXT,
    detected_at   TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (symbol, trade_date)
);

CREATE OR REPLACE VIEW v_latest_predictions AS
SELECT DISTINCT ON (symbol, model_name)
       symbol, model_name, as_of_date, horizon_days, pred_value, pred_prob_up
FROM predictions
ORDER BY symbol, model_name, as_of_date DESC;

CREATE OR REPLACE VIEW v_model_scorecard AS
SELECT DISTINCT ON (symbol, model_name)
       symbol, model_name, trained_at, n_samples, metrics
FROM model_runs
ORDER BY symbol, model_name, trained_at DESC;
