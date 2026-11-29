.DEFAULT_GOAL := help
PY ?= python
SYMBOLS ?=

.PHONY: help install db-up db-down init backfill intraday scheduler views ml ingest api dashboard demo stats bench test lint docker-up

help:  ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## install python dependencies
	$(PY) -m pip install -r requirements.txt

db-up:  ## start PostgreSQL + pgvector (docker)
	docker compose up -d db

db-down:  ## stop containers
	docker compose down

init:  ## create all tables, views and ML/RAG schemas
	$(PY) -m etl.init_db

backfill:  ## load 5y daily + recent 5m candles from Yahoo Finance
	$(PY) -m etl.run_etl --mode backfill

intraday:  ## one near-real-time poll
	$(PY) -m etl.run_etl --mode intraday

scheduler:  ## keep polling during NSE hours (5 min) + daily refresh
	$(PY) -m etl.scheduler

views:  ## (re)apply SQL views and refresh the summary
	$(PY) -m etl.apply_sql

ml:  ## train models, store forecasts, detect anomalies
	$(PY) -m ml.run_ml --task all

ingest:  ## ingest PDFs from data/docs into pgvector
	$(PY) -m rag.ingest data/docs

api:  ## run the REST API on :8000
	uvicorn api.main:app --reload

dashboard:  ## run the Streamlit dashboard on :8501
	streamlit run dashboards/streamlit_app.py

demo:  ## SYNTHETIC data end-to-end (no internet needed): init + seed + views + ML
	$(PY) -m etl.init_db
	$(PY) -m scripts.seed_demo_data

stats:  ## row counts / date ranges (numbers for your resume)
	$(PY) -m scripts.stats

bench:  ## API latency p50/p95 (API must be running)
	$(PY) -m scripts.benchmark_api

test:  ## run the test suite
	$(PY) -m pytest -q

lint:  ## ruff
	ruff check .

docker-up:  ## whole stack: db + api + dashboard
	docker compose up -d --build
