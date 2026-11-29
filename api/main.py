"""FinSight AI REST API.   Run: uvicorn api.main:app --reload   ->  http://localhost:8000/docs"""
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from sqlalchemy.exc import OperationalError, ProgrammingError

from .routers import anomalies, ask, health, market, predict, stocks

app = FastAPI(
    title="FinSight AI API",
    version="0.4.0",
    description="Market data, SQL analytics, ML forecasts, anomalies and (soon) a RAG financial analyst.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

for r in (health.router, stocks.router, market.router, predict.router, anomalies.router, ask.router):
    app.include_router(r)


@app.exception_handler(ProgrammingError)
async def missing_object(_: Request, exc: ProgrammingError):
    return JSONResponse(status_code=503, content={
        "detail": "Database objects missing. Run the ETL, `python -m etl.apply_sql` and `python -m ml.run_ml` first."})


@app.exception_handler(OperationalError)
async def db_down(_: Request, exc: OperationalError):
    return JSONResponse(status_code=503, content={"detail": "Database unavailable."})


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")
