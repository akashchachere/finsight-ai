import os

from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://finsight:finsight@localhost:5432/finsight",
)
SYMBOLS = [s.strip() for s in os.getenv(
    "SYMBOLS", "RELIANCE.NS,TCS.NS,INFY.NS,HDFCBANK.NS,ICICIBANK.NS"
).split(",") if s.strip()]
DAILY_PERIOD = os.getenv("DAILY_PERIOD", "5y")
INTRADAY_INTERVAL = os.getenv("INTRADAY_INTERVAL", "5m")
OUTLIER_RETURN_THRESHOLD = float(os.getenv("OUTLIER_RETURN_THRESHOLD", "0.20"))
