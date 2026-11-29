"""Near real-time polling with APScheduler (NSE hours, IST)."""
import logging

from apscheduler.schedulers.blocking import BlockingScheduler

from . import run_etl

logging.basicConfig(level=logging.INFO)
sched = BlockingScheduler(timezone="Asia/Kolkata")

# every 5 min, Mon-Fri, 09:00-15:55 IST (market 09:15-15:30)
sched.add_job(lambda: run_etl.run("intraday"), "cron",
              day_of_week="mon-fri", hour="9-15", minute="*/5",
              id="intraday", max_instances=1, coalesce=True)
# end-of-day refresh
sched.add_job(lambda: run_etl.run("daily"), "cron",
              day_of_week="mon-fri", hour=16, minute=0, id="daily")

if __name__ == "__main__":
    logging.info("Scheduler started")
    sched.start()
