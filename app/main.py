import os
import logging
from fastapi import FastAPI
from services.routes import router
from services import config

# Configure logging
# logging.basicConfig(level=logging.INFO, 
#                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
# logger = logging.getLogger(__name__)

# # Centralized config already loads .env; log diagnostics
# diag = config.diagnostics()
# for k, meta in diag.items():
#     if meta.get("present"):
#         logger.info(f"Config: {k} present ({meta.get('value','masked') if 'value' in meta else 'masked'})")
#     else:
#         logger.warning(f"Config: {k} MISSING")

app = FastAPI(title="Portfolio Agent API")

# Import and initialize daily refresh scheduler
from services.daily_refresh import schedule_daily_refresh
scheduler_thread = schedule_daily_refresh()
logging.info("📅 Daily market data refresh scheduler initialized")

app.include_router(router)

# @app.get("/")
# def root():
#     return {"message": "Portfolio Agent API is running"}

# @app.get("/refresh")
# def trigger_refresh():
#     """Manually trigger a market data refresh"""
#     from services.daily_refresh import refresh_market_data
#     import threading
    
#     # Run refresh in a separate thread to avoid blocking the request
#     def run_refresh():
#         return refresh_market_data()
    
#     refresh_thread = threading.Thread(target=run_refresh, daemon=False)
#     refresh_thread.start()
    
#     return {
#         "status": "started", 
#         "message": "Market data refresh started in background. Check logs for progress."
#     }

# @app.get("/refresh-status")
# def get_refresh_status():
#     """Get information about the refresh scheduler and database status"""
#     from services.daily_refresh import _get_last_refresh_date, MARKET_CLOSE_TIME_IST
#     from services.stock_metrics_db import metrics_db
#     import schedule
#     import datetime
#     import pytz
    
#     # Get current IST time
#     ist_now = datetime.datetime.now(pytz.timezone('Asia/Kolkata'))
    
#     # Get last refresh info
#     last_refresh = _get_last_refresh_date()
    
#     # Get database stats
#     db_stats = metrics_db.get_stats()
    
#     # Get scheduler info
#     jobs = schedule.jobs
#     next_runs = [job.next_run.strftime('%Y-%m-%d %H:%M:%S') if job.next_run else 'Not scheduled' for job in jobs]
    
#     return {
#         "current_time_ist": ist_now.strftime('%Y-%m-%d %H:%M:%S'),
#         "scheduled_refresh_time": MARKET_CLOSE_TIME_IST,
#         "last_refresh_date": str(last_refresh) if last_refresh else "Never",
#         "next_scheduled_runs": next_runs,
#         "total_scheduled_jobs": len(jobs),
#         "database_stats": db_stats,
#         "scheduler_active": len(jobs) > 0
#     }