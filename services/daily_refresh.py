"""
Daily market data refresh service

This module implements a scheduled daily refresh of market data
at Indian market closing time (3:30 PM IST).
"""

import os
import datetime
import time
import threading
import logging
import pandas as pd
import pytz
import schedule

from .market_data import fetch_nifty500_list_from_source, enrich_with_fundamentals
from .stock_metrics_db import metrics_db

# Global variables
LAST_REFRESH_FILE = os.path.join(os.path.dirname(__file__), "last_refresh.txt")
MARKET_CLOSE_TIME_IST = "15:30"  # 3:30 PM IST

def _convert_ist_to_local_time(ist_time_str):
    """
    Convert IST time to local system time for the schedule library.
    
    Args:
        ist_time_str (str): Time in HH:MM format (IST)
        
    Returns:
        str: Time in HH:MM format (local system time)
    """
    try:
        # Parse the IST time
        ist_time = datetime.datetime.strptime(ist_time_str, "%H:%M").time()
        
        # Create a datetime object for today at the IST time
        ist_tz = pytz.timezone('Asia/Kolkata')
        today = datetime.date.today()
        ist_datetime = ist_tz.localize(datetime.datetime.combine(today, ist_time))
        
        # Convert to local system timezone
        local_datetime = ist_datetime.astimezone()
        
        # Return in HH:MM format for the schedule library
        return local_datetime.strftime("%H:%M")
    except Exception as e:
        logging.error(f"❌ Error converting IST to local time: {e}")
        return ist_time_str  # Fallback to original

def _save_refresh_timestamp():
    """Save the current timestamp to the last refresh file"""
    now = datetime.datetime.now(pytz.timezone('Asia/Kolkata'))
    timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")
    
    try:
        with open(LAST_REFRESH_FILE, "w") as f:
            f.write(timestamp_str)
        logging.info(f"✅ Saved refresh timestamp: {timestamp_str}")
    except Exception as e:
        logging.error(f"❌ Failed to save refresh timestamp: {e}")

def _get_last_refresh_date():
    """Get the date of the last refresh from the file"""
    if not os.path.exists(LAST_REFRESH_FILE):
        return None
    
    try:
        with open(LAST_REFRESH_FILE, "r") as f:
            timestamp_str = f.read().strip()
        
        timestamp = datetime.datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S")
        return timestamp.date()
    except Exception as e:
        logging.error(f"❌ Failed to read refresh timestamp: {e}")
        return None

def refresh_market_data():
    """Refresh all market data by fetching fresh NIFTY 500 list and enriching it"""
    logging.info("🔄 Starting scheduled market data refresh for NIFTY 500")
    ist_now = datetime.datetime.now(pytz.timezone('Asia/Kolkata'))
    
    try:
        # 1. Fetch fresh NIFTY 500 list
        logging.info("📋 Step 1: Fetching NIFTY 500 list from NSE")
        fresh_data = fetch_nifty500_list_from_source()
        if fresh_data is None or fresh_data.empty:
            logging.error("❌ Failed to fetch NIFTY 500 list")
            return False
        
        logging.info(f"✅ Fetched {len(fresh_data)} stocks from NIFTY 500 list")

        # 2. Get all tickers from the fresh data
        if "Yahoo_Ticker" in fresh_data.columns:
            all_tickers = fresh_data["Yahoo_Ticker"].tolist()
        elif "Symbol" in fresh_data.columns:
            all_tickers = [f"{symbol}.NS" for symbol in fresh_data["Symbol"].tolist()]
        else:
            logging.error("❌ No ticker data found in NIFTY 500 list")
            return False
            
        logging.info(f"📊 Step 2: Fetching metrics for {len(all_tickers)} stocks and storing in SQLite database")
        
        # 3. Force refresh all NIFTY 500 stocks data in the database
        # This will fetch fresh data for all stocks and store in SQLite
        start_time = time.time()
        metrics_data = metrics_db.get_metrics_batch(all_tickers, force_refresh=True)
        elapsed_time = time.time() - start_time
        
        # Count successful vs failed fetches
        successful_count = 0
        error_count = 0
        
        for ticker, data in metrics_data.items():
            if "error" in data:
                error_count += 1
            else:
                successful_count += 1
        
        logging.info(f"✅ Step 2 completed in {elapsed_time:.2f} seconds")
        logging.info(f"📈 Successfully fetched: {successful_count} stocks")
        logging.info(f"⚠️ Failed to fetch: {error_count} stocks")
        
        # 4. Update the NIFTY 500 CSV with enriched data (optional backup)
        try:
            enriched_data = enrich_with_fundamentals()
            if enriched_data is not None and not enriched_data.empty:
                logging.info(f"💾 Updated NIFTY 500 CSV with {len(enriched_data)} records")
        except Exception as e:
            logging.warning(f"⚠️ Failed to update CSV backup: {e}")
            
        # 5. Reset expiration settings for next day (temporarily increased to 3 days for data availability)
        metrics_db.reset_expiration(max_age_days=3)
        
        # 6. Save the refresh timestamp
        _save_refresh_timestamp()
        
        # 7. Get database stats for logging
        db_stats = metrics_db.get_stats()
        
        logging.info(f"✅ Daily refresh completed successfully at {ist_now.strftime('%Y-%m-%d %H:%M:%S')}")
        logging.info(f"📊 Database now contains {db_stats.get('total_entries', 0)} stock records")
        logging.info(f"🎯 Fresh data: {db_stats.get('fresh_entries', 0)} stocks")
        logging.info(f"📡 Total API calls made: {db_stats.get('api_calls_made', 0)}")
        
        return True
        
    except Exception as e:
        logging.error(f"❌ Error during scheduled market data refresh: {e}")
        import traceback
        logging.error(f"Full traceback: {traceback.format_exc()}")
        return False

def is_refresh_needed_today():
    """Check if we need to refresh data today"""
    last_refresh = _get_last_refresh_date()
    today = datetime.datetime.now(pytz.timezone('Asia/Kolkata')).date()
    
    if last_refresh is None:
        logging.info("🔍 No previous refresh found, refresh needed")
        return True
        
    if last_refresh < today:
        logging.info(f"🔍 Last refresh was on {last_refresh}, refresh needed today")
        return True
        
    logging.info(f"🔍 Data already refreshed today ({last_refresh}), no refresh needed")
    return False

def schedule_daily_refresh():
    """
    Schedule a daily refresh of market data at 3:30 PM IST
    Returns the thread running the scheduler
    """
    ist_now = datetime.datetime.now(pytz.timezone('Asia/Kolkata'))
    current_time_ist = ist_now.strftime("%H:%M")
    
    # Convert IST time to local system time
    local_time = _convert_ist_to_local_time(MARKET_CLOSE_TIME_IST)
    
    logging.info(f"🕒 Setting up scheduled daily market data refresh at {MARKET_CLOSE_TIME_IST} IST")
    logging.info(f"⏰ Current IST time: {current_time_ist}")
    logging.info(f"🌍 Converted to local system time: {local_time}")
    
    # Clear any existing scheduled jobs
    schedule.clear()
    
    # Schedule the job to run at market close (converted to local time)
    job = schedule.every().day.at(local_time).do(refresh_market_data)
    
    # Log next run time
    next_run = job.next_run
    if next_run:
        # Convert next run time to IST for logging
        ist_tz = pytz.timezone('Asia/Kolkata')
        next_run_ist = next_run.astimezone(ist_tz)
        logging.info(f"📅 Next scheduled refresh: {next_run.strftime('%Y-%m-%d %H:%M:%S')} (Local)")
        logging.info(f"📅 Next scheduled refresh: {next_run_ist.strftime('%Y-%m-%d %H:%M:%S')} (IST)")
    
    # Run the scheduler in a separate thread
    def run_scheduler():
        logging.info("🔄 Scheduler thread started")
        while True:
            try:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
            except Exception as e:
                logging.error(f"❌ Scheduler error: {e}")
                time.sleep(60)  # Continue even if there's an error
    
    scheduler_thread = threading.Thread(target=run_scheduler, daemon=True)
    scheduler_thread.start()
    
    logging.info("✅ Daily refresh scheduler started in background thread")
    
    # Check if we need an immediate refresh
    if is_refresh_needed_today():
        # Check if market is closed using IST time
        ist_market_close = datetime.datetime.strptime(MARKET_CLOSE_TIME_IST, "%H:%M").time()
        if ist_now.time() >= ist_market_close:
            logging.info("🔄 Market already closed (IST), triggering immediate refresh")
            # Run refresh in a separate thread to avoid blocking startup
            refresh_thread = threading.Thread(target=refresh_market_data, daemon=False)
            refresh_thread.start()
        else:
            logging.info(f"⏳ Market not closed yet, scheduled refresh will run at {MARKET_CLOSE_TIME_IST} IST ({local_time} local)")
    else:
        logging.info("✅ Data already refreshed today, no immediate refresh needed")
    
    return scheduler_thread

# Scheduler will be initialized by the FastAPI app
# scheduler_thread = schedule_daily_refresh()