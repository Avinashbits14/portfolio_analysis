"""
Stock Metrics Database

This module provides persistent storage for stock metrics to avoid frequent API calls.
It maintains a CSV file with all fetched metrics and timestamps to avoid rate limits.
"""

import os
import pandas as pd
import logging
import sqlite3
from datetime import datetime, timedelta
import yfinance as yf
import time
import random
import requests
import json
from requests.adapters import HTTPAdapter, Retry

# Path to the metrics storage SQLite database
DB_PATH = os.path.join(os.path.dirname(__file__), "stock_metrics.db")

def create_robust_session():
    """
    IMPORTANT: The latest yfinance library requires curl_cffi, not requests.Session.
    This function is maintained for compatibility but should NOT be used with yfinance.
    """
    logging.warning("⚠️ Using requests.Session with yfinance is deprecated - let yfinance create its own session")
    session = requests.Session()
    
    # Configure retry strategy
    retry_strategy = Retry(
        total=3,  # Maximum number of retries
        backoff_factor=0.5,  # Exponential backoff
        status_forcelist=[429, 500, 502, 503, 504],  # Retry on these HTTP status codes
        allowed_methods=["HEAD", "GET", "OPTIONS"]  # Only retry for these methods
    )
    
    # Apply retry strategy to session
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    # Ensure proper headers for browser simulation
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    })
    
    return session

class StockMetricsDB:
    """
    Manages persistent storage and retrieval of stock metrics
    with smart caching and minimal API calls using SQLite
    """
    
    def __init__(self, db_path=DB_PATH, max_age_days=30):
        self.db_path = db_path
        self.max_age_days = max_age_days
        self.api_calls_count = 0
        self.cache_hits_count = 0
        self._init_db()
    
    def _init_db(self):
        """Initialize the SQLite database with proper schema"""
        create_table_sql = '''
        CREATE TABLE IF NOT EXISTS stock_metrics (
            ticker TEXT PRIMARY KEY,
            sector TEXT,
            market_cap REAL,
            pe_ratio REAL,
            beta REAL,
            dividend_yield REAL,
            debt_to_equity REAL,
            roe REAL,
            one_year_return REAL,
            last_updated TEXT,
            error TEXT
        );
        '''
        
        # Create indices for common query patterns
        create_sector_index = 'CREATE INDEX IF NOT EXISTS idx_sector ON stock_metrics(sector);'
        create_last_updated_index = 'CREATE INDEX IF NOT EXISTS idx_last_updated ON stock_metrics(last_updated);'
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create table and indices
            cursor.execute(create_table_sql)
            cursor.execute(create_sector_index)
            cursor.execute(create_last_updated_index)
            
            conn.commit()
            
            # Get stats for existing data
            cursor.execute('SELECT COUNT(*) FROM stock_metrics')
            count = cursor.fetchone()[0]
            
            if count > 0:
                logging.info(f"✅ Connected to database with {count} stock metrics records")
            else:
                logging.info(f"📂 Connected to empty database, ready for new data")
                
        except sqlite3.Error as e:
            logging.error(f"❌ Database initialization error: {e}")
        finally:
            if conn:
                conn.close()
    
    def _get_connection(self):
        """Get a connection to the SQLite database"""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row  # This enables column access by name
            return conn
        except sqlite3.Error as e:
            logging.error(f"❌ Database connection error: {e}")
            return None
            
    def _db_to_dict(self, row):
        """Convert a SQLite row to a dictionary"""
        if not row:
            return None
            
        result = dict(row)
        
        # Convert 'one_year_return' back to '1y_return' for compatibility
        if 'one_year_return' in result:
            result['1y_return'] = result.pop('one_year_return')
            
        return result
    
    def _is_expired(self, timestamp_str):
        """Check if data is expired based on timestamp"""
        if not timestamp_str:
            return True
            
        try:
            timestamp = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S")
            expiry = datetime.now() - timedelta(days=self.max_age_days)
            return timestamp < expiry
        except Exception:
            return True
    
    def get_metrics(self, ticker, force_refresh=False):
        """Get metrics for a ticker, from cache if available and not expired"""
        ticker = ticker.upper()
        if not ticker.endswith(".NS") and "." not in ticker:
            ticker = f"{ticker}.NS"
        
        # Check if we have non-expired data in the database
        if not force_refresh:
            conn = self._get_connection()
            if conn:
                try:
                    cursor = conn.cursor()
                    cursor.execute("SELECT * FROM stock_metrics WHERE ticker = ?", (ticker,))
                    row = cursor.fetchone()
                    
                    if row:
                        last_updated = row['last_updated']
                        if not self._is_expired(last_updated):
                            self.cache_hits_count += 1
                            result = self._db_to_dict(row)
                            
                            if result.get("error"):
                                return {"ticker": ticker, "error": result["error"]}
                            
                            # Filter out error and last_updated fields
                            return {k: v for k, v in result.items() 
                                    if k != "error" and k != "last_updated"}
                finally:
                    conn.close()
        
        try:
            # Reduce the delay between API calls to speed up processing
            # Only add delay if we're in a single-threaded context (not when called from get_metrics_batch)
            # Concurrent requests handle their own rate limiting
            if self.api_calls_count > 0 and random.random() < 0.1:  # Only delay 10% of requests
                delay = 0.1 + (random.random() * 0.2)  # Much shorter delay (0.1-0.3s)
                time.sleep(delay)
            
            self.api_calls_count += 1
            
            # Let yfinance create its own session (compatible with curl_cffi)
            stock = yf.Ticker(ticker)
            
            # Add timeout to prevent hanging requests
            import threading
            import queue
            
            # Create a queue to get the result
            result_queue = queue.Queue()
            exception_queue = queue.Queue()
            
            def fetch_info():
                try:
                    info = stock.info
                    result_queue.put(info)
                except Exception as e:
                    exception_queue.put(e)
            
            # Start the fetch in a separate thread
            fetch_thread = threading.Thread(target=fetch_info)
            fetch_thread.daemon = True
            fetch_thread.start()
            
            # Wait for result with timeout
            fetch_thread.join(timeout=8)  # 8 second timeout
            
            if fetch_thread.is_alive():
                # Thread is still running, timeout occurred
                raise TimeoutError(f"Yahoo Finance request for {ticker} timed out after 8 seconds")
            
            # Check if we got an exception
            if not exception_queue.empty():
                raise exception_queue.get()
            
            # Get the result
            if not result_queue.empty():
                info = result_queue.get()
            else:
                raise Exception(f"No data returned for {ticker}")
            
            roe = None
            roe_properties = ["returnOnEquity", "Return_on_Equity", "ROE", "return_on_equity"]
            for prop in roe_properties:
                if prop in info and info[prop] is not None:
                    roe = info[prop]
                    break
            if roe is None:
                try:
                    financials = stock.financials
                    if not financials.empty:
                        if "Net Income" in financials.index and "Total Stockholder Equity" in financials.index:
                            net_income = financials.loc["Net Income"].iloc[0]
                            equity = financials.loc["Total Stockholder Equity"].iloc[0]
                            if equity != 0:
                                roe = (net_income / equity) * 100
                except Exception:
                    pass
            
            try:
                hist = stock.history(period="1y")
                if not hist.empty:
                    one_year_return = ((hist["Close"].iloc[-1] - hist["Close"].iloc[0]) / hist["Close"].iloc[0]) * 100
                else:
                    one_year_return = None
            except Exception:
                one_year_return = None
            
            result = {
                "ticker": ticker,
                "sector": info.get("sector", "Unknown"),
                "market_cap": info.get("marketCap"),
                "pe_ratio": info.get("trailingPE"),
                "beta": info.get("beta"),
                "dividend_yield": info.get("dividendYield"),
                "debt_to_equity": info.get("debtToEquity"),
                "roe": roe,
                "1y_return": one_year_return,
                "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "error": None
            }
            
            # Save to database
            self._save_stock_data(result)
            
            # Return result without error and last_updated fields
            return {k: v for k, v in result.items() if k != "error" and k != "last_updated"}
            
        except Exception as e:
            error_msg = str(e)
            logging.error(f"⚠️ Error fetching data for {ticker}: {error_msg}")
            error_result = {
                "ticker": ticker,
                "sector": None,
                "market_cap": None,
                "pe_ratio": None, 
                "beta": None,
                "dividend_yield": None,
                "debt_to_equity": None,
                "roe": None,
                "1y_return": None,
                "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "error": error_msg
            }
            
            # Save error to database
            self._save_stock_data(error_result)
            
            return {"ticker": ticker, "error": error_msg}
    
    def _save_stock_data(self, stock_data):
        """Save stock data to SQLite database with UPSERT logic"""
        conn = self._get_connection()
        if not conn:
            return False
            
        try:
            cursor = conn.cursor()
            
            # Handle '1y_return' to 'one_year_return' conversion
            if '1y_return' in stock_data:
                stock_data['one_year_return'] = stock_data.pop('1y_return')
                
            # Prepare column names and placeholders for SQL query
            columns = list(stock_data.keys())
            placeholders = ', '.join(['?' for _ in columns])
            column_names = ', '.join(columns)
            
            # Prepare the values list
            values = [stock_data[col] for col in columns]
            
            # Create update assignments for UPSERT
            update_assignments = ', '.join([f"{col} = ?" for col in columns if col != 'ticker'])
            update_values = [stock_data[col] for col in columns if col != 'ticker']
            
            # Use SQLite UPSERT syntax (INSERT OR REPLACE)
            query = f"""
            INSERT INTO stock_metrics ({column_names})
            VALUES ({placeholders})
            ON CONFLICT(ticker) DO UPDATE SET
            {update_assignments}
            """
            
            # Execute the query with all values
            cursor.execute(query, values + update_values)
            
            conn.commit()
            return True
        except sqlite3.Error as e:
            logging.error(f"❌ Database error saving stock data for {stock_data.get('ticker')}: {e}")
            return False
        finally:
            conn.close()
    
    def get_metrics_batch(self, tickers, force_refresh=False):
        """Get metrics for multiple tickers in parallel using ThreadPoolExecutor"""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        results = {}
        tickers_to_fetch = []
        standardized_tickers = {}
        
        # TEMPORARY SPEED FIX: Force use cached data if available, ignore expiration for immediate relief
        force_use_cache = True  # Set to True for immediate speed improvement
        
        # First pass: get cached results from database and identify tickers that need fetching
        conn = self._get_connection()
        if not conn:
            # If database connection fails, fetch all tickers
            tickers_to_fetch = [t.upper() + ".NS" if not t.upper().endswith(".NS") and "." not in t.upper() else t.upper() for t in tickers]
        else:
            try:
                cursor = conn.cursor()
                
                for ticker in tickers:
                    std_ticker = ticker.upper()
                    if not std_ticker.endswith(".NS") and "." not in std_ticker:
                        std_ticker = f"{std_ticker}.NS"
                        
                    standardized_tickers[std_ticker] = ticker
                    
                    if not force_refresh:
                        # Check if we have fresh data in the database
                        cursor.execute("SELECT * FROM stock_metrics WHERE ticker = ?", (std_ticker,))
                        row = cursor.fetchone()
                        
                        # SPEED FIX: Use cached data even if expired, as long as it exists and has no error
                        cache_usable = (row and not self._is_expired(row['last_updated'])) if not force_use_cache else (row and (not row['error'] or row['error'] == ''))
                        
                        if cache_usable:
                            self.cache_hits_count += 1
                            result = self._db_to_dict(row)
                            
                            if result.get("error"):
                                results[std_ticker] = {"ticker": std_ticker, "error": result["error"]}
                            else:
                                results[std_ticker] = {k: v for k, v in result.items() 
                                                      if k != "error" and k != "last_updated"}
                            continue
                    
                    tickers_to_fetch.append(std_ticker)
            finally:
                conn.close()
        
        # Log stats about cache hits vs needs fetch
        logging.info(f"📊 Metrics batch: {len(results)} from cache, {len(tickers_to_fetch)} to fetch")
        
        if not tickers_to_fetch:
            return results
            
        # Second pass: fetch remaining tickers concurrently
        max_workers = min(5, len(tickers_to_fetch))  # Reduce concurrency to prevent overwhelming APIs
        
        # Function for ThreadPoolExecutor to process a single ticker
        def fetch_ticker(ticker):
            try:
                # Reduce retries to fail faster
                for retry in range(2):  # Try up to 2 times instead of 3
                    try:
                        if retry > 0:
                            # Shorter backoff time
                            backoff_time = 0.3 * (2 ** (retry - 1)) + (random.random() * 0.2)
                            logging.info(f"Retry {retry} for {ticker}, waiting {backoff_time:.2f}s")
                            time.sleep(backoff_time)
                            
                        return ticker, self.get_metrics(ticker, force_refresh=force_refresh)
                    except (requests.exceptions.ConnectionError, TimeoutError) as e:
                        if retry == 1:  # Last attempt (reduced from 2)
                            raise
                        logging.warning(f"Connection/timeout error on {ticker}, will retry: {e}")
                    except Exception as e:
                        # For non-connection errors, don't retry
                        raise
            except Exception as e:
                logging.error(f"Error fetching {ticker} after retries: {str(e)}")
                return ticker, {"ticker": ticker, "error": str(e)}
        
        # Use ThreadPoolExecutor for concurrent fetching
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_ticker = {executor.submit(fetch_ticker, ticker): ticker for ticker in tickers_to_fetch}
            
            # Process results as they complete
            for future in as_completed(future_to_ticker):
                ticker, data = future.result()
                results[ticker] = data
                
        return results
    
    def get_stats(self):
        conn = self._get_connection()
        if not conn:
            return {
                "total_entries": 0,
                "error_entries": 0,
                "expired_entries": 0,
                "fresh_entries": 0,
                "oldest_entry": None,
                "newest_entry": None,
                "api_calls_made": self.api_calls_count,
                "cache_hits": self.cache_hits_count,
                "database_type": "SQLite"
            }
        
        try:
            cursor = conn.cursor()
            
            # Get total entries
            cursor.execute("SELECT COUNT(*) FROM stock_metrics")
            total_entries = cursor.fetchone()[0]
            
            if total_entries == 0:
                return {
                    "total_entries": 0,
                    "error_entries": 0,
                    "expired_entries": 0,
                    "fresh_entries": 0,
                    "oldest_entry": None,
                    "newest_entry": None,
                    "api_calls_made": self.api_calls_count,
                    "cache_hits": self.cache_hits_count,
                    "database_type": "SQLite"
                }
            
            # Get error entries
            cursor.execute("SELECT COUNT(*) FROM stock_metrics WHERE error IS NOT NULL AND error != ''")
            error_entries = cursor.fetchone()[0]
            
            # Calculate expiration threshold
            expiry_date = (datetime.now() - timedelta(days=self.max_age_days)).strftime("%Y-%m-%d %H:%M:%S")
            
            # Get expired entries
            cursor.execute("SELECT COUNT(*) FROM stock_metrics WHERE last_updated < ?", (expiry_date,))
            expired_entries = cursor.fetchone()[0]
            
            # Get oldest entry date
            cursor.execute("SELECT MIN(last_updated) FROM stock_metrics")
            oldest = cursor.fetchone()[0]
            
            # Get newest entry date
            cursor.execute("SELECT MAX(last_updated) FROM stock_metrics")
            newest = cursor.fetchone()[0]
            
            return {
                "total_entries": total_entries,
                "error_entries": error_entries,
                "expired_entries": expired_entries,
                "fresh_entries": total_entries - expired_entries,
                "oldest_entry": oldest,
                "newest_entry": newest,
                "api_calls_made": self.api_calls_count,
                "cache_hits": self.cache_hits_count,
                "database_type": "SQLite",
                "database_path": self.db_path
            }
        except sqlite3.Error as e:
            logging.error(f"❌ Error getting database stats: {e}")
            return {
                "error": str(e),
                "api_calls_made": self.api_calls_count,
                "cache_hits": self.cache_hits_count,
                "database_type": "SQLite"
            }
        finally:
            conn.close()

    def purge_expired(self):
        """Delete expired entries from the database"""
        conn = self._get_connection()
        if not conn:
            return 0
        
        try:
            cursor = conn.cursor()
            expiry_date = (datetime.now() - timedelta(days=self.max_age_days)).strftime("%Y-%m-%d %H:%M:%S")
            
            # Get count of expired entries
            cursor.execute("SELECT COUNT(*) FROM stock_metrics WHERE last_updated < ?", (expiry_date,))
            expired_count = cursor.fetchone()[0]
            
            if expired_count > 0:
                # Delete expired entries
                cursor.execute("DELETE FROM stock_metrics WHERE last_updated < ?", (expiry_date,))
                conn.commit()
                logging.info(f"🧹 Purged {expired_count} expired entries from database")
            
            return expired_count
        except sqlite3.Error as e:
            logging.error(f"❌ Error purging expired entries: {e}")
            return 0
        finally:
            conn.close()
        
    def reset_expiration(self, max_age_days=None):
        """
        Reset the expiration time for all metrics
        
        Args:
            max_age_days: New maximum age in days (or None to keep current setting)
        """
        if max_age_days is not None:
            logging.info(f"📅 Updating max age from {self.max_age_days} to {max_age_days} days")
            self.max_age_days = max_age_days
            
        # For SQLite, we don't need to do anything with the database itself,
        # just update the max_age_days property which affects the _is_expired calculations
        logging.info("✅ Successfully reset expiration settings to {self.max_age_days} days")
        return True

def migrate_csv_to_sqlite(csv_path, db_path):
    """
    Migrate data from the old CSV format to the new SQLite database.
    This is a one-time operation to be called when upgrading from CSV to SQLite.
    """
    if not os.path.exists(csv_path):
        logging.info(f"No CSV file found at {csv_path}, starting with fresh database")
        return True
        
    try:
        # Read the CSV file
        df = pd.read_csv(csv_path)
        logging.info(f"📊 Read {len(df)} records from CSV file {csv_path}")
        
        if len(df) == 0:
            logging.info("CSV file is empty, no data to migrate")
            return True
            
        # Create database connection
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Create table if it doesn't exist
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS stock_metrics (
            ticker TEXT PRIMARY KEY,
            sector TEXT,
            market_cap REAL,
            pe_ratio REAL,
            beta REAL,
            dividend_yield REAL,
            debt_to_equity REAL,
            roe REAL,
            one_year_return REAL,
            last_updated TEXT,
            error TEXT
        );
        ''')
        
        # Rename 1y_return to one_year_return
        if '1y_return' in df.columns:
            df.rename(columns={'1y_return': 'one_year_return'}, inplace=True)
        
        # Insert data into SQLite
        migrated_count = 0
        for _, row in df.iterrows():
            try:
                # Convert row to dictionary
                data = row.to_dict()
                
                # Remove NaN values
                for k, v in list(data.items()):
                    if pd.isna(v):
                        data[k] = None
                        
                # Get column names and values
                columns = list(data.keys())
                placeholders = ', '.join(['?' for _ in columns])
                values = [data[col] for col in columns]
                
                # Insert into database
                query = f"INSERT OR REPLACE INTO stock_metrics ({', '.join(columns)}) VALUES ({placeholders})"
                cursor.execute(query, values)
                migrated_count += 1
            except Exception as e:
                logging.error(f"Error migrating row: {e}")
        
        # Commit changes        
        conn.commit()
        conn.close()
        
        logging.info(f"✅ Successfully migrated {migrated_count} records to SQLite database")
        
        # Optionally backup the old CSV file
        backup_path = csv_path + ".backup"
        try:
            import shutil
            shutil.copy2(csv_path, backup_path)
            logging.info(f"✅ Created backup of CSV file at {backup_path}")
        except Exception as e:
            logging.error(f"Failed to create CSV backup: {e}")
            
        return True
    except Exception as e:
        logging.error(f"❌ Migration failed: {e}")
        return False

# Path to the old CSV file
OLD_CSV_PATH = os.path.join(os.path.dirname(__file__), "stock_metrics.csv")

# Migrate data if old CSV exists
if os.path.exists(OLD_CSV_PATH):
    migrate_csv_to_sqlite(OLD_CSV_PATH, DB_PATH)

# Create a singleton instance
metrics_db = StockMetricsDB()
