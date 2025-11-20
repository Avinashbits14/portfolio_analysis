import yfinance as yf
import pandas as pd
import os
import logging
import numpy as np
import time
import re
from .stock_metrics_db import metrics_db  # Import our metrics database

# Path to NIFTY 500 CSV
NIFTY500_CSV = os.path.join(os.path.dirname(__file__), "nifty500.csv")


def normalize_symbol(symbol: str) -> str:
    """Return a normalized representation of a ticker symbol to improve matching between
    user uploaded holdings and the NIFTY500 universe.

    Normalization steps:
    - Uppercase
    - Strip surrounding whitespace
    - Remove trailing .NS if present
    - For symbols containing a hyphen (e.g. EMBASSY-RR, RIGHTS/RE), keep the first token as a base form
      (common with temporary rights or RE symbols that won't appear in the core index list)
    - Remove all non-alphanumeric characters (so & / spaces etc. are stripped)

    This creates a stable key we can use for fuzzy-equal joins (exact after normalization) without
    introducing external fuzzy libraries.
    """
    if symbol is None or (isinstance(symbol, float) and pd.isna(symbol)):
        return ""
    s = str(symbol).upper().strip()
    if s.endswith('.NS'):
        s = s[:-3]
    # If there is a suffix like -RR / -RE etc. drop it for base matching
    if '-' in s:
        # keep only first part unless the base becomes empty
        base = s.split('-')[0] or s
        s = base
    # Remove non alphanumeric
    s = re.sub(r'[^A-Z0-9]', '', s)
    return s

def fetch_nifty500_list_from_source():
    """
    Fetch NIFTY 500 list directly from NSE website.
    Returns a DataFrame with Yahoo ticker symbols and sector information.
    """
    import requests
    from io import StringIO
    from requests.adapters import HTTPAdapter, Retry
    from .stock_metrics_db import create_robust_session
    
    logging.info("🔄 Fetching NIFTY 500 list from source...")
    
    try:
        url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
        # Use the robust session with retry logic
        session = create_robust_session()
        resp = session.get(url)
        resp.raise_for_status()
        
        df = pd.read_csv(StringIO(resp.text))
        
        # Clean and format the data
        df["Yahoo_Ticker"] = df["Symbol"] + ".NS"
        
        # Check which columns exist and use appropriate ones
        if "Industry" in df.columns:
            df = df[["Symbol", "Company Name", "Industry", "Yahoo_Ticker"]].copy()
            df.rename(columns={"Industry": "Sector"}, inplace=True)
        elif "GICS Sector" in df.columns:
            df = df[["Symbol", "Company Name", "GICS Sector", "Yahoo_Ticker"]].copy()
            df.rename(columns={"GICS Sector": "Sector"}, inplace=True)
        else:
            # Fallback if neither column exists
            df = df[["Symbol", "Company Name", "Yahoo_Ticker"]].copy()
            df["Sector"] = "Unknown"
        
        logging.info(f"✅ Successfully fetched {len(df)} stocks from NIFTY 500 list")
        return df
        
    except Exception as e:
        logging.error(f"❌ Failed to fetch NIFTY 500 list: {e}")
        return pd.DataFrame()

def save_nifty500_to_csv(df):
    """
    Save NIFTY 500 DataFrame to CSV file.
    """
    try:
        df.to_csv(NIFTY500_CSV, index=False)
        logging.info(f"💾 Saved NIFTY 500 list to {NIFTY500_CSV}")
    except Exception as e:
        logging.error(f"❌ Failed to save NIFTY 500 list: {e}")

def load_nifty500_from_csv():
    """
    Load NIFTY 500 list from existing CSV file.
    """
    try:
        if os.path.exists(NIFTY500_CSV):
            df = pd.read_csv(NIFTY500_CSV)
            logging.info(f"📊 Loaded {len(df)} stocks from existing CSV")
            return df
        else:
            logging.warning("⚠️ NIFTY 500 CSV file not found")
            return pd.DataFrame()
    except Exception as e:
        logging.error(f"❌ Failed to load NIFTY 500 CSV: {e}")
        return pd.DataFrame()

def load_and_clean_nifty500():
    """
    Load NIFTY 500 list, trying CSV first then fetching from source if needed.
    """
    # Try loading from CSV first
    df = load_nifty500_from_csv()
    
    if df.empty:
        logging.info("📥 CSV file empty or missing, fetching from source...")
        df = fetch_nifty500_list_from_source()
        
        if not df.empty:
            save_nifty500_to_csv(df)
    
    return df

# Initialize NIFTY 500 DataFrame
NIFTY500_DF = load_and_clean_nifty500()

# Stock data cache for faster access during a session
_stock_data_cache = {}

def get_nifty500_from_database():
    """
    Get all NIFTY 500 stock data from the SQLite database.
    This should be used instead of NIFTY500_DF for fresh data.
    """
    import sqlite3
    import pandas as pd
    
    # Get database path
    db_path = os.path.join(os.path.dirname(__file__), "stock_metrics.db")
    
    if not os.path.exists(db_path):
        logging.warning(f"⚠️ Database not found at {db_path}, returning empty DataFrame")
        return pd.DataFrame()
    
    try:
        # Connect to database and get all stock data
        conn = sqlite3.connect(db_path)
        
        # Query to get all stocks with their data
        query = """
        SELECT 
            ticker,
            sector,
            market_cap,
            pe_ratio,
            beta,
            dividend_yield,
            debt_to_equity,
            roe,
            one_year_return as '1y_return',
            last_updated
        FROM stock_metrics
        WHERE error IS NULL OR error = ''
        ORDER BY ticker
        """
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if len(df) > 0:
            # Add columns for compatibility with existing code
            df["Yahoo_Ticker"] = df["ticker"]
            df["Symbol"] = df["ticker"].str.replace(".NS", "")
            
            # Rename columns for compatibility
            df.rename(columns={
                "market_cap": "Market Cap",
                "pe_ratio": "P/E Ratio",
                "beta": "Beta",
                "dividend_yield": "Dividend Yield",
                "debt_to_equity": "Debt to Equity",
                "roe": "ROE",
                "sector": "Sector"
            }, inplace=True)
            
            logging.info(f"📊 Retrieved {len(df)} stocks from SQLite database")
        else:
            logging.warning("⚠️ No valid stock data found in database")
            
        return df
        
    except Exception as e:
        logging.error(f"❌ Error retrieving NIFTY 500 data from database: {e}")
        return pd.DataFrame()


def get_nifty500_data():
    """
    Get NIFTY 500 data - prioritizes SQLite database over CSV file.
    This is the main function that should be used throughout the application.
    """
    # First try to get data from SQLite database
    db_data = get_nifty500_from_database()
    
    if not db_data.empty:
        logging.info(f"✅ Using SQLite database data with {len(db_data)} stocks")
        return db_data
    
    # Fallback to CSV data if database is empty
    global NIFTY500_DF
    if not NIFTY500_DF.empty:
        logging.info(f"⚠️ Falling back to CSV data with {len(NIFTY500_DF)} stocks")
        return NIFTY500_DF
    
    # Last resort: try to load fresh data
    logging.warning("⚠️ No data available, attempting to load fresh NIFTY 500 list")
    fresh_data = load_and_clean_nifty500()
    return fresh_data


def get_stock_data_with_cache(ticker):
    """
    Get stock data with caching support. 
    Uses in-memory cache first, then database cache.
    """
    # First check in-memory cache
    if ticker in _stock_data_cache:
        return _stock_data_cache[ticker]
    
    # Then check persistent metrics storage
    result = metrics_db.get_metrics(ticker)
    
    # Cache in memory for faster repeated access
    _stock_data_cache[ticker] = result
    
    return result


# Alias for backward compatibility
get_stock_data = get_stock_data_with_cache


def get_stock_data_batch(tickers):
    """
    Fetch stock data for multiple tickers in batch with optimized API calls.
    Uses persistent cache when available.
    
    Args:
        tickers (list): List of tickers to fetch data for
        
    Returns:
        dict: Dictionary mapping tickers to their data
    """
    # Log how many tickers we're fetching
    start_time = time.time()
    logging.info(f"📊 Batch fetching data for {len(tickers)} stocks")
    
    # Get metrics in batch mode to optimize API calls
    results = metrics_db.get_metrics_batch(tickers)
    
    # Update in-memory cache with results
    for ticker, data in results.items():
        _stock_data_cache[ticker] = data
    
    elapsed = time.time() - start_time
    cache_hits = metrics_db.cache_hits_count
    api_calls = metrics_db.api_calls_count
    logging.info(f"✅ Batch fetch completed in {elapsed:.2f} seconds. Cache hits: {cache_hits}, API calls: {api_calls}")
        
    return results


def clear_cache():
    """Clear the in-memory stock data cache."""
    global _stock_data_cache
    _stock_data_cache.clear()
    logging.info("🧹 Cleared in-memory stock data cache")


def refresh_nifty500_data():
    """
    Refresh NIFTY 500 data by fetching from source and updating CSV.
    """
    global NIFTY500_DF
    
    logging.info("🔄 Refreshing NIFTY 500 data...")
    
    # Fetch fresh data
    df = fetch_nifty500_list_from_source()
    
    if not df.empty:
        # Save to CSV
        save_nifty500_to_csv(df)
        
        # Update global variable
        NIFTY500_DF = df
        
        logging.info("✅ NIFTY 500 data refreshed successfully")
    else:
        logging.error("❌ Failed to refresh NIFTY 500 data")
    
    return df


def get_sector_stocks(sector):
    """
    Get all stocks from a specific sector.
    
    Args:
        sector (str): Sector name
        
    Returns:
        list: List of ticker symbols from the sector
    """
    df = get_nifty500_data()
    
    if df.empty:
        return []
    
    sector_stocks = df[df["Sector"].str.contains(sector, case=False, na=False)]["Yahoo_Ticker"].tolist()
    logging.info(f"📊 Found {len(sector_stocks)} stocks in {sector} sector")
    
    return sector_stocks


def get_all_sectors():
    """
    Get list of all unique sectors in NIFTY 500.
    
    Returns:
        list: List of sector names
    """
    df = get_nifty500_data()
    
    if df.empty:
        return []
    
    sectors = df["Sector"].dropna().unique().tolist()
    logging.info(f"📊 Found {len(sectors)} unique sectors")
    
    return sectors


def validate_ticker(ticker):
    """
    Validate if a ticker exists in NIFTY 500.
    
    Args:
        ticker (str): Ticker symbol (with or without .NS)
        
    Returns:
        str or None: Valid Yahoo ticker or None if not found
    """
    df = get_nifty500_data()
    
    if df.empty:
        return None
    
    # Add .NS if not present
    if not ticker.endswith(".NS"):
        ticker = ticker + ".NS"
    
    if ticker in df["Yahoo_Ticker"].values:
        return ticker
    
    return None


def enrich_with_fundamentals():
    """
    Get enriched NIFTY 500 data with fundamentals from the SQLite database.
    This is used by daily_refresh to get current data for CSV backup.
    
    Returns:
        DataFrame: NIFTY 500 data with fundamental metrics
    """
    logging.info("🔄 Fetching enriched fundamentals data from database...")
    
    # Get data from database
    df = get_nifty500_from_database()
    
    if df.empty:
        logging.warning("⚠️ No enriched data available in database")
        return pd.DataFrame()
    
    # Convert back to CSV-compatible format
    csv_df = df.copy()
    
    # Rename columns back to original CSV format
    csv_df.rename(columns={
        "Market Cap": "market_cap",
        "P/E Ratio": "pe_ratio",
        "Beta": "beta",
        "Dividend Yield": "dividend_yield",
        "Debt to Equity": "debt_to_equity",
        "ROE": "roe",
        "Sector": "sector"
    }, inplace=True)
    
    # Add required columns if missing
    if "Company Name" not in csv_df.columns and "Symbol" in csv_df.columns:
        csv_df["Company Name"] = csv_df["Symbol"]  # Placeholder
    
    logging.info(f"✅ Retrieved {len(csv_df)} enriched records from database")
    return csv_df