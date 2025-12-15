"""
Portfolio enrichment module: maps portfolio to NIFTY 500 for sectors and fetches fundamentals.
"""
import logging
import pandas as pd
from .sector_analysis import map_portfolio_with_sectors
from . import market_data

logger = logging.getLogger(__name__)


def enrich_portfolio(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enrich portfolio by mapping to NIFTY 500 for Sector/Industry.
    
    Note: Fundamentals (PE, ROE, etc.) are fetched on-demand during analysis
    to avoid slow upload times.
    
    Returns enriched DataFrame with Sector column.
    """
    logger.info(f"Starting portfolio enrichment for {len(df)} rows...")
    logger.info(f"Columns before enrichment: {list(df.columns)}")
    try:
        # Map to NIFTY 500 for Sector - this is fast
        logger.info("Mapping to NIFTY 500 sectors...")
        df = map_portfolio_with_sectors(df)
        logger.info(f"Columns after enrichment: {list(df.columns)}")
        logger.info(f"Sector mapping complete - enriched {len(df)} rows")
        
        # Debug: Show first few Sector values
        if 'Sector' in df.columns:
            sector_counts = df['Sector'].value_counts()
            logger.info(f"Sector distribution: {sector_counts.to_dict()}")
        else:
            logger.warning("WARNING: No 'Sector' column found after mapping!")
        
        return df
        
    except Exception as e:
        logger.error(f"Portfolio enrichment failed: {e}", exc_info=True)
        return df  # Return original if enrichment fails
