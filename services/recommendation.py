from collections import defaultdict
import pandas as pd
import numpy as np
import logging
import os
from . import market_data, sentiment_analysis, sector_analysis
from . import stock_classifier as prompting  # heuristic classifier module (renamed)

# ------------------------------------------------------------
# Configurable knobs via environment variables (with sane defaults)
# ------------------------------------------------------------
def _get_int_config(name: str, default: int, low: int, high: int) -> int:
    try:
        val = int(os.getenv(name, str(default)))
    except Exception:
        val = default
    return max(low, min(val, high))

# Default baseline values (will be re-read dynamically inside functions)
_DEFAULT_MAX_MISSING = 3
_DEFAULT_SAMPLE_PER_SECTOR = 5  # retained for any legacy calls; sector sampling now in sector_analysis
_DEFAULT_RECO_SAMPLE = 6


def map_portfolio_with_sectors(user_df: pd.DataFrame) -> pd.DataFrame:
    """Map user portfolio instruments to sectors using the NIFTY500 universe.

    Improvements over prior version:
    - Uses shared normalize_symbol helper for consistent key creation
    - Adds a 'normalized_symbol' column (internal) to debug mismatches
    - Provides a 'mapping_status' column describing whether mapping succeeded
    - Handles cases like rights / RE tickers or temporary suffixes
    """
    if 'Instrument' not in user_df.columns:
        logging.warning("Portfolio upload missing 'Instrument' column")
        user_df = user_df.copy()
        user_df['Instrument'] = ''

    # Create normalized symbol for user inputs
    user_df = user_df.copy()
    user_df['normalized_symbol'] = user_df['Instrument'].apply(market_data.normalize_symbol)
    user_df['Symbol'] = user_df['normalized_symbol']  # Backward compatibility (downstream expects 'Symbol')

    # Build mapping universe with normalized keys
    mapping_df = market_data.NIFTY500_DF.copy()
    if not mapping_df.empty:
        mapping_df['normalized_symbol'] = mapping_df['Yahoo_Ticker'].str.replace('.NS', '', regex=False).apply(market_data.normalize_symbol)
        # Drop duplicates keeping first occurrence
        mapping_df = mapping_df.drop_duplicates(subset=['normalized_symbol'])
        merge_cols = ['normalized_symbol', 'Sector']
    else:
        merge_cols = []

    merged_df = user_df.merge(mapping_df[merge_cols], on='normalized_symbol', how='left') if merge_cols else user_df

    # Add mapping status for diagnostics (not all callers may keep it, but useful now)
    merged_df['mapping_status'] = merged_df.apply(lambda r: 'mapped' if pd.notna(r.get('Sector')) and r.get('Sector') not in (None, '', 'Unknown') else 'unmatched', axis=1)

    # Summarize mapping quality in logs
    total = len(merged_df)
    mapped = (merged_df['mapping_status'] == 'mapped').sum()
    if total > 0:
        logging.info(f"Portfolio sector mapping: {mapped}/{total} ({mapped/total:.0%}) matched to known NIFTY500 sectors")
    else:
        logging.info("Empty portfolio provided for mapping.")

    return merged_df


## NOTE: sector_and_stock_data and get_comprehensive_sector_analysis have been migrated
## to sector_analysis.py for clearer separation of concerns.


# def sector_recommendations(user_df: pd.DataFrame):
#     """
#     Identify missing and promising sectors compared to user portfolio.
#     """
#     df = map_portfolio_with_sectors(user_df)

#     current_sectors = df["Sector"].dropna().unique().tolist()
#     all_sectors = market_data.NIFTY500_DF["Sector"].dropna().unique().tolist()

#     missing_sectors = [s for s in all_sectors if s not in current_sectors]

#     benchmark_return = market_data.get_benchmark_return()
#     sector_returns = defaultdict(list)

#     for _, row in market_data.NIFTY500_DF.iterrows():
#         ticker = row["Yahoo_Ticker"]
#         stock_info = market_data.get_stock_data(ticker)
#         if "error" in stock_info:
#             continue
#         sector_returns[stock_info["sector"]].append(stock_info["1y_return"])

#     avg_sector_returns = {s: sum(v) / len(v) for s, v in sector_returns.items() if v}
#     promising_sectors = [s for s, r in avg_sector_returns.items() if r > benchmark_return]

#     return missing_sectors, promising_sectors


# def stock_recommendations(promising_sectors, risk_profile="moderate"):
#     """
#     Recommend stocks dynamically using LLM classification.
#     """
#     recommended_stocks = {}

#     for sector in promising_sectors:
#         sector_df = market_data.NIFTY500_DF[market_data.NIFTY500_DF["Sector"] == sector]
#         categorized = {"safe": [], "moderate": [], "risk": []}

#         # Sample up to 5 stocks per sector
#         for _, row in sector_df.sample(n=min(5, len(sector_df)), random_state=42).iterrows():
#             ticker = row["Yahoo_Ticker"]

#             stock_info = market_data.get_stock_data(ticker)
#             sentiment = sentiment_analysis.get_stock_sentiment(ticker)
#             if "error" in stock_info:
#                 continue

#             # Merge all stock data
#             stock_data = {**row.to_dict(), **stock_info, **sentiment}

#             # Ask LLM to classify
#             classification = prompting.classify_stock(stock_data, risk_profile)

#             # Store minimal info for frontend
#             categorized[classification].append({
#                 "ticker": ticker,
#                 "sector": sector,
#                 "1y_return": stock_data.get("1y_return"),
#                 "sentiment": stock_data.get("sentiment"),
#             })

#         recommended_stocks[sector] = categorized

#     return recommended_stocks


def _adaptive_sample_size(sector_stocks: pd.DataFrame, base: int, max_cap: int) -> int:
    """(Deprecated local copy) Adaptive sampling retained for recommendation sampling only."""
    if sector_stocks is None or len(sector_stocks) <= base:
        return min(len(sector_stocks), base)
    size_factor = 1 if len(sector_stocks) < 15 else 2 if len(sector_stocks) < 30 else 3
    target = base + size_factor - 1
    return min(max_cap, min(len(sector_stocks), target))


## get_comprehensive_sector_analysis moved to sector_analysis.get_comprehensive_sector_analysis


def calculate_fundamental_score(metrics: dict) -> float:
    """
    Calculate a composite fundamental score from sector metrics
    """
    # Weights for different metrics (higher weight = more important)
    weights = {
        'roe_percentile': 0.20,
        'pe_percentile': 0.15,  # Lower PE is better, so we'll invert this
        'debt_equity_percentile': 0.10,  # Lower debt is better, so we'll invert this
        'eps_growth_percentile': 0.20,
        'revenue_growth_percentile': 0.15,
        'dividend_yield_percentile': 0.10,
        'return_1y_percentile': 0.10
    }
    
    score = 0.0
    for metric, weight in weights.items():
        value = metrics.get(metric, 50)  # Default to median if missing
        
        # Invert PE and Debt/Equity (lower is better)
        if metric in ['pe_percentile', 'debt_equity_percentile']:
            value = 100 - value
            
        score += (value / 100) * weight
    
    return score


def get_categorized_stock_recommendations(promising_sectors_ranked: list, min_stocks=1, max_stocks=5):
    """
    For each promising sector, categorize stocks into safe/moderate/risk with 1-5 stocks per category
    """
    categorized_recommendations = {}
    
    # Dynamic config values (flex limit semantics like analysis function)
    RECOMMENDATION_SAMPLE_LIMIT = _get_int_config('RECOMMENDATION_SAMPLE_PER_SECTOR', _DEFAULT_RECO_SAMPLE, 3, 20)
    FULL_SCAN_RECO = os.getenv('RECOMMENDATION_FULL', '0') == '1'
    _raw_limit = os.getenv('SECTOR_ANALYSIS_MAX_MISSING_SECTORS', 'ALL').strip()
    max_missing_limit = None
    if _raw_limit.upper() not in ('ALL', ''):
        try:
            parsed = int(_raw_limit)
            if parsed > 0:
                max_missing_limit = min(parsed, 50)
        except Exception:
            max_missing_limit = None

    top_sectors = promising_sectors_ranked if max_missing_limit is None else promising_sectors_ranked[:max_missing_limit]
    
    for sector_info in top_sectors:
        sector = sector_info['sector']
        categorized_recommendations[sector] = {
            "sector_score": sector_info['composite_score'],
            "sector_sentiment": sector_info['sentiment_analysis']['sentiment'],
            "categories": {"safe": [], "moderate": [], "risk": []}
        }

        # Get stocks from this sector
        sector_df = market_data.NIFTY500_DF[market_data.NIFTY500_DF["Sector"] == sector]
        if len(sector_df) == 0:
            continue
        # Adaptive sampling for recommendations (reuse logic but allow larger cap) - inside loop
        sample_size = _adaptive_sample_size(sector_df, RECOMMENDATION_SAMPLE_LIMIT, RECOMMENDATION_SAMPLE_LIMIT + 4)
        if FULL_SCAN_RECO:
            sector_stocks = sector_df
            sample_size = len(sector_stocks)
        else:
            sector_stocks = sector_df.sample(n=sample_size, random_state=42)

        stock_data_list = []

        # Collect tickers first & batch fetch
        tickers = sector_stocks["Yahoo_Ticker"].tolist()
        batch_metrics = market_data.get_stock_data_batch(tickers)
        for ticker in tickers:
            try:
                row = sector_stocks[sector_stocks["Yahoo_Ticker"] == ticker].iloc[0]
            except IndexError:
                continue
            stock_info = batch_metrics.get(ticker, {})
            if not stock_info or "error" in stock_info:
                continue
            # Get (cached) sentiment quickly
            sentiment = sentiment_analysis.get_stock_sentiment(ticker, articles=None)
            combined_data = {**row.to_dict(), **stock_info, **sentiment, "sector": sector}
            stock_data_list.append(combined_data)

        if not stock_data_list:
            # Attach diagnostics early and move on
            categorized_recommendations[sector]["sampling_diagnostics"] = {
                "mode": 'full' if FULL_SCAN_RECO else 'sample',
                "raw_sampled": sample_size,
                "sector_total": int(len(sector_df)),
                "categories_counts": {"safe":0,"moderate":0,"risk":0},
                "note": "No valid fundamentals returned for sampled tickers"
            }
            continue


        # Categorize stocks using LLM
        for stock_data in stock_data_list:
            try:
                classification, reasoning = prompting.classify_stock(stock_data)

                # Ensure we don't exceed max_stocks per category
                if len(categorized_recommendations[sector]["categories"][classification]) < max_stocks:
                    # Extract company name from ticker if not available
                    company_name = stock_data.get("Company Name", "")
                    if not company_name:
                        # Try to find from NIFTY500_DF
                        ticker_match = stock_data["Yahoo_Ticker"]
                        matching_rows = market_data.NIFTY500_DF[market_data.NIFTY500_DF["Yahoo_Ticker"] == ticker_match]
                        if not matching_rows.empty and "Company Name" in matching_rows.columns:
                            company_name = matching_rows.iloc[0]["Company Name"]
                        else:
                            # Extract name from ticker as last resort
                            company_name = stock_data["Yahoo_Ticker"].split('.')[0]

                    stock_summary = {
                        "ticker": stock_data["Yahoo_Ticker"],
                        "company_name": company_name,
                        "market_cap": stock_data.get("market_cap"),
                        # "pe_ratio": stock_data.get("pe_ratio"),
                        # "debt_to_equity": stock_data.get("debt_to_equity"),
                        # "roe": stock_data.get("roe"),
                        "1y_return": stock_data.get("1y_return"),
                        # "sentiment": stock_data.get("sentiment", "neutral"),
                        # "classification_reason": reasoning
                    }
                    categorized_recommendations[sector]["categories"][classification].append(stock_summary)
            except Exception as e:
                print(f"Error classifying stock {stock_data.get('Yahoo_Ticker', 'unknown')}: {e}")
                continue

        # Ensure each category has at least min_stocks if possible
        for category in ["safe", "moderate", "risk"]:
            current_count = len(categorized_recommendations[sector]["categories"][category])
            if current_count < min_stocks and len(stock_data_list) > current_count:
                # Add more stocks to reach minimum if we have data available
                remaining_stocks = [s for s in stock_data_list
                                    if s["Yahoo_Ticker"] not in [stock["ticker"] for stocks_list in categorized_recommendations[sector]["categories"].values() for stock in stocks_list]]

                needed = min_stocks - current_count
                for stock_data in remaining_stocks[:needed]:
                    # Extract company name from ticker if not available
                    company_name = stock_data.get("Company Name", "")
                    if not company_name:
                        # Try to find from NIFTY500_DF
                        ticker_match = stock_data["Yahoo_Ticker"]
                        matching_rows = market_data.NIFTY500_DF[market_data.NIFTY500_DF["Yahoo_Ticker"] == ticker_match]
                        if not matching_rows.empty and "Company Name" in matching_rows.columns:
                            company_name = matching_rows.iloc[0]["Company Name"]
                        else:
                            # Extract name from ticker as last resort
                            company_name = stock_data["Yahoo_Ticker"].split('.')[0]

                    # Generate reasoning using the fallback reasoning generator
                    detailed_reason = prompting._generate_fallback_reasoning(stock_data, category)
                    auto_reason = f"Auto-assigned to {category} to meet minimum requirements based on {detailed_reason.split('based on')[1] if 'based on' in detailed_reason else 'financial metrics'}"

                    stock_summary = {
                        "ticker": stock_data["Yahoo_Ticker"],
                        "company_name": company_name,
                        "market_cap": stock_data.get("market_cap"),
                        # "pe_ratio": stock_data.get("pe_ratio"),
                        # "debt_to_equity": stock_data.get("debt_to_equity"),
                        # "roe": stock_data.get("roe"),
                        "1y_return": stock_data.get("1y_return"),
                        # "sentiment": stock_data.get("sentiment", "neutral"),
                        # "classification_reason": auto_reason
                    }
                    categorized_recommendations[sector]["categories"][category].append(stock_summary)

        # Final safeguard: if risk bucket empty attempt reassignment ONLY if moderate has >1 stocks
        # Attach diagnostics for this sector's recommendation sampling
        categorized_recommendations[sector]["sampling_diagnostics"] = {
            "mode": 'full' if FULL_SCAN_RECO else 'sample',
            "raw_sampled": sample_size,
            "sector_total": int(len(sector_df)),
            "categories_counts": {k: len(v) for k, v in categorized_recommendations[sector]["categories"].items()}
        }

        risk_bucket = categorized_recommendations[sector]["categories"]["risk"]
        if len(risk_bucket) == 0:
            moderate_list = categorized_recommendations[sector]["categories"]["moderate"]
            # Only reassign if more than one moderate stock exists (avoid stealing the sole representative)
            if len(moderate_list) > 1:
                # Choose candidate with lowest market cap / highest leverage pattern
                def risk_sort_key(s):
                    mc = s.get("market_cap") or float('inf')
                    dte = s.get("debt_to_equity") or 0
                    neg_ret = (s.get("1y_return") or 0)
                    return (mc, -dte, neg_ret)
                candidates_sorted = sorted(moderate_list, key=risk_sort_key)
                if candidates_sorted:
                    chosen = candidates_sorted[0]
                    categorized_recommendations[sector]["categories"]["moderate"] = [c for c in moderate_list if c is not chosen]
                    mc = chosen.get("market_cap")
                    dte = chosen.get("debt_to_equity")
                    pe = chosen.get("pe_ratio")
                    ret_1y = chosen.get("1y_return")
                    sentiment_val = chosen.get("sentiment")
                    risk_signals = []
                    if dte is not None and dte and dte > 1:
                        risk_signals.append(f"high leverage (Debt/Equity {dte:.2f} > 1.0)")
                    if ret_1y is not None and ret_1y < 0:
                        risk_signals.append(f"negative 1Y return {ret_1y:.2f}%")
                    if pe is not None and pe and pe > 40:
                        risk_signals.append(f"elevated valuation (PE {pe:.1f})")
                    if mc is not None and mc and mc < 10000:
                        risk_signals.append(f"smaller market cap ({mc:,.0f} cr)")
                    if sentiment_val and sentiment_val.lower() == "negative":
                        risk_signals.append("negative sentiment")
                    if not risk_signals:
                        risk_signals.append("relative volatility proxy (lowest market cap candidate)")
                    chosen["classification_reason"] = (
                        "Reassigned from moderate to risk (ensuring diversified risk spectrum). "
                        + "Signals: " + ", ".join(risk_signals) + "."
                    )
                    chosen["reassigned"] = True
                    chosen["original_classification"] = "moderate"
                    # categorized_recommendations[sector]["categories"]["risk"].append(chosen)
        # If only one moderate stock and risk empty we intentionally leave risk empty per new requirement
    
    return categorized_recommendations
