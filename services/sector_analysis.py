import logging
import os
from collections import defaultdict
from typing import Dict, List, Any, Tuple
import pandas as pd

from . import market_data, sentiment_analysis
from .news_fetcher import fetch_news_for_sectors, get_sector_news_summary

# LLM for article selection
from . import llm_connector

# ------------------------------------------------------------
# Configurable knobs & defaults
# ------------------------------------------------------------
def _get_int_config(name: str, default: int, low: int, high: int) -> int:
    try:
        val = int(os.getenv(name, str(default)))
    except Exception:
        val = default
    return max(low, min(val, high))

_DEFAULT_SAMPLE_PER_SECTOR = 5  # for sector analysis sampling base


def map_portfolio_with_sectors(user_df: pd.DataFrame) -> pd.DataFrame:
    """Map user portfolio instruments to sectors using the NIFTY500 universe.

    Adds columns:
    - normalized_symbol
    - Symbol (normalized form for backward compatibility)
    - mapping_status (mapped | unmatched)
    """
    if 'Instrument' not in user_df.columns:
        logging.warning("Portfolio upload missing 'Instrument' column")
        user_df = user_df.copy()
        user_df['Instrument'] = ''

    user_df = user_df.copy()
    user_df['normalized_symbol'] = user_df['Instrument'].apply(market_data.normalize_symbol)
    user_df['Symbol'] = user_df['normalized_symbol']

    mapping_df = market_data.NIFTY500_DF.copy()
    if not mapping_df.empty:
        mapping_df['normalized_symbol'] = mapping_df['Yahoo_Ticker'].str.replace('.NS', '', regex=False).apply(market_data.normalize_symbol)
        mapping_df = mapping_df.drop_duplicates(subset=['normalized_symbol'])
        merge_cols = ['normalized_symbol', 'Sector']
    else:
        merge_cols = []

    merged_df = user_df.merge(mapping_df[merge_cols], on='normalized_symbol', how='left') if merge_cols else user_df

    merged_df['mapping_status'] = merged_df.apply(
        lambda r: 'mapped' if pd.notna(r.get('Sector')) and r.get('Sector') not in (None, '', 'Unknown') else 'unmatched', axis=1
    )

    total = len(merged_df)
    mapped = (merged_df['mapping_status'] == 'mapped').sum()
    if total:
        logging.info(f"Portfolio sector mapping: {mapped}/{total} ({mapped/total:.0%}) matched to known NIFTY500 sectors")
    return merged_df


def _adaptive_sample_size(sector_stocks: pd.DataFrame, base: int, max_cap: int) -> int:
    """Adaptive sampling heuristic based on sector breadth."""
    if sector_stocks is None or len(sector_stocks) <= base:
        return min(len(sector_stocks), base)
    size_factor = 1 if len(sector_stocks) < 15 else 2 if len(sector_stocks) < 30 else 3
    target = base + size_factor - 1
    return min(max_cap, min(len(sector_stocks), target))


def get_comprehensive_sector_analysis(user_df: pd.DataFrame) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Complete sector analysis combining fundamentals + news sentiment.

    Returns:
        missing_sectors: list of sector names missing from portfolio
        promising_sectors_ranked: list of sector info dicts sorted by composite score
    """
    # Only map if Sector column doesn't already exist (avoid double mapping)
    if 'Sector' not in user_df.columns:
        df = map_portfolio_with_sectors(user_df)
    else:
        df = user_df.copy()

    current_sectors = df["Sector"].dropna().unique().tolist()
    all_sectors = market_data.NIFTY500_DF["Sector"].dropna().unique().tolist() if "Sector" in market_data.NIFTY500_DF.columns else []

    def _clean(sector_list):
        cleaned = []
        for s in sector_list:
            if not s:
                continue
            if str(s).strip().lower() == 'unknown':
                continue
            cleaned.append(s)
        return cleaned

    current_sectors = _clean(current_sectors)
    all_sectors = _clean(all_sectors)

    if not all_sectors:
        logging.warning("Sector data not available in NIFTY500_DF, using sample sectors placeholder")
        missing_sectors = []
    else:
        missing_sectors = [s for s in all_sectors if s not in current_sectors]

    SAMPLE_STOCKS_PER_SECTOR = _get_int_config('SECTOR_ANALYSIS_STOCKS_PER_SECTOR', _DEFAULT_SAMPLE_PER_SECTOR, 1, 10)

    _raw_limit = os.getenv('SECTOR_ANALYSIS_MAX_MISSING_SECTORS', 'ALL').strip()
    max_missing_limit = None
    if _raw_limit.upper() not in ('ALL', ''):
        try:
            parsed = int(_raw_limit)
            if parsed > 0:
                max_missing_limit = min(parsed, 50)
        except Exception:
            max_missing_limit = None
    FULL_SCAN = os.getenv('SECTOR_ANALYSIS_FULL', '0') == '1'

    if max_missing_limit is not None and len(missing_sectors) > max_missing_limit:
        missing_sectors = missing_sectors[:max_missing_limit]

    # News + sentiment
    try:
        logging.info(f"Fetching news for {len(missing_sectors)} sectors ...")
        sector_news = fetch_news_for_sectors(missing_sectors)
        sector_sentiment = sentiment_analysis.analyze_sector_sentiment(sector_news)
    except Exception as e:
        logging.warning(f"Failed news/sentiment fetch: {e}")
        sector_news, sector_sentiment = {}, {}

    promising_sectors_ranked: List[Dict[str, Any]] = []
    for sector in missing_sectors:
        if "Sector" in market_data.NIFTY500_DF.columns:
            sector_stocks = market_data.NIFTY500_DF[market_data.NIFTY500_DF["Sector"] == sector]
        else:
            sector_stocks = pd.DataFrame()

        if len(sector_stocks) == 0:
            continue

        adaptive_target = _adaptive_sample_size(sector_stocks, SAMPLE_STOCKS_PER_SECTOR, SAMPLE_STOCKS_PER_SECTOR + 3)
        if FULL_SCAN:
            target_sample = len(sector_stocks)
            sample_stocks = sector_stocks
        else:
            target_sample = min(adaptive_target, len(sector_stocks))
            sample_stocks = sector_stocks.sample(n=target_sample, random_state=42)

        tickers = sample_stocks["Yahoo_Ticker"].tolist()
        batch_results = market_data.get_stock_data_batch(tickers)
        total_return = 0
        valid_stocks = 0
        for t in tickers:
            stock_data = batch_results.get(t, {})
            if stock_data and "error" not in stock_data:
                total_return += stock_data.get("1y_return", 0) or 0
                valid_stocks += 1
        avg_return = total_return / valid_stocks if valid_stocks else 0

        sentiment_data = sector_sentiment.get(sector, {})
        sentiment_info = sentiment_data.get('sentiment', {})
        articles_for_sector = sector_news.get(sector, []) if 'sector_news' in locals() else []
        citations = []
        if articles_for_sector:
            from urllib.parse import urlparse
            trimmed = articles_for_sector[:8]
            article_summaries = []
            for idx, art in enumerate(trimmed, start=1):
                title = (art.get('title') or '').strip()
                source = (art.get('source') or '').strip()
                desc = (art.get('description') or art.get('summary') or '')
                if len(desc) > 200:
                    desc = desc[:197] + '...'
                score_hint = art.get('score') if isinstance(art.get('score'), (int, float)) else ''
                article_summaries.append(f"[{idx}] Title: {title}\nSource: {source}\nScore: {score_hint}\nDesc: {desc}")
            prompt = (
                "You are selecting the single most relevant news article for an Indian equity sector summary. "
                "Choose exactly ONE article number that best represents forward-looking upside or material risk shift for the sector. "
                "Prefer: specificity, fundamental drivers (earnings, regulation, demand shift), credible source. Avoid generic market wrap.\n\n"
                f"Sector: {sector}\n\nArticles:\n" + "\n\n".join(article_summaries) + "\n\nRespond ONLY with a JSON object: {\"pick\": <number>, \"reason\": \"short reason\"}."
            )
            best_article = None
            try:
                llm_raw = llm_connector.query_groq_sync(prompt)
                import json as _json
                pick_num = None
                reason = None
                if llm_raw:
                    start = llm_raw.find('{')
                    end = llm_raw.find('}', start + 1)
                    if start != -1 and end != -1:
                        snippet = llm_raw[start:end+1]
                        try:
                            parsed = _json.loads(snippet)
                            pick_num = int(parsed.get('pick')) if 'pick' in parsed else None
                            reason = parsed.get('reason')
                        except Exception:
                            pass
                if pick_num and 1 <= pick_num <= len(trimmed):
                    best_article = trimmed[pick_num - 1]
                else:
                    best_article = trimmed[0]
            except Exception:
                def _fallback_score(a):
                    sc = 0
                    if isinstance(a.get('score'), (int, float)):
                        sc += a.get('score')
                    if a.get('description') or a.get('summary'):
                        sc += 0.5
                    return sc
                scored = sorted(trimmed, key=_fallback_score, reverse=True)
                best_article = scored[0] if scored else None
            if best_article:
                url = best_article.get('url')
                if url:
                    try:
                        domain = urlparse(url).netloc
                    except Exception:
                        domain = best_article.get('source') or 'unknown'
                    citations.append({
                        'title': best_article.get('title'),
                        'source': best_article.get('source') or domain,
                        # 'domain': domain,
                        'url': url,
                        # 'selection_method': 'llm'
                    })

        return_score = min(100, max(0, (avg_return + 50) / 100 * 100))
        sentiment_score = (sentiment_info.get('sentiment_score', 0.0) + 1) / 2 * 100
        composite_score = (return_score * 0.5) + (sentiment_score * 0.5)

        sector_info = {
            'sector': sector,
            'composite_score': round(composite_score, 3),
            'fundamental_metrics': {
                'avg_1y_return': round(avg_return, 2),
                # 'sample_stocks_analyzed': valid_stocks,
                # 'raw_sampled': target_sample,
                # 'target_config': SAMPLE_STOCKS_PER_SECTOR,
                # 'data_fetch_failures': max(0, target_sample - valid_stocks),
                # 'return_score': round(return_score, 2),
                # 'sector_total': int(len(sector_stocks)),
                # 'mode': 'full' if FULL_SCAN else 'sample'
            },
            'sentiment_analysis': {
                'sentiment': sentiment_info.get('overall_sentiment', 'neutral'),
                # 'score': sentiment_info.get('sentiment_score', 0.0),
                # 'confidence': sentiment_info.get('confidence', 0.0),
                'news_summary': get_sector_news_summary(sector_news.get(sector, []), sector_name=sector),
                'news_citations': citations
            }
        }
        promising_sectors_ranked.append(sector_info)

    promising_sectors_ranked.sort(key=lambda x: x['composite_score'], reverse=True)
    return missing_sectors, promising_sectors_ranked

def analyze_portfolio_sectors(portfolio_df: pd.DataFrame) -> Dict[str, Any]:
    try:
        if 'Sector' not in portfolio_df.columns:
            return {"error": "Sector information not available"}
        
        total_value = portfolio_df['Amount'].sum()
        sector_allocations = {}
        
        for sector in portfolio_df['Sector'].unique():
            sector_df = portfolio_df[portfolio_df['Sector'] == sector]
            sector_value = sector_df['Amount'].sum()
            sector_allocations[sector] = {
                "value": float(sector_value),
                "percentage": float((sector_value / total_value) * 100)
            }
        
        return {"sector_allocations": sector_allocations}
    except Exception as e:
        logging.error(f"Error analyzing sectors: {e}")
        return {"error": str(e)}
