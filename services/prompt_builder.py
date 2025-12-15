import pandas as pd
import logging
import os
import math
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, Tuple, List

from .sentiment_analysis import get_stock_sentiment
from .market_data import NIFTY500_DF
from .portfolio_health import compute_portfolio_health
from . import market_data, config

# Optional OpenAI client (for LLM portfolio inquiry); fallback provided if missing
try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore
_client = None

def _init_openai_client():
    global _client
    if _client is not None:
        return _client
    if not OpenAI:
        return None
    api_key = config.get_setting("OPENAI_API_KEY") if hasattr(config, 'get_setting') else os.getenv("OPENAI_API_KEY")
    if not api_key:
        logging.warning("OPENAI_API_KEY missing; falling back to heuristic advisory.")
        return None
    try:
        _client = OpenAI()
        logging.info("✅ OpenAI client initialized for portfolio inquiry LLM")
    except Exception as e:
        logging.warning("⚠️ Failed to initialize OpenAI client: %s", e)
        _client = None
    return _client


def get_sector_representative_tickers(sectors: list) -> dict:
    """
    Get representative tickers for sectors from NIFTY500 data.
    Returns the largest market cap stock from each sector.
    """
    sector_representatives = {}
    
   
    
    for sector in sectors:
        sector_stocks = NIFTY500_DF[NIFTY500_DF["Sector"] == sector]
        if not sector_stocks.empty and "Market Cap" in sector_stocks.columns:
            # Get stock with largest market cap
            largest_stock = sector_stocks.loc[
                sector_stocks["Market Cap"].idxmax()
            ]
            if "Yahoo_Ticker" in largest_stock:
                sector_representatives[sector] = largest_stock["Yahoo_Ticker"]
            else:
                sector_representatives[sector] = f"{largest_stock['SYMBOL']}.NS"
        else:
            # Fallback if no market cap data
            sector_representatives[sector] = "NIFTY50.NS"
    
    return sector_representatives


def build_comprehensive_portfolio_summary(df: pd.DataFrame) -> dict:
    """
    Build a comprehensive summary of the user's portfolio using real data.
    """
    summary = {
        "total_stocks": len(df),
        "total_value": 0,
        "sector_distribution": {},
        "top_holdings": [],
        "risk_metrics": {},
        "diversification_stats": {}
    }
    
    # Calculate total portfolio value if quantity and price columns exist
    value_columns = ["Value", "Current Value", "Market Value", "Amount"]
    value_col = None
    for col in value_columns:
        if col in df.columns:
            value_col = col
            break
    
    if value_col:
        summary["total_value"] = df[value_col].sum()
        # Get top holdings by value
        summary["top_holdings"] = df.nlargest(5, value_col)[
            ["Symbol", value_col, "Sector"] if "Sector" in df.columns else ["Symbol", value_col]
        ].to_dict("records")
    else:
        # Get top holdings by alphabetical order if no value data
        summary["top_holdings"] = df.head(5).to_dict("records")
    
    # Sector distribution
    if "Sector" in df.columns:
        sector_counts = df["Sector"].value_counts()
        summary["sector_distribution"] = sector_counts.to_dict()
        
        # Diversification metrics
        summary["diversification_stats"] = {
            "sectors_count": len(sector_counts),
            "largest_sector_weight": f"{(sector_counts.iloc[0] / len(df) * 100):.1f}%" if len(sector_counts) > 0 else "0%",
            "concentration_risk": "High" if len(sector_counts) < 3 else "Medium" if len(sector_counts) < 5 else "Low"
        }
    
    return summary


def get_market_context() -> dict:
    """
    Get current market context from NIFTY500 data.
    """
    context = {
        "total_nifty500_stocks": len(NIFTY500_DF),
        "available_sectors": [],
        "market_data_quality": "No data available"
    }
    
    if not NIFTY500_DF.empty:
        if "Sector" in NIFTY500_DF.columns:
            context["available_sectors"] = NIFTY500_DF["Sector"].dropna().unique().tolist()
        
        # Check data quality
        required_cols = ["Market Cap", "P/E Ratio", "ROE", "Beta"]
        available_cols = [col for col in required_cols if col in NIFTY500_DF.columns]
        context["market_data_quality"] = f"{len(available_cols)}/{len(required_cols)} fundamental metrics available"
    
    return context


def build_prompt(question: str, df: pd.DataFrame, analysis: dict = None) -> str:
    """
    Build a comprehensive, dynamic prompt for LLM using real portfolio and market data.
    
    Args:
        question (str): User's question
        df (pd.DataFrame): User's portfolio data
        analysis (dict): Optional pre-computed analysis results
    
    Returns:
        str: Rich, contextual prompt for LLM
    """
    try:
        # Build comprehensive portfolio summary
        portfolio_summary = build_comprehensive_portfolio_summary(df)
        
        # Get market context
        market_context = get_market_context()
        
        # Basic diversification snapshot in lieu of full health score
        if portfolio_summary["diversification_stats"]:
            div_stats = portfolio_summary["diversification_stats"]
            health_info = (
                "Portfolio diversification snapshot: "
                f"{div_stats.get('sectors_count', 'N/A')} sectors, "
                f"largest sector weight {div_stats.get('largest_sector_weight', 'N/A')}, "
                f"concentration risk {div_stats.get('concentration_risk', 'Unknown')}"
            )
        else:
            health_info = "Portfolio diversification metrics unavailable"
        
        # Get sectors for news/sentiment analysis
        portfolio_sectors = list(portfolio_summary["sector_distribution"].keys()) if portfolio_summary["sector_distribution"] else []
        
        # Get sector representatives for news
        sector_representatives = get_sector_representative_tickers(portfolio_sectors[:3])  # Limit to top 3 sectors
        
        # Fetch news/sentiment for key sectors
        sector_news = {}
        for sector, ticker in sector_representatives.items():
            try:
                # Use sentiment analysis without additional news fetching (articles=None means neutral sentiment)
                sentiment_data = get_stock_sentiment(ticker, articles=None)
                if sentiment_data and "error" not in sentiment_data:
                    sector_news[sector] = {
                        "representative_stock": ticker,
                        "sentiment": sentiment_data
                    }
            except Exception as e:
                logging.warning(f"Could not get sentiment for {sector}: {e}")
        
        # Build analysis insights text
        insights_text = health_info + "\n"
        if analysis:
            if "missing_sectors" in analysis:
                insights_text += f"- Missing Sectors: {', '.join(analysis['missing_sectors'])}\n"
            if "promising_sectors_ranked" in analysis:
                top_promising = analysis['promising_sectors_ranked'][:3] if analysis['promising_sectors_ranked'] else []
                insights_text += f"- Top Promising Sectors: {', '.join([s.get('sector', 'Unknown') for s in top_promising])}\n"
            if "stock_recommendations" in analysis:
                insights_text += f"- Stock Recommendation Categories: {list(analysis['stock_recommendations'].keys())}\n"
        
        # Build the comprehensive prompt
        prompt = f"""You are an expert Indian stock market financial advisor with deep knowledge of NSE/BSE markets and NIFTY 500 stocks.

=== USER'S PORTFOLIO ANALYSIS ===
Portfolio Overview:
- Total Stocks: {portfolio_summary['total_stocks']}
- Total Value: ₹{portfolio_summary['total_value']:,.2f} (if available)
- Sectors Count: {portfolio_summary['diversification_stats'].get('sectors_count', 'Unknown')}
- Concentration Risk: {portfolio_summary['diversification_stats'].get('concentration_risk', 'Unknown')}

Sector Distribution:
{dict(list(portfolio_summary['sector_distribution'].items())[:5]) if portfolio_summary['sector_distribution'] else 'Sector information not available'}

Top Holdings:
{portfolio_summary['top_holdings']}

=== MARKET CONTEXT ===
- NIFTY 500 Universe: {market_context['total_nifty500_stocks']} stocks available
- Available Sectors: {len(market_context['available_sectors'])} sectors in market
- Fundamental Data: {market_context['market_data_quality']}

=== CURRENT ANALYSIS INSIGHTS ===
{insights_text.strip()}

=== SECTOR NEWS & SENTIMENT ===
{sector_news if sector_news else 'Limited news data available - focusing on fundamental analysis'}

=== USER QUESTION ===
{question}

=== RESPONSE GUIDELINES ===
Please provide a detailed, actionable response considering:
1. The user's current portfolio composition and risk profile
2. Market fundamentals and sector performance
3. Diversification opportunities and risk management
4. Current market sentiment where available
5. Specific, NSE/BSE listed stock suggestions if relevant

Focus on practical, implementable advice suitable for Indian equity markets. If recommending stocks, ensure they are from NIFTY 500 universe where possible.
"""

        return prompt
        
    except Exception as e:
        logging.error(f"Error building prompt: {e}")
        # Fallback to simpler prompt
        return f"""You are a financial advisor for Indian stock markets.

The user has a portfolio with {len(df)} stocks and asks: {question}

Portfolio sample: {df.head(3).to_dict('records') if not df.empty else 'No data'}

Please provide helpful investment advice based on the available information."""


# =========================
# Portfolio Inquiry (moved here)
# =========================

# Optional: unified news support
try:
    from .news_fetcher import fetch_stock_news, get_sector_news_summary as summarize_news_llm  # type: ignore
except Exception:
    fetch_stock_news = None  # type: ignore
    summarize_news_llm = None  # type: ignore


def _summarize_sectors(df: pd.DataFrame) -> Dict[str, Any]:
    if "Sector" not in df.columns:
        return {"has_sector_data": False, "sector_breadth": 0, "top_sectors": []}
    vc = df["Sector"].dropna().value_counts()
    total = vc.sum() or 1
    top = [{"sector": s, "count": int(c), "percent": round(c / total * 100, 2)} for s, c in vc.head(5).items()]
    return {"has_sector_data": True, "sector_breadth": int(len(vc)), "top_sectors": top}


def _detect_return_column(df: pd.DataFrame) -> Optional[str]:
    candidates = [c for c in df.columns if any(k in c.lower() for k in ["return", "p/l", "gain", "pnl"])]
    return candidates[0] if candidates else None


def _performance_snapshot(df: pd.DataFrame, return_col: Optional[str]) -> Dict[str, Any]:
    if not return_col or return_col not in df.columns:
        return {}
    s = pd.to_numeric(df[return_col], errors="coerce").dropna()
    if s.empty:
        return {}
    return {
        "avg_return": round(s.mean(), 2),
        "median_return": round(s.median(), 2),
        "positive_pct": round((s > 0).mean() * 100, 2),
        "col": return_col,
    }


def _detect_value_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    value_col = next((c for c in df.columns if "value" in c.lower()), None)
    qty_col = next((c for c in df.columns if c.lower() in {"qty", "quantity", "shares"}), None)
    cost_col = next((c for c in df.columns if "cost" in c.lower()), None)
    return {"value_col": value_col, "qty_col": qty_col, "cost_col": cost_col}


def _compute_concentration(df: pd.DataFrame, cols: Dict[str, Optional[str]]) -> Dict[str, Any]:
    value_col = cols.get("value_col")
    qty_col = cols.get("qty_col")
    weights: List[float] = []
    method = None
    if value_col and value_col in df.columns:
        vals = pd.to_numeric(df[value_col], errors="coerce").fillna(0)
        total = vals.sum()
        if total > 0:
            weights = (vals / total).tolist()
            method = "value"
    elif qty_col and qty_col in df.columns:
        qtys = pd.to_numeric(df[qty_col], errors="coerce").fillna(0)
        total = qtys.sum()
        if total > 0:
            weights = (qtys / total).tolist()
            method = "quantity"
    if not weights:
        return {"available": False}
    weights_sorted = sorted(weights, reverse=True)
    top1 = round(weights_sorted[0] * 100, 2)
    top3 = round(sum(weights_sorted[:3]) * 100, 2)
    hhi = round(sum((w * 100) ** 2 for w in weights), 2)
    ent = -sum(w * math.log(w) for w in weights if w > 0)
    return {"available": True, "basis": method, "top1_pct": top1, "top3_pct": top3, "hhi": hhi, "entropy": round(ent, 3)}


def _map_symbols(df: pd.DataFrame) -> List[str]:
    for c in ["symbol", "ticker", "instrument", "Symbol", "Instrument"]:
        if c in df.columns:
            return list(df[c].astype(str).str.replace(".NS", "", regex=False).str.upper().unique())
    return []


def _normalize_text_for_match(text: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def _find_focal_ticker(user_query: str, df: pd.DataFrame) -> Optional[Tuple[str, str]]:
    qnorm = _normalize_text_for_match(user_query)
    # 1) Check portfolio symbols
    for sym in _map_symbols(df):
        if not sym:
            continue
        if _normalize_text_for_match(sym) in qnorm:
            return (sym + ".NS", sym)
    # 2) Check NIFTY500 symbols and company names
    try:
        nf = market_data.get_nifty500_data()
        if not nf.empty:
            if "Company Name" in nf.columns:
                for _, row in nf.iterrows():
                    name = str(row.get("Company Name", ""))
                    sym = (row.get("Yahoo_Ticker") or row.get("ticker") or (str(row.get("Symbol") or "").upper() + ".NS"))
                    if not name or not sym:
                        continue
                    n_low = (name or "").lower()
                    tokens = [t for t in n_low.replace("&", " ").replace("-", " ").split() if len(t) >= 4]
                    token_hits = sum(1 for t in tokens if _normalize_text_for_match(t) in qnorm)
                    if token_hits >= 2 or (token_hits == 1 and tokens and tokens[0] and _normalize_text_for_match(tokens[0]) in qnorm):
                        return (sym, name)
            for _, row in nf.iterrows():
                sym_raw = str(row.get("Symbol") or "").upper()
                if sym_raw and _normalize_text_for_match(sym_raw) in qnorm:
                    return ((row.get("Yahoo_Ticker") or sym_raw + ".NS"), sym_raw)
    except Exception:
        pass
    return None


def _sector_avg_1y_return(sector: Optional[str]) -> Optional[float]:
    if not sector:
        return None
    try:
        df = market_data.get_nifty500_from_database()
        if df.empty or "1y_return" not in df.columns or "Sector" not in df.columns:
            return None
        s = pd.to_numeric(df[df["Sector"].str.lower() == str(sector).lower()]["1y_return"], errors="coerce").dropna()
        return float(round(s.mean(), 2)) if not s.empty else None
    except Exception:
        return None


def _get_news_db_path() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "news.db"))


def _ensure_summary_cache_table(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS news_summary_cache (
            session_id TEXT,
            topic TEXT,
            summary TEXT,
            created_at TEXT,
            PRIMARY KEY (session_id, topic)
        )
        """
    )
    conn.commit()


def _get_cached_news_summary(session_id: Optional[str], topic: str, max_age_hours: int = 48) -> Optional[str]:
    if not session_id:
        return None
    try:
        db_path = _get_news_db_path()
        conn = sqlite3.connect(db_path)
        _ensure_summary_cache_table(conn)
        cur = conn.cursor()
        cur.execute(
            "SELECT summary, created_at FROM news_summary_cache WHERE session_id=? AND topic=?",
            (session_id, topic.lower().strip()),
        )
        row = cur.fetchone()
        conn.close()
        if not row:
            return None
        summary, created_at = row
        try:
            ts = datetime.fromisoformat(created_at)
            if datetime.now() - ts > timedelta(hours=max_age_hours):
                return None
        except Exception:
            pass
        return summary
    except Exception:
        return None


def _set_cached_news_summary(session_id: Optional[str], topic: str, summary: str) -> None:
    if not session_id:
        return
    try:
        db_path = _get_news_db_path()
        conn = sqlite3.connect(db_path)
        _ensure_summary_cache_table(conn)
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO news_summary_cache(session_id, topic, summary, created_at)
            VALUES(?,?,?,?)
            ON CONFLICT(session_id, topic) DO UPDATE SET
                summary=excluded.summary,
                created_at=excluded.created_at
            """,
            (session_id, topic.lower().strip(), summary.strip(), datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()
    except Exception:
        return


def _summarize_recent_news(topic: str, limit: int = 5, session_id: Optional[str] = None) -> str:
    try:
        cached = _get_cached_news_summary(session_id, topic)
        if cached:
            return cached
        arts = []
        if fetch_stock_news:
            arts = fetch_stock_news(topic, limit=limit)  # type: ignore
        if not arts:
            summary = "No recent news available"
            _set_cached_news_summary(session_id, topic, summary)
            return summary
        if summarize_news_llm:
            try:
                summary = summarize_news_llm(arts, sector_name=topic, max_len=360)  # type: ignore
                if summary:
                    _set_cached_news_summary(session_id, topic, summary)
                    return summary
            except Exception:
                pass
        lines = []
        for a in arts[:limit]:
            t = (a.get("title") or "").strip()
            src = a.get("source") or ""
            if t:
                lines.append(f"- {t} ({src})")
        summary = "\n".join(lines) if lines else "No recent news available"
        _set_cached_news_summary(session_id, topic, summary)
        return summary
    except Exception:
        return "No recent news available"


def _fetch_metrics(symbols: List[str], limit: int = 30) -> Dict[str, Dict[str, Any]]:
    metrics = {}
    for sym in symbols[:limit]:
        for v in [f"{sym}.NS", sym]:
            info = market_data.get_stock_data(v)
            if "error" not in info:
                metrics[sym] = {
                    "beta": info.get("beta"),
                    "debt_to_equity": info.get("debt_to_equity"),
                    "1y_return": info.get("1y_return"),
                    "market_cap": info.get("market_cap"),
                }
                break
    return metrics


def _aggregate_metric_flags(metrics: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not metrics:
        return {"available": False}
    vals = list(metrics.values())
    safe = lambda key: [v[key] for v in vals if isinstance(v.get(key), (int, float))]
    returns, debts, betas = map(safe, ["1y_return", "debt_to_equity", "beta"])
    return {
        "available": True,
        "coverage": len(vals),
        "neg_return_pct": round(sum(r < 0 for r in returns) / max(len(returns), 1) * 100, 2) if returns else None,
        "high_debt_pct": round(sum(d > 1 for d in debts) / max(len(debts), 1) * 100, 2) if debts else None,
        "high_beta_pct": round(sum(b > 1.2 for b in betas) / max(len(betas), 1) * 100, 2) if betas else None,
        "avg_beta": round(sum(betas) / len(betas), 2) if betas else None,
    }


def _few_shot_examples() -> str:
    return (
        """
### FEW-SHOT STYLE RESPONSES

Q: Why is my portfolio losing money?
A: Your portfolio appears concentrated in cyclical sectors, amplifying drawdowns during weak macro periods. Several holdings show negative 1Y returns and high beta exposure. Add defensive names (FMCG, Healthcare) and reduce volatility clusters.

Q: What do you think about my portfolio performance overall?
A: Diversification can be improved — top sectors dominate. Balance cyclical and secular growth exposure, limit single-stock weights, and define rebalance thresholds to sustain consistency.

Q: My portfolio has too many high-beta stocks. What should I do?
A: High beta increases volatility. Rotate 15–20% of exposure into low-beta or dividend-yielding stocks to stabilize returns and reduce sensitivity to short-term corrections.

Q: Why are my IT holdings underperforming?
A: IT stocks face valuation compression amid global slowdown. If overweight, consider gradual rebalancing into domestic growth or infra names. Retain quality compounders but reduce marginal players.

Q: Do I own Reliance stock in my portfolio?
A: Yes — you currently hold Reliance Industries. Your total investment is ₹1,25,000 across two tranches, forming 8.4% of your portfolio. The position is profitable with strong long-term fundamentals.

Q: Am I holding HDFC Bank in my portfolio?
A: Yes — HDFC Bank is part of your holdings with an invested amount of ₹92,500. The position accounts for 6.1% of your allocation. It provides stability and lowers overall portfolio beta.

Q: Do I have TCS in my portfolio?
A: No — TCS is not present in your current holdings. If you're seeking IT exposure, you can consider adding it gradually or review existing tech positions for overlap.

Q: Did I invest in Tata Motors?
A: Yes — you own Tata Motors with a total investment of ₹48,000, representing 3.2% of your portfolio. The stock has shown high volatility; monitor position sizing if risk tolerance is low.

Q: Is Adani Green part of my investments?
A: No — Adani Green is not included in your portfolio. If you're evaluating renewable energy exposure, consider its volatility and valuation risks before initiating a position.

Q: How much did I invest in ICICI Bank?
A: You have an active ICICI Bank position worth ₹70,000 invested, making up 4.9% of your equity exposure. It's one of the lower-risk holdings in your portfolio.

Q: Do I own any mid-cap IT stocks?
A: Yes — you hold LTIMindtree with an investment of ₹38,000. It adds mid-cap tech exposure but increases sector concentration; balance with non-tech names if needed.
"""
    ).strip()


def _build_focal_stock_section(user_query: str, df: pd.DataFrame, session_id: Optional[str] = None) -> Optional[str]:
    target = _find_focal_ticker(user_query, df)
    if not target:
        return None
    ticker, display = target
    info = market_data.get_stock_data(ticker)
    if info and "error" in info:
        info = {}
    sector = info.get("sector") if isinstance(info, dict) else None
    sec_avg = _sector_avg_1y_return(sector)
    news_summary = _summarize_recent_news(display or ticker, limit=5, session_id=session_id)

    def fmt(v, suffix=""):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "N/A"
        try:
            if isinstance(v, (int, float)):
                return f"{v:.2f}{suffix}"
            return str(v)
        except Exception:
            return str(v)

    lines = [
        f"Ticker: {ticker}",
        f"Company: {display}",
        f"Sector: {sector or 'N/A'}",
        f"1Y Return: {fmt(info.get('1y_return'), '%')}" + (f" (Sector avg: {fmt(sec_avg, '%')})" if sec_avg is not None else ""),
        f"Beta: {fmt(info.get('beta'))}",
        f"P/E: {fmt(info.get('pe_ratio'))}",
        f"Debt/Equity: {fmt(info.get('debt_to_equity'))}",
        f"ROE: {fmt(info.get('roe'), '%')}",
        f"Market Cap: {fmt(info.get('market_cap'))}",
        "",
        "Recent News Highlights:",
        news_summary,
    ]
    return "\n".join(lines)


def _build_llm_prompt(user_query: str, df: pd.DataFrame, session_id: Optional[str] = None) -> str:
    health = compute_portfolio_health(df)
    sector_data = _summarize_sectors(df)
    ret_col = _detect_return_column(df)
    perf = _performance_snapshot(df, ret_col)
    concentration = _compute_concentration(df, _detect_value_columns(df))
    metric_flags = _aggregate_metric_flags(_fetch_metrics(_map_symbols(df)))
    focal_section = _build_focal_stock_section(user_query, df, session_id=session_id)
    focal_block = ("--- FOCAL STOCK ANALYSIS ---\n" + focal_section + "\n-----------------------------") if focal_section else ""

    qual_parts: List[str] = []
    breadth = sector_data.get('sector_breadth') or 0
    if breadth == 0:
        qual_parts.append("diversification unclear (no sector data)")
    elif breadth < 3:
        qual_parts.append("high concentration")
    elif breadth < 5:
        qual_parts.append("moderate diversification")
    else:
        qual_parts.append("reasonably diversified")
    risk_level = (health.get('risk_level') or '').lower()
    if 'high' in risk_level:
        qual_parts.append("elevated risk profile")
    elif 'moderate' in risk_level:
        qual_parts.append("balanced risk stance")
    elif 'low' in risk_level:
        qual_parts.append("conservative risk stance")
    if concentration.get('available'):
        if concentration.get('top1_pct', 0) and concentration['top1_pct'] > 18:
            qual_parts.append("single-position heavy")
        if concentration.get('top3_pct', 0) and concentration['top3_pct'] > 45:
            qual_parts.append("top-3 cluster risk")
    if metric_flags.get('available'):
        if (metric_flags.get('neg_return_pct') or 0) > 50:
            qual_parts.append("broad negative momentum")
        if (metric_flags.get('high_debt_pct') or 0) > 40:
            qual_parts.append("elevated leverage exposure")
        if (metric_flags.get('avg_beta') or 0) > 1.2:
            qual_parts.append("high volatility tilt")
    qualitative_profile = ", ".join(qual_parts) if qual_parts else "profile signals limited due to sparse data"

    summary = f"""
Holdings: {len(df)}
Portfolio Profile: {qualitative_profile}
Sector Breadth: {sector_data.get('sector_breadth')}
Top Sectors: {', '.join(f"{s['sector']} {s['percent']}%" for s in sector_data.get('top_sectors', [])) or 'N/A'}
Performance Snapshot: {perf.get('avg_return', 'N/A')}% avg, {perf.get('positive_pct', 'N/A')}% positive
Concentration: Top1 {concentration.get('top1_pct', 'N/A')}%, Top3 {concentration.get('top3_pct', 'N/A')}%
Fundamental Flags: NegRet {metric_flags.get('neg_return_pct')}%, HighDebt {metric_flags.get('high_debt_pct')}%, AvgBeta {metric_flags.get('avg_beta')}
""".strip()

    # Add actual stock holdings list and sector breakdown
    inst_col = next((c for c in df.columns if c.lower() in ['instrument', 'symbol', 'stock']), None)
    sector_col = next((c for c in df.columns if c.lower() == 'sector'), None)
    
    holdings_list = ""
    if inst_col:
        stocks = df[inst_col].tolist()
        holdings_list = f"\n\nYour Current Holdings:\n{', '.join(stocks)}"
    
    # Add sector breakdown with stock names
    sector_breakdown = ""
    if sector_col and inst_col:
        sector_groups = df.groupby(sector_col)[inst_col].apply(list).to_dict()
        # Filter out Unknown/NaN sectors
        valid_sectors = {s: stocks for s, stocks in sector_groups.items() 
                        if pd.notna(s) and str(s).lower() not in ['unknown', 'nan', 'none', '']}
        if valid_sectors:
            sector_breakdown = f"\n\nSector Breakdown ({len(valid_sectors)} sectors):\n"
            for sector, stocks in sorted(valid_sectors.items(), key=lambda x: len(x[1]), reverse=True):
                stock_list = ', '.join(stocks)
                sector_breakdown += f"• {sector} ({len(stocks)}): {stock_list}\n"

    return f"""
You are a **professional portfolio analyst** for Indian equities.
Provide a concise, data-grounded response (<350 words) to the user's inquiry.
Be diagnostic, constructive, and forward-looking. Do NOT restate the query.

Use this style guide and examples:
{_few_shot_examples()}

--- PORTFOLIO SNAPSHOT ---
{summary}{holdings_list}{sector_breakdown}
---------------------------

{focal_block}

USER QUERY: {user_query}

RESPONSE REQUIREMENTS:
1. **For simple listing queries** (e.g., "name all sectors", "list holdings", "what stocks do I own", "how many sectors"):
   - Use the Sector Breakdown section above which EXCLUDES "Unknown" sectors
   - Provide ONLY a clean, direct answer (e.g., "You are investing in 4 sectors: ...")
   - Format as bullet points if listing sectors
   - Do add analysis and not commentary, nor recommendations
   - For "how many" queries, give the count first
   - Format as bullet points
   - Do NOT add commentary, rationale, or recommendations
2. **For specific stock queries** (e.g., "did I invest in X", "do I own Y"):
   - Answer YES/NO first, then provide brief context if relevant
3. **For analytical queries** (e.g., "why is X underperforming", "should I sell Y"):
   - Analyze performance using: recent news, 1Y return vs sector average, fundamentals (P/E, Beta, D/E, ROE)
   - Give 2-4 precise, actionable next steps
4. Do NOT mention any numeric health grade or internal score.
5. Qualitatively describe diversification (concentrated/moderate/broad) and risk only when asked.
6. Stay factual and context-aware. Avoid vague motivational language.
7. Use clean markdown (no emojis, no grade terms like 'Grade B+').
"""


def generate_portfolio_inquiry_response(user_query: str, df: pd.DataFrame, session_id: Optional[str] = None) -> str:
    prompt = _build_llm_prompt(user_query, df, session_id=session_id)
    client = _init_openai_client()
    if not client:
        focal = _build_focal_stock_section(user_query, df, session_id=session_id)
        head = "Focal Stock Analysis\n" + (focal or "No specific stock detected from your query.")
        tail = (
            "\n\nWhat this means:\n"
            "- 1Y return vs sector average helps quantify relative under/over-performance.\n"
            "- Beta indicates volatility; high beta can amplify drawdowns.\n"
            "- Debt/Equity and ROE indicate balance sheet strength and efficiency.\n\n"
            "Next steps:\n"
            "- If D/E is high or ROE weak vs peers, consider trimming/gradual exit.\n"
            "- If beta is high and portfolio is concentrated, reduce position size to <15% per name.\n"
            "- Re-evaluate after next earnings or material news catalysts."
        )
        return head + tail
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.30,
            max_tokens=700,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        logging.warning("Portfolio inquiry LLM error: %s", e)
        return (
            "LLM service temporarily unavailable. Focus on diversification — re-balance cyclical exposure, "
            "trim high-beta names, and strengthen cashflow-positive defensives."
        )


def detect_focal_ticker(user_query: str, df: pd.DataFrame) -> Optional[Tuple[str, str]]:
    try:
        return _find_focal_ticker(user_query, df)
    except Exception:
        return None