"""
Heuristic Stock Classifier

Provides fast, deterministic stock classification (safe/moderate/risk)
and brief reasoning text without using an LLM.

Exports:
- classify_stock(stock_data, risk_profile="moderate") -> (classification, reasoning)
- _generate_fallback_reasoning(stock_data, classification) -> str
"""

import logging
from typing import Dict, Any, Tuple
from datetime import datetime

try:
    # Lazy import to avoid circular heavy imports at startup
    from .news_fetcher import fetch_stock_news  # convenience wrapper
except Exception:  # pragma: no cover
    fetch_stock_news = None  # type: ignore

_news_cache: Dict[str, Dict[str, Any]] = {}

def _fmt_pct(val: Any) -> str:
    try:
        return f"{float(val):.1f}%"
    except Exception:
        return "N/A"

def _get_headline(ticker: str) -> str | None:
    """Fetch (or reuse cached) single headline for a ticker; returns title or None."""
    if not fetch_stock_news:
        return None
    if ticker in _news_cache:
        return _news_cache[ticker].get("title")
    try:
        articles = fetch_stock_news(ticker, limit=1)
        if articles:
            _news_cache[ticker] = articles[0]
            return articles[0].get("title")
    except Exception:
        return None
    return None

def classify_stock(stock_data: Dict[str, Any], risk_profile: str = "moderate") -> Tuple[str, str]:
    """Classify a stock into safe / moderate / risk with an explanatory narrative.

    Heuristics (ordered):
      - Market cap tiers dominate (large >50k, mid >10k else small)
      - Escalate risk if very high beta (>1.3) or high debt_to_equity (>1.5)
      - Downgrade risk (toward safe) if strong ROE (>18) and positive 1y_return (>10%)
      - Sentiment (if negative) can push moderate → risk
    """
    try:
        mc = float(stock_data.get("market_cap") or 0)
    except Exception:
        mc = 0.0
    beta = stock_data.get("beta")
    try:
        beta = float(beta) if beta is not None else None
    except Exception:
        beta = None
    dte = stock_data.get("debt_to_equity")
    try:
        dte = float(dte) if dte is not None else None
    except Exception:
        dte = None
    pe = stock_data.get("pe_ratio")
    try:
        pe = float(pe) if pe is not None else None
    except Exception:
        pe = None
    roe = stock_data.get("roe")
    try:
        roe = float(roe) if roe is not None else None
    except Exception:
        roe = None
    ret_1y = stock_data.get("1y_return")
    try:
        ret_1y = float(ret_1y) if ret_1y is not None else None
    except Exception:
        ret_1y = None
    sentiment = (stock_data.get("sentiment") or "neutral").lower()

    # Revised base classification by market cap (heuristic; assumes millions INR)
    # Large Cap: >= 80k, Upper Mid: 40k-80k, Mid: 15k-40k, Small: <15k
    if mc >= 80_000:
        classification = "safe"
    elif mc >= 40_000:
        classification = "moderate"
    elif mc >= 15_000:
        classification = "moderate"
    else:
        classification = "risk"  # small cap baseline

    # Adjust classification with risk factors
    # Risk flag evaluation
    risk_flags = []
    if beta and beta > 1.5:
        risk_flags.append("high_beta")
    if dte and dte > 2.0:
        risk_flags.append("high_leverage")
    if ret_1y is not None and ret_1y < -8:
        risk_flags.append("negative_momentum")
    if sentiment in {"negative", "bearish"}:
        risk_flags.append("negative_sentiment")
    if roe is not None and roe < 6:
        risk_flags.append("low_roe")

    severe_combo = (beta and beta > 2.0) and (ret_1y is not None and ret_1y < -15)

    # Escalation logic:
    # - Small caps stay risk.
    # - Moderate/safe escalate one level worse per multiple risk flags.
    # - Large caps only become risk if severe_combo or >=3 risk flags.
    if classification == "safe":
        if severe_combo or len(risk_flags) >= 3:
            classification = "risk"
        elif len(risk_flags) == 2:
            classification = "moderate"
    elif classification == "moderate":
        if severe_combo or len(risk_flags) >= 2:
            classification = "risk"

    # Quality upgrade (cannot upgrade past moderate if originally small cap risk)
    if classification == "risk" and (roe and roe > 18) and (ret_1y and ret_1y > 12) and (dte is not None and dte < 1.2) and (sentiment in {"positive", "bullish"}):
        classification = "moderate"
    if classification == "moderate" and (roe and roe > 22) and (ret_1y and ret_1y > 18) and not risk_flags:
        classification = "safe"

    # Build reasoning narrative
    parts = []
    if mc:
        tier = "large" if mc > 50_000 else "mid" if mc > 10_000 else "small"
        parts.append(f"{tier}-cap (₹{mc:,.0f}M)")
    if beta is not None:
        parts.append(f"beta {beta:.2f}")
    if dte is not None:
        parts.append(f"D/E {dte:.2f}")
    if pe is not None:
        parts.append(f"P/E {pe:.1f}")
    if roe is not None:
        parts.append(f"ROE {roe:.1f}%")
    if ret_1y is not None:
        parts.append(f"1Y {ret_1y:.1f}%")
    parts.append(f"sentiment {sentiment}")

    ticker = stock_data.get("Yahoo_Ticker") or stock_data.get("ticker") or "N/A"
    headline = _get_headline(ticker) if ticker else None
    if headline:
        parts.append(f"news: {headline[:60]}" + ("…" if len(headline) > 60 else ""))

    if risk_flags:
        parts.append("flags=" + "+".join(risk_flags))
    reasoning = f"Classified as {classification} due to " + ", ".join(parts)
    return classification, reasoning

def _generate_fallback_reasoning(stock_data: Dict[str, Any], classification: str) -> str:
    ticker = stock_data.get("Yahoo_Ticker") or stock_data.get("ticker") or "stock"
    return f"Classified as {classification} for {ticker} based on available fundamentals and risk heuristics"
