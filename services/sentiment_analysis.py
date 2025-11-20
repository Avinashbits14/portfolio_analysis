"""
LLM-driven sentiment analysis for stocks and sectors.
Context: Financial news / earnings / macro analysis.
"""

from __future__ import annotations
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from . import config  # your env/config loader
import sqlite3
import json

# ----------------------------- Lightweight Lexicon (Enhancement A) -----------------------------
# Minimal financial polarity lexicon for fallback when LLM unavailable.
_LEX_POS = {
    "growth": 1.0, "surge": 1.2, "record": 1.1, "strong": 1.0, "improved": 0.9,
    "profit": 0.8, "profits": 0.8, "beat": 1.0, "beats": 1.0, "expansion": 0.9,
    "resilient": 0.9, "optimistic": 1.0, "robust": 1.0, "upgrade": 0.8, "demand": 0.6
}
_LEX_NEG = {
    "loss": 1.1, "losses": 1.1, "decline": 1.0, "slump": 1.2, "weak": 0.9,
    "cut": 0.7, "cuts": 0.7, "downgrade": 1.0, "risk": 0.5, "risks": 0.5,
    "pressure": 0.7, "fall": 0.8, "drop": 0.8, "concern": 0.8, "concerns": 0.8,
    "slowdown": 1.1, "recession": 1.3, "volatility": 0.9
}
_NEGATORS = {"no", "not", "never", "without"}

def _lexicon_score_article(title: str, summary: str) -> float:
    def tok_score(txt: str) -> float:
        if not txt: return 0.0
        tokens = [t.strip(".,!?()[]{}'\"%:").lower() for t in txt.split()]
        score = 0.0
        negate = 0
        for t in tokens:
            if t in _NEGATORS:
                negate = 2
                continue
            base = 0.0
            if t in _LEX_POS: base = _LEX_POS[t]
            elif t in _LEX_NEG: base = -_LEX_NEG[t]
            if base != 0.0:
                if negate > 0:
                    base = -base
                    negate -= 1
                score += base
        return score
    # Title weighted heavier than summary
    raw = tok_score(title) * 0.65 + tok_score(summary) * 0.35
    # Bound score into [-5,5] then normalize to [-1,1]
    raw = max(-5.0, min(5.0, raw))
    return raw / 5.0

def _lexicon_aggregate(articles: list[dict]) -> dict:
    if not articles:
        return {"sentiment": "neutral", "sentiment_score": 0.0, "confidence": 0.1, "reason": "No articles provided"}
    scores = [_lexicon_score_article(a.get('title',''), a.get('summary','')) for a in articles]
    avg = sum(scores)/len(scores) if scores else 0.0
    label = 'positive' if avg > 0.18 else 'negative' if avg < -0.18 else 'neutral'
    # Confidence: logistic-ish growth by article count
    import math
    conf = round(1 - math.exp(-len(scores)/4), 3)
    return {"sentiment": label, "sentiment_score": round(avg,4), "confidence": conf, "reason": "Lexicon fallback classification"}

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

_client = None


def _init_openai_client():
    """Initialize OpenAI client once."""
    global _client
    if _client is not None:
        return _client
    if not OpenAI:
        logger.warning("OpenAI SDK not installed.")
        return None
    api_key = config.get_setting("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OPENAI_API_KEY missing; LLM sentiment disabled.")
        return None
    _client = OpenAI()
    logger.info("OpenAI client initialized for sentiment analysis.")
    return _client


# ----------------------------- DB Cache Setup -----------------------------
DB_PATH = "sentiment_cache.db"

def _init_db():
    """Create SQLite cache table if not exists."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sentiment_cache (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity TEXT,
            entity_type TEXT,
            sentiment TEXT,
            score REAL,
            confidence REAL,
            last_updated TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

_init_db()


def _get_cached_sentiment(entity: str, entity_type: str) -> Optional[Dict[str, Any]]:
    """Return cached sentiment if updated <24h ago."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT sentiment, score, confidence, last_updated 
        FROM sentiment_cache 
        WHERE entity=? AND entity_type=? 
        ORDER BY last_updated DESC LIMIT 1
    """, (entity, entity_type))
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    last_updated = datetime.fromisoformat(row[3])
    if datetime.utcnow() - last_updated > timedelta(hours=24):
        return None
    return {"sentiment": row[0], "sentiment_score": row[1], "confidence": row[2]}


def _cache_sentiment(entity: str, entity_type: str, result: Dict[str, Any]):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO sentiment_cache (entity, entity_type, sentiment, score, confidence, last_updated)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        entity,
        entity_type,
        result.get("sentiment"),
        result.get("sentiment_score"),
        result.get("confidence", 0.8),
        datetime.utcnow().isoformat()
    ))
    conn.commit()
    conn.close()


# ----------------------------- LLM Prompt -----------------------------
def _build_prompt(entity: str, articles: List[Dict[str, Any]], entity_type: str) -> str:
    examples = """
### FEW-SHOT FINANCIAL SENTIMENT EXAMPLES
Q: Company ABC reports Q2 results with 15% revenue growth but declining margins.
A: Neutral (Positive topline growth offset by profitability concerns.)

Q: XYZ shares slump after CEO warns of slower demand in coming quarters.
A: Negative (Clear forward-looking weakness and bearish market tone.)

Q: DEF surges after record profits and guidance raise for FY25.
A: Positive (Strong operational and sentiment signals.)
"""

    sample_texts = "\n".join(
        f"- {a.get('title','')} | {a.get('summary','')}" for a in articles[:5]
    )
    return f"""
You are an expert financial sentiment analyst. 
Classify the **overall sentiment** of the following {entity_type} news 
as one of: Positive | Neutral | Negative.  

For each classification, also provide:
- sentiment_score (between -1 and 1)
- confidence (0 to 1)
- one-sentence justification.

{examples}

ENTITY: {entity} ({entity_type})
ARTICLES:
{sample_texts}

Output JSON ONLY:
{{
  "sentiment": "positive|neutral|negative",
  "sentiment_score": float,
  "confidence": float,
  "reason": "..."
}}
"""


# ----------------------------- Main LLM Logic -----------------------------
def analyze_entity_sentiment(entity: str, articles: List[Dict[str, Any]], entity_type: str = "stock") -> Dict[str, Any]:
    """LLM-based sentiment for stock or sector, with SQLite caching."""
    cached = _get_cached_sentiment(entity, entity_type)
    if cached:
        return cached

    client = _init_openai_client()
    if not client:
        # Enhancement A: lexicon fallback instead of always neutral
        return _lexicon_aggregate(articles)

    prompt = _build_prompt(entity, articles, entity_type)

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=300
        )
        import json
        content = resp.choices[0].message.content.strip()
        result = json.loads(content)

        # Cache result
        _cache_sentiment(entity, entity_type, result)
        return result

    except Exception as e:
        logger.warning(f"LLM sentiment failed for {entity}: {e}")
        return {"sentiment": "neutral", "sentiment_score": 0.0, "confidence": 0.1}


def analyze_sector_sentiment(sector_news: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Batch analyze multiple sectors returning structure compatible with existing callers.

    Expected by other modules (e.g. recommendation.get_comprehensive_sector_analysis) to have:
        {
          "SectorName": {
              "sentiment": {
                   "overall_sentiment": <label>,
                   "sentiment_score": <float>,
                   "confidence": <float>
              }
          }, ...
        }
    """
    # Enhancement D: batch LLM call for uncached sectors
    results: Dict[str, Any] = {}
    uncached: Dict[str, List[Dict[str, Any]]] = {}
    client = _init_openai_client()

    # First, attempt to use cache
    for sector, articles in sector_news.items():
        cached = _get_cached_sentiment(sector, 'sector')
        if cached:
            results[sector] = {"sentiment": {
                "overall_sentiment": cached.get("sentiment", "neutral"),
                "sentiment_score": cached.get("sentiment_score", 0.0),
                "confidence": cached.get("confidence", 0.0)
            }}
        else:
            uncached[sector] = articles

    # If no uncached sectors, return immediately
    if not uncached:
        return results

    # If no client, fallback lexicon per sector
    if not client:
        for sector, arts in uncached.items():
            base = _lexicon_aggregate(arts)
            _cache_sentiment(sector, 'sector', base)
            results[sector] = {"sentiment": {
                "overall_sentiment": base.get("sentiment"),
                "sentiment_score": base.get("sentiment_score"),
                "confidence": base.get("confidence"),
                "reason": base.get("reason")
            }}
        return results

    # Build batch prompt
    # For each sector include up to 5 articles lines
    batch_blocks = []
    for sector, arts in uncached.items():
        lines = []
        for a in arts[:5]:
            lines.append(f"- {a.get('title','')} | {a.get('summary','')}")
        block = f"### SECTOR: {sector}\n" + "\n".join(lines)
        batch_blocks.append(block)

    batch_examples = """Examples:\nSECTOR: Auto\nSentiment: Positive | Score: 0.65 | Confidence: 0.78 | Reason: Strong demand and margin expansion.\nSECTOR: Metals\nSentiment: Negative | Score: -0.55 | Confidence: 0.70 | Reason: Price decline and slowdown commentary.\n"""

    batch_prompt = (
        "You are a financial sentiment classifier. For each sector block classify overall news tone as Positive, Neutral, or Negative. "
        "Return strict JSON object mapping sector name to an object with keys sentiment (lowercase), sentiment_score (-1..1), confidence (0..1), reason (short).\n\n"
        + batch_examples + "\nBLOCKS:\n" + "\n\n".join(batch_blocks) + "\n\nJSON OUTPUT:" )

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": batch_prompt}],
            temperature=0.3,
            max_tokens=800
        )
        content = resp.choices[0].message.content.strip()
        parsed = json.loads(content)
    except Exception as e:
        logger.warning(f"Batch sector sentiment failed ({e}); falling back to per-sector calls.")
        parsed = {}

    for sector, arts in uncached.items():
        if sector in parsed:
            data = parsed[sector]
            # Normalize keys
            sentiment = str(data.get('sentiment','neutral')).lower()
            score = float(data.get('sentiment_score', 0.0))
            conf = float(data.get('confidence', 0.5))
            result_obj = {
                "sentiment": sentiment,
                "sentiment_score": score,
                "confidence": conf,
                "reason": data.get('reason')
            }
            _cache_sentiment(sector, 'sector', result_obj)
            results[sector] = {"sentiment": {
                "overall_sentiment": sentiment,
                "sentiment_score": score,
                "confidence": conf,
                **({"reason": data.get('reason')} if data.get('reason') else {})
            }}
        else:
            # fallback single call or lexicon if needed
            base = analyze_entity_sentiment(sector, arts, 'sector')
            results[sector] = {"sentiment": {
                "overall_sentiment": base.get("sentiment", "neutral"),
                "sentiment_score": base.get("sentiment_score", 0.0),
                "confidence": base.get("confidence", 0.0),
                **({"reason": base.get('reason')} if base.get('reason') else {})
            }}
    return results


def get_stock_sentiment(ticker: str, articles: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Backward-compatible stock sentiment API used elsewhere.

    If articles is None/empty we return a neutral placeholder (low confidence).
    If articles exist, we reuse the LLM entity sentiment analyzer.
    """
    if not articles:
        return {"sentiment": "neutral", "sentiment_score": 0.0, "confidence": 0.15, "ticker": ticker}
    res = analyze_entity_sentiment(ticker, articles, "stock")
    return {
        "sentiment": res.get("sentiment", "neutral"),
        "sentiment_score": res.get("sentiment_score", 0.0),
        "confidence": res.get("confidence", 0.0),
        "ticker": ticker,
        **({"reason": res.get("reason")} if res.get("reason") else {})
    }


def analyze_text_sentiment(text: str) -> Dict[str, Any]:
    """Simple wrapper to classify arbitrary text (single item) with caching bypass.

    We treat the text as a pseudo-article for scoring.
    """
    # Minimal fast path if text is empty
    if not text or not text.strip():
        return {"sentiment": "neutral", "sentiment_score": 0.0, "confidence": 0.0}
    pseudo_article = {"title": text[:120], "summary": text[120:240]}
    res = analyze_entity_sentiment("_text_", [pseudo_article], "text")
    return {
        "sentiment": res.get("sentiment", "neutral"),
        "sentiment_score": res.get("sentiment_score", 0.0),
        "confidence": res.get("confidence", 0.0),
        **({"reason": res.get("reason")} if res.get("reason") else {})
    }
