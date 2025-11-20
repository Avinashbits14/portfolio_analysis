"""
News Fetching Service

This module fetches sector-specific and stock-specific financial news
for the Portfolio Agent. It uses APIs (Tavily / NewsAPI) and maintains
a local SQLite cache to avoid redundant API calls.
"""

import os
import sqlite3
import requests
import logging
import json
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from . import llm_connector
 # (Removed mock usage; no randomness required)

# ---------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

# ---------------------------------------------------------
# NewsFetcher Class
# ---------------------------------------------------------
class NewsFetcher:
    """
    Fetches sector-specific or stock-specific financial news
    and maintains a local SQLite cache to optimize requests.
    """

    def __init__(
        self,
        tavily_api_key: Optional[str] = None,
        newsapi_key: Optional[str] = None,
        db_path: str = "news.db",
        debug: bool = False
    ):
        self.tavily_api_key = tavily_api_key or os.getenv("TAVILY_API_KEY")
        self.newsapi_key = newsapi_key or os.getenv("NEWS_API_KEY")
        self.db_path = db_path
        self.debug = debug

        if self.debug:
            logging.getLogger().setLevel(logging.DEBUG)

        self._init_db()
        logging.info("📰 NewsFetcher initialized")

    # ---------------------------------------------------------
    # Database setup and maintenance
    # ---------------------------------------------------------
    def _init_db(self):
        """Initialize the SQLite database for caching news"""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS news (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sector TEXT,
                title TEXT,
                summary TEXT,
                url TEXT UNIQUE,
                source TEXT,
                publishedAt TEXT,
                fetchedAt TEXT
            )
        """)
        conn.commit()
        conn.close()

    def _clear_old_news(self):
        """Remove old news entries older than 1 day"""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cutoff = datetime.now() - timedelta(days=1)
        cur.execute("DELETE FROM news WHERE fetchedAt < ?", (cutoff.isoformat(),))
        conn.commit()
        conn.close()

    # ---------------------------------------------------------
    # Fetching from APIs
    # ---------------------------------------------------------
    def _fetch_from_tavily(self, sector: str, limit: int = 5) -> List[Dict]:
        """Fetch sector news using Tavily constrained to finance domains.

        Strategy:
        1. Domain-focused query (Mint, Economic Times, Moneycontrol, etc.)
        2. If empty, broader finance query without domain filters
        """
        if not self.tavily_api_key:
            raise ValueError("TAVILY_API_KEY not found")

        finance_domains = [
            "livemint.com",
            "economictimes.com",
            "moneycontrol.com",
            "financialexpress.com",
            "businesstoday.in",
        ]

        def _query(domains: List[str] | None) -> List[Dict]:
            domain_clause = " OR ".join([f"site:{d}" for d in domains]) if domains else ""
            search_query = (
                f"{sector} sector India "
                + (domain_clause if domain_clause else "stock market outlook earnings")
            )
            url = "https://api.tavily.com/search"
            payload = {
                "api_key": self.tavily_api_key,
                "query": search_query,
                "num_results": limit,
            }
            resp = requests.post(url, json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            arts: List[Dict] = []
            for result in data.get("results", []):
                arts.append(
                    {
                        "sector": sector,
                        "title": result.get("title"),
                        "summary": result.get("content"),
                        "url": result.get("url"),
                        "source": "tavily",
                        "publishedAt": datetime.now().isoformat(),
                        "fetchedAt": datetime.now().isoformat(),
                    }
                )
            return arts

        # First attempt: domain constrained
        articles = _query(finance_domains)
        if not articles:
            logging.info(f"Tavily domain-filter yielded 0 results for {sector}; retrying with broader query")
            try:
                articles = _query(None)
            except Exception as e:
                logging.warning(f"Tavily broad retry failed for {sector}: {e}")
        return articles

    def _fetch_from_newsapi(self, query: str, limit: int = 5) -> List[Dict]:
        """Fetch news using NewsAPI"""
        if not self.newsapi_key:
            raise ValueError("NEWS_API_KEY not found")

        url = "https://newsapi.org/v2/everything"
        params = {
            "q": query,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": limit,
            "apiKey": self.newsapi_key
        }

        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        articles = []
        for art in data.get("articles", []):
            articles.append({
                "sector": query,
                "title": art.get("title"),
                "summary": art.get("description"),
                "url": art.get("url"),
                "source": art.get("source", {}).get("name", "newsapi"),
                "publishedAt": art.get("publishedAt"),
                "fetchedAt": datetime.now().isoformat()
            })
        return articles

    # ---------------------------------------------------------
    # (Mock disabled) Previously provided synthetic articles; now we return empty to signal no news.
    def _no_articles(self, sector: str) -> List[Dict]:
        return []
    

    # ---------------------------------------------------------
    # Cache Operations
    # ---------------------------------------------------------
    def _save_news(self, articles: List[Dict]):
        """Save fetched news to local SQLite database"""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        for art in articles:
            try:
                cur.execute("""
                    INSERT OR IGNORE INTO news
                    (sector, title, summary, url, source, publishedAt, fetchedAt)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    art["sector"], art["title"], art["summary"], art["url"],
                    art["source"], art["publishedAt"], art["fetchedAt"]
                ))
            except Exception as e:
                logging.error(f"❌ DB insert error: {e}")
        conn.commit()
        conn.close()

    def _fetch_from_db(self, sector: str, limit: int = 5) -> List[Dict]:
        """Fetch cached news from SQLite"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        # Exclude legacy mock rows
        cur.execute("""
            SELECT * FROM news WHERE sector = ? AND (source IS NULL OR source != 'mock')
            ORDER BY publishedAt DESC LIMIT ?
        """, (sector, limit))
        rows = cur.fetchall()
        # If only mock content exists historically, optionally purge it
        if not rows:
            try:
                cur.execute("SELECT COUNT(*) as c FROM news WHERE sector = ? AND source = 'mock'", (sector,))
                c = cur.fetchone()[0]
                if c:
                    logging.info(f"Purging {c} legacy mock rows for sector {sector}")
                    cur.execute("DELETE FROM news WHERE sector = ? AND source = 'mock'", (sector,))
                    conn.commit()
            except Exception as e:
                logging.warning(f"Mock purge failed for {sector}: {e}")
        conn.close()
        return [dict(r) for r in rows]

    def purge_mock(self) -> int:
        """Remove all legacy mock news rows from cache."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM news WHERE source='mock'")
        count = cur.fetchone()[0]
        cur.execute("DELETE FROM news WHERE source='mock'")
        conn.commit()
        conn.close()
        if count:
            logging.info(f"Removed {count} mock news rows from cache")
        return count

    # ---------------------------------------------------------
    # Public Methods
    # ---------------------------------------------------------
    def fetch_sector_news(self, sector: str, limit: int = 5, use_db: bool = True) -> List[Dict]:
        """Fetch sector-specific news, cached or live"""
        try:
            if use_db:
                cached = self._fetch_from_db(sector, limit)
                if cached:
                    logging.info(f"📦 Using cached news for sector: {sector}")
                    return cached

            # Try Tavily
            try:
                articles = self._fetch_from_tavily(sector, limit)
                if not articles:
                    # fallback to NewsAPI if Tavily returned empty
                    logging.info(f"No Tavily results for {sector}; attempting NewsAPI fallback")
                    try:
                        articles = self._fetch_from_newsapi(sector, limit)
                    except Exception as e_news:
                        logging.warning(f"NewsAPI fallback failed for {sector}: {e_news}")
                        articles = []
            except Exception as e:
                logging.warning(f"Tavily fetch error for {sector}: {e}; attempting NewsAPI fallback")
                try:
                    articles = self._fetch_from_newsapi(sector, limit)
                except Exception as e2:
                    logging.warning(f"NewsAPI fetch failed: {e2}; returning no recent news for sector {sector}")
                    articles = []

            self._save_news(articles)
            self._clear_old_news()
            return articles

        except Exception as e:
            logging.error(f"❌ Error fetching sector news: {e}; returning no recent news")
            return []

    def fetch_stock_news(self, ticker: str, limit: int = 3) -> List[Dict]:
        """Fetch stock-specific news"""
        return self.fetch_sector_news(ticker, limit=limit)

    def summarize_sector_news(self, sector: str, limit: int = 5) -> str:
        """Generate a short textual summary of recent news"""
        articles = self.fetch_sector_news(sector, limit)
        summary = "\n".join([f"- {a['title']} ({a['url']})" for a in articles])
        return f"🗞 Latest {sector} News:\n" + summary

    def fetch_news_for_sectors(self, sectors: List[str], limit: int = 5) -> Dict[str, List[Dict]]:
        """Fetch news for multiple sectors"""
        results = {}
        for sector in sectors:
            results[sector] = self.fetch_sector_news(sector, limit)
        return results


# ---------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------
def fetch_sector_news(sector: str, limit: int = 5) -> List[Dict]:
    return NewsFetcher().fetch_sector_news(sector, limit)


def fetch_stock_news(ticker: str, limit: int = 3) -> List[Dict]:
    return NewsFetcher().fetch_stock_news(ticker, limit)


def fetch_news_for_sectors(sectors: List[str], limit: int = 5) -> Dict[str, List[Dict]]:
    """Convenience wrapper to fetch news for multiple sectors with a fresh NewsFetcher."""
    return NewsFetcher().fetch_news_for_sectors(sectors, limit)


def get_sector_news_summary(articles: List[Dict], sector_name: Optional[str] = None, max_len: int = 360) -> str:
    """LLM-based sector news summary with few-shot prompting.

    Strategy:
      1. Filter invalid/mock articles.
      2. Build a compact bullet list of up to 6 articles (title + brief synopsis).
      3. Send to LLM with few-shot examples instructing a structured, sector-specific, < ~100 word output:
         Summary; Drivers; Risks; Tone.
      4. If LLM unavailable or error -> fallback to simple joined titles.
    """
    if not articles:
        return "No recent news available"

    valid = [a for a in articles if a and a.get('title') and a.get('source') != 'mock']
    if not valid:
        return "No recent news available"

    sample = valid[:6]

    def _short(txt: str, n=140):
        if not txt:
            return ''
        t = txt.strip().replace('\n', ' ')
        return t if len(t) <= n else t[:n-3].rstrip() + '...'

    bullet_lines = []
    for i, a in enumerate(sample, start=1):
        title = _short(a.get('title', ''))
        desc = a.get('description') or a.get('summary') or ''
        desc = _short(desc, 120)
        if desc and desc.lower() != title.lower():
            bullet_lines.append(f"{i}. {title} — {desc}")
        else:
            bullet_lines.append(f"{i}. {title}")
    articles_block = "\n".join(bullet_lines)

    # Few-shot examples
    example_1 = (
        "SECTOR: Indian Banking\n"
        "ARTICLES:\n"
        "1. PSU banks see surge in credit growth — Retail and MSME lending accelerate ahead of festive quarter\n"
        "2. RBI signals vigilance on unsecured loan expansion\n"
        "OUTPUT:\n"
        "Summary: Credit momentum broad-based with retail/MSME driving growth while regulators flag prudence. Drivers: Retail loan demand, MSME refinancing. Risks: Rising unsecured exposure, margin pressure if deposit repricing accelerates. Tone: mildly positive"
    )
    example_2 = (
        "SECTOR: Indian IT Services\n"
        "ARTICLES:\n"
        "1. Large caps cite slower US discretionary deals\n"
        "2. Mid-tier players focus on cost optimization wins\n"
        "OUTPUT:\n"
        "Summary: Demand environment soft with clients deferring discretionary spend; cost takeout work sustains pipelines. Drivers: Efficiency-led deals, cloud optimization. Risks: Delayed discretionary budgets, pricing pressure. Tone: neutral"
    )

    sector_label = sector_name or 'Sector'
    instruction = (
        "You are an equity analyst. Produce a concise sector-specific synthesis under 100 words. "
        "Format exactly:\n"
        "Summary: <one sentence core development> Drivers: <comma list> Risks: <comma list> Tone: <positive|mildly positive|neutral|cautious|negative>. "
        "Avoid generic macro filler; be specific; do not invent facts."
    )

    prompt = (
        f"{instruction}\n\n" +
        example_1 + "\n\n" +
        example_2 + "\n\n" +
        f"SECTOR: {sector_label}\nARTICLES:\n{articles_block}\nOUTPUT:\n"
    )

    llm_text = None
    try:
        llm_text = llm_connector.query_groq_sync(prompt)
    except Exception:
        llm_text = None

    def _clean(out: str) -> str:
        if not out:
            return ''
        out = out.strip()
        if 'Summary:' in out:
            if 'Tone:' in out:
                start = out.find('Summary:')
                end = out.find('Tone:') + len('Tone:') + 15
                out = out[start:end]
        return out.strip()

    summary = _clean(llm_text or '')
    if not summary or summary.startswith('LLM not configured'):
        joined = '; '.join([a.get('title', '').strip() for a in sample[:3] if a.get('title')])
        summary = joined if joined else "No recent news available"

    if len(summary) > max_len:
        summary = summary[:max_len-3].rstrip() + '...'
    return summary


# ---------------------------------------------------------
# Run standalone test
# ---------------------------------------------------------
if __name__ == "__main__":
    fetcher = NewsFetcher(debug=True)
    sector = "Banking"
    news = fetcher.fetch_sector_news(sector)
    print(f"Fetched {len(news)} news articles for {sector}")
    print(fetcher.summarize_sector_news(sector))
