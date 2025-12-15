<<<<<<< HEAD
# Stock Portfolio Analysis Agent 📊

An AI-powered conversational agent for intelligent stock portfolio analysis, market insights, and investment recommendations. Built with FastAPI, Streamlit, and OpenAI GPT-4.

## Features

### 🎯 Core Capabilities
- **Portfolio Upload & Enrichment**: Upload your holdings CSV and automatically enrich with sector classification from NIFTY 500
- **Conversational Analysis**: Natural language queries about your portfolio
- **Intent-Driven Responses**: Smart classification of queries into structured analysis, portfolio inquiries, general finance, or non-finance
- **Sector Analysis**: Comprehensive sector-wise breakdown with diversification metrics
- **Portfolio Health Scoring**: Multi-dimensional evaluation of portfolio quality
- **News Aggregation**: Real-time financial news from Tavily and NewsAPI
- **Sentiment Analysis**: AI-powered sentiment scoring for stocks and sectors
- **Market Data Integration**: Live fundamental metrics (PE, ROE, Beta, Debt/Equity, 52W High/Low)
- **Daily Auto-Refresh**: Automated NIFTY 500 data refresh at 3:30 PM IST

### 🤖 Intelligence Features
- **Context-Aware Memory**: Maintains conversation history per session
- **Few-Shot Learning**: Enhanced intent classification with domain-specific examples
- **Smart Recommendations**: Sector-specific stock suggestions based on portfolio gaps
- **Batch Processing**: Efficient data fetching for large portfolios

## Architecture

### Tech Stack
- **Backend**: FastAPI (Python 3.8+)
- **Frontend**: Streamlit
- **LLM**: OpenAI GPT-4o-mini
- **Database**: SQLite (stock_metrics.db, news.db, sentiment_cache.db)
- **Data Sources**: 
  - NSE NIFTY 500 (https://archives.nseindia.com/content/indices/ind_nifty500list.csv)
  - yfinance for fundamentals
  - Tavily & NewsAPI for news
- **Memory**: LangChain ConversationBufferMemory
- **Scheduler**: Background thread with `schedule` library

### Project Structure
```
stock_Agent/
├── app/
│   ├── __init__.py
│   └── main.py                  # FastAPI application entry
├── services/
│   ├── config.py                # Configuration & API keys
│   ├── routes.py                # API endpoints (upload, chat)
│   ├── intent_classifier.py    # Query intent classification
│   ├── portfolio_enrichment.py # Sector mapping at upload
│   ├── sector_analysis.py      # Sector-wise analysis
│   ├── portfolio_health.py     # Health scoring logic
│   ├── market_data.py           # NIFTY 500 & fundamentals
│   ├── news_fetcher.py          # News aggregation with caching
│   ├── sentiment_analysis.py   # LLM sentiment scoring
│   ├── recommendation.py        # Stock recommendations
│   ├── daily_refresh.py         # Automated data refresh
│   ├── prompt_builder.py        # LLM prompt construction
│   ├── memory.py                # Conversation memory
│   ├── llm_connector.py         # OpenAI API wrapper
│   └── stock_classifier.py     # Stock categorization
├── streamlit_app.py             # Streamlit UI
└── requirements.txt             # Python dependencies
```

## Installation

### Prerequisites
- Python 3.8 or higher
- OpenAI API key
- Tavily API key (optional, for enhanced news)
- NewsAPI key (optional, fallback news source)

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd stock_Agent
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API keys**
   
   Edit `services/config.py` and add your API keys:
   ```python
   OPENAI_API_KEY = "your-openai-api-key"
   TAVILY_API_KEY = "your-tavily-api-key"
   NEWSAPI_KEY = "your-newsapi-key"
   ```

4. **Start the backend server**
   ```bash
   uvicorn app.main:app --reload
   ```
   Backend runs on `http://localhost:8000`

5. **Start the Streamlit frontend** (in a new terminal)
   ```bash
   streamlit run streamlit_app.py
   ```
   Frontend runs on `http://localhost:8501`

## Usage

### Portfolio Upload
1. Prepare your holdings CSV with columns: `Symbol`, `Quantity`, `Avg Cost`
2. Upload via Streamlit interface
3. Agent automatically enriches with Sector data from NIFTY 500

### Example CSV Format
```csv
Symbol,Quantity,Avg Cost
RELIANCE,50,2450.00
TCS,30,3500.00
HDFCBANK,100,1600.00
```

### Query Examples

**Portfolio Inquiries**
- "Do I own HDFC Bank?"
- "Show me all my technology stocks"
- "Did I invest in L&T?"
- "What's my average cost for Reliance?"

**Sector Analysis**
- "Name all sectors I'm investing in"
- "What stocks are in the technology sector?"
- "Show me sector-wise breakdown"
- "Analyze my sector diversification"

**Structured Analysis**
- "Analyze my portfolio"
- "Give me a comprehensive sector analysis"
- "What's my portfolio health score?"
- "Show me diversification metrics"

**General Finance**
- "What's happening with Infosys stock today?"
- "Latest news on banking sector"
- "Should I invest in pharma stocks?"
- "Explain PE ratio"

## Key Components

### 1. Portfolio Enrichment
**File**: `services/portfolio_enrichment.py`

Automatically maps uploaded stocks to NIFTY 500 for instant sector classification:
- Symbol normalization (handles .NS suffix, special characters)
- Fast sector mapping (< 2 seconds for typical portfolios)
- Fundamentals fetched on-demand during analysis

### 2. Intent Classification
**File**: `services/intent_classifier.py`

Four intent categories with few-shot learning:
- **portfolio_inquiry**: Simple queries about holdings
- **structured_analysis**: Request for detailed analysis
- **general_finance**: Market/stock questions without portfolio context
- **non_finance**: Off-topic queries

### 3. Daily Data Refresh
**File**: `services/daily_refresh.py`

Automated background scheduler:
- Runs daily at 3:30 PM IST (post-market close)
- Fetches fresh NIFTY 500 list from NSE
- Updates fundamental metrics for all 500 stocks
- Saves to SQLite with timestamp tracking
- Immediate refresh on startup if data is stale

### 4. News & Sentiment
**Files**: `services/news_fetcher.py`, `services/sentiment_analysis.py`

- 24-hour cache for news articles (SQLite)
- Tavily primary source (domain-focused: Mint, ET, Moneycontrol)
- NewsAPI fallback
- LLM-driven sentiment analysis with lexicon fallback
- Entity-level sentiment scoring (stock/sector)

### 5. Memory System
**File**: `services/memory.py`

Session-based conversation memory:
- Per-session chat history (JSON files)
- Portfolio context persistence
- LangChain ConversationBufferMemory integration

## Configuration

### Key Settings (services/config.py)
```python
# API Keys
OPENAI_API_KEY = "your-key"
TAVILY_API_KEY = "your-key"
NEWSAPI_KEY = "your-key"

# Model Configuration
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.3

# Cache TTL
NEWS_CACHE_HOURS = 24
SENTIMENT_CACHE_HOURS = 24

# Market Hours
MARKET_CLOSE_TIME_IST = "15:30"
```

## Data Sources

### NIFTY 500 List
- **Source**: NSE India Archives
- **URL**: https://archives.nseindia.com/content/indices/ind_nifty500list.csv
- **Refresh**: Daily at 3:30 PM IST
- **Fallback**: Local CSV backup in `services/nifty500.csv`

### Stock Fundamentals
- **Source**: yfinance
- **Metrics**: PE Ratio, ROE, Beta, Debt/Equity, 52W High/Low, 1Y Return
- **Storage**: SQLite (`stock_metrics.db`)

### News Sources
- **Primary**: Tavily API (curated financial domains)
- **Fallback**: NewsAPI
- **Cache**: 24 hours in `news.db`

## Performance Optimizations

1. **Fast Upload**: Only Sector mapping at upload time (~2s)
2. **Lazy Loading**: Fundamentals fetched on-demand during analysis
3. **Batch Queries**: Bulk data fetching for multiple stocks
4. **Smart Caching**: News, sentiment, and fundamentals cached with TTL
5. **Symbol Normalization**: Pre-processed for faster NIFTY 500 matching

## Demo Test Questions

Use these to showcase agent capabilities:

**Portfolio Basics**
1. "Show me all my holdings"
2. "What's the total value of my portfolio?"
3. "Do I own HDFC Bank stock?"

**Sector Analysis**
4. "Name all sectors I'm investing in"
5. "What stocks are in the technology sector?"
6. "Analyze my sector diversification"

**Stock Specific**
7. "Give me details about my Reliance holdings"
8. "What's the latest news on TCS?"
9. "Should I buy more Infosys?"

**Portfolio Health**
10. "Analyze my portfolio health"
11. "What are the risks in my portfolio?"
12. "Give me a comprehensive sector analysis"

**Market Insights**
13. "What's happening with IT stocks today?"
14. "Latest news on banking sector"
15. "Recommend some stocks for diversification"

## Troubleshooting

### Common Issues

**Q: Portfolio upload times out**
- **A**: Check if `enrich_portfolio()` is only mapping Sector (not fetching fundamentals). Fundamentals should be fetched on-demand.

**Q: Sector showing as "Unknown"**
- **A**: Stock symbol may not be in NIFTY 500. Check `services/nifty500.csv` or NSE list.

**Q: News seems outdated**
- **A**: Cache TTL is 24 hours. Adjust in `services/news_fetcher.py` (`timedelta(days=1)` to `timedelta(hours=6)`).

**Q: Daily refresh not working**
- **A**: Check `services/last_refresh.txt` timestamp. Verify scheduler initialized in `app/main.py`.

**Q: Intent misclassification**
- **A**: Add more few-shot examples in `services/intent_classifier.py` for specific query patterns.

## API Endpoints

### POST `/upload_portfolio`
Upload portfolio CSV for enrichment and analysis.

**Request**: `multipart/form-data` with CSV file

**Response**:
```json
{
  "message": "Portfolio uploaded successfully",
  "session_id": "abc123",
  "stocks": ["RELIANCE", "TCS", "HDFCBANK"],
  "total_stocks": 3
}
```

### POST `/chat`
Send conversational query to agent.

**Request**:
```json
{
  "session_id": "abc123",
  "query": "Show me my technology stocks"
}
```

**Response**:
```json
{
  "response": "You have 3 technology stocks: KPITTECH, TATATECH, HAPPSTMNDS",
  "intent": "portfolio_inquiry"
}
```

## Contributing

Contributions welcome! Areas for enhancement:
- Add more data sources for fundamentals
- Implement technical analysis indicators
- Support for multiple portfolios per user
- Export analysis reports (PDF/Excel)
- Real-time price alerts
- Backtesting capabilities

## License

[Add your license here]

## Contact

[Add your contact information]

---

**Built with ❤️ using FastAPI, Streamlit, and OpenAI GPT-4**
=======
Portfolio Analyzer agent
>>>>>>> e73c16775f8225ce1ccb2ed5454179ff2d36c656
