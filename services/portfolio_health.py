from __future__ import annotations
import pandas as pd
import logging
from typing import Dict, Any
from datetime import datetime
import json, re
try:
    from .llm_connector import query_groq_sync  # unified LLM connector
except Exception:
    query_groq_sync = None


def compute_portfolio_health(df: pd.DataFrame) -> Dict[str, Any]:
    """
    LLM-based portfolio health scoring.

    This function summarizes a portfolio's quality using an LLM model,
    which reviews metrics like returns, volatility, diversification, and
    valuation implied from the holdings table.

    Returns a structure with:
        - overall_score: float (1–100)
        - grade: str (A+/A/B+/B/C)
        - reasoning: str
        - generated_at: ISO timestamp
    """
    if df is None or df.empty:
        return {
            "overall_score": 0,
            "grade": "N/A",
            "reasoning": "Empty or missing portfolio file.",
            "generated_at": datetime.utcnow().isoformat()
        }

    if query_groq_sync is None:
        logging.warning("⚠️ LLM connector unavailable; fallback to neutral output.")
        return {
            "overall_score": 50,
            "grade": "B",
            "reasoning": "LLM unavailable — default neutral score.",
            "generated_at": datetime.utcnow().isoformat()
        }

    # Convert small sample of portfolio to readable JSON (truncate to 15 rows)
    df_preview = df.head(15).to_dict(orient="records")

    prompt = f"""
You are a professional portfolio risk and performance analyst.

Below is a user's stock portfolio (each record has details like ticker, sector, amount invested, returns, etc.).
Your job is to rate the portfolio health on a scale from 1 to 100, based on:
- Overall returns performance
- Volatility and diversification
- Market cap distribution (large-cap vs small-cap)
- Leverage or riskiness (if visible)
- Sector balance

Be concise but insightful. Provide a numeric score and short reasoning.

Portfolio sample:
{df}

Return your response in **this JSON format only**:
{{
  "overall_score": <number 1–100>,
  "grade": "<A+/A/A-/B+/B/B-/C>",
  "reasoning": "<short 1–2 line reasoning>"
}}
"""

    try:
        response = query_groq_sync(prompt)
        if not response:
            raise ValueError("Empty LLM response")
    except Exception as e:
        logging.error(f"LLM portfolio analysis failed: {e}")
        return {
            "overall_score": 50,
            "grade": "B",
            "reasoning": "LLM call failed; returning neutral score.",
            "generated_at": datetime.utcnow().isoformat()
        }

    # Parse structured response (LLM sometimes returns plain text)
    
    parsed = {}
    try:
        match = re.search(r"\{[\s\S]*\}", response)
        if match:
            parsed = json.loads(match.group(0))
    except Exception as e:
        logging.warning(f"⚠️ Could not parse LLM JSON: {e}")
        parsed = {}

    score = float(parsed.get("overall_score", 50))
    grade = parsed.get("grade", _grade_from_score(score))
    reasoning = parsed.get("reasoning", "Portfolio analysis summary unavailable.")

    return {
        "overall_score": round(score, 2),
        "grade": grade,
        "reasoning": reasoning.strip(),
        "generated_at": datetime.utcnow().isoformat()
    }


def _grade_from_score(score: float) -> str:
    """Generate approximate letter grade from numeric score."""
    if score >= 92: return "A+(Excellent)"
    if score >= 88: return "A(very good)"
    if score >= 84: return "A-"
    if score >= 78: return "B+(Good,can make it more diversified)"
    if score >= 72: return "B (Average, can be Improved)"
    if score >= 66: return "B-(Below Average,needs Improvement)"
    return "C"
