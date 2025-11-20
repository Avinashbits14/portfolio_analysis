from __future__ import annotations
import logging
from typing import Literal
from openai import OpenAI

Intent = Literal["structured_analysis", "portfolio_inquiry", "general_finance", "non_finance"]

logger = logging.getLogger(__name__)

# Initialize once
client = OpenAI()  # reads OPENAI_API_KEY from environment


def classify_intent(user_query: str) -> Intent:
    """
    Classify user intent using OpenAI GPT model.

    Intents:
      1️⃣ structured_analysis – Portfolio health, diversification, recommendations, suggestions,analysis.
      2️⃣ portfolio_inquiry – User’s portfolio-specific issues (losses, underperformance, etc.).
      3️⃣ general_finance – Market news or general finance-related queries not tied to user's portfolio.
      4️⃣ non_finance – Any unrelated topics (sports, weather, movies, etc.).

    Returns one of: structured_analysis | portfolio_inquiry | general_finance | non_finance
    """
    try:
        prompt = f"""
You are a high-precision **intent classification model** for a portfolio analysis system.
Your goal is to classify the user's query into one of four intents:

INTENT CATEGORIES:
1. **structured_analysis** → user wants insights, scoring, recommendations, or optimization based on their portfolio.
2. **portfolio_inquiry** → user asks "why", "what happened", or personal performance-related questions about their portfolio.
3. **general_finance** → user asks about financial or market concepts not specific to their own portfolio (e.g., “what is P/E ratio”, “how to invest”).
4. **non_finance** → user asks anything unrelated to finance or investments (e.g., weather, movies, sports, recipes, etc.).

---
FEW-SHOT EXAMPLES:

User: "Can you analyze my portfolio and suggest improvements?"
Intent: structured_analysis

User: "Analyze my portfolio diversification and give recommendations."
Intent: structured_analysis

user: "analysis"
Intent: structured_analysis

User: "What do you think of my portfolio performance?"
Intent: portfolio_inquiry

User: "Why is my portfolio losing value lately?"
Intent: portfolio_inquiry

User: "Give me an overview of the current stock market trends."
Intent: general_finance

User: "Explain what diversification means in investing."
Intent: general_finance

User: "What is the P/E ratio of Infosys?"
Intent: general_finance

User: "Who is Elon Musk?"
Intent: non_finance

User: "Tell me about the Indian cricket team."
Intent: non_finance

User: "What’s the weather in Hyderabad today?"
Intent: non_finance

---
TASK:
Determine the **intent** of the following user query.

User query: "{user_query}"

Respond **strictly with one of these four words only**:
structured_analysis | portfolio_inquiry | general_finance | non_finance

Do not explain. Do not include punctuation or extra words.
"""
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=5,
        )

        intent = response.choices[0].message.content.strip().lower()

        # Sanitize output
        if intent not in ["structured_analysis", "portfolio_inquiry", "general_finance", "non_finance"]:
            intent = "general_finance"

        return intent  # type: ignore

    except Exception as e:
        logger.warning(f"Intent classification failed: {e}")
        return "general_finance"


def get_intent_response(intent: str, user_query: str = "") -> str:
    """
    Get system response based on detected intent.
    Used when the query is not related to portfolio analysis.
    """
    if intent == "non_finance":
        return """
🤖 I'm a specialized **portfolio analysis assistant** focused on Indian stock market investments.

I can help you with:
📊 Portfolio health analysis  
📈 Stock recommendations  
⚖️ Risk assessment  
🏢 Sector diversification  
🎯 Investment strategies  

For non-financial topics, please ask a general AI assistant.  
**Try asking something about your portfolio or investments!** 🚀
        """.strip()

    elif intent == "general_finance":
        return """
💡 I specialize in **personalized portfolio analysis** using your uploaded portfolio data.

I can:
📊 Analyze your holdings  
📈 Recommend stocks based on your investments  
⚖️ Evaluate risk and sector balance  
🎯 Suggest diversification improvements  

Please **upload your portfolio CSV** to get a personalized analysis! 📁✨
        """.strip()

    # structured_analysis and portfolio_inquiry → handled by main agent logic
    return ""
