from fastapi import APIRouter, UploadFile, File, Query
from services.prompt_builder import generate_portfolio_inquiry_response, detect_focal_ticker
from . import recommendation, prompt_builder, llm_connector, intent_classifier
from .portfolio_health import compute_portfolio_health
from .memory import create_memory_enhanced_analyzer
import uuid
import pandas as pd
from fastapi import Header
import os
import openai
from . import sector_analysis
from pydantic import BaseModel
from typing import Optional
import httpx
from io import BytesIO
import json
router = APIRouter()
_portfolio_df: pd.DataFrame | None = None


# class AgentRequest(BaseModel):
#     question: str
#     session_id: Optional[str] = None
#     file_url: Optional[str] = None

# @router.post("/upload-portfolio/")
# async def upload_portfolio(file: UploadFile = File(...)):
#     """Upload portfolio CSV and cache it (no preloading complexity)."""
#     global _portfolio_df
#     df = await load_portfolio(file)
#     _portfolio_df = df
#     return {"message": "portfolio uploaded", "rows": len(df), "columns": list(df.columns)}

@router.post("/upload-portfolio/")
async def upload_portfolio(file: UploadFile = File(...)):
    """Upload portfolio CSV and cache it (no preloading complexity)."""
    global _portfolio_df
    df = await load_portfolio(file)
    _portfolio_df = df
    return {"message": "portfolio uploaded", "rows": len(df), "columns": list(df.columns)}

# Local helper: load portfolio CSV or Excel into a pandas DataFrame
async def load_portfolio(file: UploadFile):
    contents = await file.read()
    if file.filename.endswith(".csv"):
        df = pd.read_csv(BytesIO(contents))
    else:
        df = pd.read_excel(BytesIO(contents))
    return df


@router.post("/chat/")
async def chat(question: str, session_id: str | None = Query(None)):

    """Chat with memory context and structured analysis intent.

    session_id optional; if not provided a new short id is generated.
    """

    # question = request.question
    # session_id = request.session_id
    # file_url = request.file_url

    
    # if file_url:
    #     async with httpx.AsyncClient() as client:
    #         response = await client.get(file_url)
    #         response.raise_for_status()

    #         file = UploadFile(
    #             filename="hw_200.csv",
    #             file=BytesIO(response.content),
    #         )

        # global _portfolio_df
        # print(_portfolio_df)
    # Expect portfolio to be uploaded via /upload-portfolio/ prior to chat

    if _portfolio_df is None:
        return {"error": "No portfolio uploaded"}

    # Ensure session id
    if not session_id:
        session_id = str(uuid.uuid4())[:8]

    analyzer = create_memory_enhanced_analyzer(session_id)
    memory_context = analyzer.process_user_query(question, {"has_portfolio": True})

    intent = intent_classifier.classify_intent(question)
    # Intent smoothing: inherit previous intent for short follow-ups
    qlow = (question or "").strip().lower()
    last_intent = analyzer.get_last_intent() if hasattr(analyzer, 'get_last_intent') else None
    followup_triggers = ["more", "more info", "more information", "details", "tell me more", "continue", "go on"]
    if (len(qlow.split()) <= 4 and any(t in qlow for t in followup_triggers)) and last_intent:
        intent = last_intent

    # Non-finance intent: polite redirect, no portfolio context usage
    if intent == 'non_finance':
        msg = (
            "I'm specialized for Indian equity portfolio analysis (sectors, diversification, recommendations). "
            "Your query appears non-financial. Please ask about stocks, sectors, or your portfolio."
        )
        analyzer.generate_response_with_memory(msg)
        return {
            
            "session_id": session_id,
            "response": msg
                
        }

    # General finance: answer succinctly without referencing user's portfolio holdings
    if intent == 'general_finance':
        # Upgrade path: if the query mentions a specific stock and we have a portfolio, route to inquiry
        try:
            focal = detect_focal_ticker(question, _portfolio_df) if _portfolio_df is not None else None
        except Exception:
            focal = None
        stocky = any(tok in (question or '').lower() for tok in ["stock", "shares", "price", "pe", "roe", "debt", "beta"]) or focal is not None
        if focal or stocky:
            answer = generate_portfolio_inquiry_response(question, _portfolio_df, session_id=session_id)
            final = analyzer.generate_response_with_memory(answer)
            if hasattr(analyzer, 'set_last_intent'):
                analyzer.set_last_intent('portfolio_inquiry')
            return {
                "session_id": session_id,
                "response": final,
                "intent": 'portfolio_inquiry'
            }
        generic_prompt = (
            "You are a concise Indian markets finance explainer. Answer the question directly. "
            "Do NOT mention the user's personal portfolio or speculate about their holdings.\n\nQuestion: " + question
        )
        answer = await llm_connector.query_groq(generic_prompt)
        final = analyzer.generate_response_with_memory(answer)
        return {
            "response": "general_finance",
            "answer": final,
            "intent": intent,
            "session_id": session_id
            
        }

    if intent == 'structured_analysis':
        
        missing_sectors, promising = sector_analysis.get_comprehensive_sector_analysis(_portfolio_df)
        stock_recs = recommendation.get_categorized_stock_recommendations(promising)
        try:
            health = compute_portfolio_health(_portfolio_df)
            if not isinstance(health, dict):  # unexpected return type safeguard
                raise TypeError("health not dict")
        except Exception as e:
            import logging
            logging.error(f"Portfolio health computation failed: {e}")
            health = {"overall_score":0,"grade":"N/A","risk_level":"N/A","portfolio_size": len(_portfolio_df) if _portfolio_df is not None else 0, "error":"health_failed"}
        
        # 1. Generate a short conversational acknowledgement tailored to the user's query
        ack_prompt = (
            "The user asked the following which triggered a structured portfolio analysis workflow. "
            "Produce a short (max 100 words) friendly acknowledgement that: (a) confirms you'll analyze their portfolio, "
            "(b) mentions you'll highlight diversification gaps & sector opportunities, (c) sets expectation that a structured JSON summary follows. "
            "Do NOT start listing metrics or sectors yet.\n\nUser query: " + question
        )
        try:
            acknowledgement = await llm_connector.query_groq(ack_prompt)
            acknowledgement = acknowledgement.strip()
        except Exception:
            acknowledgement = (
                "Got it — generating a structured review of your portfolio with diversification gaps and sector opportunities now. See detailed JSON below."
            )
        # Build quick portfolio snapshot for summary prompt
        # Aggregate risk distribution counts
        risk_counts = {}
        for sector, data in stock_recs.items():
            cats = data.get("categories", {})
            for cat, lst in cats.items():
                risk_counts[cat] = risk_counts.get(cat, 0) + len(lst)
        risk_parts = [f"{k}:{v}" for k,v in risk_counts.items() if v > 0]
        risk_str = ", ".join(risk_parts) if risk_parts else "no categorized stocks"

        top_promising = ", ".join([s['sector'] for s in promising[:3]]) if promising else "none"
        missing_str = ", ".join(missing_sectors) if missing_sectors else "none"

        # summary_prompt = (
        #     "Provide a crisp 2-3 sentence advisory summary for an Indian equity investor. "
        #     "Base ONLY on the structured data below. Avoid repeating raw numbers excessively; highlight health grade, key gaps, and top opportunity sectors. "
        #     "End with a single actionable next step.\n\n"
        #     f"User question: {question}\n"
        #     f"Portfolio Health: grade {health.get('grade')} (score {health.get('overall_score')}), risk level {health.get('risk_level')} with size {health.get('portfolio_size')} holdings.\n"
        #     f"Missing sectors: {missing_str}. Top opportunity sectors: {top_promising}.\n"
        #     f"Risk distribution counts: {risk_str}.\n"
        #     "Return ONLY the summary sentences."
        # )

        # try:
        #     short_answer = await llm_connector.query_groq(summary_prompt)
        # except Exception:
        #     # Fallback lightweight heuristic summary
        #     short_answer = (
        #         f"Grade {health.get('grade')} portfolio with {health.get('risk_level').lower()} concentration. "
        #         f"Add exposure to {top_promising if top_promising!='none' else 'diversifying sectors'}; currently missing: {missing_str}. "
        #         "Next step: evaluate 1-2 names in top sectors before rebalancing."
        #     )

       

        # Only expose minimal health externally (grade + overall_score) per user request
        minimal_health = {"grade": health.get("grade"), "overall_score": health.get("overall_score")}

        # Strip internal diagnostics key if present
        sanitized_recs = {}
        for sec, data in stock_recs.items():
            if isinstance(data, dict):
                pruned = {k: v for k, v in data.items() if k != 'sampling_diagnostics'}
                sanitized_recs[sec] = pruned
            else:
                sanitized_recs[sec] = data

        raw_payload = {
            "acknowledgement": acknowledgement,
            # " ": short_answer.strip(),
            "response_type": "structured_analysis",
            "portfolio_health": minimal_health,
            "missing_sectors": missing_sectors,
            "promising_sectors_ranked": promising[:5],
            "stocks to look at": sanitized_recs
        }
        summary_prompt = f"""
            You are a helpful financial assistant. 
            Given the following Python dictionary containing key portfolio insights:

            {raw_payload}

            Your task:
            1. Convert this data into a **clean, well-formatted Markdown summary** suitable for chat display.  
            2. Highlight key metrics using **bold text**, and use bullet points and also use tables for better readability.  
            3. Maintain a **professional yet conversational tone**, similar to a financial analyst explaining insights to a user.  
            4. Avoid showing raw keys or JSON syntax — rewrite them as natural language phrases.  
            5. If there are any numerical fields, format them clearly (e.g., 12.45% or ₹25,000).  
            6. Ensure the response doesn't miss any information from the raw payload.
            7. Always make sure the safe, moderate, risk categorized stocks are shown and separated in the summary in table format.

            Example style:
            **Portfolio Summary**
            - Overall Score: **82 / 100**
            - Grade: **B+**
            - Reasoning: Balanced diversification with some high-risk exposure.

            


            Now generate the Markdown-formatted chat summary below:
            """



                                                   

        answer= await llm_connector.query_groq(summary_prompt)                                   
         # Platform requireent: only return top-level 'session_id' and 'response'.
        print(answer)
        structured = {
            "session_id": session_id,
            "response": answer   # includes full nested recommendations without markdown formatting
        }

        # Store response in memory (store only marker plus health grade for compactness)
        analyzer.generate_response_with_memory(
            "structured_analysis_generated",
            {"grade": health.get("grade"), "missing": missing_sectors[:3], "top_promising": top_promising}
        )
        if hasattr(analyzer, 'set_last_intent'):
            analyzer.set_last_intent('structured_analysis')
        return structured

    if intent == 'portfolio_inquiry':
        # Direct LLM-driven diagnostic generation using improved prompting
        answer = generate_portfolio_inquiry_response(question, _portfolio_df, session_id=session_id)
        final_answer = analyzer.generate_response_with_memory(answer)
        if hasattr(analyzer, 'set_last_intent'):
            analyzer.set_last_intent('portfolio_inquiry')
        return {
            "session_id": session_id,
            "response": final_answer,
            # "intent": intent
        }



    # Fallback to LLM answer
    prompt = prompt_builder.build_prompt(question, _portfolio_df)
    answer1 = await llm_connector.query_groq(prompt)
    final_answer = analyzer.generate_response_with_memory(answer1)
    if hasattr(analyzer, 'set_last_intent'):
        analyzer.set_last_intent('llm_response')
    return {
        "response": final_answer,
        # "intent": intent,
        "session_id": session_id
    }
