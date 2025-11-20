"""
Unified Memory Module

This consolidates session memory and analyzer logic.
Public API:
- create_memory_enhanced_analyzer(session_id: str | None)
- get_session(session_id: str | None)
"""

from __future__ import annotations
import os
import json
import pickle
import hashlib
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
import logging
from langchain.memory.buffer import ConversationBufferMemory
from langchain_community.chat_message_histories import FileChatMessageHistory
from langchain.schema import BaseMessage, HumanMessage


SESSION_STORAGE_DIR = os.path.join(os.path.dirname(__file__), "session_storage")
ANALYSIS_CACHE_DIR = os.path.join(SESSION_STORAGE_DIR, "analysis_cache")
os.makedirs(SESSION_STORAGE_DIR, exist_ok=True)
os.makedirs(ANALYSIS_CACHE_DIR, exist_ok=True)


class PortfolioSessionMemory:
    def __init__(self, session_id: Optional[str] = None):
        self.session_id = session_id or self._gen_session_id()
        self.session_dir = os.path.join(SESSION_STORAGE_DIR, f"session_{self.session_id}")
        os.makedirs(self.session_dir, exist_ok=True)

        history_file = os.path.join(self.session_dir, "chat_history.json")
        self.chat_history = FileChatMessageHistory(file_path=history_file)
        self.conversation_memory = ConversationBufferMemory(
            chat_memory=self.chat_history, return_messages=True, memory_key="chat_history"
        )

        self.portfolio_context: Dict[str, Any] = {}
        self.analysis_cache: Dict[str, Any] = {}
        self._load()

    def _gen_session_id(self) -> str:
        base = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{base}_{hashlib.md5(base.encode()).hexdigest()[:6]}"

    def _load(self) -> None:
        try:
            ctx_path = os.path.join(self.session_dir, "portfolio_context.json")
            if os.path.exists(ctx_path):
                with open(ctx_path, "r") as f:
                    self.portfolio_context = json.load(f)
            cache_path = os.path.join(self.session_dir, "analysis_cache.pkl")
            if os.path.exists(cache_path):
                with open(cache_path, "rb") as f:
                    self.analysis_cache = pickle.load(f)
        except Exception as e:
            logging.warning(f"Failed loading memory session data: {e}")

    def _save(self) -> None:
        try:
            ctx_path = os.path.join(self.session_dir, "portfolio_context.json")
            with open(ctx_path, "w") as f:
                json.dump(self.portfolio_context, f, indent=2, default=str)
            cache_path = os.path.join(self.session_dir, "analysis_cache.pkl")
            with open(cache_path, "wb") as f:
                pickle.dump(self.analysis_cache, f)
        except Exception as e:
            logging.error(f"Failed saving memory session data: {e}")

    # Messaging
    def add_user_message(self, message: str, context: Optional[Dict[str, Any]] = None):
        self.conversation_memory.chat_memory.add_user_message(message)
        if context:
            self.portfolio_context[datetime.now().isoformat()] = {
                "type": "user_input",
                "message": message,
                "context": context,
            }

    def add_ai_response(self, response: str, analysis_data: Optional[Dict[str, Any]] = None):
        self.conversation_memory.chat_memory.add_ai_message(response)
        if analysis_data:
            key = _hash_json(analysis_data)
            self.analysis_cache[key] = {
                "response": response,
                "analysis_data": analysis_data,
                "timestamp": datetime.now().isoformat(),
                "session_id": self.session_id,
            }

    def get_conversation_history(self, last_n_messages: int = 10) -> List[BaseMessage]:
        msgs = self.conversation_memory.chat_memory.messages
        return msgs[-last_n_messages:] if last_n_messages else msgs

    def get_conversation_summary(self) -> str:
        try:
            return f"Conversation with {len(self.conversation_memory.chat_memory.messages)} messages"
        except Exception:
            return "New conversation"

    # Portfolio analysis caching
    def cache_portfolio_analysis(self, portfolio_hash: str, analysis_result: Dict[str, Any]):
        key = f"portfolio_{portfolio_hash}"
        self.analysis_cache[key] = {
            "analysis_result": analysis_result,
            "timestamp": datetime.now().isoformat(),
            "session_id": self.session_id,
            "type": "portfolio_analysis",
        }
        self._save()

    def get_cached_portfolio_analysis(self, portfolio_hash: str) -> Optional[Dict[str, Any]]:
        key = f"portfolio_{portfolio_hash}"
        cached = self.analysis_cache.get(key)
        if not cached:
            return None
        try:
            t = datetime.fromisoformat(cached.get("timestamp", ""))
            if datetime.now() - t < timedelta(hours=1):
                return cached["analysis_result"]
        except Exception:
            pass
        # Expired or invalid
        self.analysis_cache.pop(key, None)
        self._save()
        return None

    def get_session_stats(self) -> Dict[str, Any]:
        msgs = getattr(self.conversation_memory.chat_memory, "messages", [])
        return {
            "session_id": self.session_id,
            "total_messages": len(msgs),
            "cached_analyses": len(self.analysis_cache),
            "portfolio_context_items": len(self.portfolio_context),
        }

    def export_session(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "conversation_history": [
                {
                    "type": "human" if isinstance(m, HumanMessage) else "ai",
                    "content": m.content,
                }
                for m in self.conversation_memory.chat_memory.messages
            ],
            "analysis_cache": self.analysis_cache,
            "portfolio_context": self.portfolio_context,
            "session_stats": self.get_session_stats(),
        }

    def save(self):
        self._save()


class SessionManager:
    def __init__(self):
        self.active: Dict[str, PortfolioSessionMemory] = {}

    def get(self, session_id: Optional[str] = None) -> PortfolioSessionMemory:
        if session_id and session_id in self.active:
            return self.active[session_id]
        sess = PortfolioSessionMemory(session_id)
        self.active[sess.session_id] = sess
        return sess

    def all_stats(self) -> Dict[str, Any]:
        return {sid: s.get_session_stats() for sid, s in self.active.items()}


session_manager = SessionManager()


def get_session(session_id: Optional[str] = None) -> PortfolioSessionMemory:
    return session_manager.get(session_id)


def _hash_json(data: Dict[str, Any]) -> str:
    try:
        return hashlib.md5(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()[:16]
    except Exception:
        return hashlib.md5(str(data).encode()).hexdigest()[:16]


def generate_portfolio_hash(portfolio_data) -> str:
    try:
        if hasattr(portfolio_data, "to_dict"):
            s = json.dumps(portfolio_data.to_dict(), sort_keys=True, default=str)
        elif hasattr(portfolio_data, "to_json"):
            s = portfolio_data.to_json()
        else:
            s = str(portfolio_data)
        return hashlib.md5(s.encode()).hexdigest()[:16]
    except Exception:
        return hashlib.md5(str(portfolio_data).encode()).hexdigest()[:16]


class MemoryEnhancedAnalyzer:
    def __init__(self, session_id: Optional[str] = None):
        self.session = get_session(session_id)
        self.session_id = self.session.session_id

    def process_user_query(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.session.add_user_message(query, context)
        recent = self.session.get_conversation_history(6)
        return {
            "current_query": query,
            "conversation_summary": self.session.get_conversation_summary(),
            "recent_history": [{"type": "human" if "human" in str(type(m)).lower() else "ai", "content": m.content} for m in recent],
            "session_stats": self.session.get_session_stats(),
            "additional_context": context or {},
        }

    def analyze_portfolio_with_memory(self, portfolio_data, analysis_function) -> Dict[str, Any]:
        ph = generate_portfolio_hash(portfolio_data)
        cached = self.session.get_cached_portfolio_analysis(ph)
        if cached:
            return {"result": cached, "cached": True}
        result = analysis_function(portfolio_data)
        self.session.cache_portfolio_analysis(ph, result)
        return {"result": result, "cached": False, "portfolio_hash": ph}

    def generate_response_with_memory(self, response: str, analysis_data: Optional[Dict[str, Any]] = None) -> str:
        self.session.add_ai_response(response, analysis_data)
        return response

    # intent helpers
    def set_last_intent(self, intent: str) -> None:
        self.session.portfolio_context["last_intent"] = intent
        self.session.save()

    def get_last_intent(self) -> Optional[str]:
        val = self.session.portfolio_context.get("last_intent")
        return val if isinstance(val, str) and val else None


def create_memory_enhanced_analyzer(session_id: Optional[str] = None) -> MemoryEnhancedAnalyzer:
    return MemoryEnhancedAnalyzer(session_id)
