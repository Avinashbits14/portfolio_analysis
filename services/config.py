"""Centralized application configuration loader.

Loads environment variables from the project root .env exactly once and provides
helpers to access required settings with basic masking + validation.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
import threading
import logging

_lock = threading.Lock()
_loaded = False
_env_path: Optional[Path] = None

# Keys we care about (used for diagnostics)
IMPORTANT_KEYS = [
    "TAVILY_API_KEY",
    "NEWS_API_KEY",
    "FINHUB_API_KEY",
    "OPENAI_API_KEY",
]


def _find_env_file() -> Path:
    base = Path(__file__).resolve().parent.parent  # project root (one above app/)
    candidate = base / '.env'
    return candidate


def ensure_loaded(force: bool = False) -> None:
    """Load .env file once (or reload if force=True)."""
    global _loaded, _env_path
    if _loaded and not force:
        return
    with _lock:
        if _loaded and not force:
            return
        _env_path = _find_env_file()
        if _env_path.is_file():
            load_dotenv(_env_path)  # does not overwrite existing by default
            logging.getLogger(__name__).info(
                f"Configuration loaded from {_env_path}"
            )
        else:
            logging.getLogger(__name__).warning(
                f".env file not found at expected path {_env_path}"
            )
        _loaded = True


def get_setting(key: str, default: Optional[str] = None, required: bool = False) -> Optional[str]:
    ensure_loaded()
    val = os.getenv(key, default)
    if required and (val is None or val == ""):
        raise RuntimeError(f"Required configuration key '{key}' not set")
    return val


def diagnostics(mask: bool = True) -> dict:
    ensure_loaded()
    diag = {}
    for k in IMPORTANT_KEYS:
        v = os.getenv(k)
        if v and mask:
            if len(v) <= 8:
                mv = v[0:2] + "***" + v[-2:]
            else:
                mv = v[0:4] + "..." + v[-4:]
            diag[k] = {"present": True, "value": mv}
        else:
            diag[k] = {"present": bool(v)}
    return diag


def refresh() -> None:
    """Force reload of .env (useful after editing file at runtime)."""
    ensure_loaded(force=True)


# Auto-load on module import for convenience
ensure_loaded()
