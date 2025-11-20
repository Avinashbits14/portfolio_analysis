from . import config
import logging

try:
    from openai import OpenAI  # New SDK style (>=1.0)
except ImportError:  # Fallback if lib not installed yet
    OpenAI = None  # type: ignore

OPENAI_API_KEY = config.get_setting("OPENAI_API_KEY")
MODEL_NAME = "gpt-4o-mini-2024-07-18"
# Allow longer outputs and make limit configurable (prompt+completion must fit model context)
try:
    _MAX_TOKENS = int(config.get_setting("LLM_MAX_TOKENS") or 1500)
except Exception:
    _MAX_TOKENS = 1500

_client = None
if OPENAI_API_KEY and OpenAI:
    try:
        _client = OpenAI(api_key=OPENAI_API_KEY)
        masked = OPENAI_API_KEY[:4] + "..." + OPENAI_API_KEY[-4:]
        logging.info(f"OpenAI client initialized with key {masked}")
    except Exception as e:
        logging.error(f"Failed to initialize OpenAI client: {e}")
else:
    logging.warning("OPENAI_API_KEY missing or openai package not installed.")


def generate_response(prompt: str) -> str:
    """Send prompt to OpenAI (chat.completions) and return text.

    Keeps same external API as before so routes don't change.
    """
    if not _client:
        return "LLM not configured: missing OpenAI client or API key"
    try:
        completion = _client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "system", "content": "You are a helpful financial advisor for Indian equities."},
                      {"role": "user", "content": prompt}],
            temperature=0.3698,
            max_tokens=_MAX_TOKENS,
        )
        choice = completion.choices[0]
        content = getattr(choice.message, 'content', None)
        return content or "(No content returned)"
    except Exception as e:
        logging.error(f"OpenAI API error: {e}")
        return f"OpenAI API Error: {e}"


async def query_groq(prompt: str) -> str:
    """
    Async wrapper for compatibility with routes.py
    """
    return generate_response(prompt)


def query_groq_sync(prompt: str) -> str:
    """
    Synchronous version for compatibility with prompting.py
    """
    return generate_response(prompt)

