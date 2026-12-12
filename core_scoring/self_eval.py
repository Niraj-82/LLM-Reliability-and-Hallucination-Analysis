"""
self_eval.py — NEW module (Stage 5 of the pipeline).

Asks the LLM to self-evaluate its own answer: "Is this correct? Yes or no."
Based on Kadavath et al. — "Language Models (Mostly) Know What They Know."

Features:
  - Loads API keys from .env automatically
  - Response caching for demo reliability
  - Granular error handling per API provider
  - Graceful fallback to 0.5 (neutral) on any failure
  - Never crashes the pipeline
"""

import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# .env loader (no external dependency needed)
# ---------------------------------------------------------------------------

def _load_env():
    """Load environment variables from .env file at project root."""
    # Walk up from this file to find .env
    env_paths = [
        Path(__file__).resolve().parent.parent / ".env",  # core_scoring/../.env
        Path.cwd() / ".env",                               # current working dir
    ]
    for env_path in env_paths:
        if env_path.exists():
            try:
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#") or "=" not in line:
                            continue
                        key, _, value = line.partition("=")
                        key = key.strip()
                        value = value.strip().strip('"').strip("'")
                        if key and key not in os.environ:
                            os.environ[key] = value
                logger.info(f"[self_eval] Loaded .env from {env_path}")
                return
            except Exception as e:
                logger.warning(f"[self_eval] Failed to read .env: {e}")

# Load .env on module import
_load_env()


# ---------------------------------------------------------------------------
# In-memory cache
# ---------------------------------------------------------------------------

_response_cache: dict[tuple[str, str], float] = {}


# ---------------------------------------------------------------------------
# LLM API call with granular error handling
# ---------------------------------------------------------------------------

def _call_gemini(prompt: str) -> str | None:
    """Call Google Gemini API via REST. Returns response text or None.
    
    Uses the REST endpoint directly — no SDK dependency needed.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None

    import urllib.request
    import urllib.error
    import json as _json

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-3.6-flash:generateContent?key={api_key}"
    )

    payload = _json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "maxOutputTokens": 50,
            "temperature": 0.0,
        },
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = _json.loads(resp.read().decode("utf-8"))

        # Parse response
        candidates = body.get("candidates", [])
        if not candidates:
            # Check for prompt-level block
            block_reason = body.get("promptFeedback", {}).get("blockReason")
            if block_reason:
                logger.warning(f"[self_eval] Gemini blocked prompt: {block_reason}")
            else:
                logger.warning("[self_eval] Gemini returned no candidates.")
            return None

        parts = candidates[0].get("content", {}).get("parts", [])
        if not parts:
            logger.warning("[self_eval] Gemini candidate has no parts.")
            return None

        text = parts[0].get("text", "")
        if not text.strip():
            logger.warning("[self_eval] Gemini returned blank text.")
            return None

        return text.strip()

    except urllib.error.HTTPError as e:
        code = e.code
        try:
            error_body = e.read().decode("utf-8")
        except Exception:
            error_body = ""

        if code == 400:
            logger.error(f"[self_eval] Gemini bad request (400): {error_body[:200]}")
        elif code in (401, 403):
            logger.error("[self_eval] Gemini API key invalid or unauthorized.")
        elif code == 404:
            logger.error("[self_eval] Gemini model not found -- check model name.")
        elif code == 429:
            logger.warning("[self_eval] Gemini rate limit hit (429) -- backing off.")
        elif code >= 500:
            logger.error(f"[self_eval] Gemini server error ({code}).")
        else:
            logger.error(f"[self_eval] Gemini HTTP error {code}: {error_body[:200]}")
        return None

    except urllib.error.URLError as e:
        logger.error(f"[self_eval] Gemini connection failed: {e.reason}")
        return None
    except TimeoutError:
        logger.error("[self_eval] Gemini API request timed out (15s).")
        return None
    except _json.JSONDecodeError:
        logger.error("[self_eval] Gemini returned non-JSON response.")
        return None
    except Exception as e:
        logger.error(f"[self_eval] Gemini unexpected error: {e}")
        return None


def _call_llm(prompt: str) -> str | None:
    """
    Call the LLM API. Returns response text or None.
    Currently uses Gemini REST API only.
    """
    result = _call_gemini(prompt)
    if result is not None:
        return result

    # No API available
    if not os.environ.get("GEMINI_API_KEY"):
        logger.warning(
            "[self_eval] No API key found. Set GEMINI_API_KEY in .env file."
        )
    return None


# ---------------------------------------------------------------------------
# Main self-eval function
# ---------------------------------------------------------------------------

def self_eval_confidence(question: str, answer: str) -> float:
    """
    Ask the LLM to self-evaluate its own answer.

    Returns:
        Float confidence score:
        - 0.9 if model says "yes" (high confidence)
        - 0.2 if model says "no" (low confidence)
        - 0.5 if API unavailable (neutral fallback)

    Never raises an exception — pipeline-safe.
    """
    # Validate inputs
    if not question or not question.strip():
        logger.warning("[self_eval] Empty question — returning neutral.")
        return 0.5
    if not answer or not answer.strip():
        logger.warning("[self_eval] Empty answer — returning neutral.")
        return 0.5

    cache_key = (question.strip(), answer.strip())

    # Check cache first
    if cache_key in _response_cache:
        logger.info("[self_eval] Cache hit.")
        return _response_cache[cache_key]

    # Build the self-evaluation prompt
    prompt = (
        f'Is the following answer to the question correct and well-supported? '
        f'Reply with only "yes" or "no".\n\n'
        f'Question: "{question}"\n'
        f'Answer: "{answer}"'
    )

    try:
        response = _call_llm(prompt)
    except Exception as e:
        # Absolute last-resort catch — should never reach here
        logger.error(f"[self_eval] Unexpected error in _call_llm: {e}")
        response = None

    if response is None:
        logger.warning("[self_eval] UNCERTAIN — self-eval unavailable.")
        score = 0.5
    elif "yes" in response.lower():
        score = 0.9
    elif "no" in response.lower():
        score = 0.2
    else:
        logger.info(
            f"[self_eval] Ambiguous LLM response: '{response}' — "
            f"defaulting to 0.5"
        )
        score = 0.5

    # Cache the result
    _response_cache[cache_key] = score
    return score


# ---------------------------------------------------------------------------
# Cache management
# ---------------------------------------------------------------------------

def preload_cache(entries: list[dict]) -> None:
    """
    Preload the cache with known responses for demo reliability.

    Args:
        entries: List of dicts with "question", "answer", and "score" keys.
    """
    for entry in entries:
        try:
            key = (entry["question"], entry["answer"])
            _response_cache[key] = float(entry["score"])
        except (KeyError, ValueError, TypeError) as e:
            logger.warning(f"[self_eval] Invalid cache entry skipped: {e}")


def clear_cache() -> None:
    """Clear the response cache."""
    _response_cache.clear()


def get_cache_stats() -> dict:
    """Return cache statistics for debugging."""
    return {
        "cached_entries": len(_response_cache),
        "gemini_key_set": bool(os.environ.get("GEMINI_API_KEY")),
    }
