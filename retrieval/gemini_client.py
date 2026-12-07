"""
Shared Gemini client + error classification.

Centralises:
  - Client construction with the GEMINI_API_KEY check
  - Error classification (rate-limit, auth, transient, fatal) so batch runners
    can react sensibly: back off on 429, fail fast on 401/403, continue on
    transient network blips.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

from config import GEMINI_API_KEY

logger = logging.getLogger(__name__)


@dataclass
class GeminiErrorClass:
    is_rate_limit: bool = False
    is_auth: bool = False
    is_transient: bool = False
    status: int | None = None


def get_gemini_client():
    """Lazily construct the Gemini client. Raises if key not configured or malformed."""
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Get a free key at "
            "https://aistudio.google.com/apikey and add it to .env"
        )
    # Catch obvious typos early — real keys are 'AIza' + ~35 chars.
    # We don't enforce strictly (Google may change format) but warn on clear shape errors.
    key = GEMINI_API_KEY.strip()
    if len(key) < 20 or " " in key or key.lower() == "your_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY appears malformed (too short or contains spaces). "
            "Verify it at https://aistudio.google.com/apikey and re-paste."
        )
    from google import genai
    return genai.Client(api_key=key)


def classify_error(exc: BaseException) -> GeminiErrorClass:
    """
    Classify a Gemini SDK exception so callers can decide:
      - back off on rate limits
      - fail fast on auth errors
      - retry-or-continue on transient ones.
    """
    msg = str(exc)
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    # Non-int `code` happens on non-Gemini errors that incidentally reach here
    # (e.g. SQLAlchemy DataError has code='9h9h'). Treat as unknown status.
    if not isinstance(status, int):
        status = None
    # google-genai sometimes wraps the status into the message like "... 429 ..."
    if status is None:
        m = re.search(r"\b(4\d\d|5\d\d)\b", msg)
        if m:
            try:
                status = int(m.group(1))
            except ValueError:
                status = None

    cls = GeminiErrorClass(status=status)
    if status == 429 or "rate" in msg.lower() and "limit" in msg.lower():
        cls.is_rate_limit = True
    elif status in (401, 403) or any(s in msg.lower() for s in ("api_key", "api key", "unauthorized", "forbidden", "invalid authentication")):
        cls.is_auth = True
    elif status is None or status >= 500 or "timeout" in msg.lower() or "connection" in msg.lower():
        cls.is_transient = True
    return cls


def call_with_retry(fn, *, max_attempts: int = 4, backoff_seconds: float = 10.0):
    """
    Invoke a callable, retrying on 429/503/transient errors with linear backoff.
    Auth errors stop immediately. After max_attempts, the last error is re-raised.

    Use as: result = call_with_retry(lambda: client.models.generate_content(...))
    """
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 — we classify and decide
            last_exc = exc
            cls = classify_error(exc)
            if cls.is_auth:
                logger.error("Gemini auth error — aborting (no retries): %s", exc)
                raise
            if attempt == max_attempts:
                break
            sleep_for = backoff_seconds if cls.is_rate_limit else 2.0
            logger.warning(
                "Gemini error (attempt %d/%d, status=%s, rate_limit=%s): %s — sleeping %.1fs",
                attempt, max_attempts, cls.status, cls.is_rate_limit, exc, sleep_for,
            )
            time.sleep(sleep_for)
    # last_exc must be set if we reach here (loop only exits by raise or by exhausting attempts)
    assert last_exc is not None
    raise last_exc
