"""Tests for the shared Gemini client + error classification."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from retrieval import gemini_client as gc


def test_classify_error_rate_limit_by_status_code():
    exc = Exception("RESOURCE_EXHAUSTED: rate limit exceeded")
    exc.code = 429
    cls = gc.classify_error(exc)
    assert cls.is_rate_limit
    assert not cls.is_auth
    assert cls.status == 429


def test_classify_error_rate_limit_by_message():
    cls = gc.classify_error(Exception("got 429 Too Many Requests"))
    assert cls.is_rate_limit
    assert cls.status == 429


def test_classify_error_auth_by_status_code():
    exc = Exception("invalid auth")
    exc.code = 401
    cls = gc.classify_error(exc)
    assert cls.is_auth
    assert not cls.is_rate_limit
    assert cls.status == 401


def test_classify_error_auth_by_message():
    cls = gc.classify_error(Exception("API_KEY_INVALID: invalid API key"))
    assert cls.is_auth


def test_classify_error_transient_on_500():
    exc = Exception("server error")
    exc.code = 503
    cls = gc.classify_error(exc)
    assert cls.is_transient
    assert not cls.is_auth
    assert not cls.is_rate_limit


def test_classify_error_transient_on_network_blip():
    cls = gc.classify_error(Exception("ConnectionResetError: ..."))
    assert cls.is_transient


def test_call_with_retry_returns_value_on_first_success():
    result = gc.call_with_retry(lambda: 42, max_attempts=3, backoff_seconds=0)
    assert result == 42


def test_call_with_retry_retries_on_rate_limit_then_succeeds():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            err = Exception("429 rate limit")
            err.code = 429
            raise err
        return "ok"

    out = gc.call_with_retry(flaky, max_attempts=3, backoff_seconds=0)
    assert out == "ok"
    assert calls["n"] == 2


def test_call_with_retry_does_not_retry_auth_errors():
    calls = {"n": 0}

    def always_auth():
        calls["n"] += 1
        err = Exception("API_KEY_INVALID")
        err.code = 401
        raise err

    with pytest.raises(Exception, match="API_KEY_INVALID"):
        gc.call_with_retry(always_auth, max_attempts=3, backoff_seconds=0)
    # Auth errors should fail immediately, not retry
    assert calls["n"] == 1


def test_call_with_retry_raises_after_max_attempts():
    calls = {"n": 0}

    def always_fails():
        calls["n"] += 1
        raise RuntimeError("transient blip")

    with pytest.raises(RuntimeError, match="transient blip"):
        gc.call_with_retry(always_fails, max_attempts=3, backoff_seconds=0)
    assert calls["n"] == 3


def test_get_gemini_client_raises_when_no_key():
    with patch.object(gc, "GEMINI_API_KEY", ""):
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
            gc.get_gemini_client()


def test_get_gemini_client_rejects_obviously_malformed_keys():
    """Catch typos early — a key too short or containing spaces is almost certainly wrong."""
    with patch.object(gc, "GEMINI_API_KEY", "short"):
        with pytest.raises(RuntimeError, match="malformed"):
            gc.get_gemini_client()

    with patch.object(gc, "GEMINI_API_KEY", "AIza with a space inside"):
        with pytest.raises(RuntimeError, match="malformed"):
            gc.get_gemini_client()

    with patch.object(gc, "GEMINI_API_KEY", "your_key_here"):
        with pytest.raises(RuntimeError, match="malformed"):
            gc.get_gemini_client()


# --- Vocabularies module ---

def test_vocabularies_module_exports_all_expected_names():
    from processor import vocabularies as vocab
    expected = {
        "DOCUMENT_PURPOSES", "PRIMARY_TOPICS", "HIERARCHY_SCOPES", "RELEVANCE_SCOPES",
        "DECISION_TYPES", "OUTCOMES", "AMOUNT_TYPES", "DATE_TYPES",
        "REFERENCE_TYPES", "ENTITY_TYPES", "RISK_LEVELS",
    }
    for name in expected:
        assert hasattr(vocab, name), f"Missing vocab: {name}"
        val = getattr(vocab, name)
        assert isinstance(val, list)
        assert len(val) > 0


def test_intelligence_document_imports_from_vocabularies():
    """Both modules must share the same PRIMARY_TOPICS instance."""
    from processor import intelligence_document as doc
    from processor import vocabularies as vocab
    assert doc.PRIMARY_TOPICS is vocab.PRIMARY_TOPICS


def test_intelligence_section_imports_from_vocabularies():
    from processor import intelligence_section as sec
    from processor import vocabularies as vocab
    assert sec.PRIMARY_TOPICS is vocab.PRIMARY_TOPICS
    assert sec.DECISION_TYPES is vocab.DECISION_TYPES
    assert sec.AMOUNT_TYPES is vocab.AMOUNT_TYPES


def test_most_vocabularies_have_unknown_fallback():
    from processor import vocabularies as vocab
    for name in (
        "DOCUMENT_PURPOSES", "PRIMARY_TOPICS", "HIERARCHY_SCOPES",
        "DECISION_TYPES", "OUTCOMES", "AMOUNT_TYPES", "DATE_TYPES",
        "REFERENCE_TYPES", "ENTITY_TYPES",
    ):
        assert "unknown" in getattr(vocab, name), f"{name} should include 'unknown' fallback"
