"""Tests for the query router — focuses on the post-Gemini parsing and the
fail-safe paths that turn malformed plans into reasoning fallbacks.

The Gemini call itself is mocked; we exercise the contract around it."""
from __future__ import annotations

from unittest.mock import patch

from retrieval.query_router import (
    INTENT_AGGREGATE, INTENT_FACTUAL, INTENT_HYBRID, INTENT_REASONING,
    KNOWN_TABLES, RouterPlan, route_question,
)


# --- Fail-safe paths ---

def test_route_empty_question_returns_reasoning():
    plan = route_question("")
    assert plan.intent == INTENT_REASONING
    assert plan.structured_query is None


def test_route_whitespace_question_returns_reasoning():
    plan = route_question("   \n  ")
    assert plan.intent == INTENT_REASONING


def test_route_gemini_error_falls_back_to_reasoning():
    with patch("retrieval.query_router._call_router", side_effect=RuntimeError("network down")):
        plan = route_question("what was the precept in 2019")
    assert plan.intent == INTENT_REASONING
    assert "router_error" in plan.rationale


def test_route_unknown_intent_falls_back_to_reasoning():
    with patch("retrieval.query_router._call_router", return_value={"intent": "bogus"}):
        plan = route_question("anything")
    assert plan.intent == INTENT_REASONING


def test_route_unknown_table_falls_back_to_reasoning():
    """An aggregate plan with an unrecognised table is unusable — we must
    not try to execute SQL on something we don't understand."""
    bad = {
        "intent": "aggregate",
        "structured_query": {"table": "made_up", "aggregate": "count"},
    }
    with patch("retrieval.query_router._call_router", return_value=bad):
        plan = route_question("how many made_up rows")
    assert plan.intent == INTENT_REASONING
    assert plan.structured_query is None


def test_route_unknown_aggregate_falls_back_to_reasoning():
    bad = {
        "intent": "aggregate",
        "structured_query": {"table": "amounts", "aggregate": "median"},
    }
    with patch("retrieval.query_router._call_router", return_value=bad):
        plan = route_question("median grant size")
    assert plan.intent == INTENT_REASONING


# --- Happy paths ---

def test_route_factual_lookup_passes_through():
    raw = {
        "intent": "factual_lookup",
        "rationale": "asks for specific grants by recipient",
        "structured_query": {
            "table": "amounts",
            "aggregate": "list",
            "filters": {"recipient_contains": "Caryford Hall", "amount_type": "grant"},
        },
    }
    with patch("retrieval.query_router._call_router", return_value=raw):
        plan = route_question("what grants have been awarded to Caryford Hall")
    assert plan.intent == INTENT_FACTUAL
    assert plan.structured_query is not None
    assert plan.structured_query.table == "amounts"
    assert plan.structured_query.aggregate == "list"
    assert plan.structured_query.filters["recipient_contains"] == "Caryford Hall"


def test_route_aggregate_count_passes_through():
    raw = {
        "intent": "aggregate",
        "structured_query": {
            "table": "amounts",
            "aggregate": "count",
            "filters": {"recipient_contains": "Caryford Hall", "amount_type": "grant"},
        },
    }
    with patch("retrieval.query_router._call_router", return_value=raw):
        plan = route_question("how many grants to Caryford Hall")
    assert plan.intent == INTENT_AGGREGATE
    assert plan.structured_query.aggregate == "count"


def test_route_aggregate_sum_passes_through():
    raw = {
        "intent": "aggregate",
        "structured_query": {
            "table": "amounts",
            "aggregate": "sum",
            "filters": {"amount_type": "grant", "date_from": "2024-01-01", "date_to": "2024-12-31"},
        },
    }
    with patch("retrieval.query_router._call_router", return_value=raw):
        plan = route_question("total grants awarded in 2024")
    assert plan.intent == INTENT_AGGREGATE
    assert plan.structured_query.aggregate == "sum"
    assert plan.structured_query.filters["date_from"] == "2024-01-01"


def test_route_reasoning_omits_structured_query():
    raw = {
        "intent": "reasoning",
        "rationale": "asks about the council's policy stance",
    }
    with patch("retrieval.query_router._call_router", return_value=raw):
        plan = route_question("what is the council's position on dog fouling?")
    assert plan.intent == INTENT_REASONING
    assert plan.structured_query is None


def test_route_hybrid_keeps_structured_query():
    raw = {
        "intent": "hybrid",
        "structured_query": {
            "table": "decisions", "aggregate": "list",
            "filters": {"decision_type": "planning"},
        },
    }
    with patch("retrieval.query_router._call_router", return_value=raw):
        plan = route_question("what planning decisions were made and why")
    assert plan.intent == INTENT_HYBRID
    assert plan.structured_query.table == "decisions"


# --- Schema sanity ---

def test_known_tables_is_nonempty_and_includes_amounts():
    assert "amounts" in KNOWN_TABLES
    assert len(KNOWN_TABLES) >= 5
