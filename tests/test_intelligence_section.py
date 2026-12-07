"""Tests for the section-intelligence extractor (Gemini mocked)."""
from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from processor import intelligence_section as si


FAKE_PAYLOAD = {
    "section_intelligence": {
        "section_summary": "Council approved a £150 grant to Millbrook Citizens Advice.",
        "primary_topic": "grants",
        "secondary_topics": ["finance", "community_support"],
        "question_answerable_by_section": [
            "What grant was approved?",
            "Who received the grant?",
        ],
        "named_issues": ["support for vulnerable residents"],
        "named_projects": [],
        "named_policies": [],
        "named_organisations": ["Millbrook Citizens Advice"],
        "action_required": True,
        "risk_level": "low",
        "retrieval_keywords": ["citizens advice", "grant", "£150"],
        "confidence_score": 0.94,
    },
    "decisions": [
        {
            "minute_ref": "TC104b",
            "decision_type": "grant_award",
            "decision_summary": "Approved £150 grant to Millbrook Citizens Advice.",
            "outcome": "approved",
            "vote_for": 10,
            "vote_against": 0,
            "vote_abstained": 2,
            "amount_gbp": 150.0,
            "recipient": "Millbrook Citizens Advice",
            "confidence": 0.95,
        }
    ],
    "actions": [
        {
            "action_summary": "Town Clerk to process grant payment",
            "responsible_body": "Town Clerk",
            "status": "open",
            "confidence": 0.9,
        }
    ],
    "entities": [
        {
            "entity_type": "organisation",
            "entity_name": "Millbrook Citizens Advice",
            "normalised_entity_name": "Millbrook Citizens Advice",
            "role_or_capacity": "grant_recipient",
            "confidence": 0.95,
        }
    ],
    "references": [],
    "amounts": [
        {
            "amount_gbp": 150.0,
            "amount_context": "Grant to Millbrook Citizens Advice",
            "amount_type": "grant",
            "recipient_or_subject": "Millbrook Citizens Advice",
            "confidence": 0.95,
        }
    ],
    "dates": [],
}


def test_build_prompt_includes_section_metadata():
    prompt = si._build_prompt(
        section_text="TC104b RESOLVED to approve £150 grant",
        section_ref="TC104b",
        section_title="Grants",
        document_title="Approved Minutes 16th March",
        document_type="minutes",
        council_name="Millbrook Town Council",
    )
    assert "TC104b" in prompt
    assert "Grants" in prompt
    assert "Millbrook Town Council" in prompt
    assert "section_summary" in prompt
    assert "decisions" in prompt


def test_build_prompt_includes_controlled_vocabularies():
    prompt = si._build_prompt("text", None, None, "title", "minutes", "council")
    assert "grant_award" in prompt
    assert "planning_application_ref" in prompt
    assert "organisation" in prompt
    assert "deadline" in prompt


def test_call_gemini_parses_json():
    fake_response = type("R", (), {"text": json.dumps(FAKE_PAYLOAD)})()
    fake_models = type("M", (), {"generate_content": lambda self, **kw: fake_response})()
    fake_client = type("C", (), {"models": fake_models})()
    with patch.object(si, "_get_gemini_client", return_value=fake_client):
        result = si.call_gemini_for_section("prompt")
    assert result["section_intelligence"]["primary_topic"] == "grants"
    assert result["decisions"][0]["amount_gbp"] == 150.0


def test_call_gemini_raises_on_empty():
    fake_response = type("R", (), {"text": ""})()
    fake_models = type("M", (), {"generate_content": lambda self, **kw: fake_response})()
    fake_client = type("C", (), {"models": fake_models})()
    with patch.object(si, "_get_gemini_client", return_value=fake_client):
        with pytest.raises(RuntimeError, match="empty response"):
            si.call_gemini_for_section("prompt")


def test_parse_date_handles_valid_iso():
    assert si._parse_date("2026-04-20").isoformat() == "2026-04-20"


def test_parse_date_returns_none_for_invalid():
    assert si._parse_date(None) is None
    assert si._parse_date("not a date") is None
    assert si._parse_date("") is None


def test_full_schema_has_required_top_level_fields():
    assert "section_intelligence" in si._FULL_SCHEMA["required"]
    properties = si._FULL_SCHEMA["properties"]
    assert {
        "section_intelligence", "decisions", "actions",
        "entities", "references", "amounts", "dates",
    } <= properties.keys()


def test_controlled_vocabularies_have_unknown_fallbacks():
    """Every vocab should include 'unknown' so Gemini has a safe fallback."""
    assert "unknown" in si.DECISION_TYPES
    assert "unknown" in si.AMOUNT_TYPES
    assert "unknown" in si.DATE_TYPES
    assert "unknown" in si.REFERENCE_TYPES
    assert "unknown" in si.ENTITY_TYPES


def test_write_intelligence_populates_all_tables():
    """Smoke-test the writer with a fake DB session."""
    from unittest.mock import MagicMock
    db = MagicMock()
    db.query.return_value.filter_by.return_value.one_or_none.return_value = None  # no existing record
    db.query.return_value.filter_by.return_value.delete.return_value = 0

    si._write_intelligence(db, section_id=1, document_id=42, payload=FAKE_PAYLOAD)

    # add() should have been called: 1 SectionIntelligence + 1 decision + 1 action + 1 entity + 1 amount = 5
    # (references and dates are empty in the fake payload)
    assert db.add.call_count == 5
    added_types = [type(call.args[0]).__name__ for call in db.add.call_args_list]
    assert "SectionIntelligence" in added_types
    assert "DocumentDecision" in added_types
    assert "DocumentAction" in added_types
    assert "DocumentEntity" in added_types
    assert "DocumentAmount" in added_types
