"""Tests for the document-intelligence extractor (Gemini API mocked)."""
from __future__ import annotations

from unittest.mock import patch

from processor import intelligence_document as intel


FAKE_GEMINI_RESPONSE = {
    "summary_short": "Millbrook Full Council approved minutes from 16th March.",
    "summary_detailed": (
        "The council approved previous minutes, discussed planning, finance, "
        "and grants. Resolutions covered grant awards and policy review."
    ),
    "document_purpose": "record_of_decisions",
    "primary_topic": "governance",
    "secondary_topics": ["planning", "finance", "grants"],
    "service_area": "governance",
    "policy_area": "local_government_governance",
    "audience": ["councillors", "clerk", "residents"],
    "hierarchy_scope": "own_council",
    "relevance_scope": "local_council_document",
    "key_issues": ["Pavilion complaint", "planning appeal"],
    "key_actions": ["circulate year-end bulletin"],
    "key_risks": ["planning appeal costs"],
    "key_projects": ["Market House"],
    "key_policies": ["Safeguarding Policy"],
    "key_financial_items": ["£150 grant to Millbrook Citizens Advice"],
    "planning_refs": ["25/02731/HOU"],
    "confidence_score": 0.92,
}


def test_build_prompt_includes_document_metadata():
    prompt = intel._build_prompt(
        document_title="Approved Minutes",
        document_type="minutes",
        council_name="Millbrook Town Council",
        text="TC131 Apologies. None received.",
    )
    assert "Approved Minutes" in prompt
    assert "Millbrook Town Council" in prompt
    assert "minutes" in prompt
    assert "TC131" in prompt
    assert "summary_short" in prompt


def test_build_prompt_includes_controlled_vocabularies():
    prompt = intel._build_prompt("t", "minutes", "c", "x")
    # Spot-check a representative value from each vocabulary
    assert "record_of_decisions" in prompt
    assert "governance" in prompt
    assert "national_guidance" in prompt
    assert "local_council_document" in prompt


def test_call_gemini_parses_json_response():
    import json
    fake_response = type("R", (), {"text": json.dumps(FAKE_GEMINI_RESPONSE)})()

    fake_models = type("M", (), {"generate_content": lambda self, **kw: fake_response})()
    fake_client = type("C", (), {"models": fake_models})()

    with patch.object(intel, "_get_gemini_client", return_value=fake_client):
        result = intel.call_gemini("test prompt")

    assert result["summary_short"].startswith("Millbrook")
    assert result["primary_topic"] == "governance"
    assert result["planning_refs"] == ["25/02731/HOU"]


def test_call_gemini_raises_on_empty_response():
    import pytest
    fake_response = type("R", (), {"text": ""})()
    fake_models = type("M", (), {"generate_content": lambda self, **kw: fake_response})()
    fake_client = type("C", (), {"models": fake_models})()

    with patch.object(intel, "_get_gemini_client", return_value=fake_client):
        with pytest.raises(RuntimeError, match="empty response"):
            intel.call_gemini("test prompt")


def test_get_gemini_client_raises_when_no_key():
    import pytest
    from retrieval import gemini_client as gc
    with patch.object(gc, "GEMINI_API_KEY", ""):
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
            intel._get_gemini_client()


def test_json_schema_required_fields_present():
    required = set(intel._JSON_SCHEMA["required"])
    assert {"summary_short", "primary_topic", "hierarchy_scope", "relevance_scope", "confidence_score"} <= required


def test_controlled_vocabs_align_with_schema_constraints():
    # Schema enums should be subsets of the module-level vocabs (which match the product spec)
    schema_purpose = intel._JSON_SCHEMA["properties"]["document_purpose"]["enum"]
    assert set(schema_purpose) == set(intel.DOCUMENT_PURPOSES)
    schema_topic = intel._JSON_SCHEMA["properties"]["primary_topic"]["enum"]
    assert set(schema_topic) == set(intel.PRIMARY_TOPICS)
    schema_hierarchy = intel._JSON_SCHEMA["properties"]["hierarchy_scope"]["enum"]
    assert set(schema_hierarchy) == set(intel.HIERARCHY_SCOPES)
