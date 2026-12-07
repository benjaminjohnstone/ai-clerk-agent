"""Tests for the LLM Q&A pipeline (Gemini + retrieval mocked)."""
from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from retrieval import llm_query
from retrieval.hybrid import SearchHit


def _hit(section_id: int, text: str, ref: str | None = None, rerank: float | None = 5.0) -> SearchHit:
    return SearchHit(
        section_id=section_id,
        document_id=section_id * 10,
        council_code="E04000001",
        council_name="Millbrook Town Council",
        document_title="Approved Minutes 16 March 2026",
        document_type="minutes", document_date=None,
        section_ref=ref,
        section_title="Grants",
        section_text=text,
        rrf_score=0.05,
        vector_similarity=0.9,
        keyword_rank=0.4,
        rerank_score=rerank,
    )


def _fake_gemini_response(payload: dict):
    fake_response = type("R", (), {"text": json.dumps(payload)})()
    fake_models = type("M", (), {"generate_content": lambda self, **kw: fake_response})()
    fake_client = type("C", (), {"models": fake_models})()
    return fake_client


def test_build_answer_prompt_numbers_sources():
    hits = [
        _hit(1, "TC104b: Approved £150 grant to Citizens Advice", ref="TC104b"),
        _hit(2, "TC105: Apologies — none", ref="TC105"),
    ]
    prompt = llm_query.build_answer_prompt("What grant was approved?", hits)
    assert "[1]" in prompt
    assert "[2]" in prompt
    assert "TC104b" in prompt
    assert "Citizens Advice" in prompt
    assert "What grant was approved?" in prompt


def test_build_answer_prompt_includes_council_metadata():
    hits = [_hit(1, "x", ref="TC1")]
    prompt = llm_query.build_answer_prompt("q", hits)
    assert "Millbrook Town Council" in prompt


def test_answer_question_refuses_when_no_hits():
    with patch.object(llm_query, "hybrid_search", return_value=[]):
        result = llm_query.answer_question("anything")
    assert result.refused is True
    assert "no matching documents" in (result.refusal_reason or "").lower()


def test_answer_question_refuses_when_all_hits_below_threshold():
    # Threshold is RERANK_RELEVANCE_THRESHOLD (-8.0); use clearly worse than that
    low_score_hits = [_hit(1, "irrelevant text", rerank=-12.0)]
    with patch.object(llm_query, "hybrid_search", return_value=low_score_hits):
        result = llm_query.answer_question("anything")
    assert result.refused is True
    assert "not relevant" in (result.refusal_reason or "").lower()


def test_answer_question_returns_answer_with_citations():
    hits = [
        _hit(1, "TC104b: Approved £150 grant to Citizens Advice", ref="TC104b"),
        _hit(2, "TC105: Apologies received from Frances Alden", ref="TC105"),
    ]
    fake_payload = {
        "answer": "Millbrook approved a £150 grant to Millbrook Citizens Advice [1].",
        "citations": [1],
        "confidence": 0.92,
        "refused": False,
    }
    with patch.object(llm_query, "hybrid_search", return_value=hits):
        with patch.object(llm_query, "_get_gemini_client", return_value=_fake_gemini_response(fake_payload)):
            result = llm_query.answer_question("What grant did the council approve?")
    assert result.refused is False
    assert "£150" in result.answer
    assert result.confidence == pytest.approx(0.92)
    assert len(result.citations) == 1
    assert result.citations[0].section_ref == "TC104b"


def test_answer_question_handles_llm_self_refusal():
    hits = [_hit(1, "Some text")]
    fake_payload = {
        "answer": "I can't answer based on these sources.",
        "citations": [],
        "confidence": 0.2,
        "refused": True,
        "refusal_reason": "Sources don't cover this topic.",
    }
    with patch.object(llm_query, "hybrid_search", return_value=hits):
        with patch.object(llm_query, "_get_gemini_client", return_value=_fake_gemini_response(fake_payload)):
            result = llm_query.answer_question("unrelated question")
    assert result.refused is True
    assert "don't cover" in (result.refusal_reason or "")


def test_answer_question_refuses_on_low_confidence():
    hits = [_hit(1, "text")]
    fake_payload = {
        "answer": "Maybe something about something.",
        "citations": [1],
        "confidence": 0.15,
        "refused": False,
    }
    with patch.object(llm_query, "hybrid_search", return_value=hits):
        with patch.object(llm_query, "_get_gemini_client", return_value=_fake_gemini_response(fake_payload)):
            result = llm_query.answer_question("vague question")
    assert result.refused is True


def test_answer_question_handles_llm_error_gracefully():
    hits = [_hit(1, "text")]
    fake_models = type("M", (), {"generate_content": lambda self, **kw: (_ for _ in ()).throw(RuntimeError("boom"))})()
    fake_client = type("C", (), {"models": fake_models})()
    with patch.object(llm_query, "hybrid_search", return_value=hits):
        with patch.object(llm_query, "_get_gemini_client", return_value=fake_client):
            result = llm_query.answer_question("q")
    assert result.refused is True
    assert "llm_error" in (result.refusal_reason or "")


def test_answer_question_ignores_invalid_citation_indices():
    hits = [_hit(1, "text", ref="TC1")]
    fake_payload = {
        "answer": "Answer with citations [1] [5] [99].",
        "citations": [1, 5, 99],  # only 1 is valid
        "confidence": 0.8,
        "refused": False,
    }
    with patch.object(llm_query, "hybrid_search", return_value=hits):
        with patch.object(llm_query, "_get_gemini_client", return_value=_fake_gemini_response(fake_payload)):
            result = llm_query.answer_question("q")
    assert len(result.citations) == 1


def test_answer_question_deduplicates_citations():
    hits = [_hit(1, "text", ref="TC1")]
    fake_payload = {
        "answer": "Cited [1] [1] [1].",
        "citations": [1, 1, 1],
        "confidence": 0.8,
        "refused": False,
    }
    with patch.object(llm_query, "hybrid_search", return_value=hits):
        with patch.object(llm_query, "_get_gemini_client", return_value=_fake_gemini_response(fake_payload)):
            result = llm_query.answer_question("q")
    assert len(result.citations) == 1


def test_answer_question_empty_query_refuses():
    result = llm_query.answer_question("")
    assert result.refused is True
    result = llm_query.answer_question("   ")
    assert result.refused is True
