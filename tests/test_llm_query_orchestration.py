"""Tests for the orchestration in llm_query.answer_question — how the
router's plan, structured results, and semantic hits are folded into a
single prompt and how citations are resolved back to sources."""
from __future__ import annotations

from datetime import date
from unittest.mock import patch

from retrieval.hybrid import SearchHit
from retrieval.llm_query import (
    _enriched_citations, _format_facts, build_answer_prompt,
)
from retrieval.query_router import StructuredQuery
from retrieval.structured_search import StructuredFact, StructuredResult


def _make_hit(section_id: int = 1, document_id: int = 10,
              section_text: str = "Some passage", section_ref: str = "TC101") -> SearchHit:
    return SearchHit(
        section_id=section_id, document_id=document_id,
        council_code="E04000001", council_name="Millbrook Town Council",
        document_title="Minutes 20 Oct 2025",
        document_type="minutes", document_date=None,
        section_ref=section_ref, section_title="Grants",
        section_text=section_text,
        rrf_score=0.5, vector_similarity=0.8, keyword_rank=0.1,
        rerank_score=2.5,
    )


def _make_fact(table: str = "amounts", section_id: int | None = 7,
               document_id: int = 22, summary: str = "£150 grant to Caryford Hall") -> StructuredFact:
    return StructuredFact(
        table=table,
        section_id=section_id,
        document_id=document_id,
        council_name="Millbrook Town Council",
        council_code="E04000001",
        document_title="Minutes 20 Oct 2025",
        document_date=date(2025, 10, 20),
        document_type="minutes",
        section_ref="TC80",
        summary=summary,
    )


# --- _format_facts ---

def test_format_facts_none_returns_empty():
    assert _format_facts(None) == ""


def test_format_facts_empty_result_returns_empty():
    r = StructuredResult(table="amounts", aggregate="list", scalar=None, rows=[])
    assert _format_facts(r) == ""


def test_format_facts_list_numbers_from_start_index():
    r = StructuredResult(
        table="amounts", aggregate="list", scalar=None,
        rows=[_make_fact(summary="A"), _make_fact(summary="B")],
    )
    out = _format_facts(r, start_index=1)
    assert "[1]" in out and "[2]" in out
    assert "A" in out and "B" in out


def test_format_facts_count_includes_aggregate_line():
    r = StructuredResult(
        table="amounts", aggregate="count", scalar=7,
        rows=[_make_fact()],
    )
    out = _format_facts(r)
    assert "AGGREGATE" in out
    assert "count of matching amounts = 7" in out


def test_format_facts_sum_includes_currency_format():
    r = StructuredResult(
        table="amounts", aggregate="sum", scalar=12345.67,
        rows=[_make_fact()],
    )
    out = _format_facts(r)
    assert "£12,345.67" in out


# --- build_answer_prompt ---

def test_build_answer_prompt_facts_block_comes_first():
    hits = [_make_hit(section_text="semantic content here")]
    facts = StructuredResult(
        table="amounts", aggregate="list", scalar=None,
        rows=[_make_fact(summary="£72,000 grant to Caryford Hall")],
    )
    prompt = build_answer_prompt("any q", hits, facts)
    facts_pos = prompt.find("FACTS")
    sources_pos = prompt.find("SOURCES")
    assert 0 < facts_pos < sources_pos
    # Facts get numbered first; the semantic hit becomes [2]
    assert "[1] £72,000 grant to Caryford Hall" in prompt
    assert "[2]" in prompt and "semantic content here" in prompt


def test_build_answer_prompt_without_facts_falls_back_to_semantic_only():
    hits = [_make_hit(section_text="just semantic")]
    prompt = build_answer_prompt("any q", hits, None)
    # No FACTS block header (the word may still appear in instructions)
    assert "FACTS (from structured" not in prompt
    assert "SOURCES (passages" in prompt
    # First semantic hit numbered [1] when there are no facts
    assert "[1]" in prompt and "just semantic" in prompt


def test_build_answer_prompt_no_inputs_at_all_still_returns_a_prompt():
    """Empty hits AND no facts is an upstream-refusal case but the builder
    itself must not crash — answer_question handles the refusal."""
    prompt = build_answer_prompt("q", [], None)
    assert "QUESTION: q" in prompt
    assert "(no context available)" in prompt


# --- _enriched_citations: indexing across facts then hits ---

def test_enriched_citations_fact_indices_map_to_facts():
    facts = StructuredResult(
        table="amounts", aggregate="list", scalar=None,
        rows=[_make_fact(section_id=7, summary="A"), _make_fact(section_id=8, summary="B")],
    )
    hits = [_make_hit(section_id=99)]
    cites = _enriched_citations([1, 2], hits, facts)
    assert [c.section_id for c in cites] == [7, 8]


def test_enriched_citations_hit_indices_are_offset_by_facts():
    facts = StructuredResult(
        table="amounts", aggregate="list", scalar=None,
        rows=[_make_fact(section_id=7)],
    )
    hits = [_make_hit(section_id=99), _make_hit(section_id=100)]
    # [2] should resolve to the first hit (because [1] is the fact)
    cites = _enriched_citations([2], hits, facts)
    assert cites[0].section_id == 99
    cites = _enriched_citations([3], hits, facts)
    assert cites[0].section_id == 100


def test_enriched_citations_no_facts_indexes_hits_from_one():
    hits = [_make_hit(section_id=99), _make_hit(section_id=100)]
    cites = _enriched_citations([1, 2], hits, None)
    assert [c.section_id for c in cites] == [99, 100]


def test_enriched_citations_out_of_range_ignored():
    facts = StructuredResult(
        table="amounts", aggregate="list", scalar=None,
        rows=[_make_fact(section_id=7)],
    )
    hits = [_make_hit(section_id=99)]
    cites = _enriched_citations([1, 99, 0, -5], hits, facts)
    # Only the [1] fact resolves; rest are ignored
    assert len(cites) == 1
    assert cites[0].section_id == 7


def test_enriched_citations_dedupes_repeated_section():
    facts = StructuredResult(
        table="amounts", aggregate="list", scalar=None,
        rows=[_make_fact(section_id=7, summary="A"), _make_fact(section_id=7, summary="A again")],
    )
    cites = _enriched_citations([1, 2], [], facts)
    assert len(cites) == 1
