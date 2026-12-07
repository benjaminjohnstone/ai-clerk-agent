"""Tests for the retrieval modules (heavy components — embedder, reranker — mocked)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from retrieval import hybrid, keyword_search, reranker, vector_search


# --- keyword tsquery building ---

def test_build_tsquery_strips_punctuation():
    assert keyword_search._build_tsquery("council & planning?") == "council & planning"


def test_build_tsquery_handles_empty():
    assert keyword_search._build_tsquery("") == ""
    assert keyword_search._build_tsquery("   ") == ""
    assert keyword_search._build_tsquery("?? !!") == ""


def test_build_tsquery_joins_tokens_with_and():
    assert keyword_search._build_tsquery("grant citizens advice") == "grant & citizens & advice"


def test_build_tsquery_drops_single_chars():
    assert keyword_search._build_tsquery("a planning b") == "planning"


# --- RRF ---

def test_rrf_combines_results():
    vec_hit = vector_search.VectorHit(section_id=1, document_id=10, similarity=0.92)
    kw_hit = keyword_search.KeywordHit(section_id=1, document_id=10, rank=0.45)
    results = hybrid._reciprocal_rank_fusion([vec_hit], [kw_hit])
    # Section 1 appeared in both, so its score is sum of two 1/(k+1) contributions
    assert len(results) == 1
    sid, score, vec_sim, kw_rank = results[0]
    assert sid == 1
    assert score == pytest.approx(2 / (hybrid.RRF_K + 1))
    assert vec_sim == 0.92
    assert kw_rank == 0.45


def test_rrf_prefers_top_ranked_overlap():
    vec_hits = [
        vector_search.VectorHit(section_id=1, document_id=10, similarity=0.9),
        vector_search.VectorHit(section_id=2, document_id=20, similarity=0.8),
    ]
    kw_hits = [
        keyword_search.KeywordHit(section_id=2, document_id=20, rank=0.5),
        keyword_search.KeywordHit(section_id=3, document_id=30, rank=0.3),
    ]
    results = hybrid._reciprocal_rank_fusion(vec_hits, kw_hits)
    # Section 2 appears in both lists (rank 2 in vec, rank 1 in kw) — should top
    assert results[0][0] == 2


def test_rrf_handles_only_vector_results():
    vec_hits = [vector_search.VectorHit(section_id=1, document_id=10, similarity=0.9)]
    results = hybrid._reciprocal_rank_fusion(vec_hits, [])
    assert results[0][0] == 1
    assert results[0][3] is None  # no keyword rank


def test_rrf_handles_only_keyword_results():
    kw_hits = [keyword_search.KeywordHit(section_id=5, document_id=50, rank=0.4)]
    results = hybrid._reciprocal_rank_fusion([], kw_hits)
    assert results[0][0] == 5
    assert results[0][2] is None  # no vector similarity


def test_rrf_returns_empty_when_no_inputs():
    assert hybrid._reciprocal_rank_fusion([], []) == []


def test_rrf_respects_limit():
    vec_hits = [
        vector_search.VectorHit(section_id=i, document_id=i, similarity=0.9 - i * 0.01)
        for i in range(20)
    ]
    results = hybrid._reciprocal_rank_fusion(vec_hits, [], limit=5)
    assert len(results) == 5


# --- Reranker ---

def test_rerank_returns_top_k_sorted_descending():
    candidates = [
        (1, "Council approved £150 grant"),
        (2, "Highway report on potholes"),
        (3, "Annual budget review"),
    ]
    fake_model = MagicMock()
    fake_model.predict.return_value = [0.2, 0.95, 0.6]  # candidate 2 most relevant
    reranker._model_cache.clear()
    with patch.object(reranker, "_get_model", return_value=fake_model):
        results = reranker.rerank("road maintenance", candidates, top_k=2)
    assert [r.section_id for r in results] == [2, 3]
    assert results[0].score == pytest.approx(0.95)


def test_rerank_empty_candidates_returns_empty():
    results = reranker.rerank("q", [], top_k=5)
    assert results == []


def test_rerank_passes_query_and_text_pairs_to_model():
    fake_model = MagicMock()
    fake_model.predict.return_value = [0.5, 0.5]
    candidates = [(1, "text one"), (2, "text two")]
    reranker._model_cache.clear()
    with patch.object(reranker, "_get_model", return_value=fake_model):
        reranker.rerank("test query", candidates, top_k=2)
    sent_pairs = fake_model.predict.call_args[0][0]
    assert sent_pairs == [("test query", "text one"), ("test query", "text two")]


# --- Hybrid search end-to-end (DB calls + embedding + rerank all mocked) ---

def test_hybrid_search_keyword_only_when_embedding_fails():
    """If query embedding fails (e.g. no API key), hybrid_search should
    fall back to keyword-only and not crash."""
    fake_kw_hits = [keyword_search.KeywordHit(section_id=1, document_id=1, rank=0.5)]
    fake_enriched = [
        hybrid.SearchHit(
            section_id=1, document_id=1,
            council_code="X", council_name="Test",
            document_title="Doc", document_type="minutes", document_date=None,
            section_ref="TC1", section_title="Title",
            section_text="The body text",
            rrf_score=0.01, vector_similarity=None, keyword_rank=0.5,
        )
    ]
    with patch.object(hybrid, "embed_text", side_effect=RuntimeError("no key")):
        with patch.object(hybrid, "search_by_keyword", return_value=fake_kw_hits):
            with patch.object(hybrid, "search_by_vector", return_value=[]):
                with patch.object(hybrid, "_enrich_hits", return_value=fake_enriched):
                    results = hybrid.hybrid_search("a query", rerank=False, sibling_neighbours=0)
    assert len(results) == 1
    assert results[0].section_id == 1


def test_hybrid_search_skip_rerank_returns_rrf_order():
    fake_vec = [vector_search.VectorHit(section_id=7, document_id=1, similarity=0.88)]
    fake_kw = [keyword_search.KeywordHit(section_id=7, document_id=1, rank=0.4)]
    fake_enriched = [
        hybrid.SearchHit(
            section_id=7, document_id=1,
            council_code="X", council_name="Test",
            document_title="Doc", document_type="minutes", document_date=None,
            section_ref="TC7", section_title="Title",
            section_text="body",
            rrf_score=0.03, vector_similarity=0.88, keyword_rank=0.4,
        )
    ]
    with patch.object(hybrid, "embed_text", return_value=[0.0] * 768):
        with patch.object(hybrid, "search_by_vector", return_value=fake_vec):
            with patch.object(hybrid, "search_by_keyword", return_value=fake_kw):
                with patch.object(hybrid, "_enrich_hits", return_value=fake_enriched):
                    results = hybrid.hybrid_search("q", rerank=False, sibling_neighbours=0)
    assert results[0].section_id == 7
    assert results[0].rerank_score is None


def test_hybrid_search_returns_empty_on_no_hits():
    with patch.object(hybrid, "embed_text", return_value=[0.0] * 768):
        with patch.object(hybrid, "search_by_vector", return_value=[]):
            with patch.object(hybrid, "search_by_keyword", return_value=[]):
                results = hybrid.hybrid_search("nothing matches", rerank=False)
    assert results == []


def test_extract_date_window_finds_month_year():
    from datetime import date
    out = hybrid._extract_date_window("check the june 2025 meeting minutes for traffic")
    assert out is not None
    start, end = out
    assert start == date(2025, 6, 1)
    assert end == date(2025, 7, 1)


def test_extract_date_window_short_month_form():
    from datetime import date
    out = hybrid._extract_date_window("Mar 2026 minutes")
    assert out is not None
    assert out[0] == date(2026, 3, 1) and out[1] == date(2026, 4, 1)


def test_extract_date_window_december_rolls_over_year():
    from datetime import date
    out = hybrid._extract_date_window("December 2025 budget")
    assert out is not None
    assert out[0] == date(2025, 12, 1) and out[1] == date(2026, 1, 1)


def test_extract_date_window_none_when_no_date():
    assert hybrid._extract_date_window("show me the council policies") is None
    assert hybrid._extract_date_window("") is None


def test_extract_date_window_ignores_implausible_year():
    assert hybrid._extract_date_window("June 1800 minutes") is None


def test_enrich_hits_materialises_attributes_before_session_closes():
    """Regression test: _enrich_hits must not access ORM attributes after the
    session closes. This caught a DetachedInstanceError in production.

    Integration test: needs the docker-compose database with ingested data,
    and skips otherwise."""
    import pytest
    from sqlalchemy.exc import OperationalError
    from database.connection import get_db
    from database.models import DocumentSection

    # Find any real section we have in the DB to enrich against
    try:
        with get_db() as db:
            section = db.query(DocumentSection).first()
            section_id = section.section_id if section else None
    except OperationalError:
        pytest.skip("Database not reachable — skipping live enrich test")
    if section_id is None:
        pytest.skip("No document_sections in DB — skipping live enrich test")

    rrf_results = [(section_id, 0.01, 0.9, 0.5)]
    enriched = hybrid._enrich_hits(rrf_results)

    assert len(enriched) == 1
    hit = enriched[0]
    # All these accesses must work even though _enrich_hits's session is closed
    assert hit.section_id == section_id
    assert hit.council_code is not None
    assert hit.document_title is not None
    assert isinstance(hit.section_text, str)
