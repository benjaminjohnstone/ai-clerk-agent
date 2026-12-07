"""
Hybrid retrieval orchestrator.

Combines vector and keyword search with Reciprocal Rank Fusion (RRF), then
optionally applies a cross-encoder reranker for top-K. Returns enriched
hit objects with the source section + document metadata for citation.

Reciprocal Rank Fusion is the de-facto standard for hybrid retrieval:

    score(d) = Σ 1 / (k + rank_i(d))

where rank_i is d's rank in retriever i (1-based) and k is a constant
(60 in the original paper). It's parameter-free and works well across
heterogeneous score scales (cosine similarity vs ts_rank).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import re
from datetime import date

from sqlalchemy import select

from database.connection import get_db
from database.models import Council, Document, DocumentSection
from retrieval.embeddings import embed_text
from retrieval.keyword_search import search_by_keyword
from retrieval.vector_search import search_by_vector


_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_DATE_HINT_PATTERN = re.compile(
    r"\b(?P<month>january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\s+(?P<year>\d{4})\b",
    re.IGNORECASE,
)


def _sections_in_date_range(
    start: date, end: date, council_id: int | None, document_type: str | None,
    max_sections: int = 30,
) -> list[int]:
    """Return section_ids whose document_date falls in [start, end)."""
    from sqlalchemy import and_
    with get_db() as db:
        q = (
            db.query(DocumentSection.section_id)
            .join(Document, Document.document_id == DocumentSection.document_id)
            .filter(and_(Document.document_date >= start, Document.document_date < end))
        )
        if council_id is not None:
            q = q.filter(Document.owner_council_id == council_id)
        if document_type:
            q = q.filter(Document.document_type == document_type)
        return [r[0] for r in q.limit(max_sections).all()]


def _extract_date_window(question: str) -> tuple[date, date] | None:
    """If the question mentions a month + year, return (start, end) of that month."""
    m = _DATE_HINT_PATTERN.search(question)
    if not m:
        return None
    month = _MONTHS.get(m.group("month").lower())
    year = int(m.group("year"))
    if not month or not (1900 < year < 2100):
        return None
    start = date(year, month, 1)
    end = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    return start, end

logger = logging.getLogger(__name__)


RRF_K = 60
DEFAULT_TOP_K_PER_RETRIEVER = 50
DEFAULT_RRF_LIMIT = 40
# Reranker output cap. Raised 15 → 30 (2026-06-04) to give the downstream
# LLM prompt more chunks to draw from. The MAX_CONTEXT_HITS in llm_query
# trims this further when building the prompt.
DEFAULT_RERANK_LIMIT = 30
# After RRF + rerank, no more than this many hits may come from any single
# document. Forces topical diversity so a long minutes file can't dominate
# the LLM context and squeeze out cross-document evidence. Added after user
# testing (2026-06-04) showed answers focusing on one document and missing wider
# context. None means no cap.
DEFAULT_PER_DOC_HIT_CAP = 3
# When a hit scores highly the surrounding chunks from the same document
# are often relevant too — fetching a sibling on each side gives the LLM
# the local context (e.g. the items before/after a council resolution).
DEFAULT_SIBLING_NEIGHBOURS = 1


@dataclass
class SearchHit:
    section_id: int
    document_id: int
    council_code: str | None
    council_name: str | None
    document_title: str | None
    document_type: str | None
    document_date: date | None
    section_ref: str | None
    section_title: str | None
    section_text: str
    rrf_score: float
    vector_similarity: float | None
    keyword_rank: float | None
    rerank_score: float | None = None


def _reciprocal_rank_fusion(
    vector_hits, keyword_hits, k: int = RRF_K, limit: int = DEFAULT_RRF_LIMIT,
) -> list[tuple[int, float, float | None, float | None]]:
    """
    Combine vector and keyword hits via RRF. Returns sorted list of
    (section_id, rrf_score, vector_similarity, keyword_rank).
    """
    fusion: dict[int, dict] = {}

    for rank, hit in enumerate(vector_hits, start=1):
        entry = fusion.setdefault(
            hit.section_id,
            {"score": 0.0, "vec": None, "kw": None},
        )
        entry["score"] += 1.0 / (k + rank)
        entry["vec"] = hit.similarity

    for rank, hit in enumerate(keyword_hits, start=1):
        entry = fusion.setdefault(
            hit.section_id,
            {"score": 0.0, "vec": None, "kw": None},
        )
        entry["score"] += 1.0 / (k + rank)
        entry["kw"] = hit.rank

    ranked = sorted(
        ((sid, data["score"], data["vec"], data["kw"]) for sid, data in fusion.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    return ranked[:limit]


def _cap_per_document(hits: list, cap: int | None) -> list:
    """Enforce no more than `cap` hits from any one document, preserving
    the input order. Items beyond the cap are dropped — they're outranked
    by other chunks from the same document.

    The cap is applied as a streaming filter so a small number of strongly-
    matching documents don't crowd out single-hit ones lower down the
    list. Drops keep the original ordering otherwise."""
    if not cap or cap <= 0:
        return hits
    per_doc: dict[int, int] = {}
    out = []
    for h in hits:
        doc_id = h.document_id
        if per_doc.get(doc_id, 0) >= cap:
            continue
        per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
        out.append(h)
    return out


def _expand_with_siblings(hits: list, neighbours: int) -> list:
    """For each hit, fetch the immediately-neighbouring sections from the
    same document (section_order ± 1, 2, …) so the LLM sees the local
    surrounding context. Siblings inherit the parent hit's rank but get
    no rerank score of their own — they're context, not evidence.

    Avoids re-fetching anything already in the input list. Preserves the
    original hits' positions and inserts siblings immediately after the
    hit that pulled them in, so the prompt reads coherently."""
    if not hits or not neighbours or neighbours <= 0:
        return hits

    seen = {h.section_id for h in hits}
    # Group requested neighbour spans by document so a single SQL query
    # covers all of them.
    by_doc: dict[int, list[tuple[SearchHit, int]]] = {}
    for h in hits:
        by_doc.setdefault(h.document_id, []).append((h, h.section_id))

    if not by_doc:
        return hits

    # Fetch the parent sections (need their section_order) plus all candidate
    # neighbouring sections in one query per document.
    sibling_records: dict[int, dict] = {}
    parent_orders: dict[int, int] = {}
    with get_db() as db:
        for doc_id, parents in by_doc.items():
            parent_section_ids = [sid for _, sid in parents]
            parent_orders_rows = db.execute(
                select(DocumentSection.section_id, DocumentSection.section_order)
                .where(DocumentSection.section_id.in_(parent_section_ids))
            ).all()
            order_by_sid = {sid: order for sid, order in parent_orders_rows}
            wanted_orders: set[int] = set()
            for sid in parent_section_ids:
                base_order = order_by_sid.get(sid)
                if base_order is None:
                    continue
                parent_orders[sid] = base_order
                for delta in range(1, neighbours + 1):
                    wanted_orders.add(base_order - delta)
                    wanted_orders.add(base_order + delta)
            if not wanted_orders:
                continue
            sibling_rows = db.execute(
                select(DocumentSection, Document, Council)
                .join(Document, Document.document_id == DocumentSection.document_id)
                .join(Council, Council.council_id == Document.owner_council_id)
                .where(
                    DocumentSection.document_id == doc_id,
                    DocumentSection.section_order.in_(wanted_orders),
                )
            ).all()
            for section, document, council in sibling_rows:
                if section.section_id in seen:
                    continue
                sibling_records[section.section_id] = {
                    "section_id": section.section_id,
                    "section_order": section.section_order,
                    "document_id": section.document_id,
                    "council_code": council.council_code,
                    "council_name": council.council_name,
                    "document_title": document.document_title,
                    "document_type": document.document_type,
                    "document_date": document.document_date,
                    "section_ref": section.section_ref,
                    "section_title": section.section_title,
                    "section_text": section.section_text or "",
                }

    if not sibling_records:
        return hits

    # Stitch: each original hit followed by its (newly fetched) siblings.
    out: list = []
    for h in hits:
        out.append(h)
        parent_order = parent_orders.get(h.section_id)
        if parent_order is None:
            continue
        for delta in range(1, neighbours + 1):
            for offset in (-delta, delta):
                target = parent_order + offset
                # Find a sibling for THIS document at this order
                for rec in sibling_records.values():
                    if (rec["document_id"] == h.document_id
                            and rec["section_order"] == target
                            and rec["section_id"] not in seen):
                        out.append(SearchHit(
                            section_id=rec["section_id"],
                            document_id=rec["document_id"],
                            council_code=rec["council_code"],
                            council_name=rec["council_name"],
                            document_title=rec["document_title"],
                            document_type=rec["document_type"],
                            document_date=rec.get("document_date"),
                            section_ref=rec["section_ref"],
                            section_title=rec["section_title"],
                            section_text=rec["section_text"],
                            rrf_score=h.rrf_score,
                            vector_similarity=None,
                            keyword_rank=None,
                            rerank_score=None,
                        ))
                        seen.add(rec["section_id"])
                        break
    return out


def _enrich_hits(rrf_results: list[tuple]) -> list[SearchHit]:
    """Load section + document + council metadata for the RRF top-K."""
    if not rrf_results:
        return []

    section_ids = [r[0] for r in rrf_results]

    # Materialise ORM attributes into a plain dict INSIDE the session — if we
    # let them be loaded lazily outside, SQLAlchemy fires a DetachedInstanceError.
    with get_db() as db:
        rows = db.execute(
            select(
                DocumentSection, Document, Council,
            ).join(
                Document, Document.document_id == DocumentSection.document_id,
            ).join(
                Council, Council.council_id == Document.owner_council_id,
            ).where(DocumentSection.section_id.in_(section_ids))
        ).all()
        records: dict[int, dict] = {}
        for section, document, council in rows:
            records[section.section_id] = {
                "section_id": section.section_id,
                "document_id": section.document_id,
                "council_code": council.council_code,
                "council_name": council.council_name,
                "document_title": document.document_title,
                "document_type": document.document_type,
                "document_date": document.document_date,
                "section_ref": section.section_ref,
                "section_title": section.section_title,
                "section_text": section.section_text or "",
            }

    enriched: list[SearchHit] = []
    for sid, rrf_score, vec, kw in rrf_results:
        r = records.get(sid)
        if r is None:
            continue
        enriched.append(SearchHit(
            section_id=r["section_id"],
            document_id=r["document_id"],
            council_code=r["council_code"],
            council_name=r["council_name"],
            document_title=r["document_title"],
            document_type=r["document_type"],
            document_date=r["document_date"],
            section_ref=r["section_ref"],
            section_title=r["section_title"],
            section_text=r["section_text"],
            rrf_score=rrf_score,
            vector_similarity=vec,
            keyword_rank=kw,
        ))
    return enriched


def hybrid_search(
    query: str,
    council_code: str | None = None,
    document_type: str | None = None,
    top_k_per_retriever: int = DEFAULT_TOP_K_PER_RETRIEVER,
    rrf_limit: int = DEFAULT_RRF_LIMIT,
    rerank: bool = True,
    final_top_k: int = DEFAULT_RERANK_LIMIT,
    per_document_cap: int | None = DEFAULT_PER_DOC_HIT_CAP,
    sibling_neighbours: int = DEFAULT_SIBLING_NEIGHBOURS,
) -> list[SearchHit]:
    """
    Run a hybrid (vector + keyword) search.

    1. Embed the query.
    2. Vector search top-N + keyword search top-N (both filtered by optional council/type).
    3. RRF-merge into top rrf_limit.
    4. If rerank=True, cross-encode top rrf_limit and return top final_top_k.
       Otherwise return rrf top final_top_k as-is.
    """
    council_id = None
    if council_code:
        with get_db() as db:
            council = db.query(Council).filter_by(council_code=council_code).one_or_none()
            if not council:
                raise ValueError(f"No council with code={council_code}")
            council_id = council.council_id

    try:
        query_vec = embed_text(query)
    except Exception as exc:
        logger.warning("Query embedding failed (%s) — falling back to keyword-only", exc)
        query_vec = None

    # Date-aware retrieval: if the question names a month+year, FIRST try
    # restricting both vector and keyword search to documents in that window.
    # If that produces too few hits (or the window misses entirely — e.g. when
    # documents aren't well-dated), fall back to unrestricted search so the
    # user gets *something* rather than a flat refusal.
    date_window = _extract_date_window(query)
    date_kwargs = {}
    if date_window is not None:
        date_kwargs = {"date_start": date_window[0], "date_end": date_window[1]}
        logger.info("Date hint detected — trying restricted retrieval %s..%s", *date_window)

    def _run_retrieval(extra_kwargs: dict) -> list[tuple]:
        v_hits = []
        if query_vec is not None:
            v_hits = search_by_vector(
                query_vec, top_k=top_k_per_retriever,
                council_id=council_id, document_type=document_type,
                **extra_kwargs,
            )
        k_hits = search_by_keyword(
            query, top_k=top_k_per_retriever,
            council_id=council_id, document_type=document_type,
            **extra_kwargs,
        )
        return _reciprocal_rank_fusion(v_hits, k_hits, limit=rrf_limit)

    rrf_results = _run_retrieval(date_kwargs)
    # Soft date hint: if too few results inside the window, broaden
    MIN_DATE_RESTRICTED_HITS = 3
    if date_kwargs and len(rrf_results) < MIN_DATE_RESTRICTED_HITS:
        logger.info(
            "Date-restricted retrieval returned %d hits — broadening to unrestricted",
            len(rrf_results),
        )
        broader = _run_retrieval({})
        seen = {sid for sid, *_ in rrf_results}
        for entry in broader:
            if entry[0] not in seen:
                rrf_results.append(entry)
                seen.add(entry[0])

    hits = _enrich_hits(rrf_results)

    if rerank and hits:
        from retrieval.reranker import rerank as _rerank
        try:
            rerank_input = [(h.section_id, h.section_text) for h in hits]
            reranked = _rerank(query, rerank_input, top_k=final_top_k)
            score_map = {r.section_id: r.score for r in reranked}
            # Filter & sort hits to the reranked order
            hits = [h for h in hits if h.section_id in score_map]
            for h in hits:
                h.rerank_score = score_map[h.section_id]
            hits.sort(key=lambda h: h.rerank_score or 0.0, reverse=True)
        except Exception as exc:
            logger.warning("Reranker failed (%s) — returning RRF order", exc)

    # Per-document diversity cap: applied AFTER reranking so the strongest
    # per-document chunks survive but a single long document can't crowd
    # out cross-document evidence.
    hits = _cap_per_document(hits, per_document_cap)
    hits = hits[:final_top_k]

    # Sibling expansion: pull neighbouring chunks (±N section_order) from
    # each hit's parent document so the LLM has local surrounding context.
    if sibling_neighbours and hits:
        hits = _expand_with_siblings(hits, sibling_neighbours)

    return hits
