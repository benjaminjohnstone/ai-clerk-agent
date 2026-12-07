"""
PostgreSQL FTS-backed keyword search over document_sections.

Uses the GIN-indexed section_text_tsv column added in migration 0004.
Returns top-K sections ranked by ts_rank_cd, which approximates BM25.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from sqlalchemy import text

from database.connection import get_db

logger = logging.getLogger(__name__)


@dataclass
class KeywordHit:
    section_id: int
    document_id: int
    rank: float  # ts_rank_cd score; higher is better


_PUNCT = re.compile(r"[^\w\s-]+", re.UNICODE)


def _build_tsquery(query: str) -> str:
    """
    Sanitise free-text into a tsquery-compatible string.

    Strips punctuation, joins tokens with '&' (AND). Falls back to '|' (OR) for
    one or two tokens to keep the query non-empty and useful.
    """
    cleaned = _PUNCT.sub(" ", query).strip()
    tokens = [t for t in cleaned.split() if t and len(t) > 1]
    if not tokens:
        return ""
    # AND for multi-token queries → typically narrower / more precise
    return " & ".join(tokens)


def search_by_keyword(
    query: str,
    top_k: int = 30,
    council_id: int | None = None,
    document_type: str | None = None,
    date_start=None,
    date_end=None,
) -> list[KeywordHit]:
    """
    Run a PostgreSQL FTS query and return the top-K sections by ts_rank_cd.

    Returns an empty list if the query has no usable tokens.
    Optional date_start/date_end (date objects) filter to documents in that window.
    """
    tsquery = _build_tsquery(query)
    if not tsquery:
        return []

    sql = """
        SELECT ds.section_id, ds.document_id,
               ts_rank_cd(ds.section_text_tsv, q) AS rank
        FROM document_sections ds
        JOIN documents d ON d.document_id = ds.document_id,
             to_tsquery('english', :tsq) q
        WHERE ds.section_text_tsv @@ q
    """
    params = {"tsq": tsquery}

    if council_id is not None:
        sql += " AND d.owner_council_id = :council_id"
        params["council_id"] = council_id
    if document_type:
        sql += " AND d.document_type = :doc_type"
        params["doc_type"] = document_type
    if date_start is not None and date_end is not None:
        sql += " AND d.document_date >= :date_start AND d.document_date < :date_end"
        params["date_start"] = date_start
        params["date_end"] = date_end

    sql += " ORDER BY rank DESC LIMIT :top_k"
    params["top_k"] = top_k

    with get_db() as db:
        rows = db.execute(text(sql), params).fetchall()

    return [KeywordHit(section_id=r[0], document_id=r[1], rank=float(r[2])) for r in rows]
