"""
pgvector-backed semantic search over the embeddings_index table.
Returns top-K sections ranked by cosine similarity to the query embedding.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import text

from database.connection import get_db

logger = logging.getLogger(__name__)


@dataclass
class VectorHit:
    section_id: int
    document_id: int
    similarity: float  # 1 - cosine_distance; higher is better


def search_by_vector(
    query_embedding: list[float],
    top_k: int = 30,
    council_id: int | None = None,
    document_type: str | None = None,
    date_start=None,
    date_end=None,
) -> list[VectorHit]:
    """
    Find sections nearest to the query embedding via the pgvector HNSW index.

    Optional filters scope retrieval to a specific council, document type,
    or document_date window [date_start, date_end). Used by the AI chat when
    a user is asking about a specific month/year.
    """
    if not query_embedding:
        return []

    sql = """
        SELECT e.section_id, e.document_id,
               1 - (e.embedding_vector <=> CAST(:qvec AS vector)) AS similarity
        FROM embeddings_index e
        JOIN documents d ON d.document_id = e.document_id
        WHERE e.embedding_status = 'complete'
    """
    params = {"qvec": str(query_embedding)}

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

    sql += " ORDER BY e.embedding_vector <=> CAST(:qvec AS vector) LIMIT :top_k"
    params["top_k"] = top_k

    with get_db() as db:
        rows = db.execute(text(sql), params).fetchall()

    return [VectorHit(section_id=r[0], document_id=r[1], similarity=float(r[2])) for r in rows]
