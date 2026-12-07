"""
Embedding pipeline.

Generates 768-dim embeddings via Gemini's text-embedding-004 model and stores
them in the embeddings_index pgvector table for use by hybrid retrieval.

Idempotent — sections already with an embedding are skipped unless force=True.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

from config import GEMINI_EMBEDDING_MODEL
from database.connection import get_db
from database.models import Council, Document, DocumentSection, EmbeddingsIndex
from retrieval.gemini_client import call_with_retry, classify_error, get_gemini_client

logger = logging.getLogger(__name__)


EMBEDDING_DIMENSIONS = 768
MAX_INPUT_CHARS = 30_000  # text-embedding-004 input cap is generous; chunk-level texts fit easily

# Free-tier Gemini embeddings: 1,500 RPM. Stay well under to leave headroom.
MIN_REQUEST_INTERVAL_SECONDS = 0.06  # ~16 req/s

# Backwards-compat alias — tests patch this on this module
_get_gemini_client = get_gemini_client


def embed_text(text: str, model: str = GEMINI_EMBEDDING_MODEL) -> list[float]:
    """Return a 768-dim embedding for the given text.

    gemini-embedding-001 defaults to 3072 dim; we explicitly request 768 via
    Matryoshka truncation so it matches the pgvector column + HNSW index.
    """
    text = (text or "")[:MAX_INPUT_CHARS]
    if not text.strip():
        raise ValueError("Cannot embed empty text")

    from google.genai import types
    client = _get_gemini_client()
    config = types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSIONS)
    response = call_with_retry(
        lambda: client.models.embed_content(model=model, contents=text, config=config)
    )
    embeddings = response.embeddings
    if not embeddings:
        raise RuntimeError("Gemini returned no embeddings")
    values = list(embeddings[0].values)
    if len(values) != EMBEDDING_DIMENSIONS:
        raise RuntimeError(
            f"Expected {EMBEDDING_DIMENSIONS}-dim embedding, got {len(values)}"
        )
    return values


def build_embed_input(
    section_text: str,
    *,
    document_title: str | None = None,
    council_name: str | None = None,
    document_type: str | None = None,
    section_ref: str | None = None,
    section_title: str | None = None,
) -> str:
    """Prepend a small metadata block to the section text before embedding.

    Why: a bare "RESOLVED to approve £150 grant" is hard to retrieve well
    on its own — the embedding loses the surrounding context (which council,
    which document, what kind of meeting). Prepending the title/council/type
    gives the vector more anchor points so queries like "Millbrook grants"
    pull in the right sections even when the section body itself doesn't say
    "Millbrook" or "grant".

    The block is plain key-value lines so it's also human-inspectable (we
    can store this exact string alongside the embedding for transparency).
    """
    header_lines = []
    if council_name:
        header_lines.append(f"Council: {council_name}")
    if document_title:
        header_lines.append(f"Document: {document_title}")
    if document_type:
        header_lines.append(f"Type: {document_type}")
    if section_ref:
        header_lines.append(f"Section ref: {section_ref}")
    if section_title:
        header_lines.append(f"Section title: {section_title}")
    if not header_lines:
        return section_text
    return "\n".join(header_lines) + "\n\n" + section_text


def embed_section(section_id: int, force: bool = False) -> dict:
    """Embed a single section. Idempotent unless force=True."""
    with get_db() as db:
        section = db.get(DocumentSection, section_id)
        if not section:
            raise ValueError(f"Section id={section_id} not found")

        existing = (
            db.query(EmbeddingsIndex)
            .filter_by(section_id=section_id)
            .one_or_none()
        )
        if existing and not force:
            return {"section_id": section_id, "status": "skipped_existing"}

        text = section.section_text or ""
        if not text.strip():
            return {"section_id": section_id, "status": "skipped_no_text"}

        # Quality gate: don't poison the embedding index with garbled OCR
        # output. text_quality_score is a cheap heuristic — clean prose
        # scores >0.7, OCR-shrapnel scores <0.3. The threshold sits at 0.55.
        from processor.extractor import text_quality_score, TEXT_QUALITY_THRESHOLD
        quality = text_quality_score(text)
        if quality < TEXT_QUALITY_THRESHOLD:
            logger.info(
                "Skipping section_id=%s — quality_score=%.2f below %.2f threshold",
                section_id, quality, TEXT_QUALITY_THRESHOLD,
            )
            return {
                "section_id": section_id, "status": "skipped_low_quality",
                "quality_score": quality,
            }

        document_id = section.document_id
        # Materialise the metadata for the embed input INSIDE the session so
        # the relationships resolve before we exit the transaction.
        document = db.get(Document, document_id)
        council = db.get(Council, document.owner_council_id) if document else None
        embed_input = build_embed_input(
            text,
            document_title=document.document_title if document else None,
            council_name=council.council_name if council else None,
            document_type=document.document_type if document else None,
            section_ref=section.section_ref,
            section_title=section.section_title,
        )

    try:
        vector = embed_text(embed_input)
    except Exception as exc:
        logger.warning("Embedding failed for section_id=%s: %s", section_id, exc)
        return {"section_id": section_id, "status": "failed", "error": str(exc)}

    with get_db() as db:
        existing = (
            db.query(EmbeddingsIndex)
            .filter_by(section_id=section_id)
            .one_or_none()
        )
        record = existing or EmbeddingsIndex(
            section_id=section_id, document_id=document_id,
        )
        record.embedding_model = GEMINI_EMBEDDING_MODEL
        record.embedding_vector = vector
        record.embedded_at = datetime.now(timezone.utc)
        record.embedding_status = "complete"
        record.embed_input = embed_input
        if not existing:
            db.add(record)

    return {"section_id": section_id, "status": "embedded", "dimensions": len(vector)}


def backfill_embeddings(
    council_code: str | None = None,
    document_type: str | None = None,
    section_type: str | None = None,
    limit: int | None = None,
    force: bool = False,
    throttle_seconds: float = MIN_REQUEST_INTERVAL_SECONDS,
) -> dict:
    """Backfill embeddings across many sections with rate limiting."""
    summary = {
        "considered": 0, "embedded": 0,
        "skipped_existing": 0, "skipped_no_text": 0, "failed": 0,
    }

    with get_db() as db:
        q = db.query(DocumentSection.section_id).join(
            Document, Document.document_id == DocumentSection.document_id
        )
        if council_code:
            council = db.query(Council).filter_by(council_code=council_code).one_or_none()
            if not council:
                raise ValueError(f"No council with code={council_code}")
            q = q.filter(Document.owner_council_id == council.council_id)
        if document_type:
            q = q.filter(Document.document_type == document_type)
        if section_type:
            q = q.filter(DocumentSection.section_type == section_type)
        if not force:
            q = q.filter(
                ~db.query(EmbeddingsIndex)
                .filter(EmbeddingsIndex.section_id == DocumentSection.section_id)
                .exists()
            )
        if limit:
            q = q.limit(limit)
        section_ids = [r[0] for r in q.all()]

    summary["considered"] = len(section_ids)
    logger.info("Embedding %d sections", len(section_ids))

    last_call_at = 0.0
    for i, sec_id in enumerate(section_ids, start=1):
        elapsed = time.time() - last_call_at
        if elapsed < throttle_seconds:
            time.sleep(throttle_seconds - elapsed)
        try:
            result = embed_section(sec_id, force=force)
        except Exception as exc:
            cls = classify_error(exc)
            if cls.is_auth:
                logger.error("Aborting embedding batch — Gemini auth error: %s", exc)
                summary["failed"] += 1
                summary["aborted_on_auth"] = True
                break
            logger.exception("embed_section(%s) crashed", sec_id)
            summary["failed"] += 1
            last_call_at = time.time()
            continue
        last_call_at = time.time()
        status = result.get("status", "failed")
        summary[status] = summary.get(status, 0) + 1
        if i % 50 == 0:
            logger.info("Progress: %d / %d", i, len(section_ids))

    return summary
