"""
Document-level intelligence extractor.

Calls Gemini Flash to derive structured metadata from a document's text
and writes the result into the `document_intelligence` table.

For each document we extract:
  - summary_short, summary_detailed
  - document_purpose, primary_topic, secondary_topics, service_area, policy_area
  - audience, hierarchy_scope, relevance_scope
  - key_issues, key_actions, key_risks, key_projects, key_policies, key_financial_items
  - planning_refs

Gemini's structured-output JSON mode keeps the output reliably parseable.
Idempotent — documents already with an intelligence record are skipped
unless force=True is passed.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone

from config import GEMINI_LLM_MODEL
from database.connection import get_db
from database.models import Council, Document, DocumentIntelligence, DocumentSection
from processor.vocabularies import (
    DOCUMENT_PURPOSES,
    HIERARCHY_SCOPES,
    PRIMARY_TOPICS,
    RELEVANCE_SCOPES,
)
from retrieval.gemini_client import call_with_retry, classify_error, get_gemini_client

logger = logging.getLogger(__name__)


PARSER_VERSION = "doc-intelligence-v0.1"

# Cap input text to keep within reasonable token budgets / cost
MAX_INPUT_CHARS = 20_000

# Free-tier Gemini Flash: 15 RPM. Add a small buffer.
MIN_REQUEST_INTERVAL_SECONDS = 4.5


_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "summary_short": {"type": "string"},
        "summary_detailed": {"type": "string"},
        "document_purpose": {"type": "string", "enum": DOCUMENT_PURPOSES},
        "primary_topic": {"type": "string", "enum": PRIMARY_TOPICS},
        "secondary_topics": {"type": "array", "items": {"type": "string"}},
        "service_area": {"type": "string"},
        "policy_area": {"type": "string"},
        "audience": {"type": "array", "items": {"type": "string"}},
        "hierarchy_scope": {"type": "string", "enum": HIERARCHY_SCOPES},
        "relevance_scope": {"type": "string", "enum": RELEVANCE_SCOPES},
        "key_issues": {"type": "array", "items": {"type": "string"}},
        "key_actions": {"type": "array", "items": {"type": "string"}},
        "key_risks": {"type": "array", "items": {"type": "string"}},
        "key_projects": {"type": "array", "items": {"type": "string"}},
        "key_policies": {"type": "array", "items": {"type": "string"}},
        "key_financial_items": {"type": "array", "items": {"type": "string"}},
        "planning_refs": {"type": "array", "items": {"type": "string"}},
        "confidence_score": {"type": "number"},
    },
    "required": [
        "summary_short", "document_purpose", "primary_topic",
        "hierarchy_scope", "relevance_scope", "confidence_score",
    ],
}


def _build_prompt(document_title: str, document_type: str, council_name: str, text: str) -> str:
    return f"""You extract structured metadata from UK local council documents.

Council: {council_name}
Document title: {document_title}
Document type (already categorised): {document_type}

Document text:
{text}

Return JSON with the following fields. Use the controlled vocabularies exactly.

- summary_short: 1–2 sentence summary suitable for a chat preview
- summary_detailed: 4–8 sentence structured summary covering main outcomes
- document_purpose: one of {DOCUMENT_PURPOSES}
- primary_topic: one of {PRIMARY_TOPICS}
- secondary_topics: list of additional topics (free text, lowercase_with_underscores style)
- service_area: council service area where relevant (free text)
- policy_area: policy area where relevant (free text)
- audience: list of intended audiences (e.g. councillors, clerk, residents, contractors)
- hierarchy_scope: one of {HIERARCHY_SCOPES}. Use own_council for council's own docs; national_guidance for legislation or NALC-style guidance; higher_tier_authority for unitary/county policies that apply to this council.
- relevance_scope: one of {RELEVANCE_SCOPES}
- key_issues: specific issues discussed in this document
- key_actions: actions arising from this document
- key_risks: risks or concerns identified
- key_projects: named projects mentioned
- key_policies: named policies mentioned or adopted
- key_financial_items: financial matters with brief context (e.g. "£150 grant to Citizens Advice")
- planning_refs: planning application references in standard form (e.g. "25/02731/HOU")
- confidence_score: your own 0.0–1.0 confidence in this extraction

If a field has no relevant information, return an empty list or empty string — do not invent."""


# Backwards-compatible local alias — tests still patch this attribute on this module
_get_gemini_client = get_gemini_client


def call_gemini(prompt: str, model: str = GEMINI_LLM_MODEL) -> dict:
    """Call Gemini with structured-JSON output and return the parsed dict."""
    from google.genai import types
    client = _get_gemini_client()

    def _do_call():
        return client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_JSON_SCHEMA,
                temperature=0.2,
            ),
        )

    response = call_with_retry(_do_call)
    if not response.text:
        raise RuntimeError("Gemini returned empty response")
    return json.loads(response.text)


def _gather_document_text(db, document_id: int) -> str:
    """Concatenate document_sections in order, truncate to MAX_INPUT_CHARS."""
    sections = (
        db.query(DocumentSection)
        .filter_by(document_id=document_id)
        .order_by(DocumentSection.section_order)
        .all()
    )
    full = "\n\n".join(s.section_text for s in sections if s.section_text)
    if len(full) > MAX_INPUT_CHARS:
        full = full[:MAX_INPUT_CHARS] + "\n\n[...truncated for token budget]"
    return full


def extract_for_document(document_id: int, force: bool = False) -> dict:
    """Extract intelligence for a single document. Idempotent unless force=True."""
    with get_db() as db:
        doc = db.get(Document, document_id)
        if not doc:
            raise ValueError(f"Document id={document_id} not found")

        existing = (
            db.query(DocumentIntelligence)
            .filter_by(document_id=document_id)
            .one_or_none()
        )
        if existing and not force:
            return {"document_id": document_id, "status": "skipped_existing"}

        council = db.get(Council, doc.owner_council_id)
        text = _gather_document_text(db, document_id)
        if not text:
            return {"document_id": document_id, "status": "skipped_no_text"}

        title = doc.document_title or "Untitled"
        doc_type = doc.document_type or "unknown"
        council_name = council.council_name if council else "Unknown council"

    prompt = _build_prompt(title, doc_type, council_name, text)
    try:
        result = call_gemini(prompt)
    except Exception as exc:
        logger.warning("Gemini call failed for document_id=%s: %s", document_id, exc)
        return {"document_id": document_id, "status": "failed", "error": str(exc)}

    with get_db() as db:
        existing = (
            db.query(DocumentIntelligence)
            .filter_by(document_id=document_id)
            .one_or_none()
        )
        record = existing or DocumentIntelligence(document_id=document_id)
        record.summary_short = result.get("summary_short", "")[:5000]
        record.summary_detailed = result.get("summary_detailed")
        record.document_purpose = result.get("document_purpose", "unknown")
        record.primary_topic = result.get("primary_topic", "unknown")
        record.secondary_topics = result.get("secondary_topics") or []
        record.service_area = result.get("service_area") or None
        record.policy_area = result.get("policy_area") or None
        record.audience = result.get("audience") or []
        record.hierarchy_scope = result.get("hierarchy_scope", "unknown")
        record.relevance_scope = result.get("relevance_scope", "local_council_document")
        record.key_issues = result.get("key_issues") or []
        record.key_actions = result.get("key_actions") or []
        record.key_risks = result.get("key_risks") or []
        record.key_projects = result.get("key_projects") or []
        record.key_policies = result.get("key_policies") or []
        record.key_financial_items = result.get("key_financial_items") or []
        record.planning_refs = result.get("planning_refs") or []
        record.confidence_score = result.get("confidence_score") or 0.0
        record.generated_by = f"gemini:{GEMINI_LLM_MODEL}"
        record.generated_at = datetime.now(timezone.utc)
        record.parser_version = PARSER_VERSION
        if not existing:
            db.add(record)

    return {
        "document_id": document_id,
        "status": "extracted",
        "primary_topic": result.get("primary_topic"),
        "confidence": result.get("confidence_score"),
    }


def extract_all_documents(
    council_code: str | None = None,
    document_type: str | None = None,
    limit: int | None = None,
    force: bool = False,
    throttle_seconds: float = MIN_REQUEST_INTERVAL_SECONDS,
) -> dict:
    """Run intelligence extraction across many documents with rate limiting."""
    summary = {
        "considered": 0, "extracted": 0,
        "skipped_existing": 0, "skipped_no_text": 0, "failed": 0,
    }

    with get_db() as db:
        q = db.query(Document.document_id)
        if council_code:
            council = db.query(Council).filter_by(council_code=council_code).one_or_none()
            if not council:
                raise ValueError(f"No council with code={council_code}")
            q = q.filter(Document.owner_council_id == council.council_id)
        if document_type:
            q = q.filter(Document.document_type == document_type)
        if not force:
            q = q.filter(
                ~db.query(DocumentIntelligence)
                .filter(DocumentIntelligence.document_id == Document.document_id)
                .exists()
            )
        if limit:
            q = q.limit(limit)
        document_ids = [r[0] for r in q.all()]

    summary["considered"] = len(document_ids)
    logger.info("Extracting intelligence for %d documents", len(document_ids))

    last_call_at = 0.0
    for i, doc_id in enumerate(document_ids, start=1):
        # Throttle to stay under Gemini free-tier RPM
        elapsed = time.time() - last_call_at
        if elapsed < throttle_seconds:
            time.sleep(throttle_seconds - elapsed)

        try:
            result = extract_for_document(doc_id, force=force)
        except Exception as exc:
            cls = classify_error(exc)
            if cls.is_auth:
                logger.error("Aborting batch — Gemini auth error: %s", exc)
                summary["failed"] += 1
                summary["aborted_on_auth"] = True
                break
            logger.exception("Intelligence extraction failed for document_id=%s", doc_id)
            summary["failed"] += 1
            last_call_at = time.time()
            continue

        last_call_at = time.time()
        status = result.get("status", "failed")
        summary[status] = summary.get(status, 0) + 1
        if i % 10 == 0:
            logger.info("Progress: %d / %d", i, len(document_ids))

    return summary
