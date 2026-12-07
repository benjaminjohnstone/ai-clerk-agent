"""
Section-level intelligence + structured extractors.

For each document_section we send one Gemini call and write:
  - section_intelligence (1 row)
  - document_decisions (N rows)
  - document_actions (N rows)
  - document_entities (N rows)
  - document_references (N rows)
  - document_amounts (N rows)
  - document_dates (N rows)

Gemini's structured-output mode returns a single nested JSON that we
de-structure into the seven tables. Idempotent — sections that already
have a section_intelligence record are skipped unless force=True.

This step focuses primarily on minute_item sections, where the structured
extraction yield is highest. Other section types still get intelligence
records but typically produce empty arrays for the structured tables.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone

from config import GEMINI_LLM_MODEL
from database.connection import get_db
from database.models import (
    Council,
    Document,
    DocumentAction,
    DocumentAmount,
    DocumentDate,
    DocumentDecision,
    DocumentEntity,
    DocumentReference,
    DocumentSection,
    SectionIntelligence,
)
from processor.vocabularies import (
    AMOUNT_TYPES,
    DATE_TYPES,
    DECISION_TYPES,
    ENTITY_TYPES,
    OUTCOMES,
    PRIMARY_TOPICS,
    REFERENCE_TYPES,
    RISK_LEVELS,
)
from retrieval.gemini_client import call_with_retry, classify_error, get_gemini_client

logger = logging.getLogger(__name__)


PARSER_VERSION = "section-intelligence-v0.1"

# Free-tier Gemini Flash: 15 RPM. Add a buffer.
MIN_REQUEST_INTERVAL_SECONDS = 4.5

MAX_SECTION_CHARS = 8_000

# Backwards-compat alias — tests patch this on this module
_get_gemini_client = get_gemini_client


_SECTION_INTELLIGENCE_SCHEMA = {
    "type": "object",
    "properties": {
        "section_summary": {"type": "string"},
        "primary_topic": {"type": "string", "enum": PRIMARY_TOPICS},
        "secondary_topics": {"type": "array", "items": {"type": "string"}},
        "question_answerable_by_section": {"type": "array", "items": {"type": "string"}},
        "named_issues": {"type": "array", "items": {"type": "string"}},
        "named_projects": {"type": "array", "items": {"type": "string"}},
        "named_policies": {"type": "array", "items": {"type": "string"}},
        "named_organisations": {"type": "array", "items": {"type": "string"}},
        "action_required": {"type": "boolean"},
        "risk_level": {"type": "string", "enum": RISK_LEVELS},
        "retrieval_keywords": {"type": "array", "items": {"type": "string"}},
        "confidence_score": {"type": "number"},
    },
    "required": ["section_summary", "primary_topic", "confidence_score"],
}

_FULL_SCHEMA = {
    "type": "object",
    "properties": {
        "section_intelligence": _SECTION_INTELLIGENCE_SCHEMA,
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "minute_ref": {"type": "string"},
                    "decision_type": {"type": "string", "enum": DECISION_TYPES},
                    "decision_summary": {"type": "string"},
                    "outcome": {"type": "string", "enum": OUTCOMES},
                    "vote_for": {"type": "integer"},
                    "vote_against": {"type": "integer"},
                    "vote_abstained": {"type": "integer"},
                    "amount_gbp": {"type": "number"},
                    "recipient": {"type": "string"},
                    "planning_application_ref": {"type": "string"},
                    "policy_name": {"type": "string"},
                    "supplier_name": {"type": "string"},
                    "responsible_body": {"type": "string"},
                    "deadline_date": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["decision_type", "decision_summary"],
            },
        },
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action_summary": {"type": "string"},
                    "responsible_person": {"type": "string"},
                    "responsible_body": {"type": "string"},
                    "deadline_date": {"type": "string"},
                    "status": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["action_summary"],
            },
        },
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "entity_type": {"type": "string", "enum": ENTITY_TYPES},
                    "entity_name": {"type": "string"},
                    "normalised_entity_name": {"type": "string"},
                    "role_or_capacity": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["entity_type", "entity_name"],
            },
        },
        "references": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "reference_type": {"type": "string", "enum": REFERENCE_TYPES},
                    "reference_value": {"type": "string"},
                    "normalised_reference": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["reference_type", "reference_value"],
            },
        },
        "amounts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "amount_gbp": {"type": "number"},
                    "amount_context": {"type": "string"},
                    "amount_type": {"type": "string", "enum": AMOUNT_TYPES},
                    "recipient_or_subject": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["amount_gbp", "amount_context"],
            },
        },
        "dates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "date_value": {"type": "string"},
                    "date_type": {"type": "string", "enum": DATE_TYPES},
                    "date_context": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["date_value", "date_type"],
            },
        },
    },
    "required": ["section_intelligence"],
}


def _build_prompt(
    section_text: str,
    section_ref: str | None,
    section_title: str | None,
    document_title: str,
    document_type: str,
    council_name: str,
) -> str:
    ref_line = f"Section reference: {section_ref}\n" if section_ref else ""
    title_line = f"Section title: {section_title}\n" if section_title else ""
    return f"""You extract structured intelligence from a section of a UK local council document.

Council: {council_name}
Document: {document_title}
Document type: {document_type}
{ref_line}{title_line}

Section text:
{section_text}

Return JSON with this structure (all fields required at top level, lists may be empty):

section_intelligence:
  - section_summary: 1–2 sentence plain-English summary
  - primary_topic: one of {PRIMARY_TOPICS}
  - secondary_topics: list of additional topics
  - question_answerable_by_section: 2–4 questions this section can answer (e.g. "What grant was approved?")
  - named_issues: specific issues mentioned
  - named_projects: named projects
  - named_policies: named policies
  - named_organisations: organisations mentioned
  - action_required: true if a future action is implied or stated
  - risk_level: one of {RISK_LEVELS}
  - retrieval_keywords: extra search terms a user might use to find this section
  - confidence_score: 0.0–1.0 self-assessed confidence

decisions: list of structured resolutions/decisions in this section. For each:
  - minute_ref (if stated, e.g. "TC104b")
  - decision_type: one of {DECISION_TYPES}
  - decision_summary: plain English
  - outcome: one of {OUTCOMES}
  - vote_for, vote_against, vote_abstained (integers if recorded)
  - amount_gbp (if money involved)
  - recipient (grant/payment recipient if applicable)
  - planning_application_ref, policy_name, supplier_name, responsible_body, deadline_date (YYYY-MM-DD) where applicable
  - confidence

actions: list of actions arising. For each: action_summary, responsible_person, responsible_body, deadline_date, status (open/complete/unknown), confidence

entities: list of people/organisations/places/projects/policies mentioned. For each: entity_type (one of {ENTITY_TYPES}), entity_name, normalised_entity_name (canonical form), role_or_capacity, confidence

references: list of structured references. For each: reference_type (one of {REFERENCE_TYPES}), reference_value, normalised_reference, confidence

amounts: list of financial figures with context. For each: amount_gbp (decimal), amount_context (why this amount matters), amount_type (one of {AMOUNT_TYPES}), recipient_or_subject, confidence

dates: list of dates mentioned with their meaning. For each: date_value (YYYY-MM-DD), date_type (one of {DATE_TYPES}), date_context, confidence

If a section has no decisions/actions/entities/etc., return an empty list. Do not invent."""


def call_gemini_for_section(prompt: str, model: str = GEMINI_LLM_MODEL) -> dict:
    """Call Gemini with the full section schema and return parsed dict."""
    from google.genai import types
    client = _get_gemini_client()

    def _do_call():
        return client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_FULL_SCHEMA,
                temperature=0.2,
            ),
        )

    response = call_with_retry(_do_call)
    if not response.text:
        raise RuntimeError("Gemini returned empty response")
    return json.loads(response.text)


def _parse_date(value: str | None):
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).date()
    except (TypeError, ValueError):
        return None


def _write_intelligence(db, section_id: int, document_id: int, payload: dict):
    """Write a single Gemini payload into all seven tables."""
    si_data = payload.get("section_intelligence") or {}

    existing = db.query(SectionIntelligence).filter_by(section_id=section_id).one_or_none()
    si = existing or SectionIntelligence(section_id=section_id, document_id=document_id)
    si.section_summary = si_data.get("section_summary", "")[:5000]
    si.primary_topic = si_data.get("primary_topic", "unknown")
    si.secondary_topics = si_data.get("secondary_topics") or []
    si.question_answerable_by_section = si_data.get("question_answerable_by_section") or []
    si.named_issues = si_data.get("named_issues") or []
    si.named_projects = si_data.get("named_projects") or []
    si.named_policies = si_data.get("named_policies") or []
    si.named_organisations = si_data.get("named_organisations") or []
    si.action_required = si_data.get("action_required")
    si.risk_level = si_data.get("risk_level")
    si.retrieval_keywords = si_data.get("retrieval_keywords") or []
    si.confidence_score = si_data.get("confidence_score") or 0.0
    si.generated_at = datetime.now(timezone.utc)
    si.parser_version = PARSER_VERSION
    if not existing:
        db.add(si)

    # Clear previous structured rows for this section so re-extraction stays clean
    for model_cls in (
        DocumentDecision, DocumentAction, DocumentEntity,
        DocumentReference, DocumentAmount, DocumentDate,
    ):
        db.query(model_cls).filter_by(section_id=section_id).delete()

    meeting_id = None  # filled if/when meetings table is populated

    for d in payload.get("decisions", []) or []:
        db.add(DocumentDecision(
            document_id=document_id, section_id=section_id, meeting_id=meeting_id,
            minute_ref=d.get("minute_ref"),
            decision_type=d.get("decision_type", "unknown"),
            decision_summary=d.get("decision_summary", "")[:5000],
            outcome=d.get("outcome"),
            vote_for=d.get("vote_for"),
            vote_against=d.get("vote_against"),
            vote_abstained=d.get("vote_abstained"),
            amount_gbp=d.get("amount_gbp"),
            recipient=d.get("recipient"),
            planning_application_ref=d.get("planning_application_ref"),
            policy_name=d.get("policy_name"),
            supplier_name=d.get("supplier_name"),
            responsible_body=d.get("responsible_body"),
            deadline_date=_parse_date(d.get("deadline_date")),
            confidence=d.get("confidence"),
        ))

    for a in payload.get("actions", []) or []:
        db.add(DocumentAction(
            document_id=document_id, section_id=section_id, meeting_id=meeting_id,
            action_summary=a.get("action_summary", "")[:5000],
            responsible_person=a.get("responsible_person"),
            responsible_body=a.get("responsible_body"),
            deadline_date=_parse_date(a.get("deadline_date")),
            status=a.get("status", "open"),
            confidence=a.get("confidence"),
        ))

    for e in payload.get("entities", []) or []:
        db.add(DocumentEntity(
            document_id=document_id, section_id=section_id,
            entity_type=e.get("entity_type", "unknown"),
            entity_name=e.get("entity_name", "")[:1000],
            normalised_entity_name=e.get("normalised_entity_name"),
            role_or_capacity=e.get("role_or_capacity"),
            confidence=e.get("confidence"),
        ))

    for r in payload.get("references", []) or []:
        db.add(DocumentReference(
            document_id=document_id, section_id=section_id,
            reference_type=r.get("reference_type", "unknown"),
            reference_value=r.get("reference_value", "")[:1000],
            normalised_reference=r.get("normalised_reference"),
            confidence=r.get("confidence"),
        ))

    for amt in payload.get("amounts", []) or []:
        db.add(DocumentAmount(
            document_id=document_id, section_id=section_id,
            amount_gbp=amt.get("amount_gbp"),
            amount_context=amt.get("amount_context", "")[:5000],
            amount_type=amt.get("amount_type"),
            recipient_or_subject=amt.get("recipient_or_subject"),
            confidence=amt.get("confidence"),
        ))

    for dt in payload.get("dates", []) or []:
        parsed = _parse_date(dt.get("date_value"))
        if not parsed:
            continue
        db.add(DocumentDate(
            document_id=document_id, section_id=section_id,
            date_value=parsed,
            date_type=dt.get("date_type", "unknown"),
            date_context=dt.get("date_context"),
            confidence=dt.get("confidence"),
        ))


def extract_for_section(section_id: int, force: bool = False) -> dict:
    """Run intelligence extraction for a single section. Idempotent unless force=True."""
    with get_db() as db:
        section = db.get(DocumentSection, section_id)
        if not section:
            raise ValueError(f"Section id={section_id} not found")

        existing = db.query(SectionIntelligence).filter_by(section_id=section_id).one_or_none()
        if existing and not force:
            return {"section_id": section_id, "status": "skipped_existing"}

        document = db.get(Document, section.document_id)
        council = db.get(Council, document.owner_council_id) if document else None
        section_text = (section.section_text or "")[:MAX_SECTION_CHARS]
        if not section_text.strip():
            return {"section_id": section_id, "status": "skipped_no_text"}

        prompt_args = dict(
            section_text=section_text,
            section_ref=section.section_ref,
            section_title=section.section_title,
            document_title=document.document_title if document else "Untitled",
            document_type=(document.document_type if document else "unknown") or "unknown",
            council_name=council.council_name if council else "Unknown council",
        )
        document_id = section.document_id

    prompt = _build_prompt(**prompt_args)
    try:
        payload = call_gemini_for_section(prompt)
    except Exception as exc:
        logger.warning("Gemini call failed for section_id=%s: %s", section_id, exc)
        return {"section_id": section_id, "status": "failed", "error": str(exc)}

    with get_db() as db:
        _write_intelligence(db, section_id, document_id, payload)

    return {
        "section_id": section_id,
        "status": "extracted",
        "decisions": len(payload.get("decisions") or []),
        "actions": len(payload.get("actions") or []),
        "entities": len(payload.get("entities") or []),
        "references": len(payload.get("references") or []),
        "amounts": len(payload.get("amounts") or []),
        "dates": len(payload.get("dates") or []),
    }


def extract_all_sections(
    council_code: str | None = None,
    document_type: str | None = None,
    section_type: str | None = "minute_item",
    limit: int | None = None,
    force: bool = False,
    throttle_seconds: float = MIN_REQUEST_INTERVAL_SECONDS,
) -> dict:
    """
    Run section-intelligence extraction across many sections with rate limiting.

    Default section_type='minute_item' keeps the run focused on structured
    council-meeting content where extraction yields most value. Pass None to
    process every section.
    """
    summary = {
        "considered": 0, "extracted": 0,
        "skipped_existing": 0, "skipped_no_text": 0, "failed": 0,
        "totals": {"decisions": 0, "actions": 0, "entities": 0, "references": 0, "amounts": 0, "dates": 0},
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
                ~db.query(SectionIntelligence)
                .filter(SectionIntelligence.section_id == DocumentSection.section_id)
                .exists()
            )
        if limit:
            q = q.limit(limit)
        section_ids = [r[0] for r in q.all()]

    summary["considered"] = len(section_ids)
    logger.info("Extracting section intelligence for %d sections", len(section_ids))

    last_call_at = 0.0
    for i, sec_id in enumerate(section_ids, start=1):
        elapsed = time.time() - last_call_at
        if elapsed < throttle_seconds:
            time.sleep(throttle_seconds - elapsed)
        try:
            result = extract_for_section(sec_id, force=force)
        except Exception as exc:
            cls = classify_error(exc)
            if cls.is_auth:
                logger.error("Aborting batch — Gemini auth error: %s", exc)
                summary["failed"] += 1
                summary["aborted_on_auth"] = True
                break
            logger.exception("Section intelligence failed for section_id=%s", sec_id)
            summary["failed"] += 1
            last_call_at = time.time()
            continue
        last_call_at = time.time()
        status = result.get("status", "failed")
        summary[status] = summary.get(status, 0) + 1
        if status == "extracted":
            for key in summary["totals"]:
                summary["totals"][key] += result.get(key, 0)
        if i % 10 == 0:
            logger.info("Progress: %d / %d", i, len(section_ids))

    return summary
