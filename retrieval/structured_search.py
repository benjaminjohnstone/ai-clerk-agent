"""Structured search — execute a router's plan against the intelligence tables.

Given a `StructuredQuery` from `query_router.route_question`, build and run
a SQL query over the corresponding intelligence table, joined back to
documents (and councils, for citation), and return rows the LLM can quote
verbatim alongside its semantic answer.

Why this exists: the semantic retriever only knows section text. A user
asking "what grants have been awarded to Caryford Hall" or "how many
section 106 payments did we receive" wants deterministic facts that the
ingest pipeline has already extracted into structured columns. Those
should be answered with SQL, not with a top-K of semantically similar
chunks that might miss the actual figures.

Output is a list of `StructuredFact` rows. Each row carries enough
metadata to be cited like a SearchHit: section_id + document_id +
council_name + document_title + a short text representation.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from sqlalchemy import and_, func, or_

from database.connection import get_db
from database.models import (
    Council, Document, DocumentAction, DocumentAmount, DocumentDate,
    DocumentDecision, DocumentEntity, DocumentReference, DocumentSection,
)
from retrieval.query_router import (
    AGG_COUNT, AGG_LIST, AGG_SUM,
    TABLE_ACTIONS, TABLE_AMOUNTS, TABLE_DATES, TABLE_DECISIONS,
    TABLE_ENTITIES, TABLE_REFERENCES,
    StructuredQuery,
)

logger = logging.getLogger(__name__)

# Hard ceiling on the number of rows returned for a "list" or unaggregated
# factual lookup — keeps the LLM prompt bounded. Aggregate counts/sums
# are scalars and ignore this.
DEFAULT_ROW_LIMIT = 100


@dataclass
class StructuredFact:
    """One row of structured evidence + the metadata needed to cite it."""
    table: str                       # "amounts" | "decisions" | …
    section_id: int | None
    document_id: int | None
    council_name: str | None
    council_code: str | None
    document_title: str | None
    document_date: date | None
    document_type: str | None
    section_ref: str | None
    # Human-readable one-line summary of the row, suitable for inclusion
    # in an LLM prompt or shown to the user. Built by _render_row below.
    summary: str
    # The raw column dict, in case the LLM needs more detail or the UI
    # wants to render structured fields directly.
    fields: dict[str, Any] = field(default_factory=dict)


@dataclass
class StructuredResult:
    """The full output of one structured query: scalar (for aggregates) plus
    the supporting row evidence so we can still cite where the number came
    from. Both can be populated — e.g. a COUNT query returns the count
    AND the row sample so the answer can say 'the council awarded 7 grants
    to Caryford Hall [1][2][3]…'."""
    table: str
    aggregate: str
    scalar: float | int | None       # COUNT or SUM result, None for list
    rows: list[StructuredFact] = field(default_factory=list)
    filters_applied: dict[str, Any] = field(default_factory=dict)


# Table → (Model class, money_col, recipient_col, subject_col, type_col)
# The optional columns are None when the table doesn't expose them — the
# query builder skips filters that reference missing columns.
_TABLE_CONFIG = {
    TABLE_AMOUNTS: {
        "model": DocumentAmount,
        "money_col": "amount_gbp",
        "recipient_col": "recipient_or_subject",
        "subject_col": "amount_context",
        "type_col": "amount_type",
    },
    TABLE_DECISIONS: {
        "model": DocumentDecision,
        "money_col": "amount_gbp",
        "recipient_col": "recipient",
        "subject_col": "decision_summary",
        "type_col": "decision_type",
    },
    TABLE_ACTIONS: {
        "model": DocumentAction,
        "money_col": None,
        "recipient_col": "responsible_body",
        "subject_col": "action_summary",
        "type_col": None,
    },
    TABLE_ENTITIES: {
        "model": DocumentEntity,
        "money_col": None,
        "recipient_col": "entity_name",
        "subject_col": "role_or_capacity",
        "type_col": "entity_type",
    },
    TABLE_REFERENCES: {
        "model": DocumentReference,
        "money_col": None,
        "recipient_col": None,
        "subject_col": "reference_value",
        "type_col": "reference_type",
    },
    TABLE_DATES: {
        "model": DocumentDate,
        "money_col": None,
        "recipient_col": None,
        "subject_col": "date_context",
        "type_col": "date_type",
    },
}


def _parse_iso_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return date.fromisoformat(s)
    except (TypeError, ValueError):
        return None


def _apply_filters(q, model, cfg: dict, filters: dict[str, Any], council_id: int | None):
    """Attach WHERE clauses for the supported filter keys. Filters that
    reference a column the table doesn't have are silently skipped."""
    if council_id is not None:
        q = q.filter(Document.owner_council_id == council_id)

    recipient = (filters.get("recipient_contains") or "").strip()
    if recipient and cfg["recipient_col"]:
        col = getattr(model, cfg["recipient_col"])
        q = q.filter(col.ilike(f"%{recipient}%"))

    subject = (filters.get("subject_contains") or "").strip()
    if subject and cfg["subject_col"]:
        col = getattr(model, cfg["subject_col"])
        q = q.filter(col.ilike(f"%{subject}%"))

    # type filter — one of amount_type / decision_type / entity_type /
    # reference_type depending on table. Match against whichever name the
    # router provided; only the column that exists is consulted.
    type_filters_in_order = [
        filters.get("amount_type"),
        filters.get("decision_type"),
        filters.get("entity_type"),
        filters.get("reference_type"),
    ]
    type_value = next((t for t in type_filters_in_order if t), None)
    if type_value and cfg["type_col"]:
        col = getattr(model, cfg["type_col"])
        q = q.filter(col.ilike(f"%{type_value}%"))

    date_from = _parse_iso_date(filters.get("date_from"))
    date_to = _parse_iso_date(filters.get("date_to"))
    if date_from is not None or date_to is not None:
        # Most tables don't carry their own date column — fall back to the
        # document's date. DocumentDate has its own date_value which is
        # more precise; use that when present.
        if model is DocumentDate:
            if date_from is not None:
                q = q.filter(DocumentDate.date_value >= date_from)
            if date_to is not None:
                q = q.filter(DocumentDate.date_value <= date_to)
        else:
            if date_from is not None:
                q = q.filter(Document.document_date >= date_from)
            if date_to is not None:
                q = q.filter(Document.document_date <= date_to)

    minimum_amount = filters.get("minimum_amount")
    if minimum_amount is not None and cfg["money_col"]:
        col = getattr(model, cfg["money_col"])
        q = q.filter(col >= minimum_amount)

    return q


def _render_row(table: str, row, document, council) -> str:
    """One-line human/LLM summary of a row. Style choices kept consistent
    so the LLM can quote them verbatim into its answer."""
    doc_part = ""
    if document is not None:
        bits = []
        if council is not None and council.council_name:
            bits.append(council.council_name)
        if document.document_title:
            bits.append(document.document_title)
        if document.document_date:
            bits.append(document.document_date.isoformat())
        doc_part = " — " + " / ".join(bits) if bits else ""

    if table == TABLE_AMOUNTS:
        amt = f"£{row.amount_gbp:,.2f}" if row.amount_gbp is not None else "(no amount)"
        return (
            f"{amt} {row.amount_type or ''}".strip()
            + (f" to {row.recipient_or_subject}" if row.recipient_or_subject else "")
            + (f" — {row.amount_context}" if row.amount_context else "")
            + doc_part
        )
    if table == TABLE_DECISIONS:
        amt = f" (£{row.amount_gbp:,.2f})" if row.amount_gbp is not None else ""
        recip = f" → {row.recipient}" if row.recipient else ""
        return f"[{row.decision_type or 'decision'}] {row.decision_summary}{recip}{amt}{doc_part}"
    if table == TABLE_ACTIONS:
        owner = f" (owner: {row.responsible_person or row.responsible_body})" if (row.responsible_person or row.responsible_body) else ""
        due = f" by {row.deadline_date.isoformat()}" if row.deadline_date else ""
        status = f" [{row.status}]" if row.status else ""
        return f"ACTION: {row.action_summary}{owner}{due}{status}{doc_part}"
    if table == TABLE_ENTITIES:
        role = f" — {row.role_or_capacity}" if row.role_or_capacity else ""
        return f"{row.entity_type or 'entity'}: {row.entity_name}{role}{doc_part}"
    if table == TABLE_REFERENCES:
        return f"{row.reference_type or 'reference'}: {row.reference_value}{doc_part}"
    if table == TABLE_DATES:
        return f"{row.date_type or 'date'}: {row.date_value.isoformat()} — {row.date_context or ''}".strip() + doc_part
    return f"(row from {table}){doc_part}"


def run_structured_query(
    sq: StructuredQuery,
    *,
    council_id: int | None = None,
    row_limit: int = DEFAULT_ROW_LIMIT,
) -> StructuredResult:
    """Execute the plan and return a StructuredResult.

    Filters are applied conjunctively. The query joins to Document and
    Council for citation purposes. For COUNT and SUM aggregates we also
    return the matching rows (up to row_limit) so the answer can cite
    them — a count without supporting rows is unverifiable."""
    cfg = _TABLE_CONFIG.get(sq.table)
    if cfg is None:
        raise ValueError(f"unknown structured table: {sq.table}")
    model = cfg["model"]

    with get_db() as db:
        # Base query: rows + their owning document + council for citation.
        base = (
            db.query(model, Document, Council)
            .join(Document, Document.document_id == model.document_id)
            .outerjoin(Council, Council.council_id == Document.owner_council_id)
        )
        base = _apply_filters(base, model, cfg, sq.filters or {}, council_id)

        scalar: float | int | None = None
        if sq.aggregate == AGG_COUNT:
            scalar = base.with_entities(func.count(model.__table__.primary_key.columns[0])).scalar() or 0
        elif sq.aggregate == AGG_SUM:
            if not cfg["money_col"]:
                raise ValueError(f"sum requested on table {sq.table} which has no money column")
            money_col = getattr(model, cfg["money_col"])
            scalar = float(base.with_entities(func.coalesce(func.sum(money_col), 0)).scalar() or 0)

        # Always fetch supporting rows so the answer can cite. For LIST we
        # return up to row_limit; for COUNT/SUM we return the same cap so
        # the LLM has evidence; the scalar is the source of truth.
        rows_q = base.order_by(Document.document_date.desc().nullslast(), model.__table__.primary_key.columns[0].desc()).limit(row_limit)
        results = rows_q.all()

        # section_id lookups — some intelligence rows are document-scoped
        # without a specific section; that's ok for citation, the document
        # itself is the source.
        facts: list[StructuredFact] = []
        for row, document, council in results:
            section_ref = None
            section_id = getattr(row, "section_id", None)
            if section_id is not None:
                sec = db.get(DocumentSection, section_id)
                if sec is not None:
                    section_ref = sec.section_ref
            summary = _render_row(sq.table, row, document, council)
            facts.append(StructuredFact(
                table=sq.table,
                section_id=section_id,
                document_id=getattr(row, "document_id", None),
                council_name=council.council_name if council is not None else None,
                council_code=council.council_code if council is not None else None,
                document_title=document.document_title if document is not None else None,
                document_date=document.document_date if document is not None else None,
                document_type=document.document_type if document is not None else None,
                section_ref=section_ref,
                summary=summary,
                fields=_row_to_dict(row),
            ))

    return StructuredResult(
        table=sq.table,
        aggregate=sq.aggregate,
        scalar=scalar,
        rows=facts,
        filters_applied=dict(sq.filters or {}),
    )


def _row_to_dict(row) -> dict[str, Any]:
    """Plain-Python dict of an ORM row's columns. Used for the .fields
    payload so the UI / LLM can see raw values without dragging in a
    detached SQLAlchemy instance."""
    out: dict[str, Any] = {}
    for col in row.__table__.columns:
        val = getattr(row, col.name, None)
        if hasattr(val, "isoformat"):
            val = val.isoformat()
        elif val is not None and col.type.python_type in (int, float):
            try:
                val = col.type.python_type(val)
            except Exception:
                val = str(val)
        out[col.name] = val
    return out
