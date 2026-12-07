"""Query router — classify questions and produce a structured retrieval plan.

The plain hybrid pipeline (`retrieval/hybrid.py`) only knows how to search
the body text of document sections. For governance questions that are
fundamentally lookups or aggregates over already-extracted facts —
"how many grants has the council awarded to X", "what was the precept
in 2019/20", "list all section 106 payments" — body-text retrieval is
the wrong tool. The right tool is SQL over the intelligence tables
(`document_amounts`, `document_decisions`, etc.) that the pipeline
populated at ingest time.

This module is the front door: it takes a natural-language question
and asks Gemini to classify the intent and emit a small structured
plan that ``structured_search`` can execute.

Intent values:
  - "factual_lookup"  → SELECT rows from a single intelligence table
  - "aggregate"       → COUNT / SUM / GROUP across that table
  - "reasoning"       → fall back to the semantic pipeline unchanged
  - "hybrid"          → run BOTH structured and semantic, merge for the answer

The structured plan is intentionally narrow — a handful of tables, a
handful of filter predicates. Keeping it small means Gemini can produce
it reliably and the SQL builder stays auditable. Anything more elaborate
falls back to "reasoning" so the semantic path still handles it.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from config import GEMINI_LLM_MODEL
from processor.intelligence_document import _get_gemini_client
from retrieval.gemini_client import call_with_retry

logger = logging.getLogger(__name__)


# The set of intelligence tables the structured retriever knows how to
# query. New tables can be added here + in structured_search.py together;
# the router will only emit tables in this list because the JSON schema
# enumerates them.
TABLE_AMOUNTS = "amounts"
TABLE_DECISIONS = "decisions"
TABLE_ACTIONS = "actions"
TABLE_ENTITIES = "entities"
TABLE_REFERENCES = "references"
TABLE_DATES = "dates"
KNOWN_TABLES = [
    TABLE_AMOUNTS, TABLE_DECISIONS, TABLE_ACTIONS,
    TABLE_ENTITIES, TABLE_REFERENCES, TABLE_DATES,
]

INTENT_FACTUAL = "factual_lookup"
INTENT_AGGREGATE = "aggregate"
INTENT_REASONING = "reasoning"
INTENT_HYBRID = "hybrid"
KNOWN_INTENTS = [INTENT_FACTUAL, INTENT_AGGREGATE, INTENT_REASONING, INTENT_HYBRID]

AGG_COUNT = "count"
AGG_SUM = "sum"
AGG_LIST = "list"


# The classifier's JSON output schema. Constrained enough that Gemini
# can reliably produce it; permissive enough to express the queries we
# actually care about.
ROUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": KNOWN_INTENTS},
        "rationale": {"type": "string"},
        "structured_query": {
            "type": "object",
            "properties": {
                "table": {"type": "string", "enum": KNOWN_TABLES},
                "aggregate": {
                    "type": "string", "enum": [AGG_COUNT, AGG_SUM, AGG_LIST],
                },
                "filters": {
                    "type": "object",
                    "properties": {
                        "recipient_contains": {"type": "string"},
                        "subject_contains": {"type": "string"},
                        "amount_type": {"type": "string"},
                        "decision_type": {"type": "string"},
                        "entity_type": {"type": "string"},
                        "reference_type": {"type": "string"},
                        "date_from": {"type": "string"},   # ISO date YYYY-MM-DD
                        "date_to": {"type": "string"},     # ISO date YYYY-MM-DD
                        "minimum_amount": {"type": "number"},
                    },
                },
            },
            "required": ["table", "aggregate"],
        },
    },
    "required": ["intent"],
}


@dataclass
class StructuredQuery:
    """A SQL plan emitted by the router. Consumed by structured_search."""
    table: str
    aggregate: str               # "count" | "sum" | "list"
    filters: dict[str, Any] = field(default_factory=dict)


@dataclass
class RouterPlan:
    intent: str
    rationale: str = ""
    structured_query: StructuredQuery | None = None


_ROUTER_SYSTEM_PROMPT = """You are a query router for a UK local-council document Q&A system.

The system has two retrieval paths:
  1. A SEMANTIC path that searches the body text of council minutes, agendas,
     policies and reports. Good for "why" / "how" / discussion questions.
  2. A STRUCTURED path that queries pre-extracted facts in these tables:
       - amounts:    every money value (grants, payments, budgets, precepts,
                     section 106, contributions) with amount_gbp, amount_type,
                     recipient_or_subject, amount_context, document_date.
       - decisions:  council decisions with decision_type, decision_summary,
                     amount_gbp, recipient, planning_application_ref, outcome,
                     vote counts, deadline_date.
       - actions:    tasked actions with action_summary, responsible_person,
                     deadline_date, status.
       - entities:   people / organisations / committees referenced, with
                     entity_type and entity_name.
       - references: minute references, planning application numbers, policy
                     names cross-referenced from documents.
       - dates:      important dates with date_type and date_context.

Classify the question into ONE intent:
  - "factual_lookup" : asks for specific facts that the structured tables
                       hold (e.g. "what grants have been awarded to X",
                       "who is on the planning committee", "list all
                       payments to supplier Y").
  - "aggregate"      : asks for a count / total / sum (e.g. "how many
                       grants to X", "total spend on Y", "how many planning
                       decisions in 2024").
  - "reasoning"      : asks for discussion, rationale, narrative, or
                       comparisons that only the body text can answer
                       (e.g. "why did the council reject the application",
                       "what is the council's position on X").
  - "hybrid"         : needs both — facts AND narrative context.

If intent is factual_lookup or aggregate or hybrid, emit a structured_query
choosing the most relevant table, the aggregate type ("count", "sum", or
"list"), and any filters that match information in the question:
  - recipient_contains: a person / org / hall / charity name
  - subject_contains:   keywords for the amount context or decision summary
  - amount_type:        "grant" / "payment" / "budget" / "precept" /
                        "section 106" etc. (verbatim if user used it)
  - decision_type:      "planning" / "grant" / "policy" / "procurement" etc.
  - entity_type:        "person" / "organisation" / "committee" / "councillor"
  - reference_type:     "planning_application" / "minute_ref" / "policy_name"
  - date_from / date_to: ISO YYYY-MM-DD bounds (use Jan-1 / Dec-31 for years)
  - minimum_amount:     when the user implies a threshold

For "aggregate", choose:
  - "count" when the user wants a number of items
  - "sum"   when the user wants a total monetary value
  - "list"  when the user asks for the full list (still routed as aggregate
            so we return rows, not just top-K hits — used for "list all X")

For "reasoning", you MAY still emit a structured_query when the question
has a clear topical anchor we can surface as supporting evidence — e.g.
asks about "the Traffic Working Group" or "the Market House project"
benefits from any decisions / actions / amounts about that subject even
when the question itself is narrative. Use aggregate="list" and a
subject_contains or recipient_contains filter. Omit structured_query
when the question is pure analysis with no extractable topic.

Output JSON only. Be conservative — if you're unsure between factual and
reasoning, choose "hybrid" so both paths run."""


def _call_router(question: str, model: str = GEMINI_LLM_MODEL) -> dict:
    from google.genai import types
    client = _get_gemini_client()
    config = types.GenerateContentConfig(
        system_instruction=_ROUTER_SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=ROUTER_SCHEMA,
        temperature=0.0,
    )
    response = call_with_retry(
        lambda: client.models.generate_content(
            model=model, contents=f"QUESTION: {question}", config=config
        )
    )
    if not response.text:
        raise RuntimeError("Router returned empty response")
    return json.loads(response.text)


def route_question(question: str) -> RouterPlan:
    """Classify the question and return a RouterPlan.

    Fail-safe: if Gemini errors or returns an unrecognisable plan, fall
    back to "reasoning" so the user still gets a semantic answer."""
    if not question or not question.strip():
        return RouterPlan(intent=INTENT_REASONING, rationale="empty question")

    try:
        raw = _call_router(question)
    except Exception as exc:
        logger.warning("Query router failed (%s) — defaulting to reasoning", exc)
        return RouterPlan(intent=INTENT_REASONING, rationale=f"router_error: {exc}")

    intent = raw.get("intent") or INTENT_REASONING
    if intent not in KNOWN_INTENTS:
        logger.warning("Router emitted unknown intent %r — defaulting to reasoning", intent)
        intent = INTENT_REASONING

    sq_raw = raw.get("structured_query")
    sq: StructuredQuery | None = None
    if sq_raw:
        # Reasoning intent may also carry a plan — see prompt. Accept it
        # if it's well-formed; just drop it silently if not, since reasoning
        # already has a working semantic fallback.
        table = sq_raw.get("table")
        aggregate = sq_raw.get("aggregate")
        filters = sq_raw.get("filters") or {}
        if table in KNOWN_TABLES and aggregate in (AGG_COUNT, AGG_SUM, AGG_LIST):
            sq = StructuredQuery(table=table, aggregate=aggregate, filters=filters)
        elif intent != INTENT_REASONING:
            logger.warning("Router emitted unusable plan %r — falling back to reasoning", sq_raw)
            intent = INTENT_REASONING

    return RouterPlan(
        intent=intent,
        rationale=raw.get("rationale") or "",
        structured_query=sq,
    )
