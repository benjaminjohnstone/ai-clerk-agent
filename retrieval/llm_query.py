"""
End-to-end question answering: hybrid retrieval → Gemini answer with citations.

Guardrails:
  - If retrieval returns nothing, return a clean "no information" answer.
  - If no retrieved section passes a relevance threshold, refuse rather than guess.
  - The LLM is instructed to cite numbered sources [N] and refuse honestly if
    the provided sources don't answer the question. Its self-reported refused=True
    or low confidence also triggers a refusal.

Citations are returned as enriched objects pointing back to the source
document_section so the UI can show "Source: Millbrook minutes 16 Mar 2026,
item TC104b" with clickable links once a frontend exists.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date

from config import GEMINI_LLM_MODEL
from processor.intelligence_document import _get_gemini_client
from retrieval.gemini_client import call_with_retry
from retrieval.hybrid import SearchHit, hybrid_search
from retrieval.query_router import (
    INTENT_AGGREGATE, INTENT_FACTUAL, INTENT_HYBRID, INTENT_REASONING,
    RouterPlan, route_question,
)
from retrieval.structured_search import StructuredResult, run_structured_query

logger = logging.getLogger(__name__)


# Below this rerank score we consider sections unreliable as evidence.
# MS-MARCO cross-encoder logits are unbounded; -8.0 is "almost certainly
# irrelevant", -2.0 was too strict and refused on weak-but-valid matches.
# The LLM has its own refusal logic; we only short-circuit here when ALL
# hits look like noise to the reranker.
RERANK_RELEVANCE_THRESHOLD = -8.0
# Below this LLM-self-reported confidence we refuse
MIN_LLM_CONFIDENCE = 0.4
# How many top-K hits to include in the prompt context. Raised 8 → 25
# (2026-06-04) after user testing showed that the system was zeroing in on a
# single document and missing cross-document context. Gemini 2.5 Flash
# has a 1M token window; 8 was tuned for the old 32k generation.
MAX_CONTEXT_HITS = 25
# Per-hit context character cap. Raised 1500 → 3000 so each hit carries
# enough surrounding text for the LLM to reason from, not just the
# matched paragraph. A 25-hit prompt at 3000 chars each ≈ 75k chars ≈
# ~25k tokens — comfortable headroom under the 1M cap.
MAX_HIT_CHARS = 3000


_RECENCY_PATTERN = re.compile(
    r"\b(last|latest|most recent|recent|newest|current|this year|this month)\b",
    re.IGNORECASE,
)


def _is_recency_query(question: str) -> bool:
    return bool(_RECENCY_PATTERN.search(question))


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "List of [N] source numbers from the prompt that were used.",
        },
        "confidence": {"type": "number"},
        "refused": {"type": "boolean"},
        "refusal_reason": {"type": "string"},
    },
    "required": ["answer", "confidence", "refused"],
}


@dataclass
class CitationInfo:
    section_id: int
    document_id: int
    council_name: str | None
    document_title: str | None
    section_ref: str | None
    snippet: str
    rerank_score: float | None


@dataclass
class AnswerResult:
    answer: str
    citations: list[CitationInfo] = field(default_factory=list)
    confidence: float = 0.0
    refused: bool = False
    refusal_reason: str | None = None
    hits_considered: int = 0
    # Diagnostic info about the routing decision — useful in the UI
    # ("Answered via structured lookup on document_amounts where
    # recipient_contains='Caryford Hall'") and in tests.
    intent: str = INTENT_REASONING
    rationale: str = ""
    structured_scalar: float | int | None = None
    structured_rows: int = 0


def _format_context(hits: list[SearchHit]) -> str:
    """Build a numbered [1], [2] context string for the LLM prompt."""
    lines = []
    for i, h in enumerate(hits, start=1):
        meta = []
        if h.council_name:
            meta.append(h.council_name)
        if h.document_title:
            meta.append(h.document_title)
        if h.document_date:
            meta.append(f"{h.document_date.day} {h.document_date.strftime('%B %Y')}")
        if h.section_ref:
            meta.append(f"item {h.section_ref}")
        meta_str = " — ".join(meta) if meta else "(no metadata)"

        text = (h.section_text or "")[:MAX_HIT_CHARS]
        lines.append(f"[{i}] {meta_str}\n{text}")
    return "\n\n".join(lines)


def _format_facts(facts_result: StructuredResult | None, start_index: int = 1) -> str:
    """Render a structured result as numbered FACTS for the prompt.

    Each fact is numbered like a normal source so the LLM can cite them
    interchangeably ("£72,000 grant in [3]"). The aggregate scalar, when
    present, appears as a synthesised summary line above the rows."""
    if not facts_result or (not facts_result.rows and facts_result.scalar is None):
        return ""

    lines: list[str] = []
    if facts_result.scalar is not None:
        if facts_result.aggregate == "count":
            lines.append(
                f"AGGREGATE: count of matching {facts_result.table} = "
                f"{int(facts_result.scalar)}"
            )
        elif facts_result.aggregate == "sum":
            lines.append(
                f"AGGREGATE: total of matching {facts_result.table} = "
                f"£{float(facts_result.scalar):,.2f}"
            )

    for i, fact in enumerate(facts_result.rows, start=start_index):
        bits = [fact.summary]
        if fact.section_ref:
            bits.append(f"(item {fact.section_ref})")
        lines.append(f"[{i}] " + " ".join(bits))
    return "\n".join(lines)


def build_answer_prompt(
    question: str,
    hits: list[SearchHit],
    facts_result: StructuredResult | None = None,
) -> str:
    """Build the LLM prompt with two complementary context blocks:

      - FACTS: deterministic rows pulled from the intelligence tables
               (amounts, decisions, actions, …) — already filtered by the
               router's plan. If a fact answers the question directly, the
               LLM should quote the figure verbatim.
      - SOURCES: passages from the semantic retriever, for narrative
               context and reasoning.

    Both blocks use the same numbering scheme so the LLM can cite either
    via [N]. The FACTS block, when present, comes first so the LLM
    anchors on the deterministic evidence."""
    facts_block = _format_facts(facts_result, start_index=1)
    facts_count = len(facts_result.rows) if facts_result else 0
    sources_start = facts_count + 1
    sources_lines: list[str] = []
    for i, h in enumerate(hits, start=sources_start):
        meta = []
        if h.council_name:
            meta.append(h.council_name)
        if h.document_title:
            meta.append(h.document_title)
        if h.document_date:
            meta.append(f"{h.document_date.day} {h.document_date.strftime('%B %Y')}")
        if h.section_ref:
            meta.append(f"item {h.section_ref}")
        meta_str = " — ".join(meta) if meta else "(no metadata)"
        text = (h.section_text or "")[:MAX_HIT_CHARS]
        sources_lines.append(f"[{i}] {meta_str}\n{text}")
    sources_block = "\n\n".join(sources_lines)

    blocks: list[str] = []
    if facts_block:
        blocks.append("FACTS (from structured intelligence tables — quote figures verbatim when used):\n" + facts_block)
    if sources_block:
        blocks.append("SOURCES (passages from council documents — use for narrative context):\n" + sources_block)
    context = "\n\n".join(blocks) or "(no context available)"

    return f"""You are an assistant answering questions about UK local council documents.

You must base your answer ONLY on the numbered FACTS and SOURCES provided
below. If they do not contain enough information to answer reliably, set
"refused": true and explain briefly in "refusal_reason". Do not invent
facts, dates, names, amounts, or references that aren't in the inputs.

For aggregate questions ("how many", "total", "list"), prefer the
AGGREGATE line in FACTS over counting items yourself. Quote figures and
dates verbatim from the FACTS rows when they answer the question.

When you do answer, cite the inputs you used by their numbers (e.g. [1], [3])
and populate the citations array with those numbers.

Use British English. Be concise — 1–3 sentences for simple factual questions,
slightly longer for complex ones. Quote specific minute references (e.g. TC104b)
or planning application numbers verbatim if relevant.

QUESTION: {question}

{context}

Return JSON with: answer, citations (list of source numbers), confidence (0.0–1.0),
refused (true if you cannot answer reliably), refusal_reason (only if refused)."""


def _call_gemini_for_answer(prompt: str, model: str = GEMINI_LLM_MODEL) -> dict:
    from google.genai import types
    client = _get_gemini_client()
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ANSWER_SCHEMA,
        temperature=0.1,
    )
    response = call_with_retry(
        lambda: client.models.generate_content(model=model, contents=prompt, config=config)
    )
    if not response.text:
        raise RuntimeError("Gemini returned empty response")
    return json.loads(response.text)


def _enriched_citations(
    cited_indices: list[int],
    hits: list[SearchHit],
    facts_result: StructuredResult | None,
) -> list[CitationInfo]:
    """Resolve [N] citation numbers back to source rows.

    Numbering convention (kept in sync with build_answer_prompt):
      [1..len(facts.rows)]                  → structured facts
      [len(facts.rows)+1 ..]                → semantic hits
    """
    citations: list[CitationInfo] = []
    seen_sections: set[int] = set()
    facts_count = len(facts_result.rows) if facts_result else 0

    for idx in cited_indices:
        if facts_result and 1 <= idx <= facts_count:
            fact = facts_result.rows[idx - 1]
            key = fact.section_id if fact.section_id is not None else -fact.document_id if fact.document_id else None
            if key in seen_sections:
                continue
            seen_sections.add(key)
            citations.append(CitationInfo(
                section_id=fact.section_id or 0,
                document_id=fact.document_id or 0,
                council_name=fact.council_name,
                document_title=fact.document_title,
                section_ref=fact.section_ref,
                snippet=fact.summary[:200],
                rerank_score=None,
            ))
            continue

        # Semantic-hit indices are offset by the number of facts shown first.
        hit_idx = idx - facts_count - 1
        if not (0 <= hit_idx < len(hits)):
            continue
        h = hits[hit_idx]
        if h.section_id in seen_sections:
            continue
        seen_sections.add(h.section_id)
        snippet = (h.section_text or "").strip().replace("\n", " ")[:200]
        citations.append(CitationInfo(
            section_id=h.section_id,
            document_id=h.document_id,
            council_name=h.council_name,
            document_title=h.document_title,
            section_ref=h.section_ref,
            snippet=snippet,
            rerank_score=h.rerank_score,
        ))
    return citations


def _refusal(reason: str, hits_considered: int = 0) -> AnswerResult:
    return AnswerResult(
        answer=(
            "I couldn't find a reliable answer to that in the available council "
            "documents. " + reason
        ).strip(),
        refused=True,
        refusal_reason=reason,
        confidence=0.0,
        hits_considered=hits_considered,
    )


def _resolve_council_id(council_code: str | None) -> int | None:
    """Look up a council_id once so structured + semantic see the same scope."""
    if not council_code:
        return None
    from database.connection import get_db
    from database.models import Council
    with get_db() as db:
        c = db.query(Council).filter_by(council_code=council_code).one_or_none()
        return c.council_id if c else None


def _maybe_run_structured(
    plan: RouterPlan, council_id: int | None,
) -> StructuredResult | None:
    """Execute the router's structured plan when one was emitted.

    The router will now produce a plan even for reasoning-intent
    questions when there's a clear topical anchor (e.g. "Traffic Working
    Group", "the Market House project") — those facts ride along as
    supporting evidence for the narrative answer. Return None only when
    there's nothing to execute or the SQL fails."""
    if plan.structured_query is None:
        return None
    try:
        return run_structured_query(plan.structured_query, council_id=council_id)
    except Exception as exc:
        logger.warning("Structured query failed (%s) — falling back to semantic only", exc)
        return None


def answer_question(
    question: str,
    council_code: str | None = None,
    document_type: str | None = None,
    rerank: bool = True,
    top_k: int = MAX_CONTEXT_HITS,
) -> AnswerResult:
    """
    End-to-end Q&A: route → (structured + semantic) → Gemini answer with citations.

    The router picks one of four intents:
      - reasoning      : run semantic retrieval only (the original path).
      - factual_lookup : run structured SQL + a small semantic top-up for context.
      - aggregate      : run structured COUNT/SUM and pass the scalar to the LLM.
      - hybrid         : run both structured and semantic, merge both into prompt.

    Refusal cases:
      1. No structured facts AND no semantic hits.
      2. Semantic-only and no hit passes the rerank relevance threshold.
      3. Gemini self-refuses.
      4. Gemini confidence below MIN_LLM_CONFIDENCE.
    """
    question = (question or "").strip()
    if not question:
        return _refusal("Empty question.", 0)

    council_id = _resolve_council_id(council_code)

    # Run router and semantic search in parallel — both are I/O-bound Gemini
    # calls and neither depends on the other's result at this stage.
    from concurrent.futures import ThreadPoolExecutor
    plan = None
    prefetch_hits: list[SearchHit] = []

    def _run_router():
        return route_question(question)

    def _run_semantic():
        try:
            return hybrid_search(
                question,
                council_code=council_code,
                document_type=document_type,
                rerank=rerank,
                final_top_k=top_k,
            )
        except Exception as exc:
            logger.warning("hybrid_search failed (%s)", exc)
            return []

    with ThreadPoolExecutor(max_workers=2) as pool:
        router_future = pool.submit(_run_router)
        semantic_future = pool.submit(_run_semantic)
        plan = router_future.result()
        prefetch_hits = semantic_future.result()

    facts_result = _maybe_run_structured(plan, council_id)

    # Discard prefetched hits if the router says aggregate-only with facts.
    semantic_needed = (
        plan.intent != INTENT_AGGREGATE
        or facts_result is None
        or not facts_result.rows
    )

    hits: list[SearchHit] = prefetch_hits if semantic_needed else []

    have_facts = facts_result is not None and (facts_result.rows or facts_result.scalar is not None)
    if not have_facts and not hits:
        return _refusal("No matching documents or facts were found.", 0)

    # For recency queries ("last X", "most recent", "latest"), sort hits by
    # document_date descending so the LLM sees the newest documents first.
    # This prevents a well-worded older document from outranking a newer one
    # via the reranker alone (which has no concept of recency).
    if hits and _is_recency_query(question):
        hits = sorted(hits, key=lambda h: h.document_date or date.min, reverse=True)

    # Reranker noise-floor check only when we're relying purely on semantic
    # — facts are deterministic and override the threshold.
    if (not have_facts and rerank and hits and all(
            h.rerank_score is None or h.rerank_score < RERANK_RELEVANCE_THRESHOLD
            for h in hits
    )):
        return _refusal(
            "The closest matching sections were not relevant enough to be trusted.",
            len(hits),
        )

    try:
        prompt = build_answer_prompt(question, hits, facts_result)
        result = _call_gemini_for_answer(prompt)
    except Exception as exc:
        logger.warning("Gemini answer call failed: %s", exc)
        return AnswerResult(
            answer="The AI service is currently unavailable. Please try again later.",
            refused=True,
            refusal_reason=f"llm_error: {exc}",
            hits_considered=len(hits),
            intent=plan.intent,
            rationale=plan.rationale,
        )

    if result.get("refused"):
        return AnswerResult(
            answer=result.get("answer") or "Unable to answer reliably.",
            refused=True,
            refusal_reason=result.get("refusal_reason") or "LLM declined to answer.",
            confidence=float(result.get("confidence") or 0.0),
            hits_considered=len(hits),
            intent=plan.intent,
            rationale=plan.rationale,
            structured_scalar=facts_result.scalar if facts_result else None,
            structured_rows=len(facts_result.rows) if facts_result else 0,
        )

    confidence = float(result.get("confidence") or 0.0)
    if confidence < MIN_LLM_CONFIDENCE:
        return _refusal(
            f"Best answer had low confidence ({confidence:.2f}).", len(hits),
        )

    citations = _enriched_citations(result.get("citations") or [], hits, facts_result)
    return AnswerResult(
        answer=result.get("answer", "").strip(),
        citations=citations,
        confidence=confidence,
        refused=False,
        refusal_reason=None,
        hits_considered=len(hits),
        intent=plan.intent,
        rationale=plan.rationale,
        structured_scalar=facts_result.scalar if facts_result else None,
        structured_rows=len(facts_result.rows) if facts_result else 0,
    )
