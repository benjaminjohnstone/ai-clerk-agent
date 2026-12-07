"""
Document section chunker.

Replaces the placeholder full-document sections (one giant chunk holding the
whole cleaned_text) with properly-bounded chunks. Chunking strategy is
chosen per document_type:

  - minutes / agenda: split on detected minute-item references (TC131, M156,
    Item 7, 4.2.1, etc.). Each item becomes its own section with section_ref
    populated for citation in AI answers.

  - report / policy / financial_report / risk_assessment: heading-aware
    chunking — detect short, prominent lines (ALL CAPS, title case, numbered
    "1. Introduction") that are surrounded by blank lines and use them as
    section boundaries. The heading line becomes the chunk's section_title.

  - everything else: sliding-window character chunking with paragraph-aware
    boundaries (target ~1800 chars, ~200 char overlap).

Re-running is idempotent — only documents that still have a placeholder
section are rechunked. Use force=True to rechunk already-split documents.
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field

from database.connection import get_db
from database.models import Document, DocumentSection

logger = logging.getLogger(__name__)


# Section reference patterns — first match wins per line.
# Council minutes use many variations across UK parish/town/district councils.
# These were expanded after a review against real minutes — the original 5
# patterns missed several common conventions (Min 23/24, FC 2024-01-15,
# AP/2024/12, "Agenda Item 7", etc.).
SECTION_REF_PATTERNS = [
    # Millbrook style: TC131, TC104a — 2–4 capital letters + digits + optional letter
    re.compile(r"^([A-Z]{2,4}\d{2,4}[a-z]?)\b"),
    # Numbered subsections: 4.2.1, 12.3
    re.compile(r"^(\d+\.\d+(?:\.\d+)?)\b"),
    # "Item 7", "Item 7a", "Agenda Item 7"
    re.compile(r"^(?:Agenda\s+)?(Item\s+\d+[a-z]?)\b", re.IGNORECASE),
    # "Minute 22", "Minute 22/23", "Min 23", "Min 23/24" — common parish shorthand
    re.compile(r"^(Minutes?\s+\d+(?:/\d+)?|Min\.?\s+\d+(?:/\d+)?)\b", re.IGNORECASE),
    # "Resolution 25/123", "Res 25/123", "Resolution 2026/03/12"
    re.compile(r"^(Res(?:olution)?\.?\s+\d+(?:[/.-]\d+){0,3})\b", re.IGNORECASE),
    # Committee + slash codes: "AP/2024/12", "FC/2024-01-15", "PC/24/03/02"
    # 2–4 letter committee code + at least two slash/dash separated number groups.
    re.compile(r"^([A-Z]{2,4}/\d+(?:[/\-]\d+){1,3})\b"),
    # ISO-style meeting refs: "FC 2024-01-15", "FULL COUNCIL 2024-01-15"
    re.compile(r"^([A-Z]{2,8}(?:\s+[A-Z]+)*\s+\d{4}-\d{2}-\d{2})\b"),
    # Bracketed minute numbers some councils use: "(a) 23/24", "(i) 12.3"
    re.compile(r"^\(([a-z]|\d+|[ivx]+)\)\s+\d"),
    # NOTE: words like RESOLVED/AGREED/ACTION are deliberately NOT a section
    # boundary — they appear INSIDE minute items as decision markers, not as
    # item starts. Treating them as boundaries over-splits each minute into
    # several sub-chunks and breaks downstream retrieval.
]


def _count_tokens(text: str) -> int:
    """Real LLM token count via tiktoken (cl100k_base — GPT-3.5/4 BPE).

    Used as a portable approximation of Gemini's tokeniser; the two are
    within ~10% for English prose, which is fine for context-budget
    sizing. Was previously `len(text.split())`, which under-counts on
    typical Council text by ~30%.
    """
    try:
        import tiktoken
        if not hasattr(_count_tokens, "_enc"):
            _count_tokens._enc = tiktoken.get_encoding("cl100k_base")
        return len(_count_tokens._enc.encode(text or ""))
    except Exception:
        # Fallback if tiktoken isn't installed — still better than nothing.
        return len((text or "").split())


@dataclass
class Chunk:
    section_order: int
    section_text: str
    section_ref: str | None = None
    section_title: str | None = None
    section_type: str = "body_text"
    page_start: int | None = None
    page_end: int | None = None
    token_count: int = field(init=False)
    text_hash: str = field(init=False)

    def __post_init__(self):
        self.token_count = _count_tokens(self.section_text)
        self.text_hash = hashlib.sha256(self.section_text.encode("utf-8")).hexdigest()


def find_section_boundaries(text: str) -> list[tuple[int, str, str]]:
    """
    Find section reference markers across the text.
    Returns list of (offset, ref, line) sorted by offset.
    """
    boundaries: list[tuple[int, str, str]] = []
    seen_offsets: set[int] = set()

    for line_match in re.finditer(r"^[^\n]*", text, re.MULTILINE):
        line = line_match.group(0).strip()
        if not line:
            continue
        for pattern in SECTION_REF_PATTERNS:
            m = pattern.match(line)
            if not m:
                continue
            offset = line_match.start()
            if offset in seen_offsets:
                continue
            seen_offsets.add(offset)
            boundaries.append((offset, m.group(1), line))
            break

    return boundaries


# Heuristic heading detector — works on the cleaned text directly so we don't
# have to re-open the PDF or pay the cost of plumbing font metrics through
# extractor → builder → chunker. Lines that look like a heading:
#   - short (<=80 chars stripped)
#   - surrounded by blank lines (or file edges)
#   - either ALL CAPS, title case, or numbered ("1. Title", "1.2 Title")
#   - not ending in sentence punctuation
# This catches the bulk of UK council policy/report headings; OCR'd or
# unusual layouts will fall back to the sliding-window chunker.
_HEADING_NUMBERED_RE = re.compile(r"^\d+(?:\.\d+){0,2}\.?\s+[A-Z][\w\- ]+")
_HEADING_ALLCAPS_RE = re.compile(r"^[A-Z][A-Z0-9 ,\-:&/()'\"]{2,80}$")
_HEADING_TITLECASE_RE = re.compile(
    r"^([A-Z][a-z]+(?:\s+(?:[A-Z][a-z]+|of|and|the|for|to|in|on|at|by|a|an))*)\s*$"
)


def find_heading_boundaries(text: str) -> list[tuple[int, str, str]]:
    """Detect heading-like lines and return them as (offset, title, line) tuples.

    Same shape as `find_section_boundaries` so downstream code can treat them
    interchangeably. The "ref" slot holds the heading text itself (truncated)
    so it shows up as the chunk's section_title.

    Detection rules:
      - prev line must be blank (or top of doc) — protects against picking
        up mid-paragraph fragments
      - numbered ("1. Purpose") and ALL-CAPS patterns are strong signals;
        we accept them even when body text follows directly (real policies
        rarely have a blank line after the heading)
      - title-case patterns are weaker — require a blank line on both sides
        to avoid false positives on regular sentences
    """
    boundaries: list[tuple[int, str, str]] = []

    lines = text.split("\n")
    offsets: list[int] = []
    cursor = 0
    for line in lines:
        offsets.append(cursor)
        cursor += len(line) + 1  # +1 for the \n we split on

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or len(stripped) > 80:
            continue
        if stripped.endswith((".", "!", "?", ";", ",")):
            continue
        prev_blank = i == 0 or not lines[i - 1].strip()
        next_blank = i == len(lines) - 1 or not lines[i + 1].strip()
        if not prev_blank:
            continue

        is_numbered = bool(_HEADING_NUMBERED_RE.match(stripped))
        is_allcaps = bool(_HEADING_ALLCAPS_RE.match(stripped))
        is_titlecase = bool(_HEADING_TITLECASE_RE.match(stripped))

        if is_numbered or is_allcaps:
            boundaries.append((offsets[i], stripped[:200], stripped))
        elif is_titlecase and next_blank:
            boundaries.append((offsets[i], stripped[:200], stripped))
    return boundaries


def chunk_by_headings(
    text: str,
    boundaries: list[tuple[int, str, str]],
    page_offsets: list[int] | None = None,
) -> list[Chunk]:
    """Split text at heading boundaries — like chunk_by_section_refs but
    tagged as report_section and with the heading as section_title."""
    page_offsets = page_offsets or []
    chunks: list[Chunk] = []
    for i, (offset, title, _line) in enumerate(boundaries):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        body = text[offset:end].strip()
        if not body:
            continue
        chunks.append(Chunk(
            section_order=i,
            section_text=body,
            section_title=title,
            section_type="report_section",
            page_start=_page_for_offset(offset, page_offsets),
            page_end=_page_for_offset(max(end - 1, offset), page_offsets),
        ))
    return chunks


def _page_for_offset(offset: int, page_offsets: list[int]) -> int | None:
    """Return 1-based page number that contains the given char offset.

    page_offsets is a sorted list of cumulative starting char offsets, one
    per page (e.g. [0, 1850, 3402, ...]). Returns None if the offsets list
    is empty (i.e. caller didn't supply page info)."""
    if not page_offsets:
        return None
    # Linear scan is fine — typical councils' PDFs are <50 pages.
    page = 1
    for i, start in enumerate(page_offsets):
        if offset >= start:
            page = i + 1
        else:
            break
    return page


def chunk_by_section_refs(
    text: str,
    boundaries: list[tuple[int, str, str]],
    page_offsets: list[int] | None = None,
) -> list[Chunk]:
    """Split text at boundary offsets, each piece becomes a chunk."""
    page_offsets = page_offsets or []
    chunks: list[Chunk] = []
    for i, (offset, ref, line) in enumerate(boundaries):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        section_text = text[offset:end].strip()
        if not section_text:
            continue

        # Title is whatever follows the ref on the first line
        title_part = line[len(ref):].strip(" :.-").strip()
        title = title_part[:200] if title_part else None

        chunks.append(Chunk(
            section_order=i,
            section_text=section_text,
            section_ref=ref,
            section_title=title,
            section_type="minute_item",
            page_start=_page_for_offset(offset, page_offsets),
            page_end=_page_for_offset(max(end - 1, offset), page_offsets),
        ))
    return chunks


def chunk_by_chars(
    text: str,
    max_chars: int = 1800,
    overlap: int = 200,
    section_type: str = "body_text",
    page_offsets: list[int] | None = None,
) -> list[Chunk]:
    """
    Sliding-window chunker with paragraph-aware boundaries.

    Targets max_chars per chunk, but prefers cutting at paragraph or sentence
    breaks within the last ~30% of the window. overlap characters are repeated
    across consecutive chunks for retrieval continuity.
    """
    # NB: we must NOT .strip() before chunking when page_offsets are supplied
    # — stripping shifts every offset and breaks the page lookup. Strip
    # individual chunk text instead.
    if not text or not text.strip():
        return []
    page_offsets = page_offsets or []

    chunks: list[Chunk] = []
    pos = 0
    order = 0

    while pos < len(text):
        end = min(pos + max_chars, len(text))
        if end < len(text):
            window = text[pos:end + 200]
            # Prefer paragraph break, then sentence break, in the last 30% of the window
            search_start = int(max_chars * 0.7)
            para_break = window.rfind("\n\n", search_start)
            sent_break = window.rfind(". ", search_start)
            best = max(para_break, sent_break)
            if best > search_start:
                end = pos + best + 1

        section_text = text[pos:end].strip()
        if section_text:
            chunks.append(Chunk(
                section_order=order,
                section_text=section_text,
                section_type=section_type,
                page_start=_page_for_offset(pos, page_offsets),
                page_end=_page_for_offset(max(end - 1, pos), page_offsets),
            ))
            order += 1

        if end >= len(text):
            break
        pos = max(end - overlap, pos + 1)

    return chunks


def _build_text_and_offsets(pages: list[str]) -> tuple[str, list[int]]:
    """Concatenate pages with a separator. Return (joined_text, page_offsets).

    The separator must match what the rest of the pipeline uses to round-trip
    text. We use the same "\\n\\n" as the placeholder writer + extractor.
    """
    sep = "\n\n"
    offsets: list[int] = []
    cursor = 0
    parts: list[str] = []
    for i, page in enumerate(pages):
        offsets.append(cursor)
        parts.append(page or "")
        cursor += len(page or "")
        if i < len(pages) - 1:
            cursor += len(sep)
    return sep.join(parts), offsets


def chunk_document_text(
    text: str,
    document_type: str = "unknown",
    pages: list[str] | None = None,
) -> list[Chunk]:
    """
    Pure-function entry point. Chooses chunking strategy based on document_type
    and content structure. Returns a list of Chunk dataclasses.

    If `pages` is supplied, it replaces `text` (we rebuild the joined text
    from pages so the page-offset map stays consistent) and chunks get their
    page_start/page_end populated.
    """
    page_offsets: list[int] = []
    if pages:
        text, page_offsets = _build_text_and_offsets(pages)
    if not text or not text.strip():
        return []

    # Minutes and agendas benefit most from minute-ref structural chunking
    if document_type in ("minutes", "agenda"):
        boundaries = find_section_boundaries(text)
        # Only use structural chunking if we found enough markers — a single
        # match could be a false positive in body text.
        if len(boundaries) >= 3:
            logger.debug("Using structural chunking (%d boundaries detected)", len(boundaries))
            return chunk_by_section_refs(text, boundaries, page_offsets=page_offsets)

    # Reports/policies use heading-aware chunking when enough headings exist
    _HEADING_TYPES = {"report", "policy", "financial_report", "risk_assessment", "standing_orders"}
    if document_type in _HEADING_TYPES:
        headings = find_heading_boundaries(text)
        if len(headings) >= 3:
            logger.debug("Using heading-aware chunking (%d headings detected)", len(headings))
            return chunk_by_headings(text, headings, page_offsets=page_offsets)

    # Fallback: paragraph-aware character chunking
    section_type = "report_section" if document_type == "report" else "body_text"
    return chunk_by_chars(text, section_type=section_type, page_offsets=page_offsets)


def chunk_document(document_id: int, force: bool = False) -> dict:
    """
    Re-chunk a single document. Replaces existing sections with proper chunks.

    By default, only operates on documents whose only section is the placeholder
    from Step 2. Use force=True to rechunk already-split documents.
    """
    with get_db() as db:
        doc = db.get(Document, document_id)
        if not doc:
            raise ValueError(f"Document id={document_id} not found")

        sections = (
            db.query(DocumentSection)
            .filter_by(document_id=document_id)
            .order_by(DocumentSection.section_order)
            .all()
        )

        # Skip if already properly chunked, unless force is set.
        # All-placeholder layout = ingested but not yet chunked (one placeholder
        # per page since the page-tracking refactor; one big placeholder before).
        only_placeholders = bool(sections) and all(
            s.section_type == "full_document_placeholder" for s in sections
        )
        if not only_placeholders and not force:
            return {"document_id": document_id, "status": "skipped_already_chunked", "section_count": len(sections)}

        if not sections:
            return {"document_id": document_id, "status": "skipped_no_text", "section_count": 0}

        # Reconstruct the per-page text list from the placeholder sections so
        # the chunker can populate page_start/page_end on its output. Each
        # placeholder corresponds to one source page (or to the whole document
        # for non-paginated formats / pre-refactor rows).
        pages = [s.section_text or "" for s in sections]
        full_text = "\n\n".join(pages)

        doc_type = doc.document_type or "unknown"
        chunks = chunk_document_text(full_text, document_type=doc_type, pages=pages)
        if not chunks:
            return {"document_id": document_id, "status": "skipped_empty_chunks", "section_count": 0}

        # Delete old sections and write the new ones. Embeddings reference
        # sections by FK — drop them first so the section delete doesn't
        # trip a ForeignKeyViolation. The embeddings would be stale anyway
        # (they represent the old chunk boundaries); backfill-embeddings
        # regenerates them. SectionIntelligence rows are cleaned up too for
        # the same reason — they belong to specific old chunks.
        from database.models import EmbeddingsIndex, SectionIntelligence
        section_ids = [s.section_id for s in sections]
        if section_ids:
            db.query(EmbeddingsIndex).filter(
                EmbeddingsIndex.section_id.in_(section_ids)
            ).delete(synchronize_session=False)
            db.query(SectionIntelligence).filter(
                SectionIntelligence.section_id.in_(section_ids)
            ).delete(synchronize_session=False)
            db.flush()
        for s in sections:
            db.delete(s)
        db.flush()

        for c in chunks:
            db.add(DocumentSection(
                document_id=document_id,
                section_order=c.section_order,
                section_ref=c.section_ref,
                section_title=c.section_title,
                section_type=c.section_type,
                section_text=c.section_text,
                token_count=c.token_count,
                text_hash=c.text_hash,
                page_start=c.page_start,
                page_end=c.page_end,
            ))

        return {
            "document_id": document_id,
            "status": "chunked",
            "section_count": len(chunks),
            "strategy": "structural" if chunks[0].section_type == "minute_item" else "char_window",
        }


def chunk_all_documents(
    council_code: str | None = None,
    document_type: str | None = None,
    force: bool = False,
) -> dict:
    """Chunk every eligible document; can scope by council and/or document_type."""
    summary = {
        "considered": 0,
        "chunked": 0,
        "skipped_already_chunked": 0,
        "skipped_no_text": 0,
        "skipped_empty_chunks": 0,
        "total_sections_created": 0,
        "by_strategy": {},
    }

    with get_db() as db:
        q = db.query(Document.document_id)
        if council_code:
            from database.models import Council
            council = db.query(Council).filter_by(council_code=council_code).one_or_none()
            if not council:
                raise ValueError(f"No council with code={council_code}")
            q = q.filter(Document.owner_council_id == council.council_id)
        if document_type:
            q = q.filter(Document.document_type == document_type)
        document_ids = [r[0] for r in q.all()]

    summary["considered"] = len(document_ids)

    for doc_id in document_ids:
        try:
            res = chunk_document(doc_id, force=force)
        except Exception as exc:
            logger.exception("chunk_document(%s) failed", doc_id)
            continue
        status = res["status"]
        summary[status] = summary.get(status, 0) + 1
        if status == "chunked":
            summary["total_sections_created"] += res["section_count"]
            strategy = res.get("strategy", "?")
            summary["by_strategy"][strategy] = summary["by_strategy"].get(strategy, 0) + 1

    return summary
