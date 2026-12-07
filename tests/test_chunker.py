"""Unit tests for the chunker (pure functions — no DB)."""
from __future__ import annotations

from processor.chunker import (
    Chunk,
    chunk_by_chars,
    chunk_document_text,
    find_heading_boundaries,
    find_section_boundaries,
)


MINUTES_FIXTURE = """\
MINUTES OF MILLBROOK TOWN COUNCIL MEETING
held on Monday 16th March 2026 at 7.00pm

Present: Alex Morgan (Chair), Sam Patel

TC131 Apologies for absence
Taylor Reed had sent apologies.

TC132 Declarations of personal or pecuniary interests
None received.

TC133 To approve the minutes of the Town Council Meeting
RESOLVED: it was proposed and unanimously agreed.

TC134 Community Safety and Security update
No crime report had been received.

TC135 To receive reports, updates and correspondence
a) Jordan Lee and Chris Evans (County Councillors)
Jordan Lee reported on local issues.
"""

POLICY_FIXTURE = """\
Safeguarding Policy

1. Purpose
This policy sets out the council's commitment to safeguarding children
and adults at risk who come into contact with the council.

2. Scope
This policy applies to all councillors, staff, contractors and
volunteers.

3. Definitions
Safeguarding is the action taken to promote the welfare of all and
protect those at risk of harm.

4. Responsibilities
The council has a duty of care to all individuals it engages with.
""" * 5  # repeat to make it long enough to trigger multiple char chunks


def test_find_section_boundaries_finds_tc_codes():
    boundaries = find_section_boundaries(MINUTES_FIXTURE)
    refs = [b[1] for b in boundaries]
    assert refs == ["TC131", "TC132", "TC133", "TC134", "TC135"]


def test_find_section_boundaries_handles_dotted_subsections():
    text = "4.2.1 First sub\nbody\n\n4.2.2 Second sub\nmore body"
    boundaries = find_section_boundaries(text)
    refs = [b[1] for b in boundaries]
    assert refs == ["4.2.1", "4.2.2"]


def test_find_section_boundaries_handles_item_style():
    text = "Item 7 Planning Application\nbody\n\nItem 8 Highways\nmore"
    boundaries = find_section_boundaries(text)
    refs = [b[1] for b in boundaries]
    assert refs == ["Item 7", "Item 8"]


def test_chunk_document_text_minutes_uses_structural():
    chunks = chunk_document_text(MINUTES_FIXTURE, document_type="minutes")
    assert len(chunks) == 5
    assert chunks[0].section_ref == "TC131"
    assert chunks[0].section_type == "minute_item"
    assert "Apologies" in chunks[0].section_title
    assert all(c.section_text for c in chunks)


def test_chunk_document_text_minutes_preserves_order():
    chunks = chunk_document_text(MINUTES_FIXTURE, document_type="minutes")
    refs = [c.section_ref for c in chunks]
    orders = [c.section_order for c in chunks]
    assert refs == ["TC131", "TC132", "TC133", "TC134", "TC135"]
    assert orders == [0, 1, 2, 3, 4]


def test_chunk_document_text_policy_uses_heading_chunker():
    """Policies with detectable numbered headings now use heading-aware
    chunking — each numbered section becomes its own chunk and gets the
    heading as its section_title."""
    chunks = chunk_document_text(POLICY_FIXTURE, document_type="policy")
    assert len(chunks) >= 2
    assert all(c.section_type == "report_section" for c in chunks)
    titles = [c.section_title for c in chunks if c.section_title]
    # First 4 numbered sections from the fixture
    assert any(t.startswith("1. Purpose") for t in titles)
    assert any(t.startswith("2. Scope") for t in titles)


def test_chunk_document_text_policy_no_headings_falls_back():
    """When there aren't enough heading candidates, the policy chunker
    falls back to sliding-window character chunking."""
    text = "Just a long blob of body text with no headings at all. " * 200
    chunks = chunk_document_text(text, document_type="policy")
    assert len(chunks) >= 1
    assert all(c.section_type == "body_text" for c in chunks)


def test_chunk_document_text_short_doc_returns_one_chunk():
    chunks = chunk_document_text("A short policy document.", document_type="policy")
    assert len(chunks) == 1
    assert chunks[0].section_text == "A short policy document."


def test_chunk_document_text_empty_returns_empty():
    assert chunk_document_text("", document_type="minutes") == []
    assert chunk_document_text("   \n  ", document_type="minutes") == []


def test_chunk_by_chars_respects_max_size():
    text = "Sentence. " * 1000  # 10,000 chars
    chunks = chunk_by_chars(text, max_chars=500, overlap=50)
    # No chunk dramatically larger than max_chars + look-ahead window
    assert all(len(c.section_text) <= 750 for c in chunks)
    # Chunks cover the text (allowing for overlap)
    total_chars = sum(len(c.section_text) for c in chunks)
    assert total_chars >= len(text.strip())


def test_chunk_by_chars_creates_overlap():
    text = ". ".join(f"Sentence {i}" for i in range(200))
    chunks = chunk_by_chars(text, max_chars=400, overlap=80)
    assert len(chunks) >= 2
    # Adjacent chunks should share some content (overlap)
    if len(chunks) >= 2:
        end_of_first = chunks[0].section_text[-50:]
        start_of_second = chunks[1].section_text[:200]
        # At least some words from the end of chunk 1 should appear in chunk 2
        overlap_words = set(end_of_first.split()) & set(start_of_second.split())
        assert len(overlap_words) >= 1


def test_chunk_token_count_and_hash_set():
    chunks = chunk_document_text(MINUTES_FIXTURE, document_type="minutes")
    for c in chunks:
        assert c.token_count > 0
        assert len(c.text_hash) == 64  # SHA256 hex


def test_chunk_unknown_type_falls_back_to_chars():
    text = "Some random body text. " * 200
    chunks = chunk_document_text(text, document_type="unknown")
    assert len(chunks) >= 1
    assert chunks[0].section_type == "body_text"


def test_chunk_minutes_with_too_few_markers_uses_char_chunker():
    # Only one TC marker — not enough to confirm structural pattern
    text = "Some opening text without markers. " * 100 + " TC100 Something"
    chunks = chunk_document_text(text, document_type="minutes")
    # Fewer than 3 boundaries → falls back to char chunker, no minute_item type
    assert all(c.section_type != "minute_item" for c in chunks)


# --- heading detection ---

def test_find_heading_boundaries_finds_numbered_headings():
    text = (
        "Introductory blurb.\n\n"
        "1. Purpose\n\nThe purpose of this policy is to...\n\n"
        "2. Scope\n\nThis policy applies to everyone.\n\n"
        "3. Definitions\n\nKey terms used in this policy include...\n"
    )
    boundaries = find_heading_boundaries(text)
    titles = [b[1] for b in boundaries]
    assert "1. Purpose" in titles
    assert "2. Scope" in titles
    assert "3. Definitions" in titles


def test_find_heading_boundaries_skips_sentence_lines():
    """Plain sentences (even short ones) shouldn't be treated as headings."""
    text = (
        "This is a sentence.\n\n"
        "Another short sentence here.\n\n"
        "Yet another body line.\n"
    )
    boundaries = find_heading_boundaries(text)
    # All lines end in '.' — should be filtered out
    assert boundaries == []


def test_find_heading_boundaries_finds_allcaps():
    text = (
        "preamble\n\n"
        "PART ONE INTRODUCTION\n\nbody text follows\n\n"
        "PART TWO PROCEDURES\n\nmore body text\n"
    )
    boundaries = find_heading_boundaries(text)
    titles = [b[1] for b in boundaries]
    assert "PART ONE INTRODUCTION" in titles
    assert "PART TWO PROCEDURES" in titles


# --- page-aware chunking ---

def test_chunk_with_pages_populates_page_start_end():
    pages = [
        "Page one content. " * 100,  # ~1800 chars — fits in one chunk window
        "Page two content. " * 100,
        "Page three content. " * 100,
    ]
    chunks = chunk_document_text("ignored when pages given", document_type="unknown", pages=pages)
    assert chunks, "expected at least one chunk"
    assert all(c.page_start is not None for c in chunks)
    assert all(c.page_end is not None for c in chunks)
    # First chunk's start page must be 1
    assert chunks[0].page_start == 1
    # Some chunk must reference page 3
    assert any(c.page_end == 3 or c.page_start == 3 for c in chunks)


def test_chunk_with_pages_minutes_carries_page_info():
    pages = [
        "MINUTES OF MEETING\n\nTC101 Welcome\nbody text for item 101.",
        "TC102 Apologies\nbody text for item 102.\n\nTC103 Declarations\nbody.",
        "TC104 Reports\nbody.\n\nTC105 Close\nbody close.",
    ]
    chunks = chunk_document_text("ignored", document_type="minutes", pages=pages)
    refs = [c.section_ref for c in chunks]
    assert "TC101" in refs
    assert all(c.page_start is not None and c.page_end is not None for c in chunks)
    # TC101 falls on page 1, TC105 on page 3
    tc101 = next(c for c in chunks if c.section_ref == "TC101")
    tc105 = next(c for c in chunks if c.section_ref == "TC105")
    assert tc101.page_start == 1
    assert tc105.page_start == 3


def test_chunk_no_pages_leaves_page_info_none():
    chunks = chunk_document_text(MINUTES_FIXTURE, document_type="minutes")
    # No pages list supplied → page_start/page_end stay None
    assert all(c.page_start is None and c.page_end is None for c in chunks)
