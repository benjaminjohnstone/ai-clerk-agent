"""Tests for the text quality gate + the embedding metadata builder."""
from __future__ import annotations

from processor.extractor import text_quality_score, TEXT_QUALITY_THRESHOLD
from retrieval.embeddings import build_embed_input


# --- text quality score ---

def test_quality_score_clean_prose():
    text = (
        "RESOLVED to approve the budget for 2026-27. The Clerk will write to "
        "Citizens Advice confirming the grant of £150. The motion was carried "
        "unanimously by the eleven councillors present."
    )
    score = text_quality_score(text)
    assert score >= 0.7, f"clean prose should score high, got {score}"


def test_quality_score_garbled_ocr():
    # The kind of shrapnel a skewed OCR run produces
    text = "}{> .,-+/ () !!??  ;: == //// \\\\ "
    score = text_quality_score(text)
    assert score < 0.3, f"garbled punctuation should score low, got {score}"


def test_quality_score_empty():
    assert text_quality_score("") == 0.0
    assert text_quality_score("   \n\t ") == 0.0


def test_quality_threshold_separates_clean_from_garbled():
    clean = "The council met on Thursday and approved the agenda."
    garbled = "1A 2B 3C 4D 5E " * 5
    assert text_quality_score(clean) >= TEXT_QUALITY_THRESHOLD
    assert text_quality_score(garbled) < TEXT_QUALITY_THRESHOLD


# --- build_embed_input ---

def test_embed_input_prepends_metadata_block():
    out = build_embed_input(
        "RESOLVED to approve grant",
        document_title="Approved Minutes 16 March 2026",
        council_name="Millbrook Town Council",
        document_type="minutes",
        section_ref="TC104b",
    )
    assert "Council: Millbrook Town Council" in out
    assert "Document: Approved Minutes 16 March 2026" in out
    assert "Type: minutes" in out
    assert "Section ref: TC104b" in out
    assert out.endswith("RESOLVED to approve grant")


def test_embed_input_skips_missing_fields():
    out = build_embed_input(
        "section text",
        document_title="Minutes",
        # council_name/type/refs all None
    )
    assert "Document: Minutes" in out
    assert "Council:" not in out
    assert "Type:" not in out


def test_embed_input_no_metadata_passes_text_through():
    """If there's no metadata at all, return the section text unchanged
    rather than prepending an empty separator block."""
    assert build_embed_input("just the text") == "just the text"
