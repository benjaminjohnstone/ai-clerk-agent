"""
Document builder.

Bridges Files → Documents for the new scraper pipeline. Creates a minimal
Document row for each File that doesn't have one yet, runs PDF text
extraction, and writes a placeholder DocumentSection that the chunker
(Step 9) replaces with properly-bounded chunks.

This is the v2 counterpart of the legacy `process` flow.
"""
from __future__ import annotations

import logging
from pathlib import Path

from database.connection import get_db
from database.models import Document, DocumentSection, File

logger = logging.getLogger(__name__)


def _extract_and_clean(local_path: str) -> tuple[str, int | None, list[str]]:
    """Run extraction + cleaning. Returns (cleaned_full_text, page_count, cleaned_pages).

    cleaned_pages preserves per-page boundaries so the chunker can record
    page_start/page_end on each chunk it produces.
    """
    if not local_path or not Path(local_path).is_file():
        return "", None, []
    from processor.extractor import extract_text
    from processor.cleaner import clean_text
    result = extract_text(local_path)
    raw_pages = result.get("pages") or []
    cleaned_pages = [clean_text(p or "") for p in raw_pages]
    cleaned_full = "\n\n".join(p for p in cleaned_pages if p)
    return cleaned_full, result.get("page_count"), cleaned_pages


def materialise_documents(council_id: int | None = None) -> dict:
    """
    For every File without a Document, create a Document record. Extract and
    clean the file's text, then write a single placeholder DocumentSection
    containing the whole document (chunker replaces this with proper chunks).

    Idempotent — Files with an existing Document are skipped.
    """
    summary = {"considered": 0, "created": 0, "skipped_existing": 0, "no_text": 0}

    with get_db() as db:
        q = db.query(File).filter(
            ~db.query(Document).filter(Document.file_id == File.file_id).exists()
        )
        if council_id is not None:
            q = q.filter(File.council_id == council_id)
        file_ids = [f.file_id for f in q.all()]
        summary["considered"] = len(file_ids)

    for file_id in file_ids:
        # Read file metadata in one transaction, do extraction outside DB,
        # write document + section in a final transaction.
        with get_db() as db:
            f = db.get(File, file_id)
            existing = db.query(Document).filter_by(file_id=file_id).one_or_none()
            if existing:
                summary["skipped_existing"] += 1
                continue
            local_path = f.storage_path
            council = f.council_id
            filename = f.original_filename or "untitled"

        cleaned, page_count, cleaned_pages = _extract_and_clean(local_path)

        with get_db() as db:
            f = db.get(File, file_id)
            title = filename.rsplit(".", 1)[0].replace("-", " ").replace("_", " ").strip() or "Untitled"

            doc = Document(
                file_id=file_id,
                owner_council_id=council,
                document_title=title,
                document_type="unknown",
                document_status="approved",
                language="en",
                page_count=page_count,
            )
            db.add(doc)
            db.flush()

            if page_count and not f.page_count:
                f.page_count = page_count

            if cleaned:
                # Write one placeholder per page so the chunker can recover
                # page_start/page_end for each chunk it produces. For non-PDF
                # formats (docx/xlsx/images) there's only one "page" anyway.
                pages_for_placeholders = (
                    [p for p in cleaned_pages if p] or [cleaned]
                )
                for i, page_text in enumerate(pages_for_placeholders):
                    db.add(DocumentSection(
                        document_id=doc.document_id,
                        section_order=i,
                        page_start=i + 1,
                        page_end=i + 1,
                        section_type="full_document_placeholder",
                        section_text=page_text,
                        token_count=len(page_text.split()),
                    ))
            else:
                summary["no_text"] += 1

            summary["created"] += 1

    return summary
