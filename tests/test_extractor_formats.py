"""Tests for Stage-3 non-PDF extraction: docx, xlsx, and unsupported formats.

Image OCR isn't unit-tested here (it needs a Tesseract binary + a real
image); it's exercised in integration on the server.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from processor.extractor import extract_text


def test_extract_docx(tmp_path: Path):
    from docx import Document
    doc = Document()
    doc.add_paragraph("Ashby Parish Council — Minutes")
    doc.add_paragraph("RESOLVED to approve the budget for 2026-27.")
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Item"
    table.rows[0].cells[1].text = "Amount"
    table.rows[1].cells[0].text = "Grant to Citizens Advice"
    table.rows[1].cells[1].text = "£150"
    path = tmp_path / "Minutes-March-2026.docx"
    doc.save(path)

    result = extract_text(str(path))
    assert result["extraction_status"] == "complete"
    assert result["extraction_method"] == "docx"
    assert "RESOLVED to approve the budget" in result["raw_text"]
    assert "Grant to Citizens Advice" in result["raw_text"]
    assert "£150" in result["raw_text"]


def test_extract_xlsx(tmp_path: Path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Payments"
    ws.append(["Payee", "Amount", "Date"])
    ws.append(["Citizens Advice", 150, "2026-03-15"])
    ws.append(["Grounds Maintenance Ltd", 1200, "2026-03-20"])
    path = tmp_path / "Payments-List-March.xlsx"
    wb.save(path)

    result = extract_text(str(path))
    assert result["extraction_status"] == "complete"
    assert result["extraction_method"] == "xlsx"
    assert "Payments" in result["raw_text"]
    assert "Citizens Advice" in result["raw_text"]
    assert "Grounds Maintenance Ltd" in result["raw_text"]
    assert "1200" in result["raw_text"]


def test_unsupported_open_document_format(tmp_path: Path):
    # OpenDocument formats remain unsupported (no extractor registered).
    path = tmp_path / "minutes.odt"
    path.write_bytes(b"PK\x03\x04fake-odt-zip")
    result = extract_text(str(path))
    assert result["extraction_status"] == "unsupported"
    assert result["extraction_method"] is None
    assert "unsupported_format" in result["error"]


def test_legacy_doc_routes_through_libreoffice(tmp_path: Path):
    """.doc is handled by the LibreOffice converter. When LibreOffice isn't
    installed locally the extraction is recorded as `failed` with a clear
    error (not `unsupported`) — this is the prod-deployable path; CI
    environments without LibreOffice will see the failure mode."""
    import shutil
    path = tmp_path / "old-minutes.doc"
    path.write_bytes(b"\xd0\xcf\x11\xe0fake-ole-header")
    result = extract_text(str(path))
    if shutil.which("soffice") or shutil.which("libreoffice"):
        # If LO is available it'll still fail on this junk binary, but the
        # error should mention libreoffice, not "unsupported_format".
        assert result["extraction_status"] == "failed"
        assert "doc_via_libreoffice" in (result.get("error") or "")
    else:
        assert result["extraction_status"] == "failed"
        assert "libreoffice" in (result.get("error") or "").lower()


def test_missing_file():
    result = extract_text("/no/such/file.docx")
    assert result["extraction_status"] == "failed"
    assert "file_not_found" in result["error"]
