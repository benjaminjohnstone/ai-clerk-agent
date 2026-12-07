from __future__ import annotations

import logging
import re
from pathlib import Path

import fitz  # PyMuPDF

from config import OCR_TEXT_THRESHOLD

logger = logging.getLogger(__name__)


# A "word" for quality scoring: 2+ ASCII letters, optionally with apostrophe.
# OCR garbage tends to be punctuation-heavy strings of 1-2 chars; this
# heuristic distinguishes "RESOLVED to approve" (3 words) from "}{> .,-+/"
# (zero words) without needing a dictionary.
_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z']{1,}\b")


def text_quality_score(text: str) -> float:
    """Heuristic 0.0–1.0 quality score for extracted text.

    A clean prose paragraph hits ~0.7+. Garbled OCR (random punctuation,
    1-2 char shrapnel from a skewed scan) hits <0.3. Used as a gate: text
    below the quality threshold raises a data_quality_flag and is excluded
    from embedding so a single bad scan doesn't poison retrieval.

    Score = ratio of "word-like character bytes" to total non-whitespace
    bytes. Real prose has dense alphabetic runs; garbage doesn't.
    """
    if not text:
        return 0.0
    non_ws = re.sub(r"\s+", "", text)
    if not non_ws:
        return 0.0
    word_chars = sum(len(m.group(0)) for m in _WORD_RE.finditer(text))
    return round(word_chars / len(non_ws), 3)


# Below this score we treat the extraction as garbled — kept on disk, marked
# as low-quality, NOT fed to the embedding/intelligence pipeline.
TEXT_QUALITY_THRESHOLD = 0.55


# Tesseract config tuned for council minutes — single uniform block layout
# (--psm 6) gives noticeably cleaner output than the default page-segmentation
# auto-mode on already-clean scans, and the English language model avoids the
# osd/eng/fra confusion that produces phantom accents.
_TESSERACT_LANG = "eng"
_TESSERACT_CONFIG = "--psm 6"

# pdf2image rasterisation DPI. 300 is the Tesseract-recommended floor for
# reliable OCR on body text; 200 (the previous setting) produced more
# letter-fragmentation on small-font council minutes.
_OCR_RENDER_DPI = 300


def _preprocess_for_ocr(img):
    """Grayscale + autocontrast — small but consistent OCR accuracy gain on
    scanned council PDFs, where the source is often a photocopy of a fax."""
    try:
        from PIL import ImageOps
        return ImageOps.autocontrast(img.convert("L"))
    except Exception:
        return img


def _native_extract_pages(file_path: str) -> list[str]:
    """Extract text per page using PyMuPDF. Returns a list of page strings."""
    pages: list[str] = []
    with fitz.open(file_path) as doc:
        for page in doc:
            pages.append(page.get_text("text"))
    return pages


def _ocr_extract_pages(file_path: str) -> list[str]:
    """OCR fallback using pdf2image + pytesseract. Returns a list of page strings."""
    from pdf2image import convert_from_path
    import pytesseract

    images = convert_from_path(file_path, dpi=_OCR_RENDER_DPI)
    pages: list[str] = []
    for img in images:
        prepped = _preprocess_for_ocr(img)
        pages.append(pytesseract.image_to_string(
            prepped, lang=_TESSERACT_LANG, config=_TESSERACT_CONFIG,
        ))
    return pages


def _native_extract(file_path: str) -> tuple[str, int]:
    """Backwards-compat shim — joins pages into one string. Prefer
    `_native_extract_pages` when callers need page boundaries."""
    pages = _native_extract_pages(file_path)
    return "\n\n".join(pages), len(pages)


def _ocr_extract(file_path: str) -> tuple[str, int]:
    """Backwards-compat shim — joins pages into one string."""
    pages = _ocr_extract_pages(file_path)
    return "\n\n".join(pages), len(pages)


# --- Stage 3: non-PDF document formats ---

def _extract_docx(file_path: str) -> tuple[str, int]:
    """Extract text from a .docx via python-docx — paragraphs + table cells."""
    from docx import Document as _Docx
    doc = _Docx(file_path)
    parts = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
    for table in doc.tables:
        for r in table.rows:
            cells = [c.text.strip() for c in r.cells if c.text and c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    # page_count is unknown for docx (it's reflowable); report 1 as a placeholder.
    return "\n".join(parts), 1


def _extract_xlsx(file_path: str) -> tuple[str, int]:
    """Extract text from a .xlsx via openpyxl — every non-empty cell, sheet by sheet."""
    import openpyxl
    wb = openpyxl.load_workbook(file_path, data_only=True, read_only=True)
    sheet_count = len(wb.sheetnames)  # capture before close — invalid afterwards
    parts = []
    try:
        for ws in wb.worksheets:
            parts.append(f"# Sheet: {ws.title}")
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) for c in row if c is not None and str(c).strip()]
                if cells:
                    parts.append(" | ".join(cells))
    finally:
        wb.close()
    return "\n".join(parts), sheet_count


def _extract_image_ocr(file_path: str) -> tuple[str, int]:
    """OCR a standalone image file (scanned minutes etc.) via pytesseract."""
    import pytesseract
    from PIL import Image
    with Image.open(file_path) as img:
        prepped = _preprocess_for_ocr(img)
        return pytesseract.image_to_string(
            prepped, lang=_TESSERACT_LANG, config=_TESSERACT_CONFIG,
        ), 1


def _libreoffice_convert(file_path: str, target_ext: str) -> Path:
    """Convert a legacy Office binary to its OOXML cousin via headless LO.

    Returns the path to the converted file inside a freshly created temp dir.
    Raises RuntimeError if conversion fails or the binary isn't on PATH —
    callers translate this into an "unsupported" extraction result so the
    pipeline keeps moving.
    """
    import shutil
    import subprocess
    import tempfile

    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        raise RuntimeError("libreoffice/soffice not found on PATH")

    out_dir = Path(tempfile.mkdtemp(prefix="clerk_lo_"))
    try:
        proc = subprocess.run(
            [soffice, "--headless", "--convert-to", target_ext,
             "--outdir", str(out_dir), file_path],
            capture_output=True, text=True, timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"libreoffice timed out after 120s: {exc}") from exc

    if proc.returncode != 0:
        raise RuntimeError(
            f"libreoffice exit={proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
        )

    converted = out_dir / f"{Path(file_path).stem}.{target_ext}"
    if not converted.exists():
        raise RuntimeError(f"libreoffice produced no output at {converted}")
    return converted


def _extract_doc_via_lo(file_path: str) -> tuple[str, int]:
    """.doc → libreoffice → .docx → python-docx pipeline."""
    converted = _libreoffice_convert(file_path, "docx")
    try:
        return _extract_docx(str(converted))
    finally:
        try:
            converted.unlink()
            converted.parent.rmdir()
        except OSError:
            pass


def _extract_xls_via_lo(file_path: str) -> tuple[str, int]:
    """.xls → libreoffice → .xlsx → openpyxl pipeline."""
    converted = _libreoffice_convert(file_path, "xlsx")
    try:
        return _extract_xlsx(str(converted))
    finally:
        try:
            converted.unlink()
            converted.parent.rmdir()
        except OSError:
            pass


# Dispatch table: extension → (extractor, method-label)
_FORMAT_EXTRACTORS = {
    ".docx": (_extract_docx, "docx"),
    ".xlsx": (_extract_xlsx, "xlsx"),
    ".doc":  (_extract_doc_via_lo, "doc_via_libreoffice"),
    ".xls":  (_extract_xls_via_lo, "xls_via_libreoffice"),
    ".jpg":  (_extract_image_ocr, "image_ocr"),
    ".jpeg": (_extract_image_ocr, "image_ocr"),
    ".png":  (_extract_image_ocr, "image_ocr"),
    ".tiff": (_extract_image_ocr, "image_ocr"),
    ".tif":  (_extract_image_ocr, "image_ocr"),
}
# OpenDocument formats — still unsupported until/unless a council actually
# uploads one. LibreOffice could handle these too, but YAGNI.
_UNSUPPORTED_FORMATS = {".odt", ".ods"}


def extract_text(file_path: str) -> dict:
    """Public entry point — runs the inner extractor then attaches a
    quality_score so the downstream pipeline can gate garbled OCR output."""
    result = _extract_text_inner(file_path)
    result["quality_score"] = text_quality_score(result.get("raw_text") or "")
    # Downgrade complete → low_quality if the score is bad. Downstream
    # (embeddings, intelligence) checks for this and skips poisoning the
    # search index with garbage extractions.
    if (result["extraction_status"] == "complete"
            and result["quality_score"] < TEXT_QUALITY_THRESHOLD):
        result["extraction_status"] = "low_quality"
        result["error"] = (
            f"text_quality_score={result['quality_score']} "
            f"below threshold {TEXT_QUALITY_THRESHOLD} — text looks garbled"
        )
    return result


def _extract_text_inner(file_path: str) -> dict:
    """
    Extract text from a document. PDFs use native extraction with an OCR
    fallback; Office docs (.docx/.xlsx) and images (.jpg/.png/.tiff) use
    format-specific extractors. Legacy binaries (.doc/.xls) are recorded as
    unsupported.

    Returns:
        {
          "raw_text": str,
          "pages": list[str],   # per-page text (one entry per page for PDFs;
                                # single-entry for docx/xlsx/images)
          "page_count": int,
          "extraction_method": "native" | "ocr" | "docx" | "xlsx" | "image_ocr"
                              | "doc_via_libreoffice" | "xls_via_libreoffice" | None,
          "extraction_status": "complete" | "partial" | "failed" | "unsupported" | "low_quality",
          "error": str | None,
        }
    """
    path = Path(file_path)
    if not path.exists():
        return {
            "raw_text": "", "pages": [], "page_count": 0,
            "extraction_method": None, "extraction_status": "failed",
            "error": f"file_not_found: {file_path}",
        }

    suffix = path.suffix.lower()

    # Non-PDF document formats
    if suffix in _FORMAT_EXTRACTORS:
        extractor, method = _FORMAT_EXTRACTORS[suffix]
        try:
            text, page_count = extractor(file_path)
        except Exception as exc:
            logger.warning("%s extraction failed for %s: %s", method, path.name, exc)
            return {
                "raw_text": "", "pages": [], "page_count": 0,
                "extraction_method": None, "extraction_status": "failed",
                "error": f"{method}_failed: {exc}",
            }
        status = "complete" if text.strip() else "partial"
        # Non-PDF formats are treated as a single page for ref purposes
        return {
            "raw_text": text, "pages": [text], "page_count": page_count,
            "extraction_method": method, "extraction_status": status,
            "error": None,
        }

    if suffix in _UNSUPPORTED_FORMATS:
        return {
            "raw_text": "", "pages": [], "page_count": 0,
            "extraction_method": None, "extraction_status": "unsupported",
            "error": f"unsupported_format: {suffix}",
        }

    # Default: PDF path — pull per-page text once so we can both join it for
    # the "raw_text" view and pass the page list through to the chunker.
    try:
        native_pages = _native_extract_pages(file_path)
    except Exception as exc:
        logger.warning("Native extraction failed for %s: %s", file_path, exc)
        native_pages = []
    native_text = "\n\n".join(native_pages)
    page_count = len(native_pages)

    avg_per_page = len(native_text) / page_count if page_count else 0

    if page_count > 0 and avg_per_page >= OCR_TEXT_THRESHOLD:
        return {
            "raw_text": native_text, "pages": native_pages, "page_count": page_count,
            "extraction_method": "native", "extraction_status": "complete",
            "error": None,
        }

    logger.info(
        "Native yield low (%.1f chars/page over %d pages) — attempting OCR: %s",
        avg_per_page, page_count, path.name,
    )
    try:
        ocr_pages = _ocr_extract_pages(file_path)
    except Exception as exc:
        logger.warning("OCR failed for %s: %s", file_path, exc)
        if native_text:
            return {
                "raw_text": native_text, "pages": native_pages, "page_count": page_count,
                "extraction_method": "native", "extraction_status": "partial",
                "error": f"ocr_failed: {exc}",
            }
        return {
            "raw_text": "", "pages": [], "page_count": page_count,
            "extraction_method": None, "extraction_status": "failed",
            "error": f"extraction_failed: {exc}",
        }

    ocr_text = "\n\n".join(ocr_pages)
    status = "complete" if ocr_text.strip() else "partial"
    return {
        "raw_text": ocr_text, "pages": ocr_pages,
        "page_count": len(ocr_pages) or page_count,
        "extraction_method": "ocr", "extraction_status": status,
        "error": None,
    }
