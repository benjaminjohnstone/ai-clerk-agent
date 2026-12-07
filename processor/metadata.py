from __future__ import annotations

import re
from datetime import date, datetime

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}

_DATE_LONG = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+"
    r"(january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\s+"
    r"(\d{4})\b",
    re.IGNORECASE,
)
_DATE_NUMERIC = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b")
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


def _parse_long_date(text: str) -> date | None:
    m = _DATE_LONG.search(text)
    if not m:
        return None
    day, month_word, year = m.groups()
    month = _MONTHS.get(month_word.lower())
    if not month:
        return None
    try:
        return date(int(year), month, int(day))
    except ValueError:
        return None


def _parse_numeric_date(text: str) -> date | None:
    m = _DATE_ISO.search(text)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    m = _DATE_NUMERIC.search(text)
    if m:
        d, mo, y = (int(x) for x in m.groups())
        if y < 100:
            y += 2000
        # Assume DD/MM/YYYY (UK) — council context
        try:
            return date(y, mo, d)
        except ValueError:
            return None
    return None


def infer_document_date(text: str, file_name: str | None = None, link_text: str | None = None) -> date | None:
    for source in (link_text, file_name, text[:2000] if text else None):
        if not source:
            continue
        d = _parse_long_date(source) or _parse_numeric_date(source)
        if d:
            return d
    return None


def infer_document_title(text: str, file_name: str, link_text: str | None = None) -> str:
    """Prefer the scraped anchor text, then first meaningful line, then filename."""
    if link_text and len(link_text.strip()) >= 4:
        return link_text.strip()

    if text:
        for line in text.splitlines():
            stripped = line.strip()
            if len(stripped) >= 6 and not stripped.isdigit():
                return stripped[:300]

    base = file_name.rsplit(".", 1)[0] if "." in file_name else file_name
    return base.replace("-", " ").replace("_", " ").strip() or file_name


def infer_metadata(
    raw_text: str,
    file_name: str,
    scrape_hints: dict | None = None,
) -> dict:
    """
    Build the metadata dict stored alongside extracted text.
    scrape_hints carries link_text + section from the scraper.
    """
    hints = scrape_hints or {}
    link_text = hints.get("link_text")

    title = infer_document_title(raw_text, file_name, link_text)
    doc_date = infer_document_date(raw_text, file_name, link_text)

    return {
        "document_title": title,
        "document_date": doc_date,
        "metadata_json": {
            "source_section": hints.get("section"),
            "scraped_link_text": link_text,
            "inferred_at": datetime.utcnow().isoformat(),
        },
    }
