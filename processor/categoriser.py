"""
Rule-based document categorisation.

Maps a filename (and optional title/section hints) to a document_type from
The canonical 12-type controlled vocabulary (2026-05-21):

  minutes              — meeting minutes
  agenda               — agendas
  committee_papers     — committee papers / portfolio reports
  policy               — policies (safeguarding, code of conduct, etc.)
  standing_orders      — standing orders (split from generic 'policy')
  financial_regulations — financial regulations
  audit_and_finance    — audit reports, payments-for-approval, financial statements
  budget_precept       — budget proposals, precept calculations
  report               — standalone reports (not committee papers, not minutes)
  consultation         — public consultation documents
  public_notice        — statutory public notices
  news_update          — town/parish newsletters and news bulletins
  unknown              — fallback when nothing matches

Rules are tried in order; first match wins. More specific patterns first
(standing_orders before policy; committee_papers before report; etc.)

Anything outside these 12 (planning applications, correspondence, marketing
brochures, generic "guides") falls through to 'unknown' — they're noise
per the product brief.
"""
from __future__ import annotations

import logging
import re

from database.connection import get_db
from database.models import Document, File

logger = logging.getLogger(__name__)


# Each rule: (document_type, list of regex patterns).
# Patterns are matched against a normalised lowercase string built from
# filename + title + section hints. Order matters — first match wins.
CATEGORISATION_RULES: list[tuple[str, list[str]]] = [
    ("minutes", [r"\bminutes?\b", r"\bdraft[- _]+minutes?\b"]),
    ("agenda", [r"\bagendas?\b"]),
    ("committee_papers", [
        r"\bcommittee[- _]+(papers?|reports?)\b",
        r"\bportfolio[- _]+report\b",
        r"\bworking[- _]+group[- _]+report\b",
    ]),
    # standing_orders and financial_regulations must beat the broad 'policy' bucket
    ("standing_orders",       [r"\bstanding[- _]+orders?\b"]),
    ("financial_regulations", [r"\bfinancial[- _]+regulations?\b"]),
    ("policy", [
        r"\bpolicy\b",
        r"\bpolicies\b",
        r"\bsafeguarding\b",
        r"\bcode[- _]of[- _]conduct\b",
    ]),
    # budget_precept is more specific than the generic audit_and_finance bucket
    ("budget_precept", [
        r"\bbudget(?!\s+vs)\b",
        r"\bprecept\b",
        r"\bbudget[- _]+vs[- _]+spend\b",
    ]),
    ("audit_and_finance", [
        r"\baudit\b",
        r"\baccounts?[- _]for[- _]payment\b",
        r"\bfinancial[- _]+(statement|report|year)\b",
        r"\baccounts?\b",
        r"\bpayments?\b",
    ]),
    ("consultation",  [r"\bconsultations?\b"]),
    # public_notice before news_update; both before generic 'report'
    ("public_notice", [r"\bpublic[- _]+notice\b", r"\bstatutory[- _]+notice\b", r"\bnotices?\b"]),
    ("news_update",   [r"\bnewsletters?\b", r"\bbulletin\b",
                       r"\bnews[- _]+update\b", r"\bcouncil[- _]+update\b"]),
    # 'report' is the broadest signal — last so the more specific categories win.
    ("report", [r"\breports?\b"]),
]


def _normalise(*parts: str | None) -> str:
    """Build a lowercase haystack from any number of optional source strings."""
    return " ".join(p for p in parts if p).lower()


def _match(haystack: str) -> str | None:
    """Return the first category whose patterns match, or None."""
    for category, patterns in CATEGORISATION_RULES:
        for pattern in patterns:
            if re.search(pattern, haystack):
                return category
    return None


def categorise(
    filename: str,
    link_text: str | None = None,
    section_hint: str | None = None,
    document_title: str | None = None,
) -> str:
    """
    Apply rule-based categorisation. Returns one of the document_type values.

    Filename and document_title are the most authoritative signals — try them
    first. Fall back to link_text and section_hint only if those fail, since
    a section heading may describe the parent context (e.g. an agenda containing
    several reports) rather than the document itself.
    """
    primary = _normalise(filename, document_title)
    match = _match(primary)
    if match is not None:
        return match

    fallback = _normalise(link_text, section_hint)
    match = _match(fallback)
    if match is not None:
        return match

    return "unknown"


def categorise_all_documents(force: bool = False) -> dict:
    """
    Batch-categorise documents.

    By default only re-runs on documents currently tagged 'unknown'. Pass
    `force=True` to re-tag every document — used after a vocabulary change
    (e.g. the 2026-05-21 vocabulary alignment) so legacy types like 'accounts',
    'newsletter', 'planning' map onto the new canonical 12.

    Returns a summary including a breakdown by assigned type.
    """
    summary = {
        "considered": 0,
        "categorised": 0,
        "still_unknown": 0,
        "by_type": {},
    }

    with get_db() as db:
        q = db.query(Document)
        if not force:
            q = q.filter_by(document_type="unknown")
        targets = q.all()
        summary["considered"] = len(targets)

        for doc in targets:
            file_record = db.get(File, doc.file_id)
            if not file_record:
                continue
            hints = file_record.scrape_hints or {}
            new_type = categorise(
                filename=file_record.original_filename,
                document_title=doc.document_title,
                link_text=hints.get("link_text"),
                section_hint=hints.get("section"),
            )
            if new_type == "unknown":
                summary["still_unknown"] += 1
                if force:
                    doc.document_type = "unknown"
                continue
            doc.document_type = new_type
            summary["categorised"] += 1
            summary["by_type"][new_type] = summary["by_type"].get(new_type, 0) + 1

    return summary
