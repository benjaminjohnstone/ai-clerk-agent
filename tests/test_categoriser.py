"""Unit tests for the rule-based document categoriser (pure function — no DB)."""
from __future__ import annotations

import pytest

from processor.categoriser import categorise


@pytest.mark.parametrize(
    "filename,expected",
    [
        # Canonical 12 types
        ("CCTC-Agenda-for-Town-Council-Meeting-20th-April-2026.pdf", "agenda"),
        ("Draft-CCTC-Minutes-Full-Council-20th-April-2026.pdf", "minutes"),
        ("Approved-CCTC-Minutes-Full-Council-15th-December-2025.pdf", "minutes"),
        ("Committee-Papers-Finance-March-2026.pdf", "committee_papers"),
        ("Portfolio-Report-Highways-April.pdf", "committee_papers"),
        ("Safeguarding-policy-2026-review-March-2027.pdf", "policy"),
        ("Code-of-conduct.pdf", "policy"),
        # standing_orders must beat the generic 'policy' bucket
        ("Standing-Orders-2025.pdf", "standing_orders"),
        ("Financial-Regulations-2025.pdf", "financial_regulations"),
        ("Annual-Audit-Report-2024-25.pdf", "audit_and_finance"),
        ("CCTC-Accounts-for-Payment-DPT-March-2026.pdf", "audit_and_finance"),
        ("CCTC-Accounts-for-Payment-October-2025.pdf", "audit_and_finance"),
        ("Budget-2026-27-Proposal.pdf", "budget_precept"),
        ("Precept-Calculation-2026.pdf", "budget_precept"),
        ("Public-Consultation-Local-Plan.pdf", "consultation"),
        ("Public-notice-meeting.pdf", "public_notice"),
        ("Statutory-Notice-of-Election.pdf", "public_notice"),
        ("Newsletter-spring-2025.pdf", "news_update"),
        ("Council-Update-March-2026.pdf", "news_update"),
        # 'report' is the broadest — only matches when nothing more specific does
        ("P-and-I-Report-for-Full-council-on-17.11.25.pdf", "report"),
        ("MCC-Report-to-Full-Council-10-02-25.pdf", "report"),
        # Out-of-scope per the product brief — everything else is noise
        ("Adding-an-event-CC.pdf", "unknown"),
        ("Adding-a-business-Millbrook-Town-Council.pdf", "unknown"),
        ("How-to-add-a-business.pdf", "unknown"),
        ("Planning-application-25-02731-HOU.pdf", "unknown"),
        ("Letter-to-residents.pdf", "unknown"),
        ("random-filename.pdf", "unknown"),
    ],
)
def test_categorise_filename(filename: str, expected: str):
    assert categorise(filename) == expected


def test_categorise_uses_section_hint_when_filename_ambiguous():
    # Filename gives nothing, but a section heading reveals the type
    assert categorise("doc.pdf", section_hint="2025 > Minutes") == "minutes"
    assert categorise("doc.pdf", section_hint="2025 > Agendas") == "agenda"


def test_categorise_uses_link_text():
    assert categorise("xyz.pdf", link_text="Approved minutes from full council") == "minutes"


def test_categorise_uses_document_title():
    assert categorise("xyz.pdf", document_title="Safeguarding policy review 2026") == "policy"


def test_categorise_case_insensitive():
    assert categorise("AGENDA-meeting.pdf") == "agenda"
    assert categorise("MINUTES.pdf") == "minutes"


def test_categorise_handles_empty_inputs():
    assert categorise("") == "unknown"
    assert categorise("", link_text=None, section_hint=None) == "unknown"


def test_categorise_filename_dominates_section_hint():
    """When filename has a clear signal, section_hint shouldn't override it.
    Real case: Ashby's portfolio reports live under an 'APC Agenda April 2026'
    section, but the filename clearly identifies them as committee papers."""
    # Portfolio reports are committee papers under the canonical vocabulary.
    assert (
        categorise("Highways-April-Portfolio-Report.pdf", section_hint="35 items > APC Agenda April 2026")
        == "committee_papers"
    )
    assert (
        categorise("Chairs-Portfolio-Report-April-26.pdf", section_hint="APC Agenda April 2026")
        == "committee_papers"
    )


def test_categorise_falls_back_to_section_hint_when_filename_blank():
    """If filename + title have no signal, the section_hint is used."""
    assert categorise("doc.pdf", section_hint="2026 > Minutes") == "minutes"
    assert categorise("doc.pdf", link_text="Approved minutes of March 2026") == "minutes"


def test_categorise_standing_orders_beats_policy():
    """A 'Standing Orders' document is its own canonical type, not generic 'policy'."""
    assert categorise("Standing-Orders.pdf") == "standing_orders"
    # Even if 'policy' also appears, standing_orders wins because it's listed first.
    assert categorise("Standing-Orders-Policy-Document.pdf") == "standing_orders"


def test_categorise_financial_regulations_beats_policy():
    assert categorise("Financial-Regulations-2025.pdf") == "financial_regulations"


def test_categorise_budget_precept_beats_audit():
    """Budget/precept files shouldn't fall into the broader audit_and_finance bucket."""
    assert categorise("2026-27-Budget.pdf") == "budget_precept"
    assert categorise("Precept-Calculation.pdf") == "budget_precept"


def test_categorise_committee_papers_beats_report():
    """A committee paper is more specific than the generic 'report' bucket."""
    assert categorise("Finance-Committee-Report-March.pdf") == "committee_papers"
    assert categorise("Working-Group-Report-on-Pavilion.pdf") == "committee_papers"
