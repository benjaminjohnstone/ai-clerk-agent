"""
Controlled vocabularies used across intelligence extractors, API responses,
and Gemini JSON schemas.

Single source of truth — both intelligence_document.py and intelligence_section.py
import from here. The product's reference spec (controlled_values sheet) is the
canonical spec; any updates land here first.
"""
from __future__ import annotations


# Document-level
DOCUMENT_PURPOSES = [
    "record_of_decisions", "meeting_notice", "policy_statement",
    "public_guidance", "financial_record", "consultation",
    "statutory_notice", "marketing_information", "operational_report", "unknown",
]

PRIMARY_TOPICS = [
    "planning", "finance", "governance", "staffing", "highways",
    "community_safety", "environment", "youth_services", "cemetery",
    "assets", "communications", "grants", "events", "procurement",
    "data_protection", "public_health", "housing", "transport", "unknown",
]

HIERARCHY_SCOPES = [
    "own_council", "higher_tier_authority", "legacy_higher_tier",
    "national_guidance", "cross_boundary", "unknown",
]

RELEVANCE_SCOPES = [
    "local_council_document", "higher_tier_relevant",
    "legacy_policy_relevant", "national_relevant", "general_reference",
]


# Section-level (used by intelligence_section + structured extractors)
DECISION_TYPES = [
    "planning_observation", "grant_award", "payment_approval", "budget_decision",
    "policy_adoption", "policy_review", "fee_or_charge_change", "contract_award",
    "asset_decision", "governance_decision", "information_only", "unknown",
]

OUTCOMES = ["approved", "rejected", "noted", "deferred", "withdrawn", "unknown"]

AMOUNT_TYPES = [
    "grant", "payment", "budget", "fee", "charge",
    "quote", "contract_value", "contribution", "precept", "unknown",
]

DATE_TYPES = [
    "meeting_date", "publication_date", "effective_date", "review_date",
    "expiry_date", "deadline", "future_meeting_date", "event_date", "unknown",
]

REFERENCE_TYPES = [
    "planning_application_ref", "policy_name", "legislation",
    "council_document", "url", "agenda_item", "minute_ref",
    "contract_ref", "unknown",
]

ENTITY_TYPES = [
    "person", "organisation", "body", "place", "policy", "project", "unknown",
]

RISK_LEVELS = ["low", "medium", "high"]
