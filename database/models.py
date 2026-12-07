from __future__ import annotations

from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    BigInteger,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from database.connection import Base


def _utcnow():
    return datetime.now(timezone.utc)


# =====================================================================
# Legacy tables — kept for backwards compatibility
# =====================================================================


class PdfFile(Base):
    __tablename__ = "pdf_files"

    id = Column(Integer, primary_key=True)
    source_url = Column(Text, nullable=False)
    pdf_url = Column(Text, nullable=False, unique=True, index=True)
    file_name = Column(String(500), nullable=False)
    local_file_path = Column(Text)
    download_date = Column(DateTime(timezone=True))
    file_size_bytes = Column(BigInteger)
    processing_status = Column(String(50), nullable=False, default="pending", index=True)
    error_message = Column(Text)
    scrape_hints = Column(JSONB)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    document = relationship(
        "PdfDocument",
        back_populates="pdf_file",
        uselist=False,
        cascade="all, delete-orphan",
    )


class PdfDocument(Base):
    __tablename__ = "pdf_documents"

    id = Column(Integer, primary_key=True)
    pdf_file_id = Column(
        Integer, ForeignKey("pdf_files.id", ondelete="CASCADE"),
        nullable=False, unique=True, index=True,
    )
    document_title = Column(Text)
    document_date = Column(Date)
    page_count = Column(Integer)
    access_date = Column(DateTime(timezone=True), default=_utcnow)
    extraction_method = Column(String(50))
    extraction_status = Column(String(50), nullable=False, default="complete")
    raw_text = Column(Text)
    cleaned_text = Column(Text)
    metadata_json = Column(JSONB)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(), onupdate=func.now(), nullable=False,
    )

    pdf_file = relationship("PdfFile", back_populates="document")


# =====================================================================
# Layered schema
# =====================================================================


class Council(Base):
    __tablename__ = "councils"

    council_id = Column(Integer, primary_key=True)
    council_code = Column(Text, unique=True, nullable=False)
    council_name = Column(Text, nullable=False)
    council_name_welsh = Column(Text)
    council_type = Column(String(64), nullable=False, index=True)
    country = Column(Text)
    principal_authority_flag = Column(Boolean, nullable=False, default=False)
    region = Column(Text)
    website_url = Column(Text)
    public_contact_email = Column(Text)
    population = Column(Integer)
    active_flag = Column(Boolean, nullable=False, default=True)
    source_dataset = Column(Text)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(), onupdate=func.now(), nullable=False,
    )


class CouncilRelationship(Base):
    __tablename__ = "council_relationships"

    relationship_id = Column(Integer, primary_key=True)
    child_code = Column(Text, ForeignKey("councils.council_code"), nullable=False, index=True)
    child_type = Column(String(64), nullable=False)
    parent_code = Column(Text, ForeignKey("councils.council_code"), nullable=False, index=True)
    parent_type = Column(String(64), nullable=False)
    relationship_type = Column(String(64), nullable=False)
    start_date = Column(Date)
    end_date = Column(Date)
    is_current = Column(Boolean, nullable=False, default=True, index=True)
    source_dataset = Column(Text)
    confidence_score = Column(Numeric(4, 3))
    notes = Column(Text)


class Source(Base):
    __tablename__ = "sources"

    source_id = Column(Integer, primary_key=True)
    council_id = Column(Integer, ForeignKey("councils.council_id"), nullable=False, index=True)
    source_name = Column(Text)
    source_url = Column(Text, nullable=False, unique=True)
    source_type = Column(String(64), index=True)
    page_title = Column(Text)
    last_scraped_at = Column(DateTime(timezone=True))
    scrape_status = Column(String(32))
    http_status = Column(Integer)
    error_message = Column(Text)
    crawl_depth = Column(Integer)
    scrape_config = Column(JSONB)  # per-site rules: render_js, link_selector, follow_meeting_pages, auth_required, etc.
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(), onupdate=func.now(), nullable=False,
    )


class File(Base):
    __tablename__ = "files"

    file_id = Column(Integer, primary_key=True)
    source_id = Column(Integer, ForeignKey("sources.source_id"), nullable=False, index=True)
    council_id = Column(Integer, ForeignKey("councils.council_id"), nullable=False, index=True)
    download_url = Column(Text, nullable=False)
    original_filename = Column(Text, nullable=False)
    storage_path = Column(Text, nullable=False)
    file_extension = Column(String(16), nullable=False)
    mime_type = Column(String(128))
    file_size_bytes = Column(BigInteger)
    file_hash_sha256 = Column(String(64), index=True)
    downloaded_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    page_count = Column(Integer)
    file_status = Column(String(32), default="downloaded", index=True)
    duplicate_of_file_id = Column(Integer, ForeignKey("files.file_id"))
    scrape_hints = Column(JSONB)  # link_text, section heading, etc. — used by categoriser & intelligence
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(), onupdate=func.now(), nullable=False,
    )

    __table_args__ = (
        UniqueConstraint("download_url", name="uq_files_download_url"),
    )


class Document(Base):
    __tablename__ = "documents"

    document_id = Column(Integer, primary_key=True)
    # Transitional: kept alongside the new document_files join (migration 0006).
    # Application code still reads this; a follow-up migration drops it once
    # the scrape/ingest pipeline writes through document_files instead.
    file_id = Column(Integer, ForeignKey("files.file_id"), nullable=False, unique=True, index=True)
    owner_council_id = Column(Integer, ForeignKey("councils.council_id"), nullable=False, index=True)
    document_title = Column(Text, nullable=False)
    document_type = Column(String(64), nullable=False, index=True)
    document_status = Column(String(32), nullable=False, default="approved")
    document_date = Column(Date, index=True)
    publication_date = Column(Date)
    effective_date = Column(Date)
    review_date = Column(Date)
    expiry_date = Column(Date)
    version_label = Column(String(64))
    language = Column(String(8), default="en")
    page_count = Column(Integer)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(), onupdate=func.now(), nullable=False,
    )


class DocumentFile(Base):
    __tablename__ = "document_files"

    document_file_id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.document_id"), nullable=False, index=True)
    file_id = Column(Integer, ForeignKey("files.file_id"), nullable=False, index=True)
    relationship_type = Column(String(32), nullable=False, default="primary")  # primary, replacement, appendix, version, attachment
    version_order = Column(Integer)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        UniqueConstraint("document_id", "file_id", name="uq_document_files_doc_file"),
    )


class Meeting(Base):
    __tablename__ = "meetings"

    meeting_id = Column(Integer, primary_key=True)
    council_id = Column(Integer, ForeignKey("councils.council_id"), nullable=False, index=True)
    meeting_body = Column(Text)
    committee_name = Column(Text)
    meeting_date = Column(Date, index=True)
    meeting_start_time = Column(String(8))
    meeting_location = Column(Text)
    chair = Column(Text)
    clerk = Column(Text)
    attendance_summary = Column(Text)
    financial_year = Column(String(16))
    calendar_year = Column(Integer)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(), onupdate=func.now(), nullable=False,
    )


class DocumentSection(Base):
    __tablename__ = "document_sections"

    section_id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.document_id"), nullable=False, index=True)
    meeting_id = Column(Integer, ForeignKey("meetings.meeting_id"))
    section_order = Column(Integer, nullable=False)
    page_start = Column(Integer)
    page_end = Column(Integer)
    section_ref = Column(Text)  # free text — councils format differently (TC103, 4.2.1, Item 7)
    section_title = Column(Text)
    subsection_title = Column(Text)
    section_type = Column(String(64), index=True)
    section_text = Column(Text, nullable=False)
    text_hash = Column(String(64), index=True)
    token_count = Column(Integer)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(), onupdate=func.now(), nullable=False,
    )


# ----- Intelligence layer -----


class DocumentIntelligence(Base):
    __tablename__ = "document_intelligence"

    intelligence_id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.document_id"), nullable=False, unique=True, index=True)
    summary_short = Column(Text, nullable=False)
    summary_detailed = Column(Text)
    document_purpose = Column(Text, nullable=False)
    primary_topic = Column(String(64), nullable=False, index=True)
    secondary_topics = Column(JSONB)
    # service_area and policy_area are free-text descriptions Gemini composes;
    # they routinely exceed any sensible varchar length, so kept as Text.
    service_area = Column(Text)
    policy_area = Column(Text)
    audience = Column(JSONB)
    hierarchy_scope = Column(String(64), nullable=False, index=True)  # own_council, higher_tier_authority, national_guidance, ...
    relevance_scope = Column(String(64), nullable=False, index=True)
    key_issues = Column(JSONB)
    key_actions = Column(JSONB)
    key_risks = Column(JSONB)
    key_projects = Column(JSONB)
    key_policies = Column(JSONB)
    key_financial_items = Column(JSONB)
    planning_refs = Column(JSONB)
    confidence_score = Column(Numeric(4, 3))
    generated_by = Column(Text, nullable=False)
    generated_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    parser_version = Column(String(32), nullable=False)


class SectionIntelligence(Base):
    __tablename__ = "section_intelligence"

    section_intelligence_id = Column(Integer, primary_key=True)
    section_id = Column(Integer, ForeignKey("document_sections.section_id"), nullable=False, unique=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.document_id"), nullable=False, index=True)
    section_summary = Column(Text, nullable=False)
    primary_topic = Column(String(64), nullable=False, index=True)
    secondary_topics = Column(JSONB)
    question_answerable_by_section = Column(JSONB)
    named_issues = Column(JSONB)
    named_projects = Column(JSONB)
    named_policies = Column(JSONB)
    named_organisations = Column(JSONB)
    action_required = Column(Boolean)
    risk_level = Column(String(16))
    retrieval_keywords = Column(JSONB)
    confidence_score = Column(Numeric(4, 3))
    generated_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    parser_version = Column(String(32), nullable=False)


class DocumentDecision(Base):
    __tablename__ = "document_decisions"

    decision_id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.document_id"), nullable=False, index=True)
    section_id = Column(Integer, ForeignKey("document_sections.section_id"), nullable=False, index=True)
    meeting_id = Column(Integer, ForeignKey("meetings.meeting_id"))
    minute_ref = Column(Text)
    decision_type = Column(String(64), nullable=False, index=True)
    decision_summary = Column(Text, nullable=False)
    outcome = Column(String(32))
    vote_for = Column(Integer)
    vote_against = Column(Integer)
    vote_abstained = Column(Integer)
    amount_gbp = Column(Numeric(12, 2))
    recipient = Column(Text)
    planning_application_ref = Column(Text)
    policy_name = Column(Text)
    supplier_name = Column(Text)
    responsible_body = Column(Text)
    deadline_date = Column(Date)
    confidence = Column(Numeric(4, 3))
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(), onupdate=func.now(), nullable=False,
    )


class DocumentAction(Base):
    __tablename__ = "document_actions"

    action_id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.document_id"), nullable=False, index=True)
    section_id = Column(Integer, ForeignKey("document_sections.section_id"), nullable=False, index=True)
    meeting_id = Column(Integer, ForeignKey("meetings.meeting_id"))
    action_summary = Column(Text, nullable=False)
    responsible_person = Column(Text)
    responsible_body = Column(Text)
    deadline_date = Column(Date)
    status = Column(String(32), default="open", index=True)
    confidence = Column(Numeric(4, 3))


class DocumentEntity(Base):
    __tablename__ = "document_entities"

    entity_id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.document_id"), nullable=False, index=True)
    section_id = Column(Integer, ForeignKey("document_sections.section_id"), nullable=False, index=True)
    entity_type = Column(String(64), nullable=False, index=True)
    entity_name = Column(Text, nullable=False)
    normalised_entity_name = Column(Text, index=True)
    role_or_capacity = Column(Text)
    confidence = Column(Numeric(4, 3))
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(), onupdate=func.now(), nullable=False,
    )


class DocumentReference(Base):
    __tablename__ = "document_references"

    reference_id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.document_id"), nullable=False, index=True)
    section_id = Column(Integer, ForeignKey("document_sections.section_id"))
    reference_type = Column(String(64), nullable=False, index=True)
    reference_value = Column(Text, nullable=False)
    normalised_reference = Column(Text, index=True)
    referenced_document_id = Column(Integer, ForeignKey("documents.document_id"))
    confidence = Column(Numeric(4, 3))


class DocumentAmount(Base):
    __tablename__ = "document_amounts"

    amount_id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.document_id"), nullable=False, index=True)
    section_id = Column(Integer, ForeignKey("document_sections.section_id"))
    amount_gbp = Column(Numeric(14, 2), nullable=False)
    amount_context = Column(Text, nullable=False)
    amount_type = Column(String(64), index=True)
    recipient_or_subject = Column(Text)
    confidence = Column(Numeric(4, 3))


class DocumentDate(Base):
    __tablename__ = "document_dates"

    date_id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.document_id"), nullable=False, index=True)
    section_id = Column(Integer, ForeignKey("document_sections.section_id"))
    date_value = Column(Date, nullable=False, index=True)
    date_type = Column(String(64), nullable=False, index=True)
    date_context = Column(Text)
    confidence = Column(Numeric(4, 3))


# ----- Operational tables -----


class ProcessingRun(Base):
    __tablename__ = "processing_runs"

    processing_run_id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.document_id"), index=True)
    file_id = Column(Integer, ForeignKey("files.file_id"), nullable=False, index=True)
    process_type = Column(String(64), nullable=False, index=True)
    parser_version = Column(String(32))
    started_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    completed_at = Column(DateTime(timezone=True))
    status = Column(String(32), nullable=False, index=True)
    extraction_method = Column(String(32))
    ocr_used = Column(Boolean, default=False)
    ocr_engine = Column(String(64))
    ocr_confidence = Column(Numeric(4, 3))
    text_quality_score = Column(Numeric(4, 3))  # ratio of clean alphanumeric chars to total chars (defined upfront for consistency)
    error_message = Column(Text)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class DataQualityFlag(Base):
    __tablename__ = "data_quality_flags"

    flag_id = Column(Integer, primary_key=True)
    entity_type = Column(String(64), nullable=False, index=True)
    entity_id = Column(Integer, nullable=False)
    flag_type = Column(String(64), nullable=False, index=True)
    flag_description = Column(Text)
    severity = Column(String(16), index=True)
    status = Column(String(32), default="open", index=True)
    detected_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    resolved_at = Column(DateTime(timezone=True))
    notes = Column(Text)


class User(Base):
    __tablename__ = "users"

    user_id = Column(Integer, primary_key=True)
    email = Column(Text, unique=True, nullable=False, index=True)
    full_name = Column(Text)
    organisation_name = Column(Text)
    global_role = Column(String(32))
    auth_provider = Column(String(32))  # google, microsoft, local — set up for SSO from day one
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(), onupdate=func.now(), nullable=False,
    )
    password_hash = Column(Text)
    preferred_council_code = Column(String(32))
    last_login_at = Column(DateTime(timezone=True))
    account_status = Column(String(32), nullable=False, default="active", index=True)


class UserCouncilAccess(Base):
    __tablename__ = "user_council_access"

    access_id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.user_id"), nullable=False, index=True)
    council_id = Column(Integer, ForeignKey("councils.council_id"), nullable=False, index=True)
    access_role = Column(String(32), nullable=False)
    access_scope = Column(String(64), nullable=False)
    start_date = Column(Date)
    end_date = Column(Date)
    access_status = Column(String(32), nullable=False, default="active", index=True)
    verified_at = Column(DateTime(timezone=True))


class DiscoveredUrl(Base):
    """Audit row for every URL the crawler encounters on a scrape run.

    Records the decision (downloaded / filter_rejected / robots_disallowed /
    fetch_failed / outside_domain / queued_only / etc.) and the reason, so an
    operator can answer 'why was this URL not downloaded?' for any link the
    crawler saw — without re-running the crawl.
    """
    __tablename__ = "discovered_urls"

    discovered_url_id = Column(Integer, primary_key=True)
    council_id = Column(Integer, ForeignKey("councils.council_id"), nullable=False, index=True)
    source_id = Column(Integer, ForeignKey("sources.source_id"), index=True)
    crawl_run_id = Column(Text, nullable=False, index=True)
    url = Column(Text, nullable=False, index=True)
    parent_url = Column(Text)
    anchor_text = Column(Text)
    depth = Column(Integer)
    is_pdf = Column(Boolean)
    is_html = Column(Boolean)
    file_extension = Column(Text)
    http_status = Column(Integer)
    score = Column(Integer)
    category = Column(Text)
    signals = Column(JSONB)
    decision = Column(Text, nullable=False, index=True)
    decision_reason = Column(Text)
    file_id = Column(Integer, ForeignKey("files.file_id"))
    discovered_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class EmbeddingsIndex(Base):
    __tablename__ = "embeddings_index"

    embedding_id = Column(Integer, primary_key=True)
    section_id = Column(
        Integer, ForeignKey("document_sections.section_id"),
        nullable=False, unique=True, index=True,
    )
    document_id = Column(
        Integer, ForeignKey("documents.document_id"),
        nullable=False, index=True,
    )
    embedding_model = Column(String(64), nullable=False)
    embedding_vector = Column(Vector(768))  # Gemini text-embedding-004 default dimension
    embedded_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False,
    )
    embedding_status = Column(
        String(32), nullable=False, default="complete", index=True,
    )
    # The exact text string sent to the embedding model (metadata header +
    # section text). Nullable because rows embedded before 0009 don't have it.
    embed_input = Column(Text)


class UrlCache(Base):
    """One row per (council, URL) the crawler has fetched, holding the
    HTTP validators we replay on re-scrape (ETag, Last-Modified) plus a
    content hash so we can tell whether content actually changed when a
    server returns 200 without freshness headers.

    Used by the crawler to send If-None-Match / If-Modified-Since on the
    next visit; on 304 we skip body transfer, link extraction, and (for
    documents) the AI re-classify + download round-trip entirely.
    """
    __tablename__ = "url_cache"

    url_cache_id = Column(Integer, primary_key=True)
    council_id = Column(
        Integer, ForeignKey("councils.council_id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    url = Column(Text, nullable=False)
    etag = Column(Text)
    last_modified = Column(Text)
    content_length = Column(BigInteger)
    content_hash = Column(Text)  # sha256 hex of body — null for HEAD-only entries
    last_status = Column(Integer)
    last_fetched_at = Column(
        DateTime(timezone=True), server_default=func.now(), nullable=False,
    )
    last_change_at = Column(DateTime(timezone=True))

    __table_args__ = (
        UniqueConstraint("council_id", "url", name="uq_url_cache_council_url"),
    )
