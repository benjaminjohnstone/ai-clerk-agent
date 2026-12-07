from contextlib import contextmanager
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from config import DATABASE_URL

engine = create_engine(DATABASE_URL, pool_pre_ping=True, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()


@contextmanager
def get_db():
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db():
    """Create the schema, the full-text search column and both search indexes.

    Idempotent: safe to run more than once.
    """
    from sqlalchemy import text
    from database import models  # noqa: F401 — register models with Base

    ensure_pgvector_extension()
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        # Generated tsvector column + GIN index for keyword search
        conn.execute(text(
            "ALTER TABLE document_sections ADD COLUMN IF NOT EXISTS section_text_tsv tsvector "
            "GENERATED ALWAYS AS (to_tsvector('english', coalesce(section_text, ''))) STORED"
        ))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_document_sections_tsv "
            "ON document_sections USING GIN (section_text_tsv)"
        ))
        # HNSW index for cosine-similarity vector search
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_embeddings_index_vector_hnsw "
            "ON embeddings_index USING hnsw (embedding_vector vector_cosine_ops)"
        ))


def ensure_pgvector_extension():
    """Install pgvector extension if not present. Idempotent."""
    from sqlalchemy import text
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
