"""SQLAlchemy engine and session management with SQLite WAL defaults."""

from collections.abc import Generator
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.db.base import Base
from app.db import models  # noqa: F401  # Register ORM models


def build_engine(database_url: str | None = None) -> Engine:
    """Create SQLAlchemy engine configured for SQLite WAL or optional PostgreSQL."""
    settings = get_settings()
    url = database_url or settings.effective_database_url()
    is_sqlite = url.startswith("sqlite")
    connect_args = {"check_same_thread": False, "timeout": 30} if is_sqlite else {}
    engine = create_engine(url, connect_args=connect_args, future=True)

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA busy_timeout=30000;")
            mode = cursor.execute("PRAGMA journal_mode;").fetchone()
            if not mode or str(mode[0]).lower() != "wal":
                cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()

    return engine


engine = build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def ensure_schema_migrations(target_engine: Engine | None = None) -> None:
    """Apply safe, reversible additive schema migrations for existing SQLite/PostgreSQL databases."""
    eng = target_engine or engine
    migrations: list[tuple[str, str, str]] = [
        ("syllabi", "raw_text", "TEXT"),
        ("syllabi", "coverage_dirty", "BOOLEAN DEFAULT 1"),
        ("syllabi", "coverage_cached_at", "DATETIME"),
        ("syllabus_topics", "parent_topic_id", "VARCHAR(36)"),
        ("syllabus_topics", "node_level", "VARCHAR(16) DEFAULT 'topic'"),
        ("syllabus_topics", "order_index", "INTEGER DEFAULT 0"),
        ("syllabus_topics", "mapping_evidence_json", "TEXT"),
        ("syllabus_topics", "study_hours_est", "FLOAT DEFAULT 1.0"),
        ("documents", "source_url", "VARCHAR(600)"),
        ("documents", "external_id", "VARCHAR(128)"),
        ("documents", "media_duration_sec", "FLOAT"),
        ("documents", "transcript_language", "VARCHAR(32)"),
        ("documents", "transcript_source", "VARCHAR(48)"),
        ("documents", "media_meta_json", "TEXT"),
        ("document_chunks", "start_sec", "FLOAT"),
        ("document_chunks", "end_sec", "FLOAT"),
        ("document_chunks", "source_modality", "VARCHAR(32) DEFAULT 'text'"),
        ("document_chunks", "ocr_confidence", "FLOAT"),
        ("subjects", "daily_hours_pref", "FLOAT"),
        ("subjects", "notes", "TEXT"),
        ("subjects", "is_archived", "BOOLEAN DEFAULT 0"),
        ("users", "token_version", "INTEGER NOT NULL DEFAULT 0"),
    ]
    with eng.begin() as conn:
        for table_name, col_name, col_def in migrations:
            existing_cols = {
                row[1] for row in conn.execute(text(f"PRAGMA table_info({table_name});")).fetchall()
            }
            if existing_cols and col_name not in existing_cols:
                conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def};"))


def init_db(target_engine: Engine | None = None) -> None:
    """Create all tables if they do not exist and ensure additive Phase 10A columns."""
    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)
    ensure_schema_migrations(eng)


def check_sqlite_wal(target_engine: Engine | None = None) -> str:
    """Return active SQLite journal mode (expected 'wal')."""
    eng = target_engine or engine
    with eng.connect() as conn:
        result = conn.execute(text("PRAGMA journal_mode;")).scalar_one()
        return str(result)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
