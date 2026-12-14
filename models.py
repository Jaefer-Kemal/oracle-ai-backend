import json
import logging
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (JSON, Boolean, Column, DateTime, ForeignKey, Integer,
                        String, Text, create_engine, inspect, text)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

import config

logger = logging.getLogger("oracle.models")

def _database_url(url: str) -> str:
    """Use the psycopg2 driver for plain postgres:// URLs (as given by Neon and Render)."""
    url = url or "postgresql://invalid:invalid@localhost/invalid"
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg2://" + url[len(prefix):]
    return url


engine = create_engine(
    _database_url(config.DATABASE_URL),
    pool_pre_ping=True,   # drop stale connections (serverless Postgres closes idle ones)
    pool_recycle=300,
    pool_size=5,
    max_overflow=5,
    connect_args={"connect_timeout": 10},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    role = Column(String, default="admin", nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class Document(Base):
    __tablename__ = "documents"
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, index=True)
    file_hash = Column(String, unique=True, index=True)
    category = Column(String, index=True, default="General")
    source_type = Column(String)  # 'file' or 'manual'
    created_at = Column(DateTime, default=datetime.utcnow)
    is_deleted = Column(Boolean, default=False)
    deleted_at = Column(DateTime, nullable=True)
    embeddings = relationship("VectorEntry", back_populates="document", cascade="all, delete-orphan")


class VectorEntry(Base):
    __tablename__ = "embeddings"
    id = Column(Integer, primary_key=True, index=True)
    doc_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"))
    content = Column(Text)
    embedding = Column(Vector(config.EMBED_DIMENSIONS))
    metadata_json = Column(JSON)
    document = relationship("Document", back_populates="embeddings")


class ChatSession(Base):
    __tablename__ = "chat_sessions"
    id = Column(String, primary_key=True)  # UUID created by the server
    title = Column(String, default="New conversation")
    is_internal = Column(Boolean, default=False)
    # Sample conversations shown in the read-only demo. Real visitor chats are never shown there.
    is_demo = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    messages = relationship("ChatHistory", back_populates="session", cascade="all, delete-orphan")


class ChatHistory(Base):
    __tablename__ = "chat_history"
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=True)
    query = Column(Text)
    answer = Column(Text)
    context_used = Column(JSON)
    timestamp = Column(DateTime, default=datetime.utcnow)
    session = relationship("ChatSession", back_populates="messages")


class AppSettings(Base):
    __tablename__ = "app_settings"
    key = Column(String, primary_key=True)
    value = Column(Text)


DEFAULT_SETTINGS = {
    "greeting_message": "Hello! Ask me anything about our products, delivery or policies.",
    "fallback_message": "I couldn't find that in our documents. Please contact our team and we'll help you directly.",
    # Cosine DISTANCE: 0 = identical, 1 = unrelated. Chunks further than this are ignored.
    "similarity_threshold": "0.75",
    "suggested_questions": json.dumps([
        "How long does delivery take?",
        "Which payment methods do you accept?",
        "Can I return items I didn't use?",
        "Where is your showroom and when is it open?",
        "How do I open a business account?",
    ]),
}

# Settings from the old Grok / cookie-based setup. Removed on startup.
RETIRED_SETTINGS = ["grok_model", "active_provider", "fallback_chain", "gemini_1psid", "gemini_1psidts",
                    "admin_username", "admin_password", "admin_password_hash"]


def _add_column(conn, table: str, column: str, ddl: str) -> None:
    columns = [c["name"] for c in inspect(conn).get_columns(table)]
    if column not in columns:
        conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))
        logger.info("Migration: added %s.%s", table, column)


def init_db() -> None:
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=engine)

    with engine.begin() as conn:
        _add_column(conn, "documents", "is_deleted", "BOOLEAN DEFAULT FALSE")
        _add_column(conn, "documents", "deleted_at", "TIMESTAMP")
        _add_column(conn, "chat_sessions", "is_internal", "BOOLEAN DEFAULT FALSE")
        _add_column(conn, "chat_sessions", "is_demo", "BOOLEAN DEFAULT FALSE")
        _add_column(conn, "users", "role", "VARCHAR DEFAULT 'admin' NOT NULL")
        conn.execute(text("DELETE FROM app_settings WHERE key = ANY(:keys)"), {"keys": RETIRED_SETTINGS})

        dim = conn.execute(text("""
            SELECT atttypmod FROM pg_attribute
            JOIN pg_class ON pg_attribute.attrelid = pg_class.oid
            WHERE pg_class.relname = 'embeddings' AND pg_attribute.attname = 'embedding'
        """)).scalar()
        if dim and dim != config.EMBED_DIMENSIONS:
            logger.warning("Embedding size changed (%s -> %s). Clearing stored embeddings.", dim, config.EMBED_DIMENSIONS)
            conn.execute(text("DELETE FROM embeddings"))
            conn.execute(text("ALTER TABLE embeddings DROP COLUMN embedding"))
            conn.execute(text(f"ALTER TABLE embeddings ADD COLUMN embedding vector({config.EMBED_DIMENSIONS})"))

    db = SessionLocal()
    try:
        if not db.query(User).first():
            if not config.ADMIN_PASSWORD or len(config.ADMIN_PASSWORD) < 10:
                raise RuntimeError(
                    "No admin account exists. Set ADMIN_USERNAME and ADMIN_PASSWORD "
                    "(at least 10 characters) and restart."
                )
            from auth import get_password_hash
            db.add(User(username=config.ADMIN_USERNAME, hashed_password=get_password_hash(config.ADMIN_PASSWORD), role="admin"))
            logger.info("Created admin account '%s'.", config.ADMIN_USERNAME)

        for key, value in DEFAULT_SETTINGS.items():
            if not db.query(AppSettings).filter(AppSettings.key == key).first():
                db.add(AppSettings(key=key, value=value))
        db.commit()
    finally:
        db.close()
