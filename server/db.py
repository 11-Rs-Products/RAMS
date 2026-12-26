"""Tables and small query helpers. The same schema runs on SQLite (local) and Postgres (production)."""
import time
import uuid
from contextlib import contextmanager
from typing import Any
from collections.abc import Iterator

from sqlalchemy import (JSON, Boolean, Column, Float, ForeignKey, Index, Integer, LargeBinary, MetaData,
                        String, Table, Text, create_engine, event)
from sqlalchemy.engine import Connection, Engine

from server.config import settings

meta = MetaData()


def _owned(target: str) -> ForeignKey:
    return ForeignKey(target, ondelete="CASCADE")


users = Table(
    "users", meta,
    Column("id", String(40), primary_key=True),
    Column("email", String(320), unique=True),  # null for guests
    Column("name", String(200), nullable=False),
    Column("picture", Text),
    Column("role", String(20), nullable=False),  # guest | user | admin | super_admin
    Column("created_at", Float, nullable=False),
    Column("last_seen_at", Float, nullable=False),
)

sessions = Table(
    "sessions", meta,
    Column("id", String(40), primary_key=True),
    Column("user_id", String(40), _owned("users.id"), nullable=False, index=True),
    Column("token_hash", String(64), nullable=False, unique=True),
    Column("expires_at", Float, nullable=False),
)

sources = Table(
    "sources", meta,
    Column("id", String(40), primary_key=True),
    Column("user_id", String(40), _owned("users.id"), nullable=False, index=True),
    Column("kind", String(10), nullable=False),  # link | file
    Column("url", Text),
    Column("title", Text, nullable=False),
    Column("reach", String(10), nullable=False),  # page | docs | wide
    Column("page_limit", Integer, nullable=False),
    Column("status", String(12), nullable=False),  # queued | reading | ready | failed
    Column("error", Text),
    Column("shared", Boolean, nullable=False, default=False),
    Column("private_access", Boolean, nullable=False, default=False),
    Column("generation", Integer, nullable=False, default=1),  # the reading that answers use
    Column("revision", Integer, nullable=False, default=0),  # bumps whenever searchable text changes
    Column("summary", Text),
    Column("questions", JSON),
    Column("created_at", Float, nullable=False),
    Column("read_at", Float),
    Column("heartbeat_at", Float),
)

documents = Table(
    "documents", meta,
    Column("id", String(40), primary_key=True),
    Column("source_id", String(40), _owned("sources.id"), nullable=False),
    Column("generation", Integer, nullable=False),
    Column("ordinal", Integer, nullable=False),
    Column("parent_id", String(40)),
    Column("depth", Integer, nullable=False),
    Column("identity", Text, nullable=False),
    Column("url", Text),
    Column("title", Text, nullable=False),
    Column("kind", String(20), nullable=False),
    Column("status", String(14), nullable=False),  # reading | read | duplicate | needs_access | refused | failed | empty
    Column("reason", Text),
    Column("duplicate_of", String(40)),
    Column("content_hash", String(64)),
    Column("text", Text),
    Column("pages", JSON),  # [[offset, page number], ...]
    Column("char_count", Integer, nullable=False, default=0),
    Index("documents_by_source", "source_id", "generation", "ordinal"),
)

links = Table(
    "links", meta,
    Column("id", String(40), primary_key=True),
    Column("source_id", String(40), _owned("sources.id"), nullable=False),
    Column("generation", Integer, nullable=False),
    Column("document_id", String(40), nullable=False),  # the document the link was found in
    Column("identity", Text, nullable=False),
    Column("url", Text, nullable=False),
    Column("label", Text, nullable=False),
    Column("depth", Integer, nullable=False),
    Column("state", String(12), nullable=False),  # followed | loop | skipped | waiting
    Column("reason", Text),
    Index("links_by_source", "source_id", "generation", "state"),
)

chunks = Table(
    "chunks", meta,
    Column("id", String(40), primary_key=True),
    Column("source_id", String(40), _owned("sources.id"), nullable=False),
    Column("generation", Integer, nullable=False),
    Column("document_id", String(40), nullable=False),
    Column("ordinal", Integer, nullable=False),
    Column("heading", Text, nullable=False),
    Column("prefix", Text, nullable=False),  # repeated table header, when a table was split
    Column("text", Text, nullable=False),
    Column("start", Integer, nullable=False),
    Column("end", Integer, nullable=False),
    Column("page", Integer),
    Column("text_hash", String(64), nullable=False),
    Column("embedding", LargeBinary),
    Column("embedding_model", String(100)),
    Index("chunks_by_source", "source_id", "generation"),
)

conversations = Table(
    "conversations", meta,
    Column("id", String(40), primary_key=True),
    Column("user_id", String(40), _owned("users.id"), nullable=False, index=True),
    Column("title", Text, nullable=False),
    Column("source_ids", JSON, nullable=False),
    Column("created_at", Float, nullable=False),
    Column("updated_at", Float, nullable=False),
)

messages = Table(
    "messages", meta,
    Column("id", String(40), primary_key=True),
    Column("conversation_id", String(40), _owned("conversations.id"), nullable=False, index=True),
    Column("user_id", String(40), nullable=False),
    Column("role", String(10), nullable=False),  # user | assistant
    Column("content", Text, nullable=False),
    Column("citations", JSON),
    Column("rating", Integer),  # 1 helpful, -1 not
    Column("created_at", Float, nullable=False),
    Index("messages_by_user", "user_id", "role", "created_at"),
)

# Counts towards daily allowances and the admin charts. Kept apart from messages so that deleting a
# conversation doesn't refund it, and so that admins see how much is asked but never what.
usage = Table(
    "usage", meta,
    Column("id", String(40), primary_key=True),
    Column("user_id", String(40), _owned("users.id"), nullable=False),
    Column("kind", String(10), nullable=False),  # question | source
    Column("created_at", Float, nullable=False),
    Index("usage_by_user", "user_id", "kind", "created_at"),
)

help_entries = Table(
    "help_entries", meta,
    Column("id", String(40), primary_key=True),
    Column("question", Text, nullable=False),
    Column("answer", Text, nullable=False),
    Column("created_at", Float, nullable=False),
)


def _make_engine() -> Engine:
    if not settings.database_url.startswith("sqlite"):
        return create_engine(settings.database_url, pool_pre_ping=True, pool_size=10, max_overflow=10)
    made = create_engine(settings.database_url, connect_args={"check_same_thread": False, "timeout": 30})

    @event.listens_for(made, "connect")
    def _configure(connection, _record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.close()

    return made


engine = _make_engine()


def create_tables() -> None:
    meta.create_all(engine)


@contextmanager
def transaction() -> Iterator[Connection]:
    with engine.begin() as connection:
        yield connection


def one(connection: Connection, statement) -> dict[str, Any] | None:
    row = connection.execute(statement).mappings().first()
    return dict(row) if row else None


def many(connection: Connection, statement) -> list[dict[str, Any]]:
    return [dict(row) for row in connection.execute(statement).mappings()]


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def now() -> float:
    return time.time()
