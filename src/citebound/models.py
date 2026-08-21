"""Database schema.

One schema serves both SQLite and Postgres. The only thing that genuinely
differs is how an embedding is stored, and :class:`EmbeddingVector` isolates
that: a real ``vector`` column on Postgres, a JSON array everywhere else. Nothing
above this module has to know which one it got.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from citebound.config import get_settings

#: Fixed at import because Postgres needs the dimension in the column type.
#: Changing it means a migration and a re-embed of every document; there is no
#: way to reinterpret vectors of one width as another.
EMBEDDING_DIM = get_settings().embedding_dimensions


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return uuid.uuid4().hex


class Base(DeclarativeBase):
    pass


class EmbeddingVector(TypeDecorator[list[float]]):
    """``vector(N)`` on Postgres, JSON array elsewhere.

    The JSON fallback exists so the whole service runs on SQLite for tests and
    local development. It is not a substitute for pgvector: similarity has to be
    computed in Python over every row, which :mod:`citebound.store` says so
    about, loudly.
    """

    impl = JSON
    cache_ok = True

    def __init__(self, dimensions: int = EMBEDDING_DIM) -> None:
        super().__init__()
        self.dimensions = dimensions

    def load_dialect_impl(self, dialect: Any) -> Any:
        if dialect.name == "postgresql":
            from pgvector.sqlalchemy import Vector

            return dialect.type_descriptor(Vector(self.dimensions))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        if value is None:
            return None
        return list(value)

    def process_result_value(self, value: Any, dialect: Any) -> list[float] | None:
        if value is None:
            return None
        return [float(v) for v in value]


class DocumentStatus(StrEnum):
    pending = "pending"
    processing = "processing"
    ready = "ready"
    failed = "failed"


class JobState(StrEnum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        # The same bytes uploaded twice by one tenant is a re-upload, not a new
        # document. Scoped per tenant so one tenant cannot probe another's
        # corpus by watching for a deduplication hit.
        UniqueConstraint("tenant_id", "sha256", name="uq_documents_tenant_sha256"),
        Index("ix_documents_tenant_status", "tenant_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(String(512))
    source_name: Mapped[str] = mapped_column(String(512))
    content_type: Mapped[str] = mapped_column(String(128))
    byte_size: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default=DocumentStatus.pending)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    doc_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "ordinal", name="uq_chunks_document_ordinal"),
        Index("ix_chunks_tenant", "tenant_id"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    document_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    tenant_id: Mapped[str] = mapped_column(String(64))
    ordinal: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)

    #: Breadcrumb of the headings this chunk sits under, joined with " > ".
    #: Kept because a citation reading "Billing > Refunds > Eligibility" is far
    #: more useful to a reader than "chunk 47".
    heading_path: Mapped[str] = mapped_column(String(1024), default="")

    #: Offsets into the extracted plain text, so a citation can be resolved back
    #: to an exact span in the original rather than to a paraphrase of it.
    char_start: Mapped[int] = mapped_column(Integer, default=0)
    char_end: Mapped[int] = mapped_column(Integer, default=0)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingVector(), nullable=True)

    document: Mapped[Document] = relationship(back_populates="chunks")


class IngestJob(Base):
    """A unit of ingestion work.

    A table rather than a message broker. That is a real trade-off and the
    README argues it: the work is already transactional with the document row,
    the queue depth is small, and ``SELECT ... FOR UPDATE SKIP LOCKED`` gives
    safe multi-worker dequeue without a second piece of infrastructure to run,
    monitor and back up.
    """

    __tablename__ = "ingest_jobs"
    __table_args__ = (Index("ix_jobs_state_created", "state", "created_at"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    document_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    tenant_id: Mapped[str] = mapped_column(String(64))
    state: Mapped[str] = mapped_column(String(16), default=JobState.queued)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    locked_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class Blob(Base):
    """The original bytes of an upload.

    Kept because ingestion is asynchronous: the worker that extracts a document
    runs after the request that uploaded it has returned, and it needs the file
    back. Content-addressed and scoped per tenant, so re-uploading the same
    file costs one row lookup rather than a second copy.
    """

    __tablename__ = "blobs"
    __table_args__ = (UniqueConstraint("tenant_id", "sha256", name="uq_blobs_tenant_sha256"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    sha256: Mapped[str] = mapped_column(String(64))
    byte_size: Mapped[int] = mapped_column(BigInteger)
    content: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class QueryLog(Base):
    """One row per answered question.

    Not analytics for its own sake. When someone reports a bad answer, the
    reproducible facts are the question, which chunks were retrieved and what
    they scored. Storing the answer text too would mean holding the model's
    output indefinitely, so it is deliberately not here.
    """

    __tablename__ = "query_log"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    question: Mapped[str] = mapped_column(Text)
    chunk_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    scores: Mapped[list[float]] = mapped_column(JSON, default=list)
    top_score: Mapped[float] = mapped_column(Float, default=0.0)
    answered: Mapped[bool] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
