"""Request and response bodies.

Separate from the ORM models on purpose. The database has columns that should
never leave the process (raw blob bytes, another tenant's id, the internal
document sha) and the API has fields the database does not store (a citation's
resolved locator). Serialising ORM objects directly is how one of those leaks.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    source_name: str
    content_type: str
    byte_size: int
    status: Literal["pending", "processing", "ready", "failed"]
    chunk_count: int
    error: str | None = None
    # validation_alias, not alias: FastAPI serialises response models with
    # by_alias=True, so a plain alias would read the ORM column correctly and
    # then publish the column name ("doc_metadata") as the JSON key.
    metadata: dict[str, Any] = Field(default_factory=dict, validation_alias="doc_metadata")
    created_at: datetime
    updated_at: datetime


class DocumentList(BaseModel):
    documents: list[DocumentOut]
    total: int
    limit: int
    offset: int


class UploadResponse(BaseModel):
    document: DocumentOut
    #: False when identical bytes were already present for this tenant. The
    #: upload succeeded either way; this says whether anything new happened.
    created: bool


class PassageOut(BaseModel):
    chunk_id: str
    document_id: str
    document_title: str
    heading: str
    page: int | None
    char_start: int
    char_end: int
    text: str
    score: float
    #: Where each ranker placed this passage, 1-based. A passage present in only
    #: one is a passage the other ranker disagreed about, which is worth seeing
    #: when a result looks wrong.
    ranks: dict[str, int]


class SearchResponse(BaseModel):
    query: str
    passages: list[PassageOut]
    took_ms: int


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    max_passages: int | None = Field(default=None, ge=1, le=50)
    document_ids: list[str] | None = None


class CitationOut(BaseModel):
    marker: int
    chunk_id: str
    document_id: str
    document_title: str
    heading: str
    page: int | None
    char_start: int
    char_end: int
    quote: str
    locator: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    citations: list[CitationOut]
    backend: str
    model: str | None
    usage: dict[str, int]
    took_ms: int


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


class ReadyResponse(BaseModel):
    status: Literal["ready", "degraded"]
    database: bool
    embedding_backend: str
    answer_backend: str
    queue: dict[str, int]
    #: Development defaults still in effect. Reported here rather than only
    #: logged at boot, because nobody reads a log line from six months ago.
    warnings: list[str]


class ErrorResponse(BaseModel):
    error: str
    message: str
    detail: dict[str, Any] | None = None
