from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from citebound.answering.extractive import ExtractiveAnswerer
from citebound.api.app import create_app
from citebound.config import Settings
from citebound.db import create_all, make_engine, make_sessionmaker
from citebound.embeddings import HashingEmbedder
from citebound.ingest import IngestionService
from citebound.retrieval.service import Retriever
from citebound.store.sql import SqlChunkStore

HANDBOOK = b"""# Acme Support Handbook

## Refunds

### Eligibility

Customers may request a refund within 30 days of purchase. Orders placed with a
promotional discount of more than 40 percent are final sale and are not eligible
for a refund.

### Processing time

Approved refunds are returned to the original payment method. Card refunds
settle in five to seven business days. Bank transfers can take up to fourteen
business days depending on the receiving institution.

## Shipping

### Delivery windows

Standard shipping arrives in three to five business days within the continental
United States. Expedited shipping arrives the next business day for orders
placed before 2pm local time.

### Lost packages

A package is considered lost if tracking has not updated for ten consecutive
days. File a claim with the carrier before issuing a replacement.
"""

SECURITY_POLICY = b"""# Security Policy

## Access control

Production database credentials are rotated every 90 days. Access requires
hardware multi-factor authentication and is granted through the access request
workflow, never directly.

## Incident response

A severity one incident must be acknowledged within fifteen minutes. The
on-call engineer opens an incident channel and names an incident commander
before any remediation begins.
"""


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        api_keys="",
        embedding_backend="hashing",
        embedding_dimensions=512,
        answer_backend="extractive",
        chunk_tokens=120,
        chunk_overlap_tokens=24,
    )


@pytest.fixture
def authed_settings(tmp_path) -> Settings:
    return Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'authed.db'}",
        api_keys="key-acme:acme,key-globex:globex",
        embedding_backend="hashing",
        embedding_dimensions=512,
        answer_backend="extractive",
    )


@pytest_asyncio.fixture
async def sessions(settings) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = make_engine(settings)
    await create_all(engine)
    yield make_sessionmaker(engine)
    await engine.dispose()


@pytest.fixture
def embedder(settings) -> HashingEmbedder:
    return HashingEmbedder(dimensions=settings.embedding_dimensions)


@pytest.fixture
def store() -> SqlChunkStore:
    return SqlChunkStore(dialect="sqlite")


@pytest.fixture
def ingestion(store, embedder, settings) -> IngestionService:
    return IngestionService(store, embedder, settings)


@pytest.fixture
def retriever(store, embedder) -> Retriever:
    return Retriever(store, embedder)


@pytest.fixture
def answerer() -> ExtractiveAnswerer:
    return ExtractiveAnswerer()


@pytest_asyncio.fixture
async def client(settings) -> AsyncIterator[AsyncClient]:
    """An HTTP client against the real app, worker disabled.

    The worker is off so tests drive ingestion explicitly and never race a
    background task. There is a separate test that the worker itself works.
    """
    app = create_app(settings, create_schema=True, run_worker=False)
    async with (
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http,
        app.router.lifespan_context(app),
    ):
        yield http


@pytest_asyncio.fixture
async def authed_client(authed_settings) -> AsyncIterator[AsyncClient]:
    app = create_app(authed_settings, create_schema=True, run_worker=False)
    async with (
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http,
        app.router.lifespan_context(app),
    ):
        yield http


async def upload_and_ingest(
    http: AsyncClient, content: bytes, filename: str, headers: dict[str, str] | None = None
) -> str:
    """Upload a document and run its queued job to completion."""
    response = await http.post(
        "/documents",
        files={"file": (filename, content, "text/markdown")},
        headers=headers or {},
    )
    assert response.status_code == 202, response.text
    document_id = response.json()["document"]["id"]

    app = http._transport.app  # type: ignore[attr-defined]
    from citebound.worker import IngestWorker

    worker = IngestWorker(
        app.state.sessions, app.state.services.ingestion, app.state.services.settings
    )
    handled = await worker.run_once()
    assert handled >= 1
    return document_id
