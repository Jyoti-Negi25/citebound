"""The FastAPI application."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from citebound import __version__
from citebound.answering import build_answerer
from citebound.api.deps import Services
from citebound.api.routes import ask, documents, health, search
from citebound.config import Settings, get_settings
from citebound.db import create_all, make_engine, make_sessionmaker
from citebound.embeddings import build_embedder
from citebound.errors import CiteboundError
from citebound.ingest import IngestionService
from citebound.retrieval.service import Retriever
from citebound.store.sql import SqlChunkStore
from citebound.worker import IngestWorker

log = logging.getLogger(__name__)

DESCRIPTION = """
Ask questions of your documents and get answers that cite the passages they came
from. A question the corpus does not answer returns 422, not a plausible
paragraph with no sources.
""".strip()


def build_services(settings: Settings, dialect: str) -> Services:
    store = SqlChunkStore(dialect=dialect)
    embedder = build_embedder(settings)
    return Services(
        settings=settings,
        retriever=Retriever(store, embedder),
        answerer=build_answerer(settings),
        ingestion=IngestionService(store, embedder, settings),
    )


def create_app(
    settings: Settings | None = None,
    *,
    create_schema: bool = True,
    run_worker: bool = True,
) -> FastAPI:
    """Build the application.

    Args:
        settings: Overrides the environment-derived settings, for tests.
        create_schema: Create tables at startup. Convenient locally; a
            deployment should run Alembic instead and pass False.
        run_worker: Run ingestion in-process. See :mod:`citebound.worker` for
            why a separate process is the better answer in production.
    """
    resolved = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        engine = make_engine(resolved)
        sessions = make_sessionmaker(engine)
        if create_schema:
            await create_all(engine)

        application.state.engine = engine
        application.state.sessions = sessions
        application.state.services = build_services(resolved, engine.dialect.name)

        worker_task: asyncio.Task[None] | None = None
        worker: IngestWorker | None = None
        if run_worker:
            worker = IngestWorker(sessions, application.state.services.ingestion, resolved)
            application.state.worker = worker
            worker_task = asyncio.create_task(worker.run_forever())

        for warning in resolved.production_warnings():
            log.warning("development default in effect: %s", warning)

        try:
            yield
        finally:
            if worker is not None and worker_task is not None:
                worker.stop()
                try:
                    # Bounded: a worker mid-embedding should not hold shutdown
                    # open indefinitely, and the job it drops stays queued.
                    await asyncio.wait_for(worker_task, timeout=10)
                except (TimeoutError, asyncio.CancelledError):  # pragma: no cover
                    worker_task.cancel()
            await engine.dispose()

    application = FastAPI(
        title="citebound",
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
    )

    @application.exception_handler(CiteboundError)
    async def handle_known_error(request: Request, exc: CiteboundError) -> JSONResponse:
        # One handler, because every error carries its own status. A chain of
        # isinstance checks here would drift out of sync with the error module.
        return JSONResponse(status_code=exc.status, content=exc.as_payload())

    application.include_router(health.router)
    application.include_router(documents.router)
    application.include_router(search.router)
    application.include_router(ask.router)
    return application


app = create_app()
