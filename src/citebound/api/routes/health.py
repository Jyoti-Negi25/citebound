"""Liveness and readiness.

They answer different questions and conflating them is how a rolling deploy
takes an environment down. ``/healthz`` says the process is up and can serve;
an orchestrator restarts the container when it fails. ``/readyz`` says the
process can do useful work right now, which includes reaching the database; a
load balancer takes the instance out of rotation when it fails, without killing
it. A database blip should drain traffic, not trigger a restart loop.
"""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import text

from citebound import __version__, jobs
from citebound.api.deps import SessionDep, SettingsDep
from citebound.schemas import HealthResponse, ReadyResponse

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResponse)
async def healthz() -> HealthResponse:
    """Liveness. Touches nothing external by design."""
    return HealthResponse(status="ok", version=__version__)


@router.get("/readyz", response_model=ReadyResponse)
async def readyz(session: SessionDep, settings: SettingsDep) -> ReadyResponse:
    database_ok = True
    queue: dict[str, int] = {}
    try:
        await session.execute(text("SELECT 1"))
        queue = await jobs.queue_depth(session)
    except Exception:
        database_ok = False

    return ReadyResponse(
        status="ready" if database_ok else "degraded",
        database=database_ok,
        embedding_backend=settings.embedding_backend,
        answer_backend=settings.answer_backend,
        queue=queue,
        warnings=settings.production_warnings(),
    )
