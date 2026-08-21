"""Request-scoped dependencies.

Everything expensive (the engine, the embedder, the retriever) is built once at
startup and hung off ``app.state``. Building an embedder per request would open
a client per request; building the engine per request would defeat pooling.
"""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, Request
from sqlalchemy.ext.asyncio import AsyncSession

from citebound.answering.base import Answerer
from citebound.config import Settings
from citebound.errors import Unauthorized
from citebound.ingest import IngestionService
from citebound.retrieval.service import Retriever

#: The tenant used when authentication is switched off.
ANONYMOUS_TENANT = "default"


@dataclass(slots=True)
class Services:
    """Everything built once at startup."""

    settings: Settings
    retriever: Retriever
    answerer: Answerer
    ingestion: IngestionService


def get_services(request: Request) -> Services:
    return request.app.state.services  # type: ignore[no-any-return]


def get_settings_dep(request: Request) -> Settings:
    return get_services(request).settings


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """One session per request, committed on success."""
    factory = request.app.state.sessions
    session = factory()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


def resolve_tenant(
    request: Request, x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None
) -> str:
    """Map the API key to a tenant id.

    Key comparison is constant-time. The keys are short and the endpoint is
    rate-limited by whatever sits in front of it, so a timing attack here is not
    the most likely way in; ``compare_digest`` costs nothing and removes the
    question.
    """
    settings: Settings = get_services(request).settings
    if not settings.auth_enabled:
        return ANONYMOUS_TENANT
    if not x_api_key:
        raise Unauthorized("missing X-API-Key header")
    for candidate, tenant in settings.api_key_map.items():
        if secrets.compare_digest(candidate, x_api_key):
            return tenant
    raise Unauthorized("unrecognised API key")


SessionDep = Annotated[AsyncSession, Depends(get_session)]
TenantDep = Annotated[str, Depends(resolve_tenant)]
ServicesDep = Annotated[Services, Depends(get_services)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
