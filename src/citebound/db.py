"""Engine and session management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from citebound.config import Settings, get_settings
from citebound.models import Base


def make_engine(settings: Settings | None = None) -> AsyncEngine:
    settings = settings or get_settings()
    kwargs: dict[str, object] = {"future": True, "pool_pre_ping": True}
    if settings.database_url.startswith("sqlite"):
        # SQLite has no server-side pool to ping and rejects the argument.
        kwargs.pop("pool_pre_ping")
    return create_async_engine(settings.database_url, **kwargs)


def make_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


async def create_all(engine: AsyncEngine) -> None:
    """Create the schema directly, without Alembic.

    For tests and for a first local run. Deployments use the migrations in
    ``migrations/``; this path does not record a revision, so a database created
    here cannot later be upgraded by Alembic without stamping it first.
    """
    if engine.dialect.name == "postgresql":
        from sqlalchemy import text

        async with engine.begin() as connection:
            await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)


@asynccontextmanager
async def session_scope(
    factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """A transaction that commits on success and rolls back on any exception."""
    session = factory()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()
