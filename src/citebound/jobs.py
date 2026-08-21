"""A work queue in the database.

There is no broker here, and that is a decision rather than an omission. The
ingestion work is already transactional with the document row: a job that
succeeds and a document that becomes ``ready`` have to happen together or not at
all. With the queue in the same database that is one commit. With a broker it is
a distributed commit, and the usual answer to a distributed commit is an outbox
table, which is this table with extra steps.

The cost is real and worth stating. Postgres gets safe multi-worker dequeue from
``SELECT ... FOR UPDATE SKIP LOCKED``; SQLite has no such thing, so it gets a
single-writer approximation that is fine for development and not for anything
else. Neither gives fan-out, delayed delivery, or a dead-letter queue you can
replay from a UI. When ingestion volume outgrows one database, this is the piece
to replace, and the interface here is small enough to make that a contained
change.
"""

from __future__ import annotations

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from citebound.models import Document, DocumentStatus, IngestJob, JobState, utcnow

MAX_ATTEMPTS = 3


async def enqueue(session: AsyncSession, document: Document) -> IngestJob:
    job = IngestJob(document_id=document.id, tenant_id=document.tenant_id)
    session.add(job)
    await session.flush()
    return job


async def claim(session: AsyncSession, *, worker_id: str, limit: int = 4) -> list[IngestJob]:
    """Take up to ``limit`` queued jobs, marking them running.

    On Postgres the select skips rows another worker already holds, so several
    workers can pull from the same queue without coordinating. Everywhere else
    the lock clause is dropped: SQLite serialises writers anyway, and asking for
    ``FOR UPDATE`` there is a syntax error rather than a no-op.
    """
    statement = (
        select(IngestJob)
        .where(IngestJob.state == JobState.queued)
        .order_by(IngestJob.created_at)
        .limit(limit)
    )
    if session.bind is not None and session.bind.dialect.name == "postgresql":
        statement = statement.with_for_update(skip_locked=True)

    jobs = list((await session.execute(statement)).scalars())
    if not jobs:
        return []

    now = utcnow()
    for job in jobs:
        job.state = JobState.running
        job.attempts += 1
        job.locked_by = worker_id
        job.locked_at = now

    await session.execute(
        update(Document)
        .where(Document.id.in_([job.document_id for job in jobs]))
        .values(status=DocumentStatus.processing)
    )
    await session.flush()
    return jobs


async def complete(session: AsyncSession, job: IngestJob, *, chunk_count: int) -> None:
    job.state = JobState.done
    job.locked_by = None
    job.locked_at = None
    await session.execute(
        update(Document)
        .where(Document.id == job.document_id)
        .values(status=DocumentStatus.ready, chunk_count=chunk_count, error=None)
    )


async def fail(session: AsyncSession, job: IngestJob, *, error: str) -> None:
    """Record a failure, retrying until the attempt budget is spent.

    The document is only marked failed once the job gives up. Flipping it on the
    first attempt would show a user a failed upload that is about to succeed on
    its own.
    """
    job.last_error = error[:2000]
    job.locked_by = None
    job.locked_at = None
    exhausted = job.attempts >= MAX_ATTEMPTS
    job.state = JobState.failed if exhausted else JobState.queued
    if exhausted:
        await session.execute(
            update(Document)
            .where(Document.id == job.document_id)
            .values(status=DocumentStatus.failed, error=error[:2000])
        )


async def queue_depth(session: AsyncSession) -> dict[str, int]:
    """Count by state, for ``/readyz`` and for anyone wondering why nothing moves."""
    rows = (
        await session.execute(select(IngestJob.state, IngestJob.id).order_by(IngestJob.state))
    ).all()
    depth: dict[str, int] = {state.value: 0 for state in JobState}
    for state, _ in rows:
        depth[state] = depth.get(state, 0) + 1
    return depth
