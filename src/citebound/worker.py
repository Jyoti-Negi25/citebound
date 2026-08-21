"""The ingestion worker.

Runs either as its own process (``citebound worker``) or inside the API process
as a background task. Both are supported and the trade-off is worth being
explicit about: in-process is one thing to deploy and shares the API's fate, so
a slow 400-page PDF competes with request handling for the event loop. A
separate process scales independently and can be restarted without dropping
connections. Development gets the first, production should get the second.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import socket

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from citebound import jobs
from citebound.config import Settings, get_settings
from citebound.db import session_scope
from citebound.ingest import IngestionService

log = logging.getLogger(__name__)


def worker_name() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


class IngestWorker:
    """Claims jobs and runs them until told to stop."""

    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        service: IngestionService,
        settings: Settings | None = None,
        *,
        name: str | None = None,
    ) -> None:
        self.sessions = sessions
        self.service = service
        self.settings = settings or get_settings()
        self.name = name or worker_name()
        self._stop = asyncio.Event()
        self.processed = 0
        self.failed = 0

    def stop(self) -> None:
        self._stop.set()

    async def run_once(self) -> int:
        """Claim a batch and process it. Returns how many jobs were handled.

        Each job gets its own transaction. Sharing one across the batch would
        mean a single malformed PDF rolling back the successful documents that
        happened to be claimed alongside it.
        """
        async with session_scope(self.sessions) as session:
            claimed = await jobs.claim(
                session, worker_id=self.name, limit=self.settings.worker_batch_size
            )
            job_ids = [job.id for job in claimed]

        for job_id in job_ids:
            await self._run_one(job_id)
        return len(job_ids)

    async def _run_one(self, job_id: str) -> None:
        from citebound.models import IngestJob

        try:
            async with session_scope(self.sessions) as session:
                job = await session.get(IngestJob, job_id)
                if job is None:  # pragma: no cover - deleted mid-flight
                    return
                result = await self.service.run_job(session, job)
            if result < 0:
                self.failed += 1
            else:
                self.processed += 1
        except Exception:
            # A failure inside run_job is already recorded on the job row. This
            # is the outer net for anything else, so one bad document cannot
            # take the worker loop down with it.
            self.failed += 1
            log.exception("job %s failed outside ingestion", job_id)

    async def run_forever(self) -> None:
        log.info("worker %s started", self.name)
        while not self._stop.is_set():
            try:
                handled = await self.run_once()
            except Exception:
                log.exception("worker loop error")
                handled = 0
            if handled == 0:
                # Nothing to do: wait, but stay interruptible so a shutdown
                # signal does not have to sit out the full poll interval.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        self._stop.wait(), timeout=self.settings.worker_poll_seconds
                    )
        log.info("worker %s stopped after %d jobs", self.name, self.processed)
