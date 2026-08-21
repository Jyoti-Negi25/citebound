from __future__ import annotations

import pytest
from sqlalchemy import func, select

from citebound import jobs
from citebound.blobs import DatabaseBlobStore, FilesystemBlobStore
from citebound.db import session_scope
from citebound.errors import NotFound, PayloadTooLarge, UnsupportedMediaType
from citebound.models import Blob, Chunk, Document, DocumentStatus, IngestJob, JobState
from citebound.worker import IngestWorker

from .conftest import HANDBOOK, SECURITY_POLICY


class TestRegister:
    async def test_creates_a_pending_document_and_a_job(self, sessions, ingestion):
        async with session_scope(sessions) as session:
            document, created = await ingestion.register(
                session, tenant_id="acme", data=HANDBOOK, filename="handbook.md"
            )
            assert created and document.status == DocumentStatus.pending
        async with session_scope(sessions) as session:
            assert (
                await session.execute(select(func.count()).select_from(IngestJob))
            ).scalar_one() == 1

    async def test_the_bytes_are_stored_before_the_job_is_queued(self, sessions, ingestion):
        """Otherwise a worker can claim a job and find nothing to read."""
        async with session_scope(sessions) as session:
            await ingestion.register(
                session, tenant_id="acme", data=HANDBOOK, filename="handbook.md"
            )
        async with session_scope(sessions) as session:
            assert (await session.execute(select(func.count()).select_from(Blob))).scalar_one() == 1

    async def test_identical_bytes_are_deduplicated(self, sessions, ingestion):
        async with session_scope(sessions) as session:
            first, created_first = await ingestion.register(
                session, tenant_id="acme", data=HANDBOOK, filename="a.md"
            )
            second, created_second = await ingestion.register(
                session, tenant_id="acme", data=HANDBOOK, filename="b.md"
            )
            assert created_first and not created_second
            assert first.id == second.id

    async def test_deduplication_is_scoped_per_tenant(self, sessions, ingestion):
        """A shared hash space would leak whether another tenant holds a file."""
        async with session_scope(sessions) as session:
            acme, _ = await ingestion.register(
                session, tenant_id="acme", data=HANDBOOK, filename="a.md"
            )
            globex, created = await ingestion.register(
                session, tenant_id="globex", data=HANDBOOK, filename="a.md"
            )
            assert created
            assert acme.id != globex.id

    async def test_oversized_uploads_are_rejected(self, sessions, ingestion):
        ingestion.settings.max_upload_bytes = 10
        async with session_scope(sessions) as session:
            with pytest.raises(PayloadTooLarge, match="limit is 10"):
                await ingestion.register(
                    session, tenant_id="acme", data=HANDBOOK, filename="big.md"
                )

    async def test_empty_uploads_are_rejected(self, sessions, ingestion):
        async with session_scope(sessions) as session:
            with pytest.raises(PayloadTooLarge, match="empty"):
                await ingestion.register(session, tenant_id="acme", data=b"", filename="nothing.md")


class TestProcess:
    async def test_produces_chunks_with_embeddings(self, sessions, ingestion):
        async with session_scope(sessions) as session:
            document, _ = await ingestion.register(
                session, tenant_id="acme", data=HANDBOOK, filename="handbook.md"
            )
            document_id = document.id
        async with session_scope(sessions) as session:
            count = await ingestion.process(session, document_id=document_id)
        assert count > 0
        async with session_scope(sessions) as session:
            rows = (
                (await session.execute(select(Chunk).where(Chunk.document_id == document_id)))
                .scalars()
                .all()
            )
        assert len(rows) == count
        assert all(row.embedding is not None for row in rows)
        assert all(len(row.embedding) == 512 for row in rows)

    async def test_reads_the_bytes_back_from_the_blob_store(self, sessions, ingestion):
        async with session_scope(sessions) as session:
            document, _ = await ingestion.register(
                session, tenant_id="acme", data=HANDBOOK, filename="handbook.md"
            )
            document_id = document.id
        # No `data` argument: this is the path a worker takes.
        async with session_scope(sessions) as session:
            assert await ingestion.process(session, document_id=document_id) > 0

    async def test_the_title_is_taken_from_the_document_not_the_filename(self, sessions, ingestion):
        async with session_scope(sessions) as session:
            document, _ = await ingestion.register(
                session, tenant_id="acme", data=HANDBOOK, filename="upload-4a2f.md"
            )
            document_id = document.id
        async with session_scope(sessions) as session:
            await ingestion.process(session, document_id=document_id)
        async with session_scope(sessions) as session:
            assert (await session.get(Document, document_id)).title == "Acme Support Handbook"

    async def test_reprocessing_replaces_chunks_rather_than_duplicating_them(
        self, sessions, ingestion
    ):
        async with session_scope(sessions) as session:
            document, _ = await ingestion.register(
                session, tenant_id="acme", data=HANDBOOK, filename="handbook.md"
            )
            document_id = document.id
        async with session_scope(sessions) as session:
            first = await ingestion.process(session, document_id=document_id)
        async with session_scope(sessions) as session:
            second = await ingestion.process(session, document_id=document_id)
        assert first == second
        async with session_scope(sessions) as session:
            total = (
                await session.execute(
                    select(func.count()).select_from(Chunk).where(Chunk.document_id == document_id)
                )
            ).scalar_one()
        assert total == first

    async def test_a_missing_document_is_reported_clearly(self, sessions, ingestion):
        async with session_scope(sessions) as session:
            with pytest.raises(NotFound):
                await ingestion.process(session, document_id="nope", data=HANDBOOK)

    async def test_an_unreadable_format_raises_at_processing_time(self, sessions, ingestion):
        async with session_scope(sessions) as session:
            document, _ = await ingestion.register(
                session, tenant_id="acme", data=b"\x89PNG\r\n", filename="image.png"
            )
            document_id = document.id
        async with session_scope(sessions) as session:
            with pytest.raises(UnsupportedMediaType):
                await ingestion.process(session, document_id=document_id)


class TestJobLifecycle:
    async def test_a_worker_takes_the_job_and_marks_the_document_ready(
        self, sessions, ingestion, settings
    ):
        async with session_scope(sessions) as session:
            document, _ = await ingestion.register(
                session, tenant_id="acme", data=HANDBOOK, filename="handbook.md"
            )
            document_id = document.id

        worker = IngestWorker(sessions, ingestion, settings, name="w1")
        assert await worker.run_once() == 1
        assert worker.processed == 1

        async with session_scope(sessions) as session:
            document = await session.get(Document, document_id)
            assert document.status == DocumentStatus.ready
            assert document.chunk_count > 0
            job = (await session.execute(select(IngestJob))).scalar_one()
            assert job.state == JobState.done
            assert job.locked_by is None

    async def test_a_failure_is_recorded_and_retried(self, sessions, ingestion, settings):
        async with session_scope(sessions) as session:
            document, _ = await ingestion.register(
                session, tenant_id="acme", data=b"\x89PNG\r\n", filename="image.png"
            )
            document_id = document.id

        worker = IngestWorker(sessions, ingestion, settings, name="w1")
        await worker.run_once()
        assert worker.failed == 1

        async with session_scope(sessions) as session:
            job = (await session.execute(select(IngestJob))).scalar_one()
            # Requeued, not failed: the attempt budget is not spent yet.
            assert job.state == JobState.queued
            assert job.attempts == 1
            assert "UnsupportedMediaType" in job.last_error
            # And the document is not shown as failed while a retry is pending.
            assert (await session.get(Document, document_id)).status != DocumentStatus.failed

    async def test_the_document_fails_once_the_attempt_budget_is_spent(
        self, sessions, ingestion, settings
    ):
        async with session_scope(sessions) as session:
            document, _ = await ingestion.register(
                session, tenant_id="acme", data=b"\x89PNG\r\n", filename="image.png"
            )
            document_id = document.id

        worker = IngestWorker(sessions, ingestion, settings, name="w1")
        for _ in range(jobs.MAX_ATTEMPTS):
            await worker.run_once()

        async with session_scope(sessions) as session:
            job = (await session.execute(select(IngestJob))).scalar_one()
            assert job.state == JobState.failed
            assert job.attempts == jobs.MAX_ATTEMPTS
            document = await session.get(Document, document_id)
            assert document.status == DocumentStatus.failed
            assert document.error

    async def test_one_bad_document_does_not_roll_back_a_good_one(
        self, sessions, ingestion, settings
    ):
        """Each job gets its own transaction, so a batch is not all-or-nothing."""
        async with session_scope(sessions) as session:
            good, _ = await ingestion.register(
                session, tenant_id="acme", data=HANDBOOK, filename="good.md"
            )
            await ingestion.register(
                session, tenant_id="acme", data=b"\x89PNG\r\n", filename="bad.png"
            )
            good_id = good.id

        worker = IngestWorker(sessions, ingestion, settings, name="w1")
        await worker.run_once()

        assert worker.processed == 1 and worker.failed == 1
        async with session_scope(sessions) as session:
            assert (await session.get(Document, good_id)).status == DocumentStatus.ready

    async def test_an_empty_queue_is_a_no_op(self, sessions, ingestion, settings):
        worker = IngestWorker(sessions, ingestion, settings, name="w1")
        assert await worker.run_once() == 0

    async def test_queue_depth_reports_every_state(self, sessions, ingestion):
        async with session_scope(sessions) as session:
            await ingestion.register(
                session, tenant_id="acme", data=HANDBOOK, filename="handbook.md"
            )
        async with session_scope(sessions) as session:
            depth = await jobs.queue_depth(session)
        assert depth["queued"] == 1
        assert set(depth) >= {"queued", "running", "done", "failed"}


class TestBlobStores:
    async def test_database_store_round_trip(self, sessions):
        store = DatabaseBlobStore()
        async with session_scope(sessions) as session:
            digest = await store.put(session, tenant_id="acme", data=SECURITY_POLICY)
        async with session_scope(sessions) as session:
            assert await store.get(session, tenant_id="acme", digest=digest) == SECURITY_POLICY

    async def test_database_store_is_content_addressed(self, sessions):
        store = DatabaseBlobStore()
        async with session_scope(sessions) as session:
            a = await store.put(session, tenant_id="acme", data=SECURITY_POLICY)
            b = await store.put(session, tenant_id="acme", data=SECURITY_POLICY)
            assert a == b
        async with session_scope(sessions) as session:
            assert (await session.execute(select(func.count()).select_from(Blob))).scalar_one() == 1

    async def test_database_store_is_tenant_scoped(self, sessions):
        store = DatabaseBlobStore()
        async with session_scope(sessions) as session:
            digest = await store.put(session, tenant_id="acme", data=SECURITY_POLICY)
        async with session_scope(sessions) as session:
            with pytest.raises(NotFound):
                await store.get(session, tenant_id="globex", digest=digest)

    async def test_database_store_delete(self, sessions):
        store = DatabaseBlobStore()
        async with session_scope(sessions) as session:
            digest = await store.put(session, tenant_id="acme", data=SECURITY_POLICY)
        async with session_scope(sessions) as session:
            await store.delete(session, tenant_id="acme", digest=digest)
        async with session_scope(sessions) as session:
            with pytest.raises(NotFound):
                await store.get(session, tenant_id="acme", digest=digest)

    async def test_filesystem_store_round_trip(self, sessions, tmp_path):
        store = FilesystemBlobStore(tmp_path / "blobs")
        async with session_scope(sessions) as session:
            digest = await store.put(session, tenant_id="acme", data=SECURITY_POLICY)
            assert await store.get(session, tenant_id="acme", digest=digest) == SECURITY_POLICY

    async def test_filesystem_store_fans_out_directories(self, sessions, tmp_path):
        store = FilesystemBlobStore(tmp_path / "blobs")
        async with session_scope(sessions) as session:
            digest = await store.put(session, tenant_id="acme", data=SECURITY_POLICY)
        path = store.path_for("acme", digest)
        assert path.exists()
        assert path.parent.name == digest[2:4]

    async def test_filesystem_store_leaves_no_partial_files(self, sessions, tmp_path):
        store = FilesystemBlobStore(tmp_path / "blobs")
        async with session_scope(sessions) as session:
            await store.put(session, tenant_id="acme", data=SECURITY_POLICY)
        assert not list((tmp_path / "blobs").rglob("*.partial"))

    async def test_filesystem_store_sanitises_the_tenant_id(self, sessions, tmp_path):
        store = FilesystemBlobStore(tmp_path / "blobs")
        path = store.path_for("../../etc", "a" * 64)
        assert ".." not in path.parts

    async def test_filesystem_store_missing_blob(self, sessions, tmp_path):
        store = FilesystemBlobStore(tmp_path / "blobs")
        async with session_scope(sessions) as session:
            with pytest.raises(NotFound):
                await store.get(session, tenant_id="acme", digest="0" * 64)
