"""From uploaded bytes to searchable chunks."""

from __future__ import annotations

import hashlib
import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from citebound import jobs
from citebound.blobs import BlobStore, DatabaseBlobStore
from citebound.chunking import chunk_document
from citebound.config import Settings, get_settings
from citebound.embeddings.base import Embedder
from citebound.errors import NotFound, PayloadTooLarge
from citebound.extract import extract
from citebound.models import Document, DocumentStatus, IngestJob
from citebound.store.base import ChunkStore

log = logging.getLogger(__name__)


class IngestionService:
    """Registers uploads and turns them into chunks.

    Split in two on purpose. :meth:`register` is cheap, synchronous with the
    request, and does nothing that can take an unbounded amount of time.
    :meth:`process` does the extraction and the embedding calls, and runs in a
    worker. A 200-page PDF against a rate-limited embeddings API is minutes of
    work; holding an HTTP request open for it is how uploads start timing out at
    exactly the size where they matter.
    """

    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        settings: Settings | None = None,
        blobs: BlobStore | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.settings = settings or get_settings()
        self.blobs = blobs or DatabaseBlobStore()

    async def register(
        self,
        session: AsyncSession,
        *,
        tenant_id: str,
        data: bytes,
        filename: str,
        content_type: str = "",
        metadata: dict[str, object] | None = None,
    ) -> tuple[Document, bool]:
        """Store the upload and queue it. Returns ``(document, created)``.

        Re-uploading identical bytes returns the existing document rather than a
        duplicate. The hash is scoped to the tenant, so one tenant cannot learn
        whether another already holds a file by watching for a dedupe hit.
        """
        if len(data) > self.settings.max_upload_bytes:
            raise PayloadTooLarge(
                f"{filename} is {len(data)} bytes; the limit is {self.settings.max_upload_bytes}",
                detail={"size": len(data), "limit": self.settings.max_upload_bytes},
            )
        if not data:
            raise PayloadTooLarge(f"{filename} is empty", detail={"size": 0})

        digest = hashlib.sha256(data).hexdigest()
        existing = (
            await session.execute(
                select(Document).where(Document.tenant_id == tenant_id, Document.sha256 == digest)
            )
        ).scalar_one_or_none()
        if existing is not None:
            return existing, False

        document = Document(
            tenant_id=tenant_id,
            title=filename,
            source_name=filename,
            content_type=content_type or "application/octet-stream",
            byte_size=len(data),
            sha256=digest,
            status=DocumentStatus.pending,
            doc_metadata=dict(metadata or {}),
        )
        session.add(document)
        await session.flush()
        # Bytes first, then the job. Enqueuing before the content is durable
        # would let a worker pick the job up and find nothing to read.
        await self.blobs.put(session, tenant_id=tenant_id, data=data)
        await jobs.enqueue(session, document)
        return document, True

    async def process(
        self, session: AsyncSession, *, document_id: str, data: bytes | None = None
    ) -> int:
        """Extract, chunk, embed and store. Returns the chunk count.

        ``data`` is optional; when it is not supplied the bytes are read back
        from the blob store, which is the path a worker takes.
        """
        document = await session.get(Document, document_id)
        if document is None:
            raise NotFound(f"document {document_id} is gone")
        if data is None:
            data = await self.blobs.get(
                session, tenant_id=document.tenant_id, digest=document.sha256
            )

        extracted = extract(data, filename=document.source_name, content_type=document.content_type)
        chunks = chunk_document(
            extracted,
            target_tokens=self.settings.chunk_tokens,
            overlap_tokens=self.settings.chunk_overlap_tokens,
        )
        if not chunks:
            log.warning("document %s produced no chunks", document_id)
            document.title = extracted.title or document.title
            return 0

        # Re-ingestion has to clear the old chunks first. Without this, a
        # reprocessed document would be indexed twice and every one of its
        # passages would appear in results in duplicate.
        await self.store.drop_document(
            session, tenant_id=document.tenant_id, document_id=document_id
        )

        vectors = self.embedder.embed_documents([chunk.text for chunk in chunks])
        count = await self.store.add_chunks(
            session,
            document_id=document_id,
            tenant_id=document.tenant_id,
            chunks=chunks,
            embeddings=vectors,
        )

        document.title = extracted.title or document.title
        document.doc_metadata = {
            **document.doc_metadata,
            **extracted.metadata,
            "pages": extracted.n_pages or None,
            "characters": len(extracted.text),
        }
        return count

    async def run_job(
        self, session: AsyncSession, job: IngestJob, data: bytes | None = None
    ) -> int:
        """Process one job, recording success or failure on it.

        Returns ``-1`` on failure rather than raising. That looks evasive and is
        deliberate: the failure has just been *written* to the job row, and
        letting the exception escape would roll the enclosing transaction back
        and erase the very record of what went wrong. The caller learns about
        the failure from the return value and from ``job.state``.
        """
        # Read before anything can fail: a rollback expires every loaded object,
        # and touching an expired attribute afterwards triggers a lazy refresh
        # from inside exception handling, which is where greenlet errors come
        # from in async SQLAlchemy.
        job_id, document_id = job.id, job.document_id
        try:
            count = await self.process(session, document_id=document_id, data=data)
        except Exception as exc:
            log.warning("ingestion failed for document %s: %s", document_id, exc, exc_info=True)
            # The partial work has to go before the failure is recorded, or the
            # rollback of one would take the other with it.
            await session.rollback()
            fresh = await session.get(IngestJob, job_id)
            if fresh is not None:
                await jobs.fail(session, fresh, error=f"{type(exc).__name__}: {exc}")
            return -1
        await jobs.complete(session, job, chunk_count=count)
        return count
