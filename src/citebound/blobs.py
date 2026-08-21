"""Where the uploaded bytes live until a worker gets to them.

Two implementations, both small, because the right answer depends on scale and
the interface is four methods either way.

:class:`DatabaseBlobStore` is the default. It keeps a deployment to one moving
part, and it makes the write atomic with the document row: there is no window
where a document exists and its bytes do not. It stops being a good idea
somewhere around the point where the average upload is tens of megabytes, since
every read pulls the whole thing through the connection.

:class:`FilesystemBlobStore` writes content-addressed files under a directory.
Fine for a single node or a shared volume, and it is what an S3 or SeaweedFS
implementation would look like: the same four methods with a different client.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from citebound.errors import NotFound
from citebound.models import Blob


def digest_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class BlobStore(ABC):
    @abstractmethod
    async def put(self, session: AsyncSession, *, tenant_id: str, data: bytes) -> str: ...

    @abstractmethod
    async def get(self, session: AsyncSession, *, tenant_id: str, digest: str) -> bytes: ...

    @abstractmethod
    async def delete(self, session: AsyncSession, *, tenant_id: str, digest: str) -> None: ...


class DatabaseBlobStore(BlobStore):
    """Bytes in a table, content-addressed per tenant."""

    async def put(self, session: AsyncSession, *, tenant_id: str, data: bytes) -> str:
        digest = digest_of(data)
        existing = (
            await session.execute(
                select(Blob.id).where(Blob.tenant_id == tenant_id, Blob.sha256 == digest)
            )
        ).scalar_one_or_none()
        if existing is None:
            session.add(Blob(tenant_id=tenant_id, sha256=digest, byte_size=len(data), content=data))
            await session.flush()
        return digest

    async def get(self, session: AsyncSession, *, tenant_id: str, digest: str) -> bytes:
        content = (
            await session.execute(
                select(Blob.content).where(Blob.tenant_id == tenant_id, Blob.sha256 == digest)
            )
        ).scalar_one_or_none()
        if content is None:
            raise NotFound(f"no stored content for {digest[:12]}")
        return bytes(content)

    async def delete(self, session: AsyncSession, *, tenant_id: str, digest: str) -> None:
        await session.execute(
            delete(Blob).where(Blob.tenant_id == tenant_id, Blob.sha256 == digest)
        )


class FilesystemBlobStore(BlobStore):
    """Content-addressed files under ``root/<tenant>/<ab>/<cd>/<digest>``.

    Fanned out two levels because a single directory with a hundred thousand
    entries is slow to list on most filesystems and unpleasant to work with by
    hand when something has gone wrong.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path_for(self, tenant_id: str, digest: str) -> Path:
        safe = "".join(ch for ch in tenant_id if ch.isalnum() or ch in "-_") or "default"
        return self.root / safe / digest[:2] / digest[2:4] / digest

    async def put(self, session: AsyncSession, *, tenant_id: str, data: bytes) -> str:
        digest = digest_of(data)
        target = self.path_for(tenant_id, digest)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            # Write then rename: a reader can never observe a half-written file,
            # and a crash mid-write leaves a temp file rather than a corrupt
            # blob that hashes to something it is not.
            temporary = target.with_suffix(".partial")
            temporary.write_bytes(data)
            temporary.replace(target)
        return digest

    async def get(self, session: AsyncSession, *, tenant_id: str, digest: str) -> bytes:
        target = self.path_for(tenant_id, digest)
        if not target.exists():
            raise NotFound(f"no stored content for {digest[:12]}")
        return target.read_bytes()

    async def delete(self, session: AsyncSession, *, tenant_id: str, digest: str) -> None:
        self.path_for(tenant_id, digest).unlink(missing_ok=True)
