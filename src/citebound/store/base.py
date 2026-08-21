"""The storage interface retrieval sits on."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from citebound.chunking import Chunk


@dataclass(frozen=True, slots=True)
class Passage:
    """A stored chunk, joined to enough of its document to be cited."""

    chunk_id: str
    document_id: str
    document_title: str
    ordinal: int
    text: str
    heading_path: str
    page: int | None
    char_start: int
    char_end: int


@dataclass(frozen=True, slots=True)
class ScoredId:
    chunk_id: str
    score: float


class ChunkStore(ABC):
    """Writes chunks and answers the two half-queries the retriever fuses.

    Both search methods return *ranked ids with scores*, not passages. The
    scores from the two are not on a comparable scale and are never added
    together; fusion reads positions only. Bodies are fetched once, for the
    fused shortlist, rather than for every candidate either ranker proposed.
    """

    @abstractmethod
    async def add_chunks(
        self,
        session: AsyncSession,
        *,
        document_id: str,
        tenant_id: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> int: ...

    @abstractmethod
    async def vector_search(
        self, session: AsyncSession, *, tenant_id: str, query: list[float], limit: int
    ) -> list[ScoredId]: ...

    @abstractmethod
    async def lexical_search(
        self, session: AsyncSession, *, tenant_id: str, query: str, limit: int
    ) -> list[ScoredId]: ...

    @abstractmethod
    async def fetch_passages(
        self, session: AsyncSession, *, tenant_id: str, chunk_ids: list[str]
    ) -> list[Passage]: ...

    @abstractmethod
    async def drop_document(
        self, session: AsyncSession, *, tenant_id: str, document_id: str
    ) -> None: ...

    def invalidate(self, tenant_id: str) -> None:
        """Tell the store a tenant's corpus changed. No-op unless it caches."""
        return None
