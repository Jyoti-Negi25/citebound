"""SQLAlchemy-backed storage for both Postgres and SQLite.

The two backends differ in exactly two places, and both are here rather than
smeared through the retriever:

*Vector search.* Postgres uses pgvector's cosine-distance operator with an index
behind it. Everywhere else, the vectors are loaded and the similarity is a numpy
matrix multiply. That is a full scan of the tenant's corpus on every query, and
the docstring on the method says so; it is fine for a test suite and a demo and
it is not a production strategy.

*Lexical search.* Postgres uses ``ts_rank_cd`` over a GIN index. Everywhere else
it is the BM25 implementation in this package, over an in-memory index cached
per tenant and dropped on write.

These two do not merely score differently. They disagree about what a match
*is*. ``plainto_tsquery`` is conjunctive, so "refund window" requires both terms
and returns nothing when a passage has only one. BM25 is disjunctive and happily
ranks a passage containing just "refund". Postgres also stems, so "refund"
reaches "refunds"; the BM25 index does not. Both behaviours are pinned by tests.

That is the strongest argument for fusing by rank rather than by score: two
rankers that disagree on recall *and* on scale cannot be usefully combined by
normalising and adding, but their orderings still carry information.
"""

from __future__ import annotations

import numpy as np
from sqlalchemy import Float, bindparam, delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from citebound.chunking import Chunk
from citebound.models import Chunk as ChunkRow
from citebound.models import Document as DocumentRow
from citebound.retrieval.bm25 import BM25Index
from citebound.store.base import ChunkStore, Passage, ScoredId


class SqlChunkStore(ChunkStore):
    def __init__(self, *, dialect: str) -> None:
        self.dialect = dialect
        self._bm25: dict[str, BM25Index] = {}

    @property
    def is_postgres(self) -> bool:
        return self.dialect == "postgresql"

    # ----------------------------------------------------------------- write

    async def add_chunks(
        self,
        session: AsyncSession,
        *,
        document_id: str,
        tenant_id: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"got {len(chunks)} chunks and {len(embeddings)} embeddings; "
                "a mismatch here would silently attach the wrong vector to a passage"
            )
        session.add_all(
            [
                ChunkRow(
                    document_id=document_id,
                    tenant_id=tenant_id,
                    ordinal=ordinal,
                    text=chunk.text,
                    heading_path=chunk.heading,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    page=chunk.page,
                    token_count=chunk.token_count,
                    embedding=vector,
                )
                for ordinal, (chunk, vector) in enumerate(zip(chunks, embeddings, strict=True))
            ]
        )
        await session.flush()
        self.invalidate(tenant_id)
        return len(chunks)

    async def drop_document(
        self, session: AsyncSession, *, tenant_id: str, document_id: str
    ) -> None:
        await session.execute(
            delete(ChunkRow).where(
                ChunkRow.document_id == document_id, ChunkRow.tenant_id == tenant_id
            )
        )
        self.invalidate(tenant_id)

    def invalidate(self, tenant_id: str) -> None:
        self._bm25.pop(tenant_id, None)

    # ---------------------------------------------------------------- search

    async def vector_search(
        self, session: AsyncSession, *, tenant_id: str, query: list[float], limit: int
    ) -> list[ScoredId]:
        if self.is_postgres:
            return await self._pg_vector_search(session, tenant_id, query, limit)
        return await self._scan_vector_search(session, tenant_id, query, limit)

    async def lexical_search(
        self, session: AsyncSession, *, tenant_id: str, query: str, limit: int
    ) -> list[ScoredId]:
        if self.is_postgres:
            return await self._pg_lexical_search(session, tenant_id, query, limit)
        index = await self._bm25_index(session, tenant_id)
        return [ScoredId(hit.doc_id, hit.score) for hit in index.search(query, limit)]

    async def fetch_passages(
        self, session: AsyncSession, *, tenant_id: str, chunk_ids: list[str]
    ) -> list[Passage]:
        """Load the shortlist, preserving the order it was given in.

        SQL has no obligation to return rows in the order of an ``IN`` list, and
        the caller's order *is* the ranking, so it is restored here rather than
        left to chance.
        """
        if not chunk_ids:
            return []
        rows = (
            await session.execute(
                select(
                    ChunkRow.id,
                    ChunkRow.document_id,
                    DocumentRow.title,
                    ChunkRow.ordinal,
                    ChunkRow.text,
                    ChunkRow.heading_path,
                    ChunkRow.page,
                    ChunkRow.char_start,
                    ChunkRow.char_end,
                )
                .join(DocumentRow, DocumentRow.id == ChunkRow.document_id)
                .where(ChunkRow.tenant_id == tenant_id, ChunkRow.id.in_(chunk_ids))
            )
        ).all()

        by_id = {row[0]: Passage(*row) for row in rows}
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    # -------------------------------------------------------- postgres paths
    #
    # Built as Core constructs rather than raw text(), which matters for more
    # than tidiness: a hand-written "FROM chunks" ignores SQLAlchemy's schema
    # translation, so the same statement that works against the default schema
    # silently fails against a translated one. Going through the mapped table
    # keeps the query and the metadata in agreement.

    async def _pg_vector_search(
        self, session: AsyncSession, tenant_id: str, query: list[float], limit: int
    ) -> list[ScoredId]:
        # The literal text form of a vector is bound as a parameter and cast, so
        # this stays a prepared statement rather than string interpolation.
        literal = "[" + ",".join(f"{value:.8f}" for value in query) + "]"
        distance = ChunkRow.embedding.op("<=>", return_type=Float)(text("CAST(:vector AS vector)"))
        statement = (
            select(ChunkRow.id, (1 - distance).label("score"))
            .where(ChunkRow.tenant_id == tenant_id, ChunkRow.embedding.is_not(None))
            .order_by(distance)
            .limit(limit)
        )
        rows = (await session.execute(statement, {"vector": literal})).all()
        return [ScoredId(row[0], float(row[1])) for row in rows]

    async def _pg_lexical_search(
        self, session: AsyncSession, tenant_id: str, query: str, limit: int
    ) -> list[ScoredId]:
        document = func.to_tsvector(text("'english'"), ChunkRow.text)
        search = func.plainto_tsquery(text("'english'"), bindparam("query", value=query))
        score = func.ts_rank_cd(document, search)
        statement = (
            select(ChunkRow.id, score.label("score"))
            .where(ChunkRow.tenant_id == tenant_id, document.op("@@")(search))
            .order_by(score.desc(), ChunkRow.id)
            .limit(limit)
        )
        rows = (await session.execute(statement)).all()
        return [ScoredId(row[0], float(row[1])) for row in rows]

    # --------------------------------------------------------- generic paths

    async def _scan_vector_search(
        self, session: AsyncSession, tenant_id: str, query: list[float], limit: int
    ) -> list[ScoredId]:
        """Cosine similarity over every vector the tenant owns.

        A full scan. Acceptable at the scale SQLite is used for here, and the
        reason ``/readyz`` warns when the service is not on Postgres.
        """
        rows = (
            await session.execute(
                select(ChunkRow.id, ChunkRow.embedding).where(
                    ChunkRow.tenant_id == tenant_id, ChunkRow.embedding.is_not(None)
                )
            )
        ).all()
        if not rows:
            return []

        ids = [row[0] for row in rows]
        matrix = np.asarray([row[1] for row in rows], dtype=np.float64)
        vector = np.asarray(query, dtype=np.float64)
        if matrix.shape[1] != vector.shape[0]:
            raise ValueError(
                f"stored vectors are {matrix.shape[1]}-dimensional but the query is "
                f"{vector.shape[0]}-dimensional; the embedding backend or its "
                "dimension changed without a re-index"
            )

        # Both sides are unit length by the Embedder contract, so a dot product
        # is the cosine and no per-row normalisation is needed.
        scores = matrix @ vector
        top = np.argsort(-scores)[:limit]
        return [ScoredId(ids[int(i)], float(scores[int(i)])) for i in top]

    async def _bm25_index(self, session: AsyncSession, tenant_id: str) -> BM25Index:
        cached = self._bm25.get(tenant_id)
        if cached is not None:
            return cached
        rows = (
            await session.execute(
                select(ChunkRow.id, ChunkRow.text).where(ChunkRow.tenant_id == tenant_id)
            )
        ).all()
        index = BM25Index.build((row[0], row[1]) for row in rows)
        self._bm25[tenant_id] = index
        return index
