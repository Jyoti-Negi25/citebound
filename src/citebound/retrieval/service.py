"""Hybrid retrieval: two rankers, one fused shortlist."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from citebound.embeddings.base import Embedder
from citebound.retrieval.fusion import DEFAULT_K, reciprocal_rank_fusion
from citebound.store.base import ChunkStore, Passage

#: How deep to go in each ranker before fusing. Wider than the returned limit on
#: purpose: a passage the vector side ranks 30th and the lexical side ranks 2nd
#: is exactly the kind of result hybrid retrieval exists to surface, and a
#: candidate pool the same size as the output would never see it.
DEFAULT_CANDIDATES = 40


@dataclass(frozen=True, slots=True)
class Hit:
    """A retrieved passage with its fused score and where each ranker put it."""

    passage: Passage
    score: float
    ranks: dict[str, int]

    @property
    def found_by_both(self) -> bool:
        return len(self.ranks) > 1


class Retriever:
    """Runs vector and lexical search and fuses the results by rank.

    Args:
        store: Where the chunks live.
        embedder: Must be the same backend and dimension the chunks were
            written with; the store raises rather than returning nonsense if it
            is not.
        candidates: Depth of each ranker before fusion.
        rrf_k: Rank damping. See :mod:`citebound.retrieval.fusion`.
        weights: Per-ranker multipliers, for example
            ``{"vector": 1.0, "lexical": 0.6}`` when the embeddings are known to
            be good and the corpus is full of near-duplicate boilerplate.
    """

    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        *,
        candidates: int = DEFAULT_CANDIDATES,
        rrf_k: int = DEFAULT_K,
        weights: dict[str, float] | None = None,
    ) -> None:
        if candidates < 1:
            raise ValueError("candidates must be at least 1")
        self.store = store
        self.embedder = embedder
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.weights = weights or {}

    async def search(
        self, session: AsyncSession, *, tenant_id: str, query: str, limit: int = 8
    ) -> list[Hit]:
        if not query.strip():
            return []

        # Sequential, not concurrent. An AsyncSession is a single connection and
        # is not safe to use from two tasks at once; gathering these would work
        # in tests and corrupt state under load.
        vector_hits = await self.store.vector_search(
            session,
            tenant_id=tenant_id,
            query=self.embedder.embed_query(query),
            limit=self.candidates,
        )
        lexical_hits = await self.store.lexical_search(
            session, tenant_id=tenant_id, query=query, limit=self.candidates
        )

        fused = reciprocal_rank_fusion(
            {
                "vector": [hit.chunk_id for hit in vector_hits],
                "lexical": [hit.chunk_id for hit in lexical_hits],
            },
            k=self.rrf_k,
            weights=self.weights,
            limit=limit,
        )
        if not fused:
            return []

        passages = await self.store.fetch_passages(
            session, tenant_id=tenant_id, chunk_ids=[item.doc_id for item in fused]
        )
        by_id = {passage.chunk_id: passage for passage in passages}
        return [
            Hit(passage=by_id[item.doc_id], score=item.score, ranks=item.ranks)
            for item in fused
            if item.doc_id in by_id
        ]
