"""Retrieval without an answer.

Worth exposing separately. When an answer looks wrong the first question is
always whether retrieval found the right passage, and being able to ask that
directly turns a vague complaint into a reproducible one. The ``ranks`` field on
each passage is there for the same reason: it shows which of the two rankers
found it and where they put it.
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Query

from citebound.api.deps import ServicesDep, SessionDep, TenantDep
from citebound.schemas import PassageOut, SearchResponse

router = APIRouter(tags=["search"])


@router.get("/search", response_model=SearchResponse)
async def search(
    session: SessionDep,
    tenant: TenantDep,
    services: ServicesDep,
    q: str = Query(min_length=1, max_length=2000),
    limit: int = Query(default=8, ge=1, le=50),
) -> SearchResponse:
    started = time.perf_counter()
    hits = await services.retriever.search(session, tenant_id=tenant, query=q, limit=limit)
    return SearchResponse(
        query=q,
        passages=[
            PassageOut(
                chunk_id=hit.passage.chunk_id,
                document_id=hit.passage.document_id,
                document_title=hit.passage.document_title,
                heading=hit.passage.heading_path,
                page=hit.passage.page,
                char_start=hit.passage.char_start,
                char_end=hit.passage.char_end,
                text=hit.passage.text,
                score=hit.score,
                ranks=hit.ranks,
            )
            for hit in hits
        ],
        took_ms=int((time.perf_counter() - started) * 1000),
    )
