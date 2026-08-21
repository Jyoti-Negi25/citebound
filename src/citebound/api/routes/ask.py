"""Question answering."""

from __future__ import annotations

import time

from fastapi import APIRouter, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from citebound.api.deps import ServicesDep, SessionDep, TenantDep
from citebound.db import session_scope
from citebound.errors import NoEvidence
from citebound.models import QueryLog
from citebound.retrieval.service import Hit
from citebound.schemas import AnswerResponse, AskRequest, CitationOut

router = APIRouter(tags=["ask"])


@router.post("/ask", response_model=AnswerResponse)
async def ask(
    request: Request,
    session: SessionDep,
    tenant: TenantDep,
    services: ServicesDep,
    body: AskRequest,
) -> AnswerResponse:
    """Answer a question from the tenant's documents, with citations.

    Returns 422 when nothing relevant was retrieved, rather than an answer with
    an empty citation list. That is the one behaviour this service exists to
    guarantee: an unsupported answer is worse than no answer, because it is
    indistinguishable from a supported one until someone checks.
    """
    started = time.perf_counter()
    settings = services.settings
    limit = body.max_passages or settings.max_context_chunks

    hits = await services.retriever.search(
        session, tenant_id=tenant, query=body.question, limit=limit
    )
    if body.document_ids:
        wanted = set(body.document_ids)
        hits = [hit for hit in hits if hit.passage.document_id in wanted]

    # The floor is applied after fusion, so it is a threshold on the combined
    # evidence rather than on either ranker's opinion alone.
    hits = [hit for hit in hits if hit.score >= settings.relevance_floor]

    top_score = hits[0].score if hits else 0.0
    sessions = request.app.state.sessions
    try:
        answer = services.answerer.answer(body.question, hits)
    except NoEvidence:
        await _log_query(sessions, tenant, body.question, hits, top_score, started, answered=False)
        raise

    await _log_query(sessions, tenant, body.question, hits, top_score, started, answered=True)
    return AnswerResponse(
        question=body.question,
        answer=answer.text,
        citations=[
            CitationOut(
                marker=citation.marker,
                chunk_id=citation.chunk_id,
                document_id=citation.document_id,
                document_title=citation.document_title,
                heading=citation.heading,
                page=citation.page,
                char_start=citation.char_start,
                char_end=citation.char_end,
                quote=citation.quote,
                locator=citation.locator,
            )
            for citation in answer.citations
        ],
        backend=answer.backend,
        model=answer.model,
        usage=answer.usage,
        took_ms=int((time.perf_counter() - started) * 1000),
    )


async def _log_query(
    sessions: async_sessionmaker[AsyncSession],
    tenant: str,
    question: str,
    hits: list[Hit],
    top_score: float,
    started: float,
    *,
    answered: bool,
) -> None:
    """Record what was retrieved, including for questions that were refused.

    In its own transaction, deliberately. A refusal raises, the request-scoped
    session rolls back, and a log row written on that session would go with it,
    so the half of the traffic most worth analysing would never be recorded.

    The refusals are that half. A cluster of unanswerable questions on one topic
    is a gap in the corpus, and it is invisible if only answers are logged.
    """
    async with session_scope(sessions) as session:
        session.add(
            QueryLog(
                tenant_id=tenant,
                question=question[:4000],
                chunk_ids=[hit.passage.chunk_id for hit in hits],
                scores=[round(hit.score, 6) for hit in hits],
                top_score=top_score,
                answered=int(answered),
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        )
