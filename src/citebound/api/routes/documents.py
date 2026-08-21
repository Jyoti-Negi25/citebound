"""Upload, list, inspect and delete documents."""

from __future__ import annotations

from fastapi import APIRouter, File, Query, UploadFile, status
from sqlalchemy import delete as sql_delete
from sqlalchemy import func, select

from citebound.api.deps import ServicesDep, SessionDep, TenantDep
from citebound.errors import NotFound
from citebound.models import Document, IngestJob
from citebound.schemas import DocumentList, DocumentOut, UploadResponse

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload(
    session: SessionDep,
    tenant: TenantDep,
    services: ServicesDep,
    file: UploadFile = File(...),  # noqa: B008 - FastAPI's declaration style
) -> UploadResponse:
    """Accept a file and queue it for ingestion.

    202, not 201: the document row exists when this returns but its chunks do
    not, and the status field says so. Returning 201 would imply the document is
    searchable, and a client that immediately queried for it would get nothing
    and reasonably conclude the upload failed.
    """
    data = await file.read()
    document, created = await services.ingestion.register(
        session,
        tenant_id=tenant,
        data=data,
        filename=file.filename or "upload",
        content_type=file.content_type or "",
    )
    return UploadResponse(document=DocumentOut.model_validate(document), created=created)


@router.get("", response_model=DocumentList)
async def list_documents(
    session: SessionDep,
    tenant: TenantDep,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    document_status: str | None = Query(default=None, alias="status"),
) -> DocumentList:
    conditions = [Document.tenant_id == tenant]
    if document_status:
        conditions.append(Document.status == document_status)

    total = (
        await session.execute(select(func.count()).select_from(Document).where(*conditions))
    ).scalar_one()
    rows = (
        await session.execute(
            select(Document)
            .where(*conditions)
            .order_by(Document.created_at.desc(), Document.id)
            .limit(limit)
            .offset(offset)
        )
    ).scalars()

    return DocumentList(
        documents=[DocumentOut.model_validate(row) for row in rows],
        total=int(total),
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(session: SessionDep, tenant: TenantDep, document_id: str) -> DocumentOut:
    document = await _owned(session, tenant, document_id)
    return DocumentOut.model_validate(document)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    session: SessionDep, tenant: TenantDep, services: ServicesDep, document_id: str
) -> None:
    document = await _owned(session, tenant, document_id)
    digest = document.sha256

    await services.ingestion.store.drop_document(session, tenant_id=tenant, document_id=document_id)
    await session.execute(sql_delete(IngestJob).where(IngestJob.document_id == document_id))
    await session.delete(document)
    await session.flush()

    # The blob is shared by content hash, so it can only go once nothing else
    # points at it. Deleting it unconditionally would break a second document
    # that happens to be byte-identical.
    remaining = (
        await session.execute(
            select(func.count())
            .select_from(Document)
            .where(Document.tenant_id == tenant, Document.sha256 == digest)
        )
    ).scalar_one()
    if not remaining:
        await services.ingestion.blobs.delete(session, tenant_id=tenant, digest=digest)


async def _owned(session: SessionDep, tenant: str, document_id: str) -> Document:
    """Fetch a document, scoped to the tenant.

    The tenant filter is in the query rather than checked afterwards. Loading by
    primary key and then comparing is the same code one refactor away from
    forgetting the comparison, and the failure mode is cross-tenant disclosure.
    """
    document = (
        await session.execute(
            select(Document).where(Document.id == document_id, Document.tenant_id == tenant)
        )
    ).scalar_one_or_none()
    if document is None:
        # Deliberately identical to the response for a document that never
        # existed. A 403 here would confirm the id is real to someone guessing.
        raise NotFound(f"no document {document_id}")
    return document
