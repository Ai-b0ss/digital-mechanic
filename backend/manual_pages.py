"""Cited-pages-only manual text viewer router with strict session token verification."""

from __future__ import annotations

import re
from typing import Any

import anyio
from fastapi import APIRouter, Depends, Request
from fastapi import Path as PathParam
from pydantic import BaseModel, ConfigDict, Field

from backend.middleware import APIError, get_correlation_id, make_token_auth_dependency
from contracts.ports import EngineCapabilityPort, RetrieverPort, StateStorePort

_SAFE_DOCUMENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{1,63}$")


class ManualPageResponse(BaseModel):
    """Structured text and metadata view of a manual page cited in the active chat."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    manual: str
    engine_group: str
    pdf_page: int = Field(..., ge=1)
    text: str
    tables: list[dict[str, Any]] = Field(default_factory=list)
    extraction_mode: str
    numeric_norms_eligible: bool
    has_visual_diagram: bool = False
    diagram_labels: list[str] = Field(default_factory=list)
    total_pages: int | None = None
    index_version: str
    correlation_id: str


def create_manual_pages_router(
    *,
    state_store: StateStorePort,
    retriever: RetrieverPort,
    capability_port: EngineCapabilityPort,
) -> APIRouter:
    """Create the cited-pages-only manual viewer router (text/metadata only, no image route)."""
    router = APIRouter(tags=["manuals"])
    require_token = make_token_auth_dependency(state_store)

    @router.get(
        "/api/v1/manuals/{document_id}/pages/{pdf_page}",
        response_model=ManualPageResponse,
    )
    async def get_cited_manual_page(
        request: Request,
        document_id: str = PathParam(..., min_length=2, max_length=64),
        pdf_page: int = PathParam(..., ge=1),
        chat_id: str = Depends(require_token),
    ) -> ManualPageResponse:
        clean_doc_id = document_id.strip()
        if ".." in clean_doc_id or not _SAFE_DOCUMENT_ID_RE.match(clean_doc_id):
            raise APIError(
                status_code=403,
                code="MANUAL_PAGE_NOT_CITED",
                message_ru="Доступ разрешён только к страницам руководств, процитированным в текущей сессии.",
                retryable=False,
                details={"document_id": document_id, "pdf_page": pdf_page},
            )

        is_cited = await anyio.to_thread.run_sync(
            state_store.is_page_cited_in_chat,
            chat_id,
            clean_doc_id,
            pdf_page,
        )
        if not is_cited:
            raise APIError(
                status_code=403,
                code="MANUAL_PAGE_NOT_CITED",
                message_ru="Доступ к странице руководства запрещён: страница не цитировалась в текущей сессии.",
                retryable=False,
                details={"document_id": clean_doc_id, "pdf_page": pdf_page},
            )

        def _load_page_bundle() -> tuple[Any, Any, str]:
            page_obj = retriever.get_page_text(clean_doc_id, pdf_page)
            manual_rec = capability_port.get_manual_record(clean_doc_id)
            manifest = retriever.get_index_manifest()
            return page_obj, manual_rec, manifest.index_version

        page, manual_record, index_version = await anyio.to_thread.run_sync(_load_page_bundle)
        if page is None:
            raise APIError(
                status_code=404,
                code="MANUAL_PAGE_NOT_FOUND",
                message_ru="Процитированная страница отсутствует в активном снимке индекса руководств.",
                retryable=False,
                details={"document_id": clean_doc_id, "pdf_page": pdf_page},
            )

        return ManualPageResponse(
            document_id=page.document_id,
            manual=page.manual_citation,
            engine_group=page.engine_group,
            pdf_page=page.pdf_page,
            text=page.text,
            tables=list(page.tables),
            extraction_mode=page.extraction_mode,
            numeric_norms_eligible=page.numeric_norms_eligible,
            has_visual_diagram=page.has_visual_diagram,
            diagram_labels=list(page.diagram_labels),
            total_pages=manual_record.pages if manual_record is not None else None,
            index_version=index_version,
            correlation_id=get_correlation_id(request),
        )

    return router
