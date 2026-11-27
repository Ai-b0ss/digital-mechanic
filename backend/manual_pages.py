"""Cited-pages-only manual text viewer router with strict session token verification."""

from __future__ import annotations

import re
from typing import Any

import anyio
from fastapi import APIRouter, Depends, Request
from fastapi import Path as PathParam
from pydantic import BaseModel, ConfigDict, Field

from backend.middleware import APIError, get_correlation_id, make_token_auth_dependency
from contracts.models import SessionState, StructuredDiagnosticSections, TicketDraft, TicketReference
from contracts.ports import EngineCapabilityPort, RetrieverPort, StateStorePort

_SAFE_DOCUMENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{1,63}$")
_INACTIVE_SESSION_STATES: frozenset[SessionState] = frozenset({SessionState.CANCELLED, SessionState.CLOSED})


def _collect_section_refs(sections: StructuredDiagnosticSections) -> list[TicketReference]:
    refs: list[TicketReference] = list(sections.citations)
    for item in sections.manual_checks:
        refs.extend(item.references)
    for item in sections.manual_repair_actions:
        refs.extend(item.references)
    for conflict in sections.source_conflicts:
        refs.append(conflict.source_a)
        refs.append(conflict.source_b)
    return refs


def _collect_draft_refs(draft: TicketDraft) -> list[TicketReference]:
    refs: list[TicketReference] = list(draft.references)
    for item in draft.operation_evidence:
        refs.extend(item.references)
    if draft.urgency_rationale.prohibition_reference is not None:
        refs.append(draft.urgency_rationale.prohibition_reference)
    return refs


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

        def _authorize_and_load() -> tuple[str, Any, Any, str]:
            session = state_store.get_chat_session(chat_id)
            if session is None or session.state in _INACTIVE_SESSION_STATES:
                return ("not_cited", None, None, "")

            if session.engine_model:
                try:
                    allowed_docs = {
                        m.document_id for m in capability_port.get_documents_for_engine(session.engine_model)
                    }
                except ValueError:
                    return ("not_cited", None, None, "")
                if clean_doc_id not in allowed_docs:
                    return ("not_cited", None, None, "")

            target_pair = (clean_doc_id, pdf_page)
            cited_in_current_ctx = False
            matching_refs: list[TicketReference] = []

            for msg in state_store.list_messages(chat_id):
                if msg.context_version != session.context_version:
                    continue
                if target_pair in msg.cited_pages:
                    cited_in_current_ctx = True
                if msg.sections is not None:
                    for ref in _collect_section_refs(msg.sections):
                        if (ref.document_id, ref.pdf_page) == target_pair:
                            cited_in_current_ctx = True
                            matching_refs.append(ref)

            if session.active_draft_id:
                active_draft = state_store.load_draft(chat_id, session.active_draft_id)
                if active_draft is not None and active_draft.context_version == session.context_version:
                    for ref in _collect_draft_refs(active_draft):
                        if (ref.document_id, ref.pdf_page) == target_pair:
                            cited_in_current_ctx = True
                            matching_refs.append(ref)

            if not cited_in_current_ctx or not matching_refs:
                return ("not_cited", None, None, "")

            manifest = retriever.get_index_manifest()
            active_index_version = manifest.index_version
            if not any(ref.index_version == active_index_version for ref in matching_refs):
                return ("stale_index", None, None, active_index_version)

            page_obj = retriever.get_page_text(clean_doc_id, pdf_page)
            manual_rec = capability_port.get_manual_record(clean_doc_id)

            # Guard against concurrent /select or /cancel completing while loading page content.
            latest_session = state_store.get_chat_session(chat_id)
            if (
                latest_session is None
                or latest_session.state in _INACTIVE_SESSION_STATES
                or latest_session.context_version != session.context_version
            ):
                return ("not_cited", None, None, "")

            if page_obj is None:
                return ("not_found", None, manual_rec, active_index_version)
            return ("ok", page_obj, manual_rec, active_index_version)

        status_tag, page, manual_record, index_version = await anyio.to_thread.run_sync(_authorize_and_load)
        if status_tag == "not_cited":
            raise APIError(
                status_code=403,
                code="MANUAL_PAGE_NOT_CITED",
                message_ru="Доступ к странице руководства запрещён: страница не цитировалась в текущей сессии.",
                retryable=False,
                details={"document_id": clean_doc_id, "pdf_page": pdf_page},
            )
        if status_tag == "stale_index":
            raise APIError(
                status_code=409,
                code="MANUAL_INDEX_VERSION_MISMATCH",
                message_ru=(
                    "Снимок индекса руководств обновился: "
                    "повторите диагностику для получения актуального источника."
                ),
                retryable=True,
                details={
                    "document_id": clean_doc_id,
                    "pdf_page": pdf_page,
                    "active_index_version": index_version,
                },
            )
        if status_tag == "not_found" or page is None:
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
