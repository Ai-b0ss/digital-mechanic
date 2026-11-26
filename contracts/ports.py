"""Layer-1 synchronous Protocol ports decoupling domain layers."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from contracts.models import (
    AttemptRecord,
    CapabilityStatus,
    ChatMessage,
    ChatSession,
    EvidenceChunk,
    FaultType,
    GroundedItem,
    IndexedPage,
    IndexManifest,
    LLMResponse,
    ManualRecord,
    MLDiagnosis,
    RetrievalResult,
    SessionState,
    SessionSummary,
    SourceConflict,
    StructuredDiagnosticSections,
    SubmissionRecord,
    SubmissionStatus,
    TicketDraft,
    TOiRTicketResponse,
    VehicleCard,
    VerificationResult,
)


@runtime_checkable
class FleetCatalogPort(Protocol):
    """Read-only fleet vehicle, session, and fault-type catalog."""

    def list_vehicles(self) -> list[VehicleCard]: ...

    def get_vehicle(self, vehicle_id: str) -> VehicleCard | None: ...

    def list_sessions(self, vehicle_id: str) -> list[SessionSummary]: ...

    def get_fault_type(self, code: str) -> FaultType | None: ...

    def list_fault_types(self) -> list[FaultType]: ...


@runtime_checkable
class MLClientPort(Protocol):
    """Synchronous client for the external acoustic ML diagnosis service."""

    def diagnose(self, vehicle_id: str, session_id: str) -> MLDiagnosis: ...

    def health_check(self) -> bool: ...


@runtime_checkable
class TOiRClientPort(Protocol):
    """Synchronous zero-retry client for TOiR ticket submission."""

    def create_ticket(self, payload: dict[str, Any]) -> TOiRTicketResponse: ...

    def health_check(self) -> bool: ...


@runtime_checkable
class StateStorePort(Protocol):
    """Transactional session, draft, submission ledger, and attempt storage."""

    def create_chat_session(self) -> tuple[ChatSession, str]: ...

    def authenticate_token(self, raw_token: str) -> str | None: ...

    def verify_chat_token(self, chat_id: str, raw_token: str) -> bool: ...

    def get_chat_session(self, chat_id: str) -> ChatSession | None: ...

    def transition_state(
        self,
        chat_id: str,
        new_state: SessionState,
        *,
        expected_context_version: int,
        increment_context: bool = False,
        vehicle_id: str | None = None,
        session_id: str | None = None,
        engine_model: str | None = None,
        active_draft_id: str | None = None,
    ) -> ChatSession: ...

    def append_message(self, chat_id: str, message: ChatMessage) -> ChatMessage: ...

    def list_messages(self, chat_id: str) -> list[ChatMessage]: ...

    def is_page_cited_in_chat(self, chat_id: str, document_id: str, pdf_page: int) -> bool: ...

    def save_draft(self, draft: TicketDraft) -> TicketDraft: ...

    def load_draft(self, chat_id: str, draft_id: str) -> TicketDraft | None: ...

    def patch_draft(
        self,
        chat_id: str,
        draft_id: str,
        expected_version: int,
        expected_version_hash: str,
        patched: TicketDraft,
    ) -> TicketDraft: ...

    def acquire_submission_lock(
        self,
        chat_id: str,
        draft: TicketDraft,
        idempotency_key: str,
        correlation_id: str,
    ) -> SubmissionRecord: ...

    def finalize_submission(
        self,
        submission_id: str,
        lease_generation: int,
        status: SubmissionStatus,
        *,
        external_ticket_id: str | None = None,
        http_status: int | None = None,
        error_code: str | None = None,
    ) -> SubmissionRecord: ...

    def recover_orphaned_submissions(self) -> int: ...

    def list_submitted_tickets_for_vehicle(self, vehicle_id: str) -> list[SubmissionRecord]: ...

    def record_attempt(self, record: AttemptRecord) -> None: ...

    def list_attempts(self, scenario_id: str | None = None) -> list[AttemptRecord]: ...

    def close_all(self) -> None: ...


@runtime_checkable
class EngineCapabilityPort(Protocol):
    """Leaf port mapping engine models to groups, manuals, and fault applicability."""

    def get_engine_group(self, engine_model: str) -> str: ...

    def get_documents_for_engine(self, engine_model: str) -> tuple[ManualRecord, ...]: ...

    def get_capability_status(self, engine_model: str, fault_code: str) -> CapabilityStatus: ...

    def get_manual_record(self, document_id: str) -> ManualRecord | None: ...


@runtime_checkable
class RetrieverPort(Protocol):
    """Engine-locked manual retrieval and page lookup."""

    def search(
        self,
        engine_model: str,
        query: str,
        fault_code: str | None = None,
        top_k: int = 6,
    ) -> RetrievalResult: ...

    def get_page_text(self, document_id: str, pdf_page: int) -> IndexedPage | None: ...

    def get_index_manifest(self) -> IndexManifest: ...


@runtime_checkable
class VerifierPort(Protocol):
    """Deterministic grounding, conflict, and proof verification boundary."""

    def verify_answer(
        self,
        engine_model: str,
        sections: StructuredDiagnosticSections,
        retrieved_chunks: list[EvidenceChunk],
        conflicts: list[SourceConflict],
        *,
        ml: MLDiagnosis | None,
    ) -> VerificationResult: ...

    def verify_ticket_draft(
        self,
        engine_model: str,
        draft: TicketDraft,
        retrieved_chunks: list[EvidenceChunk],
        *,
        ml: MLDiagnosis,
    ) -> VerificationResult: ...

    def verify_patched_draft(
        self,
        engine_model: str,
        original_draft: TicketDraft,
        patched_draft: TicketDraft,
        retrieved_chunks: list[EvidenceChunk],
        *,
        ml: MLDiagnosis,
    ) -> VerificationResult: ...

    def extract_verified_checks(
        self,
        engine_model: str,
        ml: MLDiagnosis,
        retrieved_chunks: list[EvidenceChunk],
        conflicts: list[SourceConflict],
    ) -> list[GroundedItem]: ...

    def detect_source_conflicts(
        self,
        engine_model: str,
        chunks: list[EvidenceChunk],
    ) -> list[SourceConflict]: ...


@runtime_checkable
class LLMProviderPort(Protocol):
    """Synchronous tool-calling LLM transport port."""

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_s: float,
        *,
        correlation_id: str,
    ) -> LLMResponse: ...

    def provider_metadata(self) -> dict[str, Any]: ...


@runtime_checkable
class HistoryReaderPort(Protocol):
    """Read-only vehicle check history and fleet summary provider."""

    def get_vehicle_history(self, vehicle_id: str, limit: int = 5) -> dict[str, Any]: ...

    def get_fleet_summary(self) -> dict[str, Any]: ...


ALL_PORTS: tuple[type[Any], ...] = (
    FleetCatalogPort,
    MLClientPort,
    TOiRClientPort,
    StateStorePort,
    EngineCapabilityPort,
    RetrieverPort,
    VerifierPort,
    LLMProviderPort,
    HistoryReaderPort,
)
