"""Shared pytest fixtures for contract, configuration, and hygiene tests."""

from __future__ import annotations

import pytest

from config.settings import CANONICAL_ENV_VARS
from contracts.models import (
    OFFICIAL_MANUALS,
    URGENCY_OPERATIONAL_MEANINGS,
    EvidenceChunk,
    GroundedItem,
    MLDiagnosis,
    PriorityRationale,
    TicketDraft,
    TicketReference,
    compute_ml_fact_hash,
)

_COMPAT_ALIAS_ENV_VARS: tuple[str, ...] = (
    "MOCK_ML_URL",
    "MOCK_TOIR_URL",
    "DM_CONFIDENCE_WARNING_MIN",
)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear all Digital Mechanic environment variables and compatibility aliases."""
    for name in (*CANONICAL_ENV_VARS, *_COMPAT_ALIAS_ENV_VARS):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def sample_ml_diagnosis() -> MLDiagnosis:
    """Return a canonical anomaly MLDiagnosis payload."""
    return MLDiagnosis(
        vehicle_id="M333YK47",
        session_id="S-0005",
        status="anomaly",
        anomaly_type="F08",
        anomaly_title="Дизельная топливоподача",
        anomaly_score=0.76,
        confidence=0.73,
        signal_quality="good",
        description="Жёсткая работа с резким стуком в цилиндрах, дымный выхлоп",
        model_version="mock-v1",
    )


@pytest.fixture
def sample_evidence_chunk() -> EvidenceChunk:
    """Return a synthetic evidence chunk carrying valid server-bound provenance fields."""
    manual = OFFICIAL_MANUALS[0]
    return EvidenceChunk(
        chunk_id="chunk-g1-op-p37-01",
        document_id=manual.document_id,
        manual=manual.manual_citation,
        engine_group=manual.engine_group,
        pdf_page=37,
        document_sha256=manual.sha256,
        document_version="1.0.0",
        index_version="idx-2026.11-test",
        text="На остановленном двигателе проверить давление начала впрыскивания форсунок на стенде.",
        breadcrumb="Топливная аппаратура > Форсунки",
        score=8.4,
        provenance_verified=True,
        citation_eligible=True,
        numeric_norms_eligible=True,
    )


@pytest.fixture
def sample_ticket_reference(sample_evidence_chunk: EvidenceChunk) -> TicketReference:
    """Construct a server-bound TicketReference directly from a retrieved chunk."""
    return sample_evidence_chunk.to_ticket_reference(
        verbatim_quote="На остановленном двигателе проверить давление начала впрыскивания форсунок на стенде."
    )


@pytest.fixture
def sample_ticket_draft(
    sample_ml_diagnosis: MLDiagnosis,
    sample_ticket_reference: TicketReference,
) -> TicketDraft:
    """Construct a complete, submittable TicketDraft with computed canonical hashes."""
    op_text = "На остановленном двигателе проверить давление начала впрыскивания форсунок на стенде."
    grounded_item = GroundedItem(
        text=op_text,
        references=[sample_ticket_reference],
        item_kind="check",
        required_conditions=["двигатель остановлен"],
    )
    rationale = PriorityRationale(
        urgency="medium",
        operational_meaning=URGENCY_OPERATIONAL_MEANINGS["medium"],
        base_fault_urgency="medium",
        score_adjustment_note="Базовая срочность по коду F08 сохранена.",
        explicit_dispatch_prohibition=False,
        prohibition_reference=None,
    )
    draft = TicketDraft(
        draft_id="draft-0001",
        draft_version=1,
        version_hash="0" * 64,
        context_version=2,
        chat_id="chat-0001",
        vehicle_id=sample_ml_diagnosis.vehicle_id,
        session_id=sample_ml_diagnosis.session_id,
        anomaly_type="F08",
        conclusion="Подозрение на отклонение дизельной топливоподачи; требуется проверка форсунок.",
        urgency="medium",
        urgency_rationale=rationale,
        operations=[op_text],
        operation_evidence=[grounded_item],
        ml_fact_hash=compute_ml_fact_hash(sample_ml_diagnosis),
        spare_parts=["Уплотнительная шайба форсунки"],
        references=[sample_ticket_reference],
        can_submit=True,
        requires_ack=False,
        inspection_acknowledged=False,
        human_edited=False,
        evidence_gap=None,
    )
    return draft.with_computed_version_hash()
