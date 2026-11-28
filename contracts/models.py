"""Layer-1 domain DTOs, enums, immutable metadata catalogs, and 16-state conversation FSM."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Callable, Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Literal, cast

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

EngineGroup = Literal["G1", "G2", "G3", "G4"]
UrgencyLevel = Literal["low", "medium", "high"]
DiagnosisStatus = Literal["normal", "anomaly", "check_failed"]
SignalQuality = Literal["good", "warning", "bad"]
UsageSource = Literal[
    "provider_observed",
    "lexical_zero",
    "estimated",
    "unknown_missing",
    "unknown_invalid",
]
AttemptStepKind = Literal[
    "ml_diagnosis",
    "policy_gate",
    "tool_selection",
    "rag_search",
    "query_embedding",
    "evidence_verification",
    "answer_generation",
    "ticket_drafting",
    "retry_correction",
    "fallback_execution",
    "toir_submission",
]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FAULT_CODE_RE = re.compile(r"^F(0[1-9]|1[0-4])$")
_UNKNOWN_USAGE_SOURCES: frozenset[str] = frozenset({"unknown_missing", "unknown_invalid"})
_ACTIONABLE_ITEM_KINDS: frozenset[str] = frozenset({"check", "repair_action"})

TOIR_WIRE_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "vehicle_id",
        "session_id",
        "anomaly_type",
        "conclusion",
        "urgency",
        "operations",
        "spare_parts",
        "references",
    }
)
TOIR_REFERENCE_WIRE_ALLOWED_KEYS: frozenset[str] = frozenset({"manual", "pdf_page"})

URGENCY_OPERATIONAL_MEANINGS: Mapping[UrgencyLevel, str] = MappingProxyType(
    {
        "high": "машина ставится на дефектовку до выпуска в рейс",
        "medium": "дефектовка планируется на ближайшее ТО, машина работает под наблюдением",
        "low": "машина работает, узел проверяется на следующей проверке",
    }
)


def _require_non_blank(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    if "\x00" in value:
        raise ValueError(f"{field_name} must not contain NUL bytes")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank")
    return stripped


def _require_sha256(value: object, field_name: str) -> str:
    cleaned = _require_non_blank(value, field_name)
    if not _SHA256_RE.match(cleaned):
        raise ValueError(f"{field_name} must be a 64-character lowercase SHA-256 hex digest")
    return cleaned


def _require_finite_float(value: float | None, field_name: str) -> float | None:
    if value is not None and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    return value


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class SessionState(StrEnum):
    """Canonical 16-state conversation lifecycle FSM."""

    IDLE = "IDLE"
    SELECTED = "SELECTED"
    FETCHING_DIAGNOSIS = "FETCHING_DIAGNOSIS"
    NORMAL = "NORMAL"
    RECORDING_FAILURE = "RECORDING_FAILURE"
    DIAGNOSED_ANOMALY = "DIAGNOSED_ANOMALY"
    DRAFT_READY = "DRAFT_READY"
    NEEDS_ACK = "NEEDS_ACK"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    SUBMITTING = "SUBMITTING"
    SUBMITTED = "SUBMITTED"
    SUBMIT_FAILED = "SUBMIT_FAILED"
    SUBMIT_UNKNOWN = "SUBMIT_UNKNOWN"
    SERVICE_ERROR = "SERVICE_ERROR"
    CANCELLED = "CANCELLED"
    CLOSED = "CLOSED"


ALLOWED_STATE_TRANSITIONS: Mapping[SessionState, frozenset[SessionState]] = MappingProxyType(
    {
        SessionState.IDLE: frozenset({SessionState.SELECTED, SessionState.CLOSED}),
        SessionState.SELECTED: frozenset(
            {
                SessionState.SELECTED,
                SessionState.FETCHING_DIAGNOSIS,
                SessionState.CANCELLED,
                SessionState.CLOSED,
            }
        ),
        SessionState.FETCHING_DIAGNOSIS: frozenset(
            {
                SessionState.NORMAL,
                SessionState.RECORDING_FAILURE,
                SessionState.DIAGNOSED_ANOMALY,
                SessionState.SERVICE_ERROR,
                SessionState.CANCELLED,
                SessionState.CLOSED,
            }
        ),
        SessionState.NORMAL: frozenset({SessionState.NORMAL, SessionState.CLOSED}),
        SessionState.RECORDING_FAILURE: frozenset({SessionState.RECORDING_FAILURE, SessionState.CLOSED}),
        SessionState.DIAGNOSED_ANOMALY: frozenset(
            {
                SessionState.DIAGNOSED_ANOMALY,
                SessionState.DRAFT_READY,
                SessionState.NEEDS_ACK,
                SessionState.INSUFFICIENT_EVIDENCE,
                SessionState.SERVICE_ERROR,
                SessionState.CANCELLED,
                SessionState.CLOSED,
            }
        ),
        SessionState.DRAFT_READY: frozenset(
            {
                SessionState.DRAFT_READY,
                SessionState.NEEDS_ACK,
                SessionState.SUBMITTING,
                SessionState.INSUFFICIENT_EVIDENCE,
                SessionState.CANCELLED,
                SessionState.CLOSED,
            }
        ),
        SessionState.NEEDS_ACK: frozenset(
            {
                SessionState.NEEDS_ACK,
                SessionState.DRAFT_READY,
                SessionState.SUBMITTING,
                SessionState.INSUFFICIENT_EVIDENCE,
                SessionState.CANCELLED,
                SessionState.CLOSED,
            }
        ),
        SessionState.INSUFFICIENT_EVIDENCE: frozenset(
            {SessionState.INSUFFICIENT_EVIDENCE, SessionState.CLOSED}
        ),
        SessionState.SUBMITTING: frozenset(
            {
                SessionState.SUBMITTED,
                SessionState.SUBMIT_FAILED,
                SessionState.SUBMIT_UNKNOWN,
            }
        ),
        SessionState.SUBMITTED: frozenset({SessionState.SUBMITTED, SessionState.CLOSED}),
        SessionState.SUBMIT_FAILED: frozenset(
            {
                SessionState.SUBMIT_FAILED,
                SessionState.SUBMITTING,
                SessionState.DRAFT_READY,
                SessionState.NEEDS_ACK,
                SessionState.CLOSED,
            }
        ),
        SessionState.SUBMIT_UNKNOWN: frozenset({SessionState.SUBMIT_UNKNOWN, SessionState.CLOSED}),
        SessionState.SERVICE_ERROR: frozenset({SessionState.FETCHING_DIAGNOSIS, SessionState.CLOSED}),
        SessionState.CANCELLED: frozenset({SessionState.FETCHING_DIAGNOSIS, SessionState.CLOSED}),
        SessionState.CLOSED: frozenset(),
    }
)

CONTEXT_SWITCH_FORBIDDEN_STATES: frozenset[SessionState] = frozenset(
    {SessionState.SUBMITTING, SessionState.CLOSED}
)
CANCELLABLE_STATES: frozenset[SessionState] = frozenset(
    {
        SessionState.SELECTED,
        SessionState.FETCHING_DIAGNOSIS,
        SessionState.DIAGNOSED_ANOMALY,
        SessionState.DRAFT_READY,
        SessionState.NEEDS_ACK,
    }
)


def is_transition_allowed(
    current: SessionState,
    target: SessionState,
    *,
    context_switch: bool = False,
) -> bool:
    """Validate same-session or explicit vehicle/session context-switch transitions."""
    if context_switch:
        return target == SessionState.SELECTED and current not in CONTEXT_SWITCH_FORBIDDEN_STATES
    return target in ALLOWED_STATE_TRANSITIONS[current]


class SubmissionStatus(StrEnum):
    """Persistent TOiR submission ledger states."""

    SUBMITTING = "SUBMITTING"
    SUBMITTED = "SUBMITTED"
    SUBMIT_FAILED = "SUBMIT_FAILED"
    SUBMIT_UNKNOWN = "SUBMIT_UNKNOWN"


class CapabilityStatus(StrEnum):
    """Engine-to-fault applicability classification."""

    SUPPORTED_IN_MANUAL = "SUPPORTED_IN_MANUAL"
    PHYSICALLY_IMPOSSIBLE = "PHYSICALLY_IMPOSSIBLE"
    NOT_COVERED_IN_ENGINE_MANUAL = "NOT_COVERED_IN_ENGINE_MANUAL"


class ManualRecord(BaseModel):
    """Immutable metadata for an authorized engine manual (contains zero manual body text)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str
    engine_group: EngineGroup
    engine_models: tuple[str, ...] = Field(..., min_length=1)
    filename: str
    manual_citation: str
    pages: int = Field(..., ge=1)
    sha256: str

    @field_validator("document_id", "filename", "manual_citation", mode="before")
    @classmethod
    def _validate_non_blank(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("engine_models", mode="before")
    @classmethod
    def _validate_engine_models(cls, value: object) -> tuple[str, ...]:
        if isinstance(value, (list, tuple)):
            cleaned = tuple(_require_non_blank(item, "engine_models") for item in value)
            if not cleaned:
                raise ValueError("engine_models must not be empty")
            return cleaned
        raise ValueError("engine_models must be a tuple or list of engine names")

    @field_validator("sha256", mode="before")
    @classmethod
    def _validate_sha256(cls, value: object) -> str:
        return _require_sha256(value, "sha256")


OFFICIAL_MANUALS: tuple[ManualRecord, ...] = (
    ManualRecord(
        document_id="G1-YAMZ236M2-OP",
        engine_group="G1",
        engine_models=("ЯМЗ-236М2",),
        filename="ЯМЗ_236_руководство по эксплуатации.pdf",
        manual_citation="236-3902150-Б РЭ",
        pages=172,
        sha256="4268a9519e02a668a826fe6d154de0360f6767015868ca2de7410ba570d73dd1",
    ),
    ManualRecord(
        document_id="G1-YAMZ236M2-REP",
        engine_group="G1",
        engine_models=("ЯМЗ-236М2",),
        filename="ЯМЗ_236_руководство по РЕМОНТУ.pdf",
        manual_citation="236.01.01 РК",
        pages=287,
        sha256="231e067ea9d220dec0ab7629bf19fbbf59d29e01d81e9f3bf5b0b1dee76a141b",
    ),
    ManualRecord(
        document_id="G2-YAMZ536-OP",
        engine_group="G2",
        engine_models=("ЯМЗ-536",),
        filename="yamz-536_re_2016.pdf",
        manual_citation="536.3902150 РЭ",
        pages=285,
        sha256="402bc070b9f63d9aab3058e44e8418fcfaf5b9198f7a22a4cc93d9bbef94a7c3",
    ),
    ManualRecord(
        document_id="G2-YAMZ536-REP",
        engine_group="G2",
        engine_models=("ЯМЗ-536",),
        filename="yamz-536_rk_2013.pdf",
        manual_citation="536.01.02 РК",
        pages=603,
        sha256="9b8b920c6757ee2492d97d0d29159507219997ba05678d835d778ba25e402828",
    ),
    ManualRecord(
        document_id="G3-ZMZ5234-REP",
        engine_group="G3",
        engine_models=("ЗМЗ-5234.10",),
        filename="zmz-5234_rk_2025.pdf",
        manual_citation="Двигатели ЗМЗ-5234.10 со сцеплением. Руководство по ремонту",
        pages=158,
        sha256="1abd24d9c7f81167a895bec4372bc439e85995aa6207349d8b6e8edb4eac9c09",
    ),
    ManualRecord(
        document_id="G4-ZMZ409-COMB",
        engine_group="G4",
        engine_models=("ЗМЗ-40904.10", "ЗМЗ-40905.10"),
        filename="zmz-40904-40905_rk_2025.pdf",
        manual_citation=(
            "ЗМЗ-40904.10 и ЗМЗ-40905.10: Руководство по эксплуатации, "
            "техническому обслуживанию и ремонту"
        ),
        pages=238,
        sha256="99cf64334c578d668ce67bc4c9a1d7b0bb1e9c59ddac982b6061ea18533a7147",
    ),
)

OFFICIAL_MANUAL_CITATIONS: frozenset[str] = frozenset(m.manual_citation for m in OFFICIAL_MANUALS)


class FaultType(BaseModel):
    """Acoustic anomaly taxonomy entry (F01..F14)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str
    title: str
    description: str
    base_urgency: UrgencyLevel

    @field_validator("code", mode="before")
    @classmethod
    def _validate_code(cls, value: object) -> str:
        cleaned = _require_non_blank(value, "code").upper()
        if not _FAULT_CODE_RE.match(cleaned):
            raise ValueError(f"Unsupported fault code: {value!r}")
        return cleaned

    @field_validator("title", "description", mode="before")
    @classmethod
    def _validate_text(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)


OFFICIAL_FAULT_TYPES: tuple[FaultType, ...] = (
    FaultType(
        code="F01",
        title="Клапанный механизм",
        description=(
            "Отклонения в работе газораспределительного и клапанного механизма "
            "(зазоры клапанов, коромысла, толкатели, штанги)."
        ),
        base_urgency="medium",
    ),
    FaultType(
        code="F02",
        title="Низкое давление масла",
        description=(
            "Признаки снижения давления в системе смазки двигателя "
            "(масляный насос, редукционный клапан, фильтры, вкладыши)."
        ),
        base_urgency="high",
    ),
    FaultType(
        code="F03",
        title="Перегрев, охлаждающая жидкость в масле",
        description=(
            "Признаки перегрева двигателя или попадания охлаждающей жидкости в масло "
            "(система охлаждения, прокладка и головка блока цилиндров)."
        ),
        base_urgency="high",
    ),
    FaultType(
        code="F04",
        title="Ремённый привод агрегатов",
        description=(
            "Отклонения в работе ремённого привода навесных агрегатов "
            "(износ или проскальзывание ремня, ролики, шкивы, натяжитель)."
        ),
        base_urgency="low",
    ),
    FaultType(
        code="F05",
        title="Генератор",
        description="Отклонения в работе генератора (подшипники, шкив, привод, зарядка).",
        base_urgency="low",
    ),
    FaultType(
        code="F06",
        title="Сцепление",
        description=(
            "Отклонения в работе узла сцепления "
            "(выжимной подшипник, ведомый и нажимной диски, маховик)."
        ),
        base_urgency="low",
    ),
    FaultType(
        code="F07",
        title="Коробка передач",
        description="Отклонения в работе коробки передач (подшипники валов, шестерни, синхронизаторы).",
        base_urgency="low",
    ),
    FaultType(
        code="F08",
        title="Дизельная топливоподача",
        description=(
            "Отклонения в работе дизельной топливной аппаратуры "
            "(ТНВД, форсунки, распылители, подача топлива)."
        ),
        base_urgency="medium",
    ),
    FaultType(
        code="F09",
        title="Турбокомпрессор, наддув",
        description=(
            "Отклонения в работе турбокомпрессора и системы наддува воздуха "
            "(ротор, крыльчатка, тракт наддува, охладитель)."
        ),
        base_urgency="medium",
    ),
    FaultType(
        code="F10",
        title="Компрессор пневмотормозов, насос ГУР",
        description=(
            "Отклонения в работе компрессора пневматической тормозной системы "
            "или насоса гидроусилителя руля."
        ),
        base_urgency="low",
    ),
    FaultType(
        code="F11",
        title="Рециркуляция отработавших газов",
        description=(
            "Отклонения в работе системы рециркуляции отработавших газов "
            "(клапан, контур и охладитель рециркуляции)."
        ),
        base_urgency="low",
    ),
    FaultType(
        code="F12",
        title="Зажигание",
        description=(
            "Отклонения в работе системы зажигания бензинового двигателя "
            "(свечи, катушки, высоковольтные цепи, пропуски воспламенения)."
        ),
        base_urgency="medium",
    ),
    FaultType(
        code="F13",
        title="Подача бензина",
        description=(
            "Отклонения в работе бензиновой топливной системы "
            "(топливный насос, рампа, форсунки, регулятор давления, карбюратор)."
        ),
        base_urgency="medium",
    ),
    FaultType(
        code="F14",
        title="Цепь ГРМ, гидронатяжитель",
        description=(
            "Отклонения в работе цепного привода газораспределительного механизма "
            "(цепь, гидронатяжитель, башмаки, звёздочки)."
        ),
        base_urgency="high",
    ),
)


class VehicleCard(BaseModel):
    """Fleet vehicle catalog entry."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    plate: str | None = None
    model: str | None = None
    engine_model: str
    engine_group: EngineGroup
    session_count: int = Field(default=0, ge=0)

    @field_validator("vehicle_id", "engine_model", mode="before")
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)


class SessionSummary(BaseModel):
    """Summary of a recorded acoustic inspection session for a vehicle."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    vehicle_id: str
    recorded_at: str
    status: DiagnosisStatus | None = None
    signal_quality: SignalQuality | None = None
    anomaly_score: float | None = None
    confidence: float | None = None
    anomaly_type: str | None = None

    @field_validator("session_id", "vehicle_id", "recorded_at", mode="before")
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("anomaly_score", "confidence")
    @classmethod
    def _validate_floats(cls, value: float | None, info: Any) -> float | None:
        return _require_finite_float(value, info.field_name)


class ChatSession(BaseModel):
    """Persistent mechanic dialogue session state."""

    model_config = ConfigDict(extra="forbid")

    chat_id: str
    state: SessionState
    context_version: int = Field(default=1, ge=1)
    vehicle_id: str | None = None
    session_id: str | None = None
    engine_model: str | None = None
    active_draft_id: str | None = None
    owner_id: str | None = None
    conversation_id: str | None = None
    created_at: str
    updated_at: str

    @field_validator("chat_id", "created_at", "updated_at", mode="before")
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)


class MLDiagnosis(BaseModel):
    """Pinned acoustic ML diagnosis payload."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    session_id: str
    status: DiagnosisStatus
    anomaly_type: str | None = None
    anomaly_title: str | None = None
    anomaly_score: float | None = None
    confidence: float | None = None
    signal_quality: SignalQuality
    description: str
    model_version: str

    @field_validator("vehicle_id", "session_id", "model_version", mode="before")
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("anomaly_score", "confidence")
    @classmethod
    def _validate_floats(cls, value: float | None, info: Any) -> float | None:
        return _require_finite_float(value, info.field_name)

    def canonical_fact_hash(self) -> str:
        """Compute canonical SHA-256 digest of the pinned ML diagnosis."""
        return compute_ml_fact_hash(self)


def compute_ml_fact_hash(ml: MLDiagnosis) -> str:
    """Compute SHA-256 of MLDiagnosis JSON (UTF-8, sorted keys, compact separators, allow_nan=False)."""
    return _canonical_json_sha256(ml.model_dump(mode="json"))


class TOiRTicketResponse(BaseModel):
    """Response returned by TOiR ticket creation endpoint."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    status: Literal["created"]

    @field_validator("ticket_id", mode="before")
    @classmethod
    def _validate_ticket_id(cls, value: object) -> str:
        return _require_non_blank(value, "ticket_id")


class TicketReference(BaseModel):
    """Server-bound manual citation proof linked to an exact indexed chunk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str
    manual: str
    pdf_page: int = Field(..., ge=1)
    verbatim_quote: str
    chunk_id: str
    document_sha256: str
    document_version: str
    index_version: str

    @field_validator(
        "document_id",
        "manual",
        "verbatim_quote",
        "chunk_id",
        "document_version",
        "index_version",
        mode="before",
    )
    @classmethod
    def _validate_non_blank(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("document_sha256", mode="before")
    @classmethod
    def _validate_document_sha256(cls, value: object) -> str:
        return _require_sha256(value, "document_sha256")

    def to_toir_wire_dict(self) -> dict[str, str | int]:
        """Project to the strict external TOiR reference wire schema."""
        return {"manual": self.manual, "pdf_page": self.pdf_page}


class GroundedItem(BaseModel):
    """Manual-grounded diagnostic check, repair action, or technical norm with required proofs."""

    model_config = ConfigDict(extra="forbid")

    text: str
    references: list[TicketReference] = Field(..., min_length=1)
    item_kind: Literal["check", "repair_action", "norm"] = "check"
    required_conditions: list[str]

    @field_validator("text", mode="before")
    @classmethod
    def _validate_text(cls, value: object) -> str:
        return _require_non_blank(value, "text")

    @field_validator("required_conditions")
    @classmethod
    def _validate_required_conditions(cls, values: list[str]) -> list[str]:
        return [_require_non_blank(cond, "required_conditions") for cond in values]


class PriorityRationale(BaseModel):
    """Transparent urgency justification and dispatch-prohibition provenance."""

    model_config = ConfigDict(extra="forbid")

    urgency: UrgencyLevel
    operational_meaning: str
    base_fault_urgency: UrgencyLevel
    score_adjustment_note: str
    explicit_dispatch_prohibition: bool = False
    prohibition_reference: TicketReference | None = None

    @field_validator("operational_meaning", mode="before")
    @classmethod
    def _validate_operational_meaning(cls, value: object) -> str:
        return _require_non_blank(value, "operational_meaning")

    @model_validator(mode="after")
    def _validate_prohibition_reference(self) -> PriorityRationale:
        if self.explicit_dispatch_prohibition and self.prohibition_reference is None:
            raise ValueError(
                "prohibition_reference is required when explicit_dispatch_prohibition is True"
            )
        if not self.explicit_dispatch_prohibition and self.prohibition_reference is not None:
            raise ValueError(
                "prohibition_reference must be None when explicit_dispatch_prohibition is False"
            )
        return self


class ManualEvidenceGap(BaseModel):
    """Structured explanation when no applicable same-engine manual procedure supports a ticket."""

    model_config = ConfigDict(extra="forbid")

    reason_code: Literal[
        "NO_APPLICABLE_PROCEDURE",
        "PHYSICALLY_IMPOSSIBLE",
        "NOT_COVERED_IN_ENGINE_MANUAL",
        "INSUFFICIENT_CITATIONS",
    ]
    engine_model: str
    fault_code: str | None = None
    checked_documents: list[str]
    recommendation_text: str
    off_product_defectoscopy_suggested: bool = True

    @field_validator("engine_model", "recommendation_text", mode="before")
    @classmethod
    def _validate_non_blank(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)


class SourceConflict(BaseModel):
    """Detected numeric or condition-polarity conflict between two cited manual passages."""

    model_config = ConfigDict(extra="forbid")

    conflict_kind: Literal["numeric", "condition_polarity"]
    topic: str
    source_a: TicketReference
    claim_a: str
    source_b: TicketReference
    claim_b: str
    conservative_guidance: str
    requires_specialist_clarification: bool = True

    @field_validator("topic", "claim_a", "claim_b", "conservative_guidance", mode="before")
    @classmethod
    def _validate_non_blank(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)


class StructuredDiagnosticSections(BaseModel):
    """Ordered diagnostic response separating ML observations, hypotheses, and manual-grounded items."""

    model_config = ConfigDict(extra="forbid")

    observations: list[str]
    engineering_hypotheses: list[str]
    manual_checks: list[GroundedItem]
    manual_repair_actions: list[GroundedItem]
    citations: list[TicketReference]
    limitations: list[str]
    source_conflicts: list[SourceConflict]
    evidence_gap: ManualEvidenceGap | None = None


class ChatMessage(BaseModel):
    """Single message persisted in a mechanic chat session."""

    model_config = ConfigDict(extra="forbid")

    message_id: int = Field(..., ge=0)
    chat_id: str
    context_version: int = Field(default=1, ge=1)
    role: Literal["user", "assistant", "system"]
    content: str
    sections: StructuredDiagnosticSections | None = None
    cited_pages: list[tuple[str, int]] = Field(default_factory=list)
    correlation_id: str
    created_at: str
    vehicle_id: str | None = None
    session_id: str | None = None
    conversation_id: str | None = None

    @field_validator("chat_id", "correlation_id", "created_at", mode="before")
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("cited_pages")
    @classmethod
    def _validate_cited_pages(cls, values: list[tuple[str, int]]) -> list[tuple[str, int]]:
        validated: list[tuple[str, int]] = []
        for doc_id, page in values:
            cleaned_doc_id = _require_non_blank(doc_id, "cited_pages.document_id")
            if page < 1:
                raise ValueError("cited_pages pdf_page must be >= 1")
            validated.append((cleaned_doc_id, page))
        return validated


def compute_draft_version_hash(draft_payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest of draft state excluding version_hash itself."""
    without_hash = {k: v for k, v in draft_payload.items() if k != "version_hash"}
    return _canonical_json_sha256(without_hash)


class TicketDraft(BaseModel):
    """Server-owned defectoscopy ticket draft bound to verified manual proofs and pinned ML facts."""

    model_config = ConfigDict(extra="forbid")

    draft_id: str
    draft_version: int = Field(..., ge=1)
    version_hash: str
    context_version: int = Field(..., ge=1)
    chat_id: str
    vehicle_id: str
    session_id: str
    anomaly_type: str
    conclusion: str
    urgency: UrgencyLevel
    urgency_rationale: PriorityRationale
    operations: list[str]
    operation_evidence: list[GroundedItem]
    ml_fact_hash: str
    spare_parts: list[str]
    references: list[TicketReference]
    can_submit: bool
    requires_ack: bool
    inspection_acknowledged: bool
    human_edited: bool = False
    evidence_gap: ManualEvidenceGap | None = None

    @field_validator(
        "draft_id",
        "chat_id",
        "vehicle_id",
        "session_id",
        "anomaly_type",
        "conclusion",
        mode="before",
    )
    @classmethod
    def _validate_required_strings(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("version_hash", "ml_fact_hash", mode="before")
    @classmethod
    def _validate_hashes(cls, value: object, info: Any) -> str:
        return _require_sha256(value, info.field_name)

    @field_validator("operations", "spare_parts")
    @classmethod
    def _validate_string_lists(cls, values: list[str], info: Any) -> list[str]:
        return [_require_non_blank(item, info.field_name) for item in values]

    @model_validator(mode="after")
    def _validate_proof_and_submission_invariants(self) -> TicketDraft:
        if self.urgency != self.urgency_rationale.urgency:
            raise ValueError("urgency must match urgency_rationale.urgency")

        if [item.text for item in self.operation_evidence] != self.operations:
            raise ValueError(
                "operations must match [item.text for item in operation_evidence] in exact order"
            )

        for item in self.operation_evidence:
            if item.item_kind not in _ACTIONABLE_ITEM_KINDS:
                raise ValueError(
                    f"operation_evidence item_kind must be actionable ('check' or 'repair_action'), "
                    f"got {item.item_kind!r}"
                )

        op_refs: set[TicketReference] = {
            ref for item in self.operation_evidence for ref in item.references
        }
        prohib_refs: set[TicketReference] = (
            {self.urgency_rationale.prohibition_reference}
            if (
                self.urgency_rationale.explicit_dispatch_prohibition
                and self.urgency_rationale.prohibition_reference is not None
            )
            else set()
        )
        draft_refs: set[TicketReference] = set(self.references)

        if not op_refs.issubset(draft_refs):
            raise ValueError("references must include all references from operation_evidence")
        if not draft_refs.issubset(op_refs | prohib_refs):
            raise ValueError(
                "references must be the exact union of attested operation_evidence references"
            )

        if self.can_submit:
            if self.evidence_gap is not None:
                raise ValueError("can_submit cannot be True when evidence_gap is present")
            if not self.operations:
                raise ValueError("can_submit requires non-empty operations")
            if not self.references:
                raise ValueError("can_submit requires non-empty references")

        return self

    def compute_version_hash(self) -> str:
        """Compute canonical SHA-256 hash covering draft fields, proofs, ML hash, version, and ack state."""
        return compute_draft_version_hash(self.model_dump(mode="json"))

    def verify_version_hash(self) -> bool:
        """Return True iff version_hash matches the canonical digest of the current draft."""
        return hmac.compare_digest(self.version_hash, self.compute_version_hash())

    def with_computed_version_hash(self) -> TicketDraft:
        """Return a validated copy with version_hash recomputed from canonical fields."""
        return self.model_copy(update={"version_hash": self.compute_version_hash()})

    def to_toir_payload(self) -> dict[str, Any]:
        """Serialize strictly to the 8-field external TOiR wire contract."""
        # Pydantic exposes these decorated methods as ordinary bound callables at runtime.
        cast(Callable[[], PriorityRationale], self.urgency_rationale._validate_prohibition_reference)()
        cast(Callable[[], TicketDraft], self._validate_proof_and_submission_invariants)()
        if not self.can_submit or self.evidence_gap is not None:
            raise ValueError("Cannot serialize non-submittable ticket draft to TOiR payload")
        if not self.operations or not self.references:
            raise ValueError("TOiR payload requires non-empty operations and references")

        wire_references: list[dict[str, str | int]] = []
        seen_pairs: set[tuple[str, int]] = set()
        for ref in self.references:
            pair = (ref.manual, ref.pdf_page)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            wire_ref = ref.to_toir_wire_dict()
            wire_references.append(
                {k: wire_ref[k] for k in ("manual", "pdf_page") if k in TOIR_REFERENCE_WIRE_ALLOWED_KEYS}
            )

        payload: dict[str, Any] = {
            "vehicle_id": self.vehicle_id,
            "session_id": self.session_id,
            "anomaly_type": self.anomaly_type,
            "conclusion": self.conclusion,
            "urgency": self.urgency,
            "operations": list(self.operations),
            "spare_parts": list(self.spare_parts),
            "references": wire_references,
        }
        return {k: payload[k] for k in payload if k in TOIR_WIRE_ALLOWED_KEYS}


class IndexedPage(BaseModel):
    """Extracted text and structural metadata for a single physical PDF page."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    manual_citation: str
    engine_group: EngineGroup
    pdf_page: int = Field(..., ge=1)
    text: str
    tables: list[dict[str, Any]] = Field(default_factory=list)
    extraction_mode: Literal["native", "ocr", "mixed"]
    rotation_deg: int = 0
    ocr_confidence: float | None = None
    ocr_min_numeric_confidence: float | None = None
    numeric_norms_eligible: bool = True
    has_visual_diagram: bool = False
    diagram_labels: tuple[str, ...] = ()

    @field_validator("document_id", "manual_citation", mode="before")
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("rotation_deg")
    @classmethod
    def _validate_rotation(cls, value: int) -> int:
        if value not in (0, 90, 180, 270):
            raise ValueError("rotation_deg must be one of 0, 90, 180, 270")
        return value

    @field_validator("ocr_confidence", "ocr_min_numeric_confidence")
    @classmethod
    def _validate_ocr_conf(cls, value: float | None, info: Any) -> float | None:
        return _require_finite_float(value, info.field_name)


class EvidenceChunk(BaseModel):
    """Retrievable manual chunk with full provenance metadata."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    manual: str
    engine_group: EngineGroup
    pdf_page: int = Field(..., ge=1)
    document_sha256: str
    document_version: str
    index_version: str
    text: str
    breadcrumb: str = ""
    score: float = 0.0
    provenance_verified: bool = True
    citation_eligible: bool = True
    numeric_norms_eligible: bool = True
    has_visual_diagram: bool = False
    diagram_labels: tuple[str, ...] = ()

    @field_validator(
        "chunk_id",
        "document_id",
        "manual",
        "document_version",
        "index_version",
        "text",
        mode="before",
    )
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("document_sha256", mode="before")
    @classmethod
    def _validate_sha256(cls, value: object) -> str:
        return _require_sha256(value, "document_sha256")

    @field_validator("score")
    @classmethod
    def _validate_score(cls, value: float) -> float:
        checked = _require_finite_float(value, "score")
        assert checked is not None
        return checked

    def to_ticket_reference(self, verbatim_quote: str) -> TicketReference:
        """Build a server-bound TicketReference directly from this chunk's provenance."""
        return TicketReference(
            document_id=self.document_id,
            manual=self.manual,
            pdf_page=self.pdf_page,
            verbatim_quote=verbatim_quote,
            chunk_id=self.chunk_id,
            document_sha256=self.document_sha256,
            document_version=self.document_version,
            index_version=self.index_version,
        )


class IndexManifest(BaseModel):
    """Versioned manifest describing an atomic manual index snapshot."""

    model_config = ConfigDict(extra="forbid")

    index_version: str
    snapshot_id: str
    extractor_version: str
    ocr_backend: str
    created_at: str
    documents: list[ManualRecord]
    total_pages: int = Field(..., ge=0)
    total_chunks: int = Field(..., ge=0)
    citable_chunks: int = Field(..., ge=0)
    chunks_content_sha256: str

    @field_validator(
        "index_version",
        "snapshot_id",
        "extractor_version",
        "ocr_backend",
        "created_at",
        mode="before",
    )
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("chunks_content_sha256", mode="before")
    @classmethod
    def _validate_sha256(cls, value: object) -> str:
        return _require_sha256(value, "chunks_content_sha256")


class RetrievalResult(BaseModel):
    """Engine-locked retrieval output with detected conflicts and refusal metadata."""

    model_config = ConfigDict(extra="forbid")

    engine_model: str
    engine_group: EngineGroup
    query: str
    index_version: str
    chunks: list[EvidenceChunk]
    conflicts: list[SourceConflict]
    sibling_diversity_applied: bool = False
    coverage_refusal_reason: str | None = None

    @field_validator("engine_model", "index_version", mode="before")
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)


class VerificationResult(BaseModel):
    """Deterministic evidence verification outcome."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    error_codes: list[str]
    warnings: list[str]
    conflicts: list[SourceConflict]
    evidence_gap: ManualEvidenceGap | None = None
    explicit_dispatch_prohibition: bool = False
    prohibition_reference: TicketReference | None = None
    ungrounded_entities: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_prohibition_ref(self) -> VerificationResult:
        if self.explicit_dispatch_prohibition and self.prohibition_reference is None:
            raise ValueError(
                "prohibition_reference is required when explicit_dispatch_prohibition is True"
            )
        if not self.explicit_dispatch_prohibition and self.prohibition_reference is not None:
            raise ValueError(
                "prohibition_reference must be None when explicit_dispatch_prohibition is False"
            )
        return self


class LLMToolCall(BaseModel):
    """Single structured tool invocation returned by an LLM provider."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    name: str
    arguments: dict[str, Any]

    @field_validator("call_id", "name", mode="before")
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)


class LLMResponse(BaseModel):
    """Normalized LLM completion response preserving unknown token usage as None."""

    model_config = ConfigDict(extra="forbid")

    content: str
    tool_calls: list[LLMToolCall]
    provider: str
    model: str
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    usage_source: UsageSource
    latency_ms: int = Field(..., ge=0)
    finish_reason: str
    correlation_id: str

    @field_validator("provider", "model", "finish_reason", "correlation_id", mode="before")
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @model_validator(mode="after")
    def _validate_unknown_usage(self) -> LLMResponse:
        if self.usage_source in _UNKNOWN_USAGE_SOURCES:
            if self.prompt_tokens is not None or self.completion_tokens is not None:
                raise ValueError(
                    "prompt_tokens and completion_tokens must remain None when usage_source is unknown"
                )
        return self


class AttemptRecord(BaseModel):
    """Audit and cost-accounting record for one pipeline step (unknown usage stays None)."""

    model_config = ConfigDict(extra="forbid")

    attempt_id: str
    chat_id: str
    scenario_id: str
    correlation_id: str
    step_kind: AttemptStepKind
    provider: str
    model: str
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    embedding_tokens: int | None = Field(default=None, ge=0)
    llm_cost_usd: float | None = Field(default=None, ge=0.0)
    embedding_cost_usd: float | None = Field(default=None, ge=0.0)
    usage_source: UsageSource
    accounting_complete: bool
    latency_ms: int = Field(..., ge=0)
    succeeded: bool
    error_code: str | None = None
    created_at: str

    @field_validator(
        "attempt_id",
        "chat_id",
        "scenario_id",
        "correlation_id",
        "provider",
        "model",
        "created_at",
        mode="before",
    )
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("llm_cost_usd", "embedding_cost_usd")
    @classmethod
    def _validate_costs(cls, value: float | None, info: Any) -> float | None:
        return _require_finite_float(value, info.field_name)

    @model_validator(mode="after")
    def _validate_usage_semantics(self) -> AttemptRecord:
        if self.usage_source in _UNKNOWN_USAGE_SOURCES:
            if self.accounting_complete:
                raise ValueError("accounting_complete must be False when usage_source is unknown")
            if (
                self.prompt_tokens is not None
                or self.completion_tokens is not None
                or self.embedding_tokens is not None
                or self.llm_cost_usd is not None
                or self.embedding_cost_usd is not None
            ):
                raise ValueError(
                    "Unknown token/cost values must stay None and never be coerced to 0"
                )
        return self


class SubmissionRecord(BaseModel):
    """Append-only TOiR ticket submission ledger entry with lease fencing."""

    model_config = ConfigDict(extra="forbid")

    submission_id: str
    chat_id: str
    draft_id: str
    draft_version: int = Field(..., ge=1)
    version_hash: str
    vehicle_id: str
    session_id: str
    idempotency_key: str
    lease_generation: int = Field(..., ge=1)
    status: SubmissionStatus
    external_ticket_id: str | None = None
    http_status: int | None = None
    error_code: str | None = None
    correlation_id: str
    recovered_on_startup: bool = False
    created_at: str
    updated_at: str

    @field_validator(
        "submission_id",
        "chat_id",
        "draft_id",
        "vehicle_id",
        "session_id",
        "idempotency_key",
        "correlation_id",
        "created_at",
        "updated_at",
        mode="before",
    )
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("version_hash", mode="before")
    @classmethod
    def _validate_version_hash(cls, value: object) -> str:
        return _require_sha256(value, "version_hash")


class ConfirmDraftRequest(BaseModel):
    """Explicit mechanic confirmation payload for submitting a ticket draft."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    draft_version: int = Field(..., ge=1)
    version_hash: str
    inspection_acknowledged: bool = Field(
        default=False,
        validation_alias=AliasChoices("inspection_acknowledged", "warning_acknowledged"),
    )
    mechanic_name: str | None = None

    @field_validator("version_hash", mode="before")
    @classmethod
    def _validate_version_hash(cls, value: object) -> str:
        return _require_sha256(value, "version_hash")


class ApiErrorEnvelope(BaseModel):
    """Canonical error response body for all 4xx and 5xx HTTP responses."""

    model_config = ConfigDict(extra="forbid")

    code: str
    message_ru: str
    retryable: bool
    details: dict[str, Any] = Field(default_factory=dict)
    correlation_id: str

    @field_validator("code", "message_ru", "correlation_id", mode="before")
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)


class OperatorSession(BaseModel):
    """Server-side authenticated operator session backed by an HttpOnly cookie."""

    model_config = ConfigDict(extra="forbid")

    operator_session_id: str
    user_id: str
    active_chat_id: str | None = None
    created_at: str
    last_seen_at: str
    expires_at: str

    @field_validator("operator_session_id", "user_id", "created_at", "last_seen_at", "expires_at", mode="before")
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)


class VehicleSessionContext(BaseModel):
    """Durable per-(scope, vehicle_id, session_id) conversation bookmark and snapshot metadata."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str
    scope_key: str
    chat_id: str
    vehicle_id: str
    session_id: str
    engine_model: str | None = None
    state: SessionState
    has_diagnosis: bool = False
    diagnosis_status: DiagnosisStatus | None = None
    anomaly_type: str | None = None
    anomaly_score: float | None = None
    message_count: int = Field(default=0, ge=0)
    submitted_ticket_count: int = Field(default=0, ge=0)
    last_active_at: str
    created_at: str
    updated_at: str

    @field_validator(
        "conversation_id",
        "scope_key",
        "chat_id",
        "vehicle_id",
        "session_id",
        "last_active_at",
        "created_at",
        "updated_at",
        mode="before",
    )
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("anomaly_score")
    @classmethod
    def _validate_score(cls, value: float | None, info: Any) -> float | None:
        return _require_finite_float(value, info.field_name)


class VehicleMemoryInspection(BaseModel):
    """Single factual acoustic inspection entry in a vehicle's B1 memory timeline."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    recorded_at: str | None = None
    status: DiagnosisStatus | None = None
    signal_quality: SignalQuality | None = None
    anomaly_type: str | None = None
    anomaly_title: str | None = None
    anomaly_score: float | None = None
    confidence: float | None = None
    source: Literal["catalog", "diagnosed_context", "catalog_and_context"] = "catalog"

    @field_validator("session_id", mode="before")
    @classmethod
    def _validate_session_id(cls, value: object) -> str:
        return _require_non_blank(value, "session_id")

    @field_validator("anomaly_score", "confidence")
    @classmethod
    def _validate_metrics(cls, value: float | None, info: Any) -> float | None:
        return _require_finite_float(value, info.field_name)


class VehicleMemoryTicket(BaseModel):
    """Enriched submitted TOiR ticket summary for a vehicle's B1 memory."""

    model_config = ConfigDict(extra="forbid")

    submission_id: str
    external_ticket_id: str | None = None
    session_id: str
    draft_id: str
    status: SubmissionStatus
    anomaly_type: str | None = None
    urgency: UrgencyLevel | None = None
    conclusion: str | None = None
    created_at: str

    @field_validator("submission_id", "session_id", "draft_id", "created_at", mode="before")
    @classmethod
    def _validate_required(cls, value: object, info: Any) -> str:
        return _require_non_blank(value, info.field_name)


class VehicleMemorySummary(BaseModel):
    """Factual B1 vehicle memory aggregating past inspections, tickets, and deterministic comparisons."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    engine_model: str | None = None
    recent_inspections: list[VehicleMemoryInspection] = Field(default_factory=list)
    submitted_tickets: list[VehicleMemoryTicket] = Field(default_factory=list)
    trend_direction: Literal["worsening", "improving", "stable", "insufficient_data"] = "insufficient_data"
    comparison_notes: list[str] = Field(default_factory=list)
    total_inspections: int = Field(default=0, ge=0)
    total_submitted_tickets: int = Field(default=0, ge=0)

    @field_validator("vehicle_id", mode="before")
    @classmethod
    def _validate_vehicle_id(cls, value: object) -> str:
        return _require_non_blank(value, "vehicle_id")
