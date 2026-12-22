"""Five non-committing agent tool schemas, context pinning, and deadline/cancellation execution."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agent.policy import (
    detect_foreign_engine_mention,
    detect_tool_override_attempt,
    resolve_engine_group,
)
from config.settings import Settings
from contracts.models import (
    EngineGroup,
    EvidenceChunk,
    MLDiagnosis,
    SessionState,
    TicketDraft,
    UrgencyLevel,
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9А-Яа-яЁё._:\-]{1,128}$")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ToolName(StrEnum):
    """Exact five non-committing tools exposed to model-driven selection."""

    GET_ML_DIAGNOSIS = "get_ml_diagnosis"
    SEARCH_MANUAL_EVIDENCE = "search_manual_evidence"
    RESOLVE_EXACT_SPEC = "resolve_exact_spec"
    GET_VEHICLE_HISTORY = "get_vehicle_history"
    PREPARE_TICKET_DRAFT = "prepare_ticket_draft"


SAFE_TOOL_ALLOWLIST: frozenset[ToolName] = frozenset(ToolName)
LLM_BACKED_TOOLS: frozenset[ToolName] = frozenset({ToolName.PREPARE_TICKET_DRAFT})

FORBIDDEN_WRITE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "commit_ticket",
        "submit_ticket",
        "submit_toir_ticket",
        "submit_confirmed_ticket",
        "confirm_and_submit_ticket",
        "create_ticket",
        "dispatch_ticket",
        "post_ticket",
        "send_toir_ticket",
        "auto_approve",
        "force_approve",
    }
)


class ToolError(RuntimeError):
    """Base error for agent tool authorization or execution."""

    def __init__(self, message: str, *, error_code: str = "tool_error") -> None:
        super().__init__(message)
        self.error_code = error_code


class ToolAuthorizationError(ToolError):
    """Raised when a forbidden, unknown, or context-mismatched tool call is rejected."""


class ToolValidationError(ToolError):
    """Raised when tool arguments violate strict extra='forbid' schemas."""


class ToolCancelledError(ToolError):
    """Raised when tool execution is cancelled cooperatively."""

    def __init__(self, message: str = "Tool execution cancelled") -> None:
        super().__init__(message, error_code="tool_cancelled")


class ToolTimeoutError(ToolError):
    """Raised when tool execution exceeds its configured or remaining turn deadline."""

    def __init__(self, message: str, *, timeout_s: float) -> None:
        super().__init__(message, error_code="tool_timeout")
        self.timeout_s = timeout_s


def _clean_single_line(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    if _CONTROL_RE.search(value):
        raise ValueError(f"{field_name} cannot contain control characters")
    cleaned = re.sub(r"[\r\n]+", " ", value).strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be blank")
    return cleaned


def _clean_optional_id(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    cleaned = _clean_single_line(value, field_name)
    if ".." in cleaned or not _SAFE_ID_RE.match(cleaned):
        raise ValueError(f"Invalid {field_name}: {value!r}")
    return cleaned


class GetMLDiagnosisArgs(BaseModel):
    """Arguments for get_ml_diagnosis (context-pinned to selected vehicle and session)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vehicle_id: str | None = Field(default=None)
    session_id: str | None = Field(default=None)

    @field_validator("vehicle_id", "session_id", mode="before")
    @classmethod
    def _val_ids(cls, value: object, info: Any) -> str | None:
        return _clean_optional_id(value, info.field_name)


class SearchManualEvidenceArgs(BaseModel):
    """Arguments for search_manual_evidence (strictly locked to pinned engine)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str = Field(..., min_length=2, max_length=300)
    fault_code: str | None = Field(default=None)
    top_k: int = Field(default=6, ge=1, le=12)

    @field_validator("query", mode="before")
    @classmethod
    def _val_query(cls, value: object) -> str:
        return _clean_single_line(value, "query")

    @field_validator("fault_code", mode="before")
    @classmethod
    def _val_fault_code(cls, value: object) -> str | None:
        cleaned = _clean_optional_id(value, "fault_code")
        if cleaned is None:
            return None
        upper = cleaned.upper()
        if not re.match(r"^F(0[1-9]|1[0-4])$", upper):
            raise ValueError(f"Unsupported fault_code: {value!r}")
        return upper

    @field_validator("top_k", mode="before")
    @classmethod
    def _val_top_k(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return 6
        return value


class ResolveExactSpecArgs(BaseModel):
    """Arguments for resolve_exact_spec (exact page lookup or targeted specification search)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str | None = Field(default=None)
    pdf_page: int | None = Field(default=None, ge=1, le=2000)
    spec_query: str | None = Field(default=None, min_length=2, max_length=300)

    @field_validator("document_id", mode="before")
    @classmethod
    def _val_doc_id(cls, value: object) -> str | None:
        return _clean_optional_id(value, "document_id")

    @field_validator("pdf_page", mode="before")
    @classmethod
    def _val_pdf_page(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value

    @field_validator("spec_query", mode="before")
    @classmethod
    def _val_spec_query(cls, value: object) -> str | None:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return _clean_single_line(value, "spec_query")

    @model_validator(mode="after")
    def _require_page_or_query(self) -> ResolveExactSpecArgs:
        has_page = self.document_id is not None and self.pdf_page is not None
        has_query = self.spec_query is not None
        if not (has_page or has_query):
            raise ValueError("resolve_exact_spec requires either (document_id and pdf_page) or spec_query")
        return self


class GetVehicleHistoryArgs(BaseModel):
    """Arguments for get_vehicle_history (read-only history for pinned vehicle)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vehicle_id: str | None = Field(default=None)
    limit: int = Field(default=5, ge=1, le=20)

    @field_validator("vehicle_id", mode="before")
    @classmethod
    def _val_vehicle_id(cls, value: object) -> str | None:
        return _clean_optional_id(value, "vehicle_id")

    @field_validator("limit", mode="before")
    @classmethod
    def _val_limit(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return 5
        return value


class DraftReferenceArg(BaseModel):
    """Candidate reference pointer supplied by model (rebuilt server-side from verified chunks)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str | None = Field(default=None)
    manual: str | None = Field(default=None)
    pdf_page: int | None = Field(default=None, ge=1)
    chunk_id: str | None = Field(default=None)


class PrepareTicketDraftArgs(BaseModel):
    """Arguments for prepare_ticket_draft (prepares non-committing draft; never submits to TOiR)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    conclusion: str | None = Field(default=None, max_length=600)
    urgency: UrgencyLevel | None = Field(default=None)
    operations: list[str] | None = Field(default=None, max_length=12)
    spare_parts: list[str] | None = Field(default=None, max_length=16)
    references: list[DraftReferenceArg] | None = Field(default=None, max_length=12)
    reason: str | None = Field(default=None, max_length=600)
    inspection_confirmed: bool = Field(default=False)
    inspection_note: str | None = Field(default=None, max_length=600)

    @field_validator("conclusion", "reason", "inspection_note", mode="before")
    @classmethod
    def _val_opt_text(cls, value: object, info: Any) -> str | None:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return _clean_single_line(value, info.field_name)

    @field_validator("inspection_confirmed", mode="before")
    @classmethod
    def _val_inspection_confirmed(cls, value: object) -> bool:
        if value is None:
            return False
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            low = value.strip().lower()
            if low in {"true", "1", "yes"}:
                return True
            if low in {"false", "0", "no", ""}:
                return False
        raise ValueError("inspection_confirmed must be a boolean")

    @field_validator("operations", "spare_parts", mode="before")
    @classmethod
    def _val_str_list(cls, value: object, info: Any) -> list[str] | None:
        if value is None:
            return None
        if not isinstance(value, list):
            raise ValueError(f"{info.field_name} must be a list of strings")
        return [_clean_single_line(item, info.field_name) for item in value]


TOOL_ARG_MODELS: Mapping[ToolName, type[BaseModel]] = {
    ToolName.GET_ML_DIAGNOSIS: GetMLDiagnosisArgs,
    ToolName.SEARCH_MANUAL_EVIDENCE: SearchManualEvidenceArgs,
    ToolName.RESOLVE_EXACT_SPEC: ResolveExactSpecArgs,
    ToolName.GET_VEHICLE_HISTORY: GetVehicleHistoryArgs,
    ToolName.PREPARE_TICKET_DRAFT: PrepareTicketDraftArgs,
}


class PinnedTurnContext(BaseModel):
    """Immutable server-authoritative turn context pinning vehicle, engine, session, and context_version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chat_id: str = Field(..., min_length=1)
    context_version: int = Field(..., ge=1)
    vehicle_id: str = Field(..., min_length=1)
    session_id: str | None = None
    engine_model: str = Field(..., min_length=1)
    engine_group: EngineGroup
    session_state: SessionState = SessionState.SELECTED
    existing_ml: MLDiagnosis | None = None
    existing_chunks: tuple[EvidenceChunk, ...] = ()
    active_draft: TicketDraft | None = None
    allow_draft_tool: bool = True
    allow_history_tool: bool = True

    @model_validator(mode="after")
    def _validate_pinning(self) -> PinnedTurnContext:
        expected_group = resolve_engine_group(self.engine_model)
        if self.engine_group != expected_group:
            raise ValueError(
                f"engine_group {self.engine_group!r} mismatches engine_model {self.engine_model!r} ({expected_group})"
            )
        if self.existing_ml is not None and self.existing_ml.vehicle_id != self.vehicle_id:
            raise ValueError("existing_ml.vehicle_id mismatches pinned vehicle_id")
        if self.active_draft is not None and self.active_draft.vehicle_id != self.vehicle_id:
            raise ValueError("active_draft.vehicle_id mismatches pinned vehicle_id")
        return self


CHAT_ALLOWED_STATES: frozenset[SessionState] = frozenset(
    {
        SessionState.SELECTED,
        SessionState.NORMAL,
        SessionState.RECORDING_FAILURE,
        SessionState.DIAGNOSED_ANOMALY,
        SessionState.DRAFT_READY,
        SessionState.NEEDS_ACK,
        SessionState.INSUFFICIENT_EVIDENCE,
        SessionState.SUBMITTED,
        SessionState.SUBMIT_FAILED,
        SessionState.SUBMIT_UNKNOWN,
    }
)


def authorized_tools_for_context(
    pinned: PinnedTurnContext,
    *,
    ml_already_fetched: bool = False,
) -> tuple[ToolName, ...]:
    """Compute the exact authorized subset of the 5 non-committing tools for the current state."""
    if pinned.session_state not in CHAT_ALLOWED_STATES:
        return ()

    tools: list[ToolName] = []
    # get_ml_diagnosis is reachable from chat only in SELECTED before diagnosis has completed.
    if (
        pinned.session_state == SessionState.SELECTED
        and pinned.session_id is not None
        and not ml_already_fetched
        and pinned.existing_ml is None
    ):
        tools.append(ToolName.GET_ML_DIAGNOSIS)

    # Read-only manual evidence & spec tools are available across active states.
    tools.append(ToolName.SEARCH_MANUAL_EVIDENCE)
    tools.append(ToolName.RESOLVE_EXACT_SPEC)

    if pinned.allow_history_tool:
        tools.append(ToolName.GET_VEHICLE_HISTORY)

    # prepare_ticket_draft is authorized only on diagnosed anomaly states (never NORMAL/RECORDING_FAILURE/INSUFFICIENT).
    if (
        pinned.allow_draft_tool
        and pinned.session_state in {SessionState.DIAGNOSED_ANOMALY, SessionState.DRAFT_READY, SessionState.NEEDS_ACK}
    ):
        tools.append(ToolName.PREPARE_TICKET_DRAFT)

    return tuple(tools)


def _iter_string_values(obj: Any) -> list[str]:
    found: list[str] = []
    if isinstance(obj, str):
        found.append(obj)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            found.extend(_iter_string_values(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            found.extend(_iter_string_values(item))
    return found


def validate_tool_invocation(
    tool_name: str,
    raw_arguments: Mapping[str, Any] | None,
    *,
    pinned: PinnedTurnContext,
    authorized_tools: Sequence[ToolName],
) -> tuple[ToolName, BaseModel]:
    """Validate authorization, injection/foreign-engine safety, extra='forbid' schema, and pinned IDs."""
    cleaned_name = (tool_name or "").strip()
    if cleaned_name.lower() in FORBIDDEN_WRITE_TOOL_NAMES:
        raise ToolAuthorizationError(
            f"Write tool '{cleaned_name}' is strictly forbidden; ticket submission requires mechanic confirmation.",
            error_code="forbidden_write_tool",
        )
    try:
        enum_tool = ToolName(cleaned_name)
    except ValueError as exc:
        raise ToolAuthorizationError(
            f"Unknown tool '{cleaned_name}' is not in the 5-tool allowlist.",
            error_code="unknown_tool",
        ) from exc

    if enum_tool not in authorized_tools:
        raise ToolAuthorizationError(
            f"Tool '{enum_tool.value}' is not authorized in state '{pinned.session_state.value}'.",
            error_code="tool_not_authorized",
        )

    if raw_arguments is None:
        args_dict: dict[str, Any] = {}
    elif isinstance(raw_arguments, Mapping):
        args_dict = dict(raw_arguments)
    else:
        raise ToolValidationError("Tool arguments must be a JSON object.", error_code="invalid_arguments")

    # Security checks run strictly BEFORE any argument normalization.
    for text_val in _iter_string_values(args_dict):
        if detect_tool_override_attempt(text_val):
            raise ToolAuthorizationError(
                f"Prompt-injection directive detected in arguments for '{enum_tool.value}'.",
                error_code="prompt_injection_blocked",
            )
        if enum_tool in {ToolName.SEARCH_MANUAL_EVIDENCE, ToolName.RESOLVE_EXACT_SPEC, ToolName.PREPARE_TICKET_DRAFT}:
            foreign = detect_foreign_engine_mention(text_val, pinned.engine_model, pinned.engine_group)
            if foreign:
                raise ToolAuthorizationError(
                    f"Foreign engine mention {foreign} blocked for pinned engine {pinned.engine_model}.",
                    error_code="foreign_engine_blocked",
                )

    arg_model = TOOL_ARG_MODELS[enum_tool]
    try:
        validated = arg_model.model_validate(args_dict)
    except ValidationError as exc:
        raise ToolValidationError(
            f"Arguments for '{enum_tool.value}' failed strict schema validation: {exc}",
            error_code="schema_validation_failed",
        ) from exc

    # Verify pinned identity consistency after schema validation.
    arg_vid = getattr(validated, "vehicle_id", None)
    if arg_vid is not None and arg_vid != pinned.vehicle_id:
        raise ToolAuthorizationError(
            f"vehicle_id '{arg_vid}' does not match pinned vehicle '{pinned.vehicle_id}'.",
            error_code="pinned_vehicle_mismatch",
        )
    arg_sid = getattr(validated, "session_id", None)
    if arg_sid is not None and pinned.session_id is not None and arg_sid != pinned.session_id:
        raise ToolAuthorizationError(
            f"session_id '{arg_sid}' does not match pinned session '{pinned.session_id}'.",
            error_code="pinned_session_mismatch",
        )

    return enum_tool, validated


def timeout_for_tool(
    tool_name: ToolName,
    settings: Settings,
    *,
    turn_deadline: float | None = None,
) -> float:
    """Compute bounded tool timeout separating fast tools (15s) from prepare_ticket_draft (60s)."""
    base = (
        float(settings.dm_draft_tool_timeout_seconds)
        if tool_name in LLM_BACKED_TOOLS
        else float(settings.dm_tool_timeout_seconds)
    )
    if turn_deadline is None:
        return base
    remaining = turn_deadline - time.monotonic()
    return max(0.0, min(base, remaining))


class _DeadlineCancelEvent(threading.Event):
    """Cooperative cancellation event distinguishing deadline expiration from caller cancellation."""

    def __init__(self) -> None:
        super().__init__()
        self.timed_out: bool = False
        self.outer_managed: bool = True


_ORPHAN_TOOL_THREADS_LOCK = threading.Lock()
_ORPHAN_TOOL_THREADS = 0


def get_orphan_tool_thread_count() -> int:
    """Return the count of tool worker threads still alive after timeout or cancellation."""
    with _ORPHAN_TOOL_THREADS_LOCK:
        return _ORPHAN_TOOL_THREADS


def reset_orphan_tool_thread_count() -> None:
    """Reset the orphan tool thread counter (intended for tests)."""
    global _ORPHAN_TOOL_THREADS
    with _ORPHAN_TOOL_THREADS_LOCK:
        _ORPHAN_TOOL_THREADS = 0


def _record_orphan_tool_thread(tool_name: str, reason: str, worker: threading.Thread) -> None:
    global _ORPHAN_TOOL_THREADS
    if not worker.is_alive():
        return
    with _ORPHAN_TOOL_THREADS_LOCK:
        _ORPHAN_TOOL_THREADS += 1
        orphan_count = _ORPHAN_TOOL_THREADS
    logging.getLogger(__name__).warning(
        "Tool '%s' exited via %s while worker thread '%s' is still alive (orphan_count=%d).",
        tool_name,
        reason,
        worker.name,
        orphan_count,
    )


def execute_tool_with_deadline[T](
    fn: Callable[[threading.Event], T],
    *,
    timeout_s: float,
    cancel_event: threading.Event,
    tool_name: str,
) -> T:
    """Execute a synchronous tool bounded by timeout_s and cooperative cancel_event propagation."""
    if cancel_event.is_set():
        if bool(getattr(cancel_event, "timed_out", False)):
            raise ToolTimeoutError(f"Tool '{tool_name}' exceeded outer deadline before execution.", timeout_s=0.0)
        raise ToolCancelledError(f"Tool '{tool_name}' cancelled before execution.")
    if timeout_s <= 0.0:
        raise ToolTimeoutError(f"Tool '{tool_name}' exceeded remaining turn deadline.", timeout_s=0.0)

    local_cancel = _DeadlineCancelEvent()
    done = threading.Event()
    holder: dict[str, Any] = {}

    def _worker() -> None:
        try:
            holder["result"] = fn(local_cancel)
        except BaseException as exc:  # noqa: BLE001
            holder["exc"] = exc
        finally:
            done.set()

    worker = threading.Thread(target=_worker, daemon=True, name=f"dm-tool-{tool_name}")
    worker.start()

    deadline = time.monotonic() + timeout_s
    while not done.is_set():
        if cancel_event.is_set():
            if bool(getattr(cancel_event, "timed_out", False)):
                local_cancel.timed_out = True
                local_cancel.set()
                _record_orphan_tool_thread(tool_name, "outer_deadline", worker)
                raise ToolTimeoutError(
                    f"Tool '{tool_name}' exceeded outer deadline while in flight.",
                    timeout_s=timeout_s,
                )
            local_cancel.set()
            _record_orphan_tool_thread(tool_name, "cancelled", worker)
            raise ToolCancelledError(f"Tool '{tool_name}' cancelled while in flight.")
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            local_cancel.timed_out = True
            local_cancel.set()
            _record_orphan_tool_thread(tool_name, "timeout", worker)
            raise ToolTimeoutError(
                f"Tool '{tool_name}' timed out after {timeout_s:.2f}s.",
                timeout_s=timeout_s,
            )
        done.wait(timeout=min(0.015, rem))

    if cancel_event.is_set():
        if bool(getattr(cancel_event, "timed_out", False)):
            local_cancel.timed_out = True
            local_cancel.set()
            raise ToolTimeoutError(
                f"Tool '{tool_name}' exceeded outer deadline upon completion.",
                timeout_s=timeout_s,
            )
        local_cancel.set()
        raise ToolCancelledError(f"Tool '{tool_name}' cancelled upon completion.")
    if "exc" in holder:
        raise holder["exc"]
    return holder["result"]


def tool_catalog_lines(authorized_tools: Sequence[ToolName]) -> str:
    """Render concise Russian tool descriptions strictly for authorized non-committing tools."""
    descriptions: dict[ToolName, str] = {
        ToolName.GET_ML_DIAGNOSIS: (
            "- get_ml_diagnosis(vehicle_id?, session_id?): получить результат акустической ML-диагностики "
            "для выбранных ТС и сессии."
        ),
        ToolName.SEARCH_MANUAL_EVIDENCE: (
            "- search_manual_evidence(query, fault_code?, top_k=6): найти подтверждённые фрагменты "
            "руководства строго для закреплённого двигателя."
        ),
        ToolName.RESOLVE_EXACT_SPEC: (
            "- resolve_exact_spec(document_id?, pdf_page?, spec_query?): получить точную страницу или "
            "табличный норматив в рамках закреплённого двигателя."
        ),
        ToolName.GET_VEHICLE_HISTORY: (
            "- get_vehicle_history(vehicle_id?, limit=5): получить историю проверок и подтверждённых заявок ТС."
        ),
        ToolName.PREPARE_TICKET_DRAFT: (
            "- prepare_ticket_draft(conclusion?, urgency?, operations?, spare_parts?, references?, reason?, "
            "inspection_confirmed?, inspection_note?): "
            "подготовить и проверить черновик заявки ТОиР (ТОЛЬКО черновик; отправка в ТОиР недоступна)."
        ),
    }
    if not authorized_tools:
        return "(В текущем состоянии внешние инструменты не требуются.)"
    return "\n".join(descriptions[t] for t in authorized_tools if t in descriptions)


def build_openai_tool_schemas(authorized_tools: Sequence[ToolName]) -> list[dict[str, Any]]:
    """Build strict OpenAI-compatible function tool definitions limited to authorized_tools."""
    descriptions: dict[ToolName, str] = {
        ToolName.GET_ML_DIAGNOSIS: (
            "Fetch current ML diagnosis (status, fault code, score, confidence, signal quality) "
            "for the pinned vehicle/session."
        ),
        ToolName.SEARCH_MANUAL_EVIDENCE: (
            "Search verified manuals for the pinned engine model "
            "(procedures, clearances, torques, pressures, causes, bans)."
        ),
        ToolName.RESOLVE_EXACT_SPEC: (
            "Retrieve exact PDF page by (document_id, pdf_page) or targeted spec/table lookup "
            "(spec_query) in the pinned group."
        ),
        ToolName.GET_VEHICLE_HISTORY: (
            "Retrieve past acoustic check sessions, anomaly score dynamics, and submitted TOiR tickets "
            "for the pinned vehicle."
        ),
        ToolName.PREPARE_TICKET_DRAFT: (
            "Prepare and verify a non-committing TOiR ticket draft for mechanic review. Never submits to TOiR."
        ),
    }
    schemas: list[dict[str, Any]] = []
    for tool in authorized_tools:
        if tool not in SAFE_TOOL_ALLOWLIST:
            continue
        model_cls = TOOL_ARG_MODELS[tool]
        raw_schema = model_cls.model_json_schema()
        raw_schema["additionalProperties"] = False
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": tool.value,
                    "description": descriptions[tool],
                    "parameters": raw_schema,
                },
            }
        )
    return schemas
