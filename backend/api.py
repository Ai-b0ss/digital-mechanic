"""FastAPI HTTP API surface, lifecycle management, and synchronous port orchestration."""

from __future__ import annotations

import asyncio
import hmac
import importlib
import importlib.util
import logging
import math
import mimetypes
import os
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import anyio
from fastapi import Body, Depends, FastAPI, Header, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agent.llm_provider import (
    LLMCancelledError,
    LLMTimeoutError,
)
from agent.orchestrator import (
    DiagnosticOrchestrator,
    DraftBuildOutcome,
    OrchestratorCancelledError,
    StaleContextError,
    TurnOutcome,
    has_inline_citation_leak,
    is_executable_procedural_step,
)
from agent.policy import (
    SCORE_ESCALATION_THRESHOLD,
    SOFT_LOW_ANOMALY_SCORE_THRESHOLD,
    EvidenceGateResult,
    assess_diagnosis_policy,
    detect_foreign_engine_mention,
    detect_polarity_conflicts,
    detect_tool_override_attempt,
    evaluate_evidence_gate,
    get_confidence_policy_metadata,
    has_false_healthy_clearance,
    has_unnegated_drive_permission,
    resolve_engine_group,
    sanitize_untrusted_excerpt,
    sanitize_untrusted_field,
    validate_confirmation_policy,
    validate_diagnosis_safety,
)
from agent.tools import ToolCancelledError, ToolTimeoutError, execute_tool_with_deadline
from backend.fleet_catalog import FleetCatalog
from backend.manual_pages import create_manual_pages_router
from backend.middleware import (
    APIError,
    SecurityAndObservabilityMiddleware,
    clear_operator_auth_cookie,
    emit_http_log,
    extract_operator_cookie,
    get_correlation_id,
    make_chat_owner_dependency,
    make_token_auth_dependency,
    register_exception_handlers,
    set_operator_auth_cookie,
    verify_same_origin_cookie_request,
)
from backend.ml_client import MLClient
from backend.state_store import (
    ContextVersionConflictError,
    DraftNotFoundError,
    DraftVersionConflictError,
    InvalidStateTransitionError,
    LeaseFencingError,
    SessionNotFoundError,
    SQLiteStateStore,
    StaleDraftError,
    SubmissionConflictError,
)
from backend.support_events import emit_support_escalation_event
from backend.toir_client import (
    TOiRClient,
    TOiRPayloadValidationError,
    TOiRRejectedError,
    TOiRUnknownOutcomeError,
)
from config.settings import Settings, get_settings
from contracts.models import (
    CANCELLABLE_STATES,
    OFFICIAL_FAULT_TYPES,
    URGENCY_OPERATIONAL_MEANINGS,
    AttemptRecord,
    ChatMessage,
    ChatSession,
    ConfirmDraftRequest,
    EvidenceChunk,
    FaultType,
    GroundedItem,
    MLDiagnosis,
    PriorityRationale,
    SessionState,
    SessionSummary,
    SourceConflict,
    StructuredDiagnosticSections,
    SubmissionRecord,
    SubmissionStatus,
    TicketDraft,
    TicketReference,
    UrgencyLevel,
    VehicleCard,
    is_transition_allowed,
)
from contracts.ports import (
    EngineCapabilityPort,
    FleetCatalogPort,
    HistoryReaderPort,
    LLMProviderPort,
    MLClientPort,
    RetrieverPort,
    StateStorePort,
    TOiRClientPort,
    VerifierPort,
)

if TYPE_CHECKING:
    from rag.index_store import IndexStore

mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("font/woff", ".woff")

_DRAFT_ALLOWED_STATES: frozenset[SessionState] = frozenset(
    {
        SessionState.DIAGNOSED_ANOMALY,
        SessionState.DRAFT_READY,
        SessionState.NEEDS_ACK,
        SessionState.SUBMIT_FAILED,
    }
)
_DIAGNOSE_ALLOWED_STATES: frozenset[SessionState] = frozenset(
    {
        SessionState.SELECTED,
        SessionState.SERVICE_ERROR,
        SessionState.CANCELLED,
    }
)
_CHAT_FORBIDDEN_STATES: frozenset[SessionState] = frozenset(
    {
        SessionState.IDLE,
        SessionState.FETCHING_DIAGNOSIS,
        SessionState.SUBMITTING,
        SessionState.SERVICE_ERROR,
        SessionState.CANCELLED,
        SessionState.CLOSED,
    }
)
_PATCH_FORBIDDEN_STATES: frozenset[SessionState] = frozenset(
    {
        SessionState.IDLE,
        SessionState.SELECTED,
        SessionState.FETCHING_DIAGNOSIS,
        SessionState.NORMAL,
        SessionState.RECORDING_FAILURE,
        SessionState.SUBMITTING,
        SessionState.SUBMITTED,
        SessionState.SUBMIT_UNKNOWN,
        SessionState.CANCELLED,
        SessionState.CLOSED,
    }
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_IDEMPOTENCY_KEY_RE = re.compile(r"^[A-Za-z0-9._:\-]{1,128}$")
_CANCEL_WAIT_TIMEOUT_S = 2.5

_FALLBACK_HTML_SHELL = """<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="robots" content="noindex, nofollow">
  <title>Цифровой механик — диагностика двигателей</title>
</head>
<body>
  <main>
    <h1>Цифровой механик</h1>
    <p>HTTP API диагностики двигателей и подготовки заявок ТОиР активен.</p>
    <p>Используйте <code>/api/v1/health</code>, <code>/api/v1/vehicles</code> и <code>/api/v1/chats</code>.</p>
  </main>
</body>
</html>
"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower().replace("ё", "е"))


class SelectContextRequest(BaseModel):
    """Payload binding a chat session to a specific vehicle and acoustic inspection session."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str = Field(..., min_length=1, max_length=128)
    session_id: str = Field(..., min_length=1, max_length=128)
    reset: bool = False

    @field_validator("vehicle_id", "session_id", mode="before")
    @classmethod
    def _strip_ids(cls, value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("must be a non-blank string")
        return value.strip()


ExpectedContextVersion = Annotated[int | None, Header(alias="X-Context-Version", ge=1)]


def _require_context_version(session: ChatSession, expected: int | None) -> None:
    if expected is not None and session.context_version != expected:
        raise APIError(
            status_code=409,
            code="CONTEXT_VERSION_CONFLICT",
            message_ru="Контекст записи изменился. Выберите запись заново.",
            retryable=True,
        )


class ChatMessageRequest(BaseModel):
    """Incoming mechanic chat message request."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    content: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        validation_alias=AliasChoices("content", "message"),
    )

    @field_validator("content", mode="before")
    @classmethod
    def _strip_content(cls, value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("content must be a non-blank string")
        return value.strip()


class CreateDraftRequest(BaseModel):
    """Optional mechanic hints for explicit server-verified draft preparation."""

    model_config = ConfigDict(extra="forbid")

    conclusion: str | None = Field(default=None, max_length=1000)
    operations: list[str] | None = Field(default=None, max_length=12)
    spare_parts: list[str] | None = Field(default=None, max_length=16)
    inspection_confirmed: bool = False
    inspection_note: str | None = Field(default=None, max_length=1000)


class PatchDraftRequest(BaseModel):
    """CAS-guarded mechanic draft edit request (never accepts client-provided proofs or hashes)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    draft_version: int = Field(..., ge=1)
    version_hash: str
    conclusion: str | None = Field(default=None, max_length=2000)
    operations: list[str] | None = Field(default=None, max_length=12)
    spare_parts: list[str] | None = Field(default=None, max_length=16)
    urgency: UrgencyLevel | None = None
    inspection_acknowledged: bool | None = Field(
        default=None,
        validation_alias=AliasChoices("inspection_acknowledged", "warning_acknowledged"),
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_conflicting_ack_aliases(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            has_primary = "inspection_acknowledged" in data
            has_alias = "warning_acknowledged" in data
            if has_primary and has_alias:
                if bool(data["inspection_acknowledged"]) != bool(data["warning_acknowledged"]):
                    raise ValueError(
                        "inspection_acknowledged and warning_acknowledged cannot disagree"
                    )
                copied = dict(data)
                copied.pop("warning_acknowledged", None)
                return copied
        return data

    @field_validator("version_hash", mode="before")
    @classmethod
    def _validate_hash(cls, value: object) -> str:
        if not isinstance(value, str) or not _SHA256_RE.match(value.strip()):
            raise ValueError("version_hash must be a 64-character lowercase SHA-256 hex digest")
        return value.strip()

    @field_validator("conclusion", mode="before")
    @classmethod
    def _validate_conclusion(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("conclusion must be a non-blank string when provided")
        return value.strip()

    @field_validator("operations", "spare_parts")
    @classmethod
    def _validate_lists(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("list items must be non-blank strings")
            cleaned.append(item.strip())
        return cleaned


def _summarize_vehicle_history_dynamics(
    score_series: Sequence[Mapping[str, Any]],
    submitted_tickets: Sequence[Mapping[str, Any]],
) -> tuple[str, list[str]]:
    """Compute factual check-to-check comparison notes and trend without fabricating failure dates or coercing None."""
    notes: list[str] = []
    valid_points: list[Mapping[str, Any]] = []
    failed_sessions: list[str] = []
    for entry in score_series:
        sid = str(entry.get("session_id") or "")
        status = entry.get("status")
        score = entry.get("anomaly_score")
        if status == "check_failed" or score is None:
            if sid:
                failed_sessions.append(sid)
            continue
        valid_points.append(entry)

    trend_direction = "insufficient_data"
    if len(valid_points) >= 2:
        prev = valid_points[-2]
        latest = valid_points[-1]
        prev_score = float(prev["anomaly_score"])
        latest_score = float(latest["anomaly_score"])
        delta = latest_score - prev_score
        prev_sid = str(prev.get("session_id") or "")
        latest_sid = str(latest.get("session_id") or "")
        prev_status = str(prev.get("status") or "unknown")
        latest_status = str(latest.get("status") or "unknown")
        prev_code = prev.get("anomaly_type")
        latest_code = latest.get("anomaly_type")

        if delta >= 0.08 or (prev_status == "normal" and latest_status == "anomaly"):
            trend_direction = "worsening"
        elif delta <= -0.08 or (prev_status == "anomaly" and latest_status == "normal"):
            trend_direction = "improving"
        else:
            trend_direction = "stable"

        prev_tag = f"{prev_status}" + (f"/{prev_code}" if prev_code else "")
        latest_tag = f"{latest_status}" + (f"/{latest_code}" if latest_code else "")
        notes.append(
            f"Сравнение последних валидных проверок: {prev_sid} ({prev_tag}, оценка {prev_score:.2f}) -> "
            f"{latest_sid} ({latest_tag}, оценка {latest_score:.2f}, изменение {delta:+.2f})."
        )
        if len(valid_points) >= 3:
            first = valid_points[0]
            first_score = float(first["anomaly_score"])
            total_delta = latest_score - first_score
            notes.append(
                f"Динамика по {len(valid_points)} валидным проверкам ({first.get('session_id')} -> {latest_sid}): "
                f"{first_score:.2f} -> {latest_score:.2f} ({total_delta:+.2f})."
            )
    elif len(valid_points) == 1:
        only = valid_points[0]
        only_tag = str(only.get("status") or "unknown") + (
            f"/{only['anomaly_type']}" if only.get("anomaly_type") else ""
        )
        notes.append(
            f"Зафиксирована 1 валидная проверка: {only.get('session_id')} "
            f"({only_tag}, оценка {float(only['anomaly_score']):.2f})."
        )

    fault_counts: dict[str, int] = {}
    for pt in valid_points:
        code = pt.get("anomaly_type")
        if isinstance(code, str) and code.strip():
            fault_counts[code.strip().upper()] = fault_counts.get(code.strip().upper(), 0) + 1
    repeated = [f"{code} ({cnt}x)" for code, cnt in sorted(fault_counts.items()) if cnt >= 2]
    if repeated:
        notes.append(f"Повторяющиеся коды аномалий в истории ТС: {', '.join(repeated)}.")

    if failed_sessions:
        notes.append(
            f"Сессии со сбоем записи (check_failed, метрики отсутствуют / null): {', '.join(failed_sessions)}."
        )

    if submitted_tickets:
        ticket_parts: list[str] = []
        for t in submitted_tickets[-3:]:
            tid = t.get("external_ticket_id") or t.get("submission_id")
            tsid = t.get("session_id")
            tcode = t.get("anomaly_type")
            turg = t.get("urgency")
            extra = ", ".join(p for p in (tcode, turg) if p)
            ticket_parts.append(f"{tid} (сессия {tsid}" + (f", {extra}" if extra else "") + ")")
        notes.append(f"Ранее отправленные заявки ТОиР ({len(submitted_tickets)}): {'; '.join(ticket_parts)}.")

    return trend_direction, notes


_TREND_DEADBAND = 0.05
_TREND_NO_PREDICTION_NOTE = (
    "Оценка отражает только историческую динамику anomaly_score по выполненным проверкам "
    "и не является прогнозом даты отказа или остаточного ресурса двигателя."
)
_FLEET_TRIAGE_RULE_VERSION = "b3-triage-v1"
_URGENCY_LADDER: tuple[UrgencyLevel, ...] = ("low", "medium", "high")
_OFFICIAL_FAULTS_MAP: dict[str, FaultType] = {ft.code: ft for ft in OFFICIAL_FAULT_TYPES}
_HIGH_BASE_FAULT_CODES: tuple[str, ...] = tuple(
    sorted(ft.code for ft in OFFICIAL_FAULT_TYPES if ft.base_urgency == "high")
)
_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)


def _safe_parse_timestamp_utc(raw: str | None) -> tuple[int, datetime, str]:
    """Parse ISO-8601 timestamp safely without raising on missing or malformed values."""
    if not isinstance(raw, str) or not raw.strip():
        return (1, datetime.min.replace(tzinfo=UTC), "")
    cleaned = raw.strip()
    normalized = f"{cleaned[:-1]}+00:00" if cleaned.endswith("Z") else cleaned
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return (1, datetime.min.replace(tzinfo=UTC), cleaned)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    else:
        parsed = parsed.astimezone(UTC)
    return (0, parsed, cleaned)


def _finite_metric(value: object) -> float | None:
    """Return a rounded finite float or None; never coerces missing values to 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    return round(fval, 4)


def _resolve_fault_entry(catalog: FleetCatalogPort, code: str | None) -> FaultType | None:
    if not isinstance(code, str) or not code.strip():
        return None
    norm_code = code.strip().upper()
    entry = catalog.get_fault_type(norm_code)
    if entry is not None:
        return entry
    return _OFFICIAL_FAULTS_MAP.get(norm_code)


def _build_chronological_points(
    sessions: Sequence[SessionSummary],
    *,
    catalog: FleetCatalogPort,
    tickets_by_session: Mapping[str, list[str]],
) -> list[dict[str, Any]]:
    """Order sessions chronologically oldest -> newest, preserving null scores for gaps/check_failed."""
    ordered = sorted(
        sessions,
        key=lambda sess: (_safe_parse_timestamp_utc(sess.recorded_at), sess.session_id),
    )
    points: list[dict[str, Any]] = []
    for sess in ordered:
        is_failed = sess.status == "check_failed" or sess.signal_quality == "bad"
        score = None if is_failed else _finite_metric(sess.anomaly_score)
        conf = None if is_failed else _finite_metric(sess.confidence)
        raw_code = (
            sess.anomaly_type.strip().upper()
            if isinstance(sess.anomaly_type, str) and sess.anomaly_type.strip()
            else None
        )
        anomaly_type = None if is_failed else raw_code
        fault = _resolve_fault_entry(catalog, anomaly_type)
        sess_tickets = list(tickets_by_session.get(sess.session_id, ()))
        points.append(
            {
                "session_id": sess.session_id,
                "recorded_at": sess.recorded_at,
                "status": sess.status,
                "signal_quality": sess.signal_quality,
                "anomaly_score": score,
                "confidence": conf,
                "anomaly_type": anomaly_type,
                "anomaly_title": fault.title if fault is not None else None,
                "is_gap": bool(is_failed or score is None),
                "requires_repeat_recording": is_failed,
                "has_submitted_ticket": bool(sess_tickets),
                "ticket_ids": sess_tickets,
            }
        )
    return points


def _compute_history_trend(points: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute explicit non-predictive B2 trend explanation over valid scored chronological points."""
    valid = [p for p in points if not p["is_gap"] and p["anomaly_score"] is not None]
    gap_count = len(points) - len(valid)
    latest_check_failed = bool(points and points[-1]["requires_repeat_recording"])
    has_anomaly_in_window = any(
        p["status"] == "anomaly" and not p["requires_repeat_recording"] for p in points
    )

    consecutive_anomalies = 0
    if not latest_check_failed:
        for point in reversed(points):
            if point["is_gap"]:
                continue
            if point["status"] == "anomaly":
                consecutive_anomalies += 1
            else:
                break

    gap_note = (
        f" Пропущено замеров из-за сбоя записи или отсутствия оценки: {gap_count} "
        "(отображаются как разрыв null, не как 0.00)."
        if gap_count > 0
        else ""
    )
    latest_fail_note = (
        " Последняя проверка завершилась сбоем записи (check_failed / качество bad): "
        "выводы о текущем состоянии двигателя не делаются, требуется повторная запись."
        if latest_check_failed
        else ""
    )

    if not valid:
        if not points:
            explanation = "История акустических проверок по данному ТС отсутствует; расчёт динамики невозможен."
        else:
            explanation = (
                f"В выбранном окне ({len(points)} проверок) нет валидных значений anomaly_score."
                f"{gap_note}{latest_fail_note}"
            )
        return {
            "direction": "insufficient_data",
            "direction_label_ru": "Недостаточно валидных замеров",
            "delta": None,
            "latest_step_delta": None,
            "valid_points_count": 0,
            "gap_points_count": gap_count,
            "first_valid_score": None,
            "last_valid_score": None,
            "min_score": None,
            "max_score": None,
            "latest_check_failed": latest_check_failed,
            "has_anomaly_in_window": has_anomaly_in_window,
            "consecutive_anomalies": 0,
            "explanation_ru": explanation.strip(),
            "no_failure_prediction_note": _TREND_NO_PREDICTION_NOTE,
            "forecast_included": False,
        }

    scores = [float(p["anomaly_score"]) for p in valid]
    first_s = scores[0]
    last_s = scores[-1]
    min_s = min(scores)
    max_s = max(scores)

    if len(valid) == 1:
        only = valid[0]
        explanation = (
            f"Доступен только 1 валидный замер ({only['session_id']}: anomaly_score = {first_s:.2f}); "
            "для оценки динамики требуется не менее 2 валидных проверок."
            f"{gap_note}{latest_fail_note}"
        )
        return {
            "direction": "insufficient_data",
            "direction_label_ru": "Недостаточно валидных замеров",
            "delta": None,
            "latest_step_delta": None,
            "valid_points_count": 1,
            "gap_points_count": gap_count,
            "first_valid_score": first_s,
            "last_valid_score": last_s,
            "min_score": min_s,
            "max_score": max_s,
            "latest_check_failed": latest_check_failed,
            "has_anomaly_in_window": has_anomaly_in_window,
            "consecutive_anomalies": consecutive_anomalies,
            "explanation_ru": explanation.strip(),
            "no_failure_prediction_note": _TREND_NO_PREDICTION_NOTE,
            "forecast_included": False,
        }

    prev_s = scores[-2]
    delta = round(last_s - first_s, 4)
    step_delta = round(last_s - prev_s, 4)
    first_id = valid[0]["session_id"]
    last_id = valid[-1]["session_id"]

    if (
        has_anomaly_in_window
        and valid[-1]["status"] == "normal"
        and last_s < max_s
        and step_delta <= -0.10
    ):
        direction = "decreasing"
        direction_label_ru = "Снижение после ранее зафиксированного отклонения"
        base_expl = (
            f"По {len(valid)} валидным проверкам показатель снизился до {last_s:.2f} ({last_id}) "
            f"после максимума {max_s:.2f} (последний шаг {step_delta:+.2f}; "
            f"от {first_id} {first_s:.2f} к {last_id} {last_s:.2f}, итог {delta:+.2f}). "
            "Отсутствие отклонения на последнем замере не является автоматическим допуском — "
            "оценку эксплуатации выполняет ответственный механик."
        )
    elif (delta >= _TREND_DEADBAND and step_delta >= -0.05) or step_delta >= 0.15:
        direction = "increasing"
        direction_label_ru = "Рост показателя"
        base_expl = (
            f"Зафиксирован рост anomaly_score по {len(valid)} валидным проверкам: "
            f"с {first_s:.2f} ({first_id}) до {last_s:.2f} ({last_id}), "
            f"изменение {delta:+.2f} (последний шаг {step_delta:+.2f}, диапазон {min_s:.2f}–{max_s:.2f})."
        )
    elif (delta <= -_TREND_DEADBAND and step_delta <= 0.05) or step_delta <= -0.15:
        direction = "decreasing"
        direction_label_ru = "Снижение показателя"
        base_expl = (
            f"Зафиксировано снижение anomaly_score по {len(valid)} валидным проверкам: "
            f"с {first_s:.2f} ({first_id}) до {last_s:.2f} ({last_id}), "
            f"изменение {delta:+.2f} (последний шаг {step_delta:+.2f}, диапазон {min_s:.2f}–{max_s:.2f})."
        )
    else:
        direction = "stable"
        direction_label_ru = "Стабильный уровень"
        base_expl = (
            f"Показатель anomaly_score по {len(valid)} валидным проверкам остаётся в стабильном диапазоне "
            f"{min_s:.2f}–{max_s:.2f}: с {first_s:.2f} ({first_id}) до {last_s:.2f} ({last_id}), "
            f"изменение {delta:+.2f} (последний шаг {step_delta:+.2f})."
        )

    return {
        "direction": direction,
        "direction_label_ru": direction_label_ru,
        "delta": delta,
        "latest_step_delta": step_delta,
        "valid_points_count": len(valid),
        "gap_points_count": gap_count,
        "first_valid_score": first_s,
        "last_valid_score": last_s,
        "min_score": min_s,
        "max_score": max_s,
        "latest_check_failed": latest_check_failed,
        "has_anomaly_in_window": has_anomaly_in_window,
        "consecutive_anomalies": consecutive_anomalies,
        "explanation_ru": f"{base_expl}{gap_note}{latest_fail_note}".strip(),
        "no_failure_prediction_note": _TREND_NO_PREDICTION_NOTE,
        "forecast_included": False,
    }


def _evaluate_vehicle_triage(
    card: VehicleCard,
    all_points: Sequence[dict[str, Any]],
    *,
    catalog: FleetCatalogPort,
    submitted_tickets: Sequence[SubmissionRecord],
    warning_threshold: float,
) -> tuple[dict[str, Any], tuple[Any, ...]]:
    """Classify a vehicle into normal / attention / quarantine with justified policy-aligned priority."""
    window_points = list(all_points[-5:])
    trend = _compute_history_trend(window_points)
    latest = all_points[-1] if all_points else None
    latest_ts_parsed = _safe_parse_timestamp_utc(latest["recorded_at"] if latest else None)
    latest_epoch = (
        (latest_ts_parsed[1] - _EPOCH_UTC).total_seconds() if latest_ts_parsed[0] == 0 else float("-inf")
    )
    prior_anomalies = sum(
        1 for p in all_points[:-1] if p["status"] == "anomaly" and not p["requires_repeat_recording"]
    )

    urgency: UrgencyLevel | None = None
    base_urgency: UrgencyLevel | None = None
    requires_repeat = False
    requires_ack_warning = False

    if latest is None or latest["status"] is None:
        triage_status = "attention"
        triage_label_ru = "Требует внимания"
        triage_reason_code = "missing_data"
        triage_reason_ru = (
            "Данные диагностических проверок отсутствуют или неполны: требуется первичная проверка "
            "(не относится к норме или карантину)."
        )
        bucket_rank = 2
        sub_rank = 0
        sort_score = -1.0
        priority_score = 25
    elif latest["requires_repeat_recording"]:
        triage_status = "attention"
        triage_label_ru = "Требует внимания"
        triage_reason_code = "repeat_recording_required"
        triage_reason_ru = (
            "Последняя запись отбракована (check_failed / качество bad): выводы о состоянии двигателя "
            "не делаются, ТС не помещается в карантин — требуется повторная запись."
        )
        requires_repeat = True
        bucket_rank = 2
        sub_rank = 1
        sort_score = -1.0
        priority_score = 30
    elif latest["status"] == "anomaly":
        fault_code = latest["anomaly_type"]
        fault_entry = _resolve_fault_entry(catalog, fault_code)
        base_urgency = fault_entry.base_urgency if fault_entry is not None else "medium"
        score = latest["anomaly_score"]
        conf = latest["confidence"]
        escalated = False
        if score is not None and score >= SCORE_ESCALATION_THRESHOLD and base_urgency != "high":
            urgency = _URGENCY_LADDER[_URGENCY_LADDER.index(base_urgency) + 1]
            escalated = True
        else:
            urgency = base_urgency

        requires_ack_warning = bool(
            latest["signal_quality"] == "warning"
            or (conf is not None and conf < warning_threshold)
            or (score is not None and score < SOFT_LOW_ANOMALY_SCORE_THRESHOLD)
        )
        fault_label = (
            f"{fault_code} ({latest['anomaly_title']})"
            if fault_code and latest["anomaly_title"]
            else (fault_code or "без кода")
        )
        score_txt = f"{score:.2f}" if score is not None else "н/д"
        warn_suffix = (
            " Требуется очный осмотр и явное подтверждение из-за предупреждения качества записи "
            "или сниженной уверенности ML."
            if requires_ack_warning
            else ""
        )
        sort_score = float(score) if score is not None else -1.0
        score_unit = float(score) if score is not None else 0.0

        if urgency == "high":
            triage_status = "quarantine"
            triage_label_ru = "Карантин"
            bucket_rank = 3
            if base_urgency == "high":
                triage_reason_code = "critical_fault_high"
                triage_reason_ru = (
                    f"Высокий приоритет ({fault_label}, anomaly_score={score_txt}): базовая критичность узла high — "
                    f"рекомендация: {URGENCY_OPERATIONAL_MEANINGS['high']} "
                    f"(не является автоматическим запретом без подтверждённой ссылки на руководство).{warn_suffix}"
                )
                sub_rank = 2
                priority_score = min(100, 90 + round(score_unit * 10))
            else:
                triage_reason_code = "escalated_score_high"
                triage_reason_ru = (
                    f"Высокий приоритет ({fault_label}, anomaly_score={score_txt} >= "
                    f"{SCORE_ESCALATION_THRESHOLD:.2f}): базовая срочность {base_urgency} повышена на +1 ступень "
                    f"до high — рекомендация: {URGENCY_OPERATIONAL_MEANINGS['high']}.{warn_suffix}"
                )
                sub_rank = 1
                priority_score = min(89, 80 + round(score_unit * 9))
        elif urgency == "medium":
            triage_status = "attention"
            triage_label_ru = "Требует внимания"
            triage_reason_code = "anomaly_medium"
            bucket_rank = 2
            sub_rank = 3
            priority_score = min(75, 55 + round(score_unit * 20))
            if escalated:
                triage_reason_ru = (
                    f"Средний приоритет ({fault_label}, anomaly_score={score_txt} >= "
                    f"{SCORE_ESCALATION_THRESHOLD:.2f}): базовая срочность {base_urgency} повышена на +1 ступень "
                    f"до medium — плановая дефектовка на ближайшем ТО под наблюдением.{warn_suffix}"
                )
            else:
                triage_reason_ru = (
                    f"Средний приоритет ({fault_label}, anomaly_score={score_txt}): "
                    f"плановая дефектовка на ближайшем ТО под контролем механика.{warn_suffix}"
                )
        else:
            triage_status = "attention"
            triage_label_ru = "Требует внимания"
            triage_reason_code = "anomaly_low"
            bucket_rank = 2
            sub_rank = 2
            priority_score = min(54, 35 + round(score_unit * 19))
            triage_reason_ru = (
                f"Низкий приоритет ({fault_label}, anomaly_score={score_txt}): "
                f"плановая проверка узла при следующем обслуживании.{warn_suffix}"
            )
    else:
        triage_status = "normal"
        triage_label_ru = "Норма"
        triage_reason_code = "normal_latest"
        score = latest["anomaly_score"]
        score_txt = f"{score:.2f}" if score is not None else "н/д"
        prior_suffix = f" В истории ранее фиксировались отклонения ({prior_anomalies})." if prior_anomalies else ""
        triage_reason_ru = (
            f"По последней проверке отклонений не выявлено (anomaly_score={score_txt}).{prior_suffix} "
            "Окончательное решение по эксплуатации принимает ответственный механик."
        )
        bucket_rank = 1
        sub_rank = 1 if prior_anomalies > 0 else 0
        sort_score = float(score) if score is not None else -1.0
        base_normal_score = round((float(score) if score is not None else 0.0) * 20)
        priority_score = min(22, base_normal_score + (2 if prior_anomalies else 0))

    latest_ticket_id = submitted_tickets[-1].external_ticket_id if submitted_tickets else None
    item = {
        "vehicle_id": card.vehicle_id,
        "plate": card.plate,
        "model": card.model,
        "display_model": card.model if (isinstance(card.model, str) and card.model.strip()) else "Модель не указана",
        "engine_model": card.engine_model,
        "engine_group": card.engine_group,
        "session_count": len(all_points),
        "triage_status": triage_status,
        "triage_label_ru": triage_label_ru,
        "triage_reason_code": triage_reason_code,
        "triage_reason_ru": triage_reason_ru,
        "urgency": urgency,
        "base_urgency": base_urgency,
        "priority_score": priority_score,
        "priority_rank": 0,
        "requires_repeat_recording": requires_repeat,
        "requires_ack_warning": requires_ack_warning,
        "latest_session_id": latest["session_id"] if latest is not None else None,
        "latest_recorded_at": latest["recorded_at"] if latest is not None else None,
        "latest_status": latest["status"] if latest is not None else None,
        "latest_signal_quality": latest["signal_quality"] if latest is not None else None,
        "latest_anomaly_type": latest["anomaly_type"] if latest is not None else None,
        "latest_anomaly_title": latest["anomaly_title"] if latest is not None else None,
        "latest_anomaly_score": latest["anomaly_score"] if latest is not None else None,
        "latest_confidence": latest["confidence"] if latest is not None else None,
        "trend_direction": trend["direction"],
        "trend_delta": trend["delta"],
        "submitted_tickets_count": len(submitted_tickets),
        "latest_ticket_id": latest_ticket_id,
    }
    sort_key = (
        -bucket_rank,
        -sub_rank,
        -sort_score,
        -int(trend["consecutive_anomalies"]),
        -latest_epoch,
        card.vehicle_id,
    )
    return item, sort_key


def _fleet_triage_policy_metadata() -> dict[str, Any]:
    return {
        "rule_version": _FLEET_TRIAGE_RULE_VERSION,
        "score_escalation_threshold": SCORE_ESCALATION_THRESHOLD,
        "high_base_faults": list(_HIGH_BASE_FAULT_CODES),
        "bad_recording_is_quarantine": False,
        "quarantine_rule_ru": (
            "Последняя проверка — отклонение (anomaly) с эффективной срочностью high: "
            "критический базовый код (F02, F03, F14) либо код со срочностью medium при anomaly_score >= 0.85 "
            "(ограниченное повышение +1 ступень; уверенность confidence не меняет приоритет)."
        ),
        "attention_rule_ru": (
            "Отклонения со срочностью medium/low, сбой записи (check_failed / signal_quality=bad — "
            "только повторная запись, не карантин), либо отсутствие данных проверок."
        ),
        "normal_rule_ru": (
            "Последняя проверка завершилась со статусом normal при годном качестве сигнала."
        ),
        "dispatch_permission_note_ru": (
            "Сводка парка носит информационно-рекомендательный характер: не заменяет очную дефектовку, "
            "не формирует запрет эксплуатации без ссылки на руководство и не выдаёт автоматический допуск в рейс."
        ),
    }


class CatalogStoreHistoryReader(HistoryReaderPort):
    """Default HistoryReaderPort backed by FleetCatalogPort and StateStorePort."""

    def __init__(
        self,
        catalog: FleetCatalogPort,
        state_store: StateStorePort,
        *,
        warning_confidence_threshold: float = 0.65,
    ) -> None:
        self._catalog = catalog
        self._state_store = state_store
        self._warning_threshold = float(warning_confidence_threshold)

    def get_vehicle_history(self, vehicle_id: str, limit: int = 5) -> dict[str, Any]:
        """Return chronological inspection points (null-safe), B2 trend, B3 triage, and enriched B1 memory."""
        bounded_limit = max(1, min(int(limit), 20))
        cleaned_id = vehicle_id.strip() if isinstance(vehicle_id, str) else ""
        vehicle = self._catalog.get_vehicle(cleaned_id) if cleaned_id else None
        catalog_sessions = self._catalog.list_sessions(cleaned_id) if vehicle is not None else []
        submitted = self._state_store.list_submitted_tickets_for_vehicle(cleaned_id) if vehicle is not None else []

        # Overlay persisted runtime ML diagnoses from vehicle_contexts without coercing check_failed None to 0.
        diag_by_session: dict[str, dict[str, Any]] = {}
        diag_lister = getattr(self._state_store, "list_diagnosed_sessions_for_vehicle", None)
        if vehicle is not None and callable(diag_lister):
            for rec in diag_lister(cleaned_id, limit=max(bounded_limit, 20)):
                sid = str(rec.get("session_id") or "")
                if sid:
                    diag_by_session[sid] = rec

        merged_sessions: list[SessionSummary] = []
        seen_sids: set[str] = set()
        for sess in catalog_sessions:
            seen_sids.add(sess.session_id)
            diag_rec = diag_by_session.get(sess.session_id)
            if diag_rec is None:
                merged_sessions.append(sess)
                continue
            status = sess.status if sess.status is not None else diag_rec.get("status")
            sig_q = sess.signal_quality if sess.signal_quality is not None else diag_rec.get("signal_quality")
            is_failed = status == "check_failed" or sig_q == "bad"
            a_score = (
                None
                if is_failed
                else (sess.anomaly_score if sess.anomaly_score is not None else diag_rec.get("anomaly_score"))
            )
            conf = (
                None
                if is_failed
                else (sess.confidence if sess.confidence is not None else diag_rec.get("confidence"))
            )
            a_type = (
                None
                if is_failed
                else (sess.anomaly_type if sess.anomaly_type is not None else diag_rec.get("anomaly_type"))
            )
            merged_sessions.append(
                sess.model_copy(
                    update={
                        "status": status,
                        "signal_quality": sig_q,
                        "anomaly_score": a_score,
                        "confidence": conf,
                        "anomaly_type": a_type,
                    }
                )
            )
        for sid, diag_rec in diag_by_session.items():
            if sid in seen_sids:
                continue
            st_val = diag_rec.get("status")
            sig_val = diag_rec.get("signal_quality")
            is_failed = st_val == "check_failed" or sig_val == "bad"
            merged_sessions.append(
                SessionSummary(
                    session_id=sid,
                    vehicle_id=cleaned_id,
                    recorded_at=str(diag_rec.get("recorded_at") or ""),
                    status=st_val,
                    signal_quality=sig_val,
                    anomaly_score=None if is_failed else _finite_metric(diag_rec.get("anomaly_score")),
                    confidence=None if is_failed else _finite_metric(diag_rec.get("confidence")),
                    anomaly_type=None if is_failed else diag_rec.get("anomaly_type"),
                )
            )

        tickets_by_session: dict[str, list[str]] = {}
        for rec in submitted:
            if rec.session_id and rec.external_ticket_id:
                tickets_by_session.setdefault(rec.session_id, []).append(rec.external_ticket_id)

        all_points = _build_chronological_points(
            merged_sessions,
            catalog=self._catalog,
            tickets_by_session=tickets_by_session,
        )
        for pt in all_points:
            if pt["anomaly_title"] is None and not pt["requires_repeat_recording"]:
                diag_rec = diag_by_session.get(str(pt["session_id"]))
                if diag_rec and diag_rec.get("anomaly_title"):
                    pt["anomaly_title"] = diag_rec.get("anomaly_title")

        recent_points = all_points[-bounded_limit:]
        recent_ids = {p["session_id"] for p in recent_points}
        ordered_sessions = sorted(
            merged_sessions,
            key=lambda sess: (_safe_parse_timestamp_utc(sess.recorded_at), sess.session_id),
        )
        recent_sessions = [sess for sess in ordered_sessions if sess.session_id in recent_ids][-bounded_limit:]

        enriched_lister = getattr(self._state_store, "list_submitted_tickets_for_vehicle_enriched", None)
        if vehicle is not None and callable(enriched_lister):
            recent_tickets_out = list(enriched_lister(cleaned_id, limit=bounded_limit))
        else:
            recent_tickets_out = [
                {
                    "submission_id": item.submission_id,
                    "external_ticket_id": item.external_ticket_id,
                    "session_id": item.session_id,
                    "draft_id": item.draft_id,
                    "status": item.status.value,
                    "anomaly_type": None,
                    "urgency": None,
                    "conclusion": None,
                    "created_at": item.created_at,
                }
                for item in submitted[-bounded_limit:]
            ]

        trend = _compute_history_trend(recent_points)
        trend_direction, comparison_notes = _summarize_vehicle_history_dynamics(
            recent_points,
            recent_tickets_out,
        )
        triage: dict[str, Any] | None = None
        if vehicle is not None:
            triage_item, _ = _evaluate_vehicle_triage(
                vehicle,
                all_points,
                catalog=self._catalog,
                submitted_tickets=submitted,
                warning_threshold=self._warning_threshold,
            )
            triage = {
                "triage_status": triage_item["triage_status"],
                "triage_label_ru": triage_item["triage_label_ru"],
                "triage_reason_code": triage_item["triage_reason_code"],
                "triage_reason_ru": triage_item["triage_reason_ru"],
                "urgency": triage_item["urgency"],
                "base_urgency": triage_item["base_urgency"],
                "priority_score": triage_item["priority_score"],
                "requires_repeat_recording": triage_item["requires_repeat_recording"],
                "requires_ack_warning": triage_item["requires_ack_warning"],
            }

        return {
            "vehicle_id": vehicle.vehicle_id if vehicle is not None else cleaned_id,
            "found": vehicle is not None,
            "vehicle": (
                {
                    **vehicle.model_dump(mode="json"),
                    "display_model": (
                        vehicle.model
                        if (isinstance(vehicle.model, str) and vehicle.model.strip())
                        else "Модель не указана"
                    ),
                }
                if vehicle is not None
                else None
            ),
            "sessions": [sess.model_dump(mode="json") for sess in recent_sessions],
            "anomaly_score_series": recent_points,
            "trend": trend,
            "triage": triage,
            "submitted_tickets": recent_tickets_out,
            "trend_direction": trend_direction,
            "comparison_notes": comparison_notes,
            "total_sessions": len(all_points),
            "total_submitted_tickets": len(submitted),
        }

    def get_fleet_summary(
        self,
        *,
        status: str | None = None,
        engine_group: str | None = None,
        query: str | None = None,
    ) -> dict[str, Any]:
        """Return B3 Chief Mechanic fleet overview with normal/attention/quarantine counts and priority list."""
        vehicles = self._catalog.list_vehicles()
        status_counts: dict[str, int] = {
            "normal": 0,
            "anomaly": 0,
            "check_failed": 0,
            "no_data": 0,
        }
        group_counts: dict[str, int] = {"G1": 0, "G2": 0, "G3": 0, "G4": 0}
        triage_counts: dict[str, int] = {"normal": 0, "attention": 0, "quarantine": 0}
        attention_breakdown: dict[str, int] = {
            "anomaly": 0,
            "repeat_recording": 0,
            "missing_data": 0,
        }

        ranked_entries: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        for card in vehicles:
            group_counts[card.engine_group] = group_counts.get(card.engine_group, 0) + 1
            sessions = self._catalog.list_sessions(card.vehicle_id)
            submitted = self._state_store.list_submitted_tickets_for_vehicle(card.vehicle_id)
            tickets_by_session: dict[str, list[str]] = {}
            for rec in submitted:
                if rec.session_id and rec.external_ticket_id:
                    tickets_by_session.setdefault(rec.session_id, []).append(rec.external_ticket_id)

            all_points = _build_chronological_points(
                sessions,
                catalog=self._catalog,
                tickets_by_session=tickets_by_session,
            )
            if not all_points or all_points[-1]["status"] is None:
                status_counts["no_data"] += 1
            else:
                latest_raw_status = str(all_points[-1]["status"])
                status_counts[latest_raw_status] = status_counts.get(latest_raw_status, 0) + 1

            item, sort_key = _evaluate_vehicle_triage(
                card,
                all_points,
                catalog=self._catalog,
                submitted_tickets=submitted,
                warning_threshold=self._warning_threshold,
            )
            bucket = str(item["triage_status"])
            triage_counts[bucket] = triage_counts.get(bucket, 0) + 1
            if bucket == "attention":
                reason_code = str(item["triage_reason_code"])
                if reason_code == "repeat_recording_required":
                    attention_breakdown["repeat_recording"] += 1
                elif reason_code == "missing_data":
                    attention_breakdown["missing_data"] += 1
                else:
                    attention_breakdown["anomaly"] += 1
            ranked_entries.append((sort_key, item))

        ranked_entries.sort(key=lambda pair: pair[0])
        ordered_items: list[dict[str, Any]] = []
        for idx, (_, item) in enumerate(ranked_entries, start=1):
            item["priority_rank"] = idx
            ordered_items.append(item)

        filtered = ordered_items
        if isinstance(status, str) and status.strip():
            norm_status = status.strip().lower()
            filtered = [item for item in filtered if item["triage_status"] == norm_status]
        if isinstance(engine_group, str) and engine_group.strip():
            norm_group = engine_group.strip().upper()
            filtered = [item for item in filtered if item["engine_group"] == norm_group]
        if isinstance(query, str) and query.strip():
            needle = query.strip().lower().replace("ё", "е")
            filtered = [
                item
                for item in filtered
                if needle
                in " ".join(
                    str(part or "")
                    for part in (
                        item["vehicle_id"],
                        item["plate"],
                        item["display_model"],
                        item["engine_model"],
                        item["latest_anomaly_type"],
                        item["latest_anomaly_title"],
                    )
                )
                .lower()
                .replace("ё", "е")
            ]

        return {
            "total_vehicles": len(vehicles),
            "filtered_total": len(filtered),
            "counts": triage_counts,
            "attention_breakdown": attention_breakdown,
            "engine_groups": group_counts,
            "latest_status_counts": status_counts,
            "triage_policy": _fleet_triage_policy_metadata(),
            "vehicles": filtered,
        }


@dataclass
class _ActiveTurnHandle:
    kind: str
    cancel_event: threading.Event
    done_event: threading.Event = field(default_factory=threading.Event)


def _project_reference(ref: TicketReference) -> dict[str, Any]:
    return {
        "document_id": ref.document_id,
        "manual": ref.manual,
        "pdf_page": ref.pdf_page,
    }


def _project_grounded_item(item: GroundedItem) -> dict[str, Any]:
    return {
        "text": item.text,
        "item_kind": item.item_kind,
        "required_conditions": list(item.required_conditions),
        "references": [_project_reference(ref) for ref in item.references],
    }


def _project_conflict(conflict: SourceConflict) -> dict[str, Any]:
    return {
        "conflict_kind": conflict.conflict_kind,
        "topic": conflict.topic,
        "source_a": _project_reference(conflict.source_a),
        "claim_a": conflict.claim_a,
        "source_b": _project_reference(conflict.source_b),
        "claim_b": conflict.claim_b,
        "conservative_guidance": conflict.conservative_guidance,
        "requires_specialist_clarification": conflict.requires_specialist_clarification,
    }


def _project_sections(sections: StructuredDiagnosticSections | None) -> dict[str, Any] | None:
    if sections is None:
        return None
    return {
        "observations": list(sections.observations),
        "engineering_hypotheses": list(sections.engineering_hypotheses),
        "manual_checks": [_project_grounded_item(item) for item in sections.manual_checks],
        "manual_repair_actions": [_project_grounded_item(item) for item in sections.manual_repair_actions],
        "citations": [_project_reference(ref) for ref in sections.citations],
        "limitations": list(sections.limitations),
        "source_conflicts": [_project_conflict(conflict) for conflict in sections.source_conflicts],
        "evidence_gap": sections.evidence_gap.model_dump(mode="json") if sections.evidence_gap is not None else None,
    }


def _project_draft(draft: TicketDraft | None) -> dict[str, Any] | None:
    if draft is None:
        return None
    rationale = draft.urgency_rationale
    return {
        "draft_id": draft.draft_id,
        "draft_version": draft.draft_version,
        "version_hash": draft.version_hash,
        "context_version": draft.context_version,
        "chat_id": draft.chat_id,
        "vehicle_id": draft.vehicle_id,
        "session_id": draft.session_id,
        "anomaly_type": draft.anomaly_type,
        "conclusion": draft.conclusion,
        "urgency": draft.urgency,
        "urgency_rationale": {
            "urgency": rationale.urgency,
            "operational_meaning": rationale.operational_meaning,
            "base_fault_urgency": rationale.base_fault_urgency,
            "score_adjustment_note": rationale.score_adjustment_note,
            "explicit_dispatch_prohibition": rationale.explicit_dispatch_prohibition,
            "prohibition_reference": (
                _project_reference(rationale.prohibition_reference)
                if rationale.prohibition_reference is not None
                else None
            ),
        },
        "operations": list(draft.operations),
        "operation_evidence": [_project_grounded_item(item) for item in draft.operation_evidence],
        "spare_parts": list(draft.spare_parts),
        "references": [_project_reference(ref) for ref in draft.references],
        "can_submit": draft.can_submit,
        "requires_ack": draft.requires_ack,
        "inspection_acknowledged": draft.inspection_acknowledged,
        "human_edited": draft.human_edited,
        "evidence_gap": draft.evidence_gap.model_dump(mode="json") if draft.evidence_gap is not None else None,
    }


def _project_message(message: ChatMessage) -> dict[str, Any]:
    return {
        "message_id": message.message_id,
        "chat_id": message.chat_id,
        "context_version": message.context_version,
        "role": message.role,
        "content": message.content,
        "sections": _project_sections(message.sections),
        "cited_pages": [[doc_id, page] for doc_id, page in message.cited_pages],
        "correlation_id": message.correlation_id,
        "created_at": message.created_at,
        "vehicle_id": message.vehicle_id,
        "session_id": message.session_id,
        "conversation_id": message.conversation_id,
    }


def _project_submission(record: SubmissionRecord) -> dict[str, Any]:
    return {
        "submission_id": record.submission_id,
        "chat_id": record.chat_id,
        "draft_id": record.draft_id,
        "draft_version": record.draft_version,
        "version_hash": record.version_hash,
        "vehicle_id": record.vehicle_id,
        "session_id": record.session_id,
        "lease_generation": record.lease_generation,
        "status": record.status.value,
        "external_ticket_id": record.external_ticket_id,
        "http_status": record.http_status,
        "error_code": record.error_code,
        "correlation_id": record.correlation_id,
        "recovered_on_startup": record.recovered_on_startup,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }


def _project_evidence_refs(chunks: Sequence[EvidenceChunk]) -> list[dict[str, Any]]:
    seen: set[tuple[str, int]] = set()
    projected: list[dict[str, Any]] = []
    for chunk in chunks:
        key = (chunk.document_id, chunk.pdf_page)
        if key in seen:
            continue
        seen.add(key)
        projected.append(
            {
                "document_id": chunk.document_id,
                "manual": chunk.manual,
                "pdf_page": chunk.pdf_page,
                "engine_group": chunk.engine_group,
                "has_visual_diagram": chunk.has_visual_diagram,
                "diagram_labels": list(chunk.diagram_labels),
            }
        )
    return projected


class _AppContainer:
    """Internal runtime wiring holding ports, locks, cancel registry, and session evidence cache."""

    def __init__(
        self,
        *,
        settings: Settings,
        catalog: FleetCatalogPort,
        ml_client: MLClientPort,
        toir_client: TOiRClientPort,
        state_store: StateStorePort,
        capability_port: EngineCapabilityPort,
        retriever: RetrieverPort,
        verifier: VerifierPort,
        llm_provider: LLMProviderPort,
        history_reader: HistoryReaderPort,
        orchestrator: DiagnosticOrchestrator,
        index_store: IndexStore | None,
        owned_closables: list[Any],
    ) -> None:
        self.settings = settings
        self.catalog = catalog
        self.ml_client = ml_client
        self.toir_client = toir_client
        self.state_store = state_store
        self.capability_port = capability_port
        self.retriever = retriever
        self.verifier = verifier
        self.llm_provider = llm_provider
        self.history_reader = history_reader
        self.orchestrator = orchestrator
        self.index_store = index_store
        self._owned_closables = owned_closables

        self.active_cancel_events: dict[str, threading.Event] = {}
        self._active_turns: dict[str, _ActiveTurnHandle] = {}
        self._turns_lock = threading.Lock()
        self._chat_locks: dict[str, threading.Lock] = {}
        self._chat_locks_guard = threading.Lock()
        self._evidence_cache: dict[tuple[str, int], dict[str, EvidenceChunk]] = {}
        self._evidence_lock = threading.Lock()
        self.support_events: deque[dict[str, Any]] = deque(maxlen=256)
        list_support_fn = getattr(state_store, "list_support_events", None)
        if callable(list_support_fn):
            try:
                for persisted_ev in list_support_fn(limit=256):
                    if isinstance(persisted_ev, dict):
                        self.support_events.append(persisted_ev)
            except Exception:
                pass
        self.history_enabled = False
        self.b3_fleet_enabled = False

    def probe_llm_readiness(self, *, timeout_s: float = 0.6) -> tuple[bool, dict[str, Any]]:
        """Probe configured LLM readiness without spending generation tokens or leaking secrets."""
        readiness_fn = getattr(self.llm_provider, "readiness_status", None)
        if callable(readiness_fn):
            try:
                try:
                    status = readiness_fn(timeout_s=timeout_s)
                except TypeError:
                    status = readiness_fn()
                if isinstance(status, Mapping):
                    ready = bool(status.get("ready", False))
                    return ready, dict(status)
            except Exception:
                return False, {
                    "ready": False,
                    "status": "degraded",
                    "reason": "probe_error",
                    "provider": self.settings.dm_llm_provider,
                    "model": self.settings.dm_llm_model,
                }

        meta: dict[str, Any] = {}
        try:
            raw_meta = self.llm_provider.provider_metadata()
            if isinstance(raw_meta, Mapping):
                meta = dict(raw_meta)
        except Exception:
            meta = {}

        health_fn = getattr(self.llm_provider, "health_check", None)
        if callable(health_fn):
            try:
                ready = bool(health_fn())
            except Exception:
                ready = False
            reason = "ok" if ready else "health_check_failed"
        else:
            circuit_state = str(meta.get("circuit_state", "closed"))
            ready = circuit_state != "open" and meta.get("healthy", True) is not False
            reason = "ok" if ready else ("circuit_breaker_open" if circuit_state == "open" else "unhealthy")

        return ready, {
            "ready": ready,
            "status": "ok" if ready else "degraded",
            "reason": reason,
            "provider": str(meta.get("provider", self.settings.dm_llm_provider)),
            "model": str(meta.get("model", self.settings.dm_llm_model)),
            "circuit_state": str(meta.get("circuit_state", "closed")),
            "egress_allowed": True,
            "budget_ok": True,
        }

    def emit_support_escalation(
        self,
        *,
        correlation_id: str,
        route: str,
        chat_id: str,
        context_version: int,
        vehicle_id: str | None = None,
        session_id: str | None = None,
        engine_model: str | None = None,
        session_state: str | None = None,
        anomaly_type: str | None = None,
        evidence_gap: Any = None,
        source_conflicts: Sequence[SourceConflict] = (),
        cited_pages: Sequence[tuple[str, int]] = (),
        question_text: str | None = None,
        error_codes: Sequence[str] = (),
    ) -> dict[str, Any]:
        engine_group: str | None = None
        if engine_model:
            try:
                engine_group = resolve_engine_group(engine_model, self.capability_port)
            except ValueError:
                engine_group = None
        record = emit_support_escalation_event(
            correlation_id=correlation_id,
            route=route,
            chat_id=chat_id,
            context_version=context_version,
            vehicle_id=vehicle_id,
            session_id=session_id,
            engine_model=engine_model,
            engine_group=engine_group,
            session_state=session_state,
            anomaly_type=anomaly_type,
            evidence_gap=evidence_gap,
            source_conflicts=source_conflicts,
            cited_pages=cited_pages,
            question_text=question_text,
            error_codes=error_codes,
            sink=self.support_events,
        )
        record_fn = getattr(self.state_store, "record_support_event", None)
        if callable(record_fn):
            try:
                record_fn(record)
            except Exception:
                pass
        return record

    def get_chat_lock(self, chat_id: str) -> threading.Lock:
        with self._chat_locks_guard:
            lock = self._chat_locks.get(chat_id)
            if lock is None:
                if len(self._chat_locks) >= 1024:
                    stale_chat_ids = [
                        existing_chat_id
                        for existing_chat_id, existing in self._chat_locks.items()
                        if not existing.locked()
                    ]
                    for existing_chat_id in stale_chat_ids:
                        del self._chat_locks[existing_chat_id]
                lock = threading.Lock()
                self._chat_locks[chat_id] = lock
            return lock

    def begin_turn(self, chat_id: str, *, kind: str) -> _ActiveTurnHandle:
        with self._turns_lock:
            existing = self._active_turns.get(chat_id)
            if existing is not None and not existing.done_event.is_set():
                raise APIError(
                    status_code=409,
                    code="TURN_IN_PROGRESS",
                    message_ru="В текущей сессии уже выполняется операция. Дождитесь завершения или отмените её.",
                    retryable=True,
                )
            cancel_event = threading.Event()
            handle = _ActiveTurnHandle(kind=kind, cancel_event=cancel_event)
            self._active_turns[chat_id] = handle
            self.active_cancel_events[chat_id] = cancel_event
            return handle

    def end_turn(self, chat_id: str, handle: _ActiveTurnHandle) -> None:
        handle.done_event.set()
        with self._turns_lock:
            if self._active_turns.get(chat_id) is handle:
                self._active_turns.pop(chat_id, None)
            if self.active_cancel_events.get(chat_id) is handle.cancel_event:
                self.active_cancel_events.pop(chat_id, None)

    def signal_cancel(self, chat_id: str) -> _ActiveTurnHandle | None:
        with self._turns_lock:
            handle = self._active_turns.get(chat_id)
            evt = self.active_cancel_events.get(chat_id)
        if evt is not None:
            evt.set()
        if handle is not None:
            handle.cancel_event.set()
        return handle

    def record_evidence(self, chat_id: str, context_version: int, chunks: Sequence[EvidenceChunk]) -> None:
        if not chunks:
            return
        key = (chat_id, context_version)
        with self._evidence_lock:
            bucket = self._evidence_cache.setdefault(key, {})
            for chunk in chunks:
                bucket[chunk.chunk_id] = chunk

    def prune_chat_evidence(self, chat_id: str, *, keep_context_version: int | None = None) -> None:
        with self._evidence_lock:
            stale_keys = [
                key
                for key in self._evidence_cache
                if key[0] == chat_id and (keep_context_version is None or key[1] != keep_context_version)
            ]
            for key in stale_keys:
                self._evidence_cache.pop(key, None)

    def _resolve_reference_to_live_chunk(self, ref: TicketReference) -> EvidenceChunk | None:
        if self.index_store is not None:
            return self.index_store.get_chunk(ref.chunk_id)

        page = self.retriever.get_page_text(ref.document_id, ref.pdf_page)
        if page is None:
            return None
        manifest = self.retriever.get_index_manifest()
        manual_rec = self.capability_port.get_manual_record(ref.document_id)
        doc_sha = manual_rec.sha256 if manual_rec is not None else ref.document_sha256
        return EvidenceChunk(
            chunk_id=ref.chunk_id,
            document_id=page.document_id,
            manual=page.manual_citation,
            engine_group=page.engine_group,
            pdf_page=page.pdf_page,
            document_sha256=doc_sha,
            document_version=ref.document_version,
            index_version=manifest.index_version,
            text=page.text,
            breadcrumb="",
            score=1.0,
            provenance_verified=True,
            citation_eligible=True,
            numeric_norms_eligible=page.numeric_norms_eligible,
            has_visual_diagram=page.has_visual_diagram,
            diagram_labels=page.diagram_labels,
        )

    def collect_session_evidence_chunks(
        self,
        *,
        chat_id: str,
        context_version: int,
        engine_model: str | None,
        ml: MLDiagnosis | None = None,
        draft: TicketDraft | None = None,
        allow_cold_search: bool = False,
    ) -> list[EvidenceChunk]:
        """Collect the full retrieved session evidence set across cache, SQLite citations, and live index."""
        collected: dict[str, EvidenceChunk] = {}
        with self._evidence_lock:
            cached = self._evidence_cache.get((chat_id, context_version), {})
            had_cache = bool(cached)
            for cid, chunk in cached.items():
                collected[cid] = chunk

        refs: list[TicketReference] = []
        list_citations = getattr(self.state_store, "list_session_citations", None)
        if callable(list_citations):
            refs.extend(list_citations(chat_id, context_version=context_version))
        if draft is not None:
            refs.extend(draft.references)
            for item in draft.operation_evidence:
                refs.extend(item.references)
            if (
                draft.urgency_rationale.explicit_dispatch_prohibition
                and draft.urgency_rationale.prohibition_reference is not None
            ):
                refs.append(draft.urgency_rationale.prohibition_reference)

        for ref in refs:
            if ref.chunk_id in collected:
                continue
            live_chunk = self._resolve_reference_to_live_chunk(ref)
            if live_chunk is not None:
                collected[live_chunk.chunk_id] = live_chunk

        if allow_cold_search and not had_cache and engine_model and ml is not None and ml.status == "anomaly":
            try:
                docs = self.capability_port.get_documents_for_engine(engine_model)
            except ValueError:
                docs = ()
            present_docs = {chunk.document_id for chunk in collected.values()}
            if not collected or (len(docs) >= 2 and len(present_docs) < 2):
                clean_desc, _ = sanitize_untrusted_field(ml.description or "")
                query = f"{ml.anomaly_title or ''} {clean_desc}".strip() or (ml.anomaly_type or "проверка")
                try:
                    retrieval = self.retriever.search(
                        engine_model,
                        query,
                        fault_code=ml.anomaly_type,
                        top_k=6,
                    )
                    for chunk in retrieval.chunks:
                        collected.setdefault(chunk.chunk_id, chunk)
                except Exception:
                    pass

        return list(collected.values())

    def current_index_version(self) -> str:
        return self.retriever.get_index_manifest().index_version

    def load_pinned_ml(self, chat_id: str) -> MLDiagnosis | None:
        loader = getattr(self.state_store, "load_session_diagnosis", None)
        if callable(loader):
            return loader(chat_id)
        return None

    def save_pinned_ml(self, chat_id: str, *, context_version: int, ml: MLDiagnosis) -> None:
        saver = getattr(self.state_store, "save_session_diagnosis", None)
        if callable(saver):
            try:
                saver(chat_id, expected_context_version=context_version, diagnosis=ml)
            except (InvalidStateTransitionError, ContextVersionConflictError, StaleDraftError):
                pass

    def list_chat_submissions(
        self,
        chat_id: str,
        vehicle_id: str | None,
        *,
        session_id: str | None = None,
        owner_id: str | None = None,
    ) -> list[SubmissionRecord]:
        scoped_lister = getattr(self.state_store, "list_submissions_for_vehicle_session", None)
        if vehicle_id and session_id and callable(scoped_lister):
            return list(
                scoped_lister(
                    vehicle_id=vehicle_id,
                    session_id=session_id,
                    chat_id=chat_id,
                    owner_id=owner_id,
                )
            )
        chat_lister = getattr(self.state_store, "list_submissions_for_chat", None)
        if callable(chat_lister):
            all_subs = list(chat_lister(chat_id))
            if vehicle_id and session_id:
                return [s for s in all_subs if s.vehicle_id == vehicle_id and s.session_id == session_id]
            return all_subs
        if vehicle_id:
            return [
                rec
                for rec in self.state_store.list_submitted_tickets_for_vehicle(vehicle_id)
                if rec.chat_id == chat_id and (session_id is None or rec.session_id == session_id)
            ]
        return []

    def close_owned_resources(self) -> None:
        for obj in self._owned_closables:
            close_fn = getattr(obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        try:
            self.state_store.close_all()
        except Exception:
            pass


def _select_quote_in_chunk(chunk: EvidenceChunk, claim_text: str) -> str | None:
    san, _ = sanitize_untrusted_excerpt(chunk.text)
    segments = [
        re.sub(r"\s+", " ", seg).strip()
        for seg in re.split(r"(?<=[.!?])\s+|\n+", san)
        if seg.strip() and "[ДИРЕКТИВА ОТФИЛЬТРОВАНА" not in seg
    ]
    if not segments:
        cleaned = re.sub(r"\s+", " ", chunk.text).strip()
        return cleaned[:240] if cleaned else None
    claim_words = {w[:5] for w in re.findall(r"[a-zа-яё0-9]{4,}", _norm_ws(claim_text))}
    if not claim_words:
        return segments[0][:240]
    best = max(
        segments,
        key=lambda seg: sum(1 for w in claim_words if w in _norm_ws(seg)),
    )
    return best[:240]


_DRAFT_TOPIC_STOP_STEMS: frozenset[str] = frozenset(
    {
        "шум",
        "стук",
        "вибр",
        "двиг",
        "двигател",
        "мотор",
        "провер",
        "помех",
        "сигнал",
        "отклонен",
        "неисправн",
        "дефект",
        "работ",
        "состоян",
        "признак",
        "узел",
        "механизм",
        "систем",
        "запис",
        "модел",
        "аномал",
        "высок",
        "низк",
        "повышен",
        "требу",
        "рекоменд",
        "ямз",
        "змз",
        "руководств",
        "страниц",
        "обслуживан",
        "осмотр",
        "контрол",
        "выполн",
        "провод",
        "норм",
        "величин",
        "составля",
        "должн",
        "допуска",
        "разреша",
        "запреща",
        "следу",
        "необход",
        "нужн",
        "можн",
        "нельз",
        "мен",
        "бол",
        "ран",
        "поздн",
        "через",
        "посл",
        "перед",
        "прогрет",
        "холодн",
        "горяч",
        "остановлен",
        "остановк",
        "минут",
        "мин",
        "сраз",
        "течен",
        "услов",
        "такж",
        "тольк",
        "врем",
        "эксплуатац",
        "ремонт",
        "техническ",
    }
)


def _extract_non_generic_stems(text: str) -> set[str]:
    from rag.text_norm import tokenize_and_stem

    return {
        stem
        for stem in tokenize_and_stem(text)
        if len(stem) >= 3
        and not any(ch.isdigit() for ch in stem)
        and stem not in _DRAFT_TOPIC_STOP_STEMS
    }


def _collect_draft_ref_chunk_ids(draft: TicketDraft | None) -> set[str]:
    if draft is None:
        return set()
    ids: set[str] = {ref.chunk_id for ref in draft.references}
    for item in draft.operation_evidence:
        for ref in item.references:
            ids.add(ref.chunk_id)
    if (
        draft.urgency_rationale.explicit_dispatch_prohibition
        and draft.urgency_rationale.prohibition_reference is not None
    ):
        ids.add(draft.urgency_rationale.prohibition_reference.chunk_id)
    return ids


def _scope_draft_evidence(
    *,
    full_chunks: Sequence[EvidenceChunk],
    engine_model: str,
    ml: MLDiagnosis,
    capability_port: EngineCapabilityPort,
    draft: TicketDraft | None = None,
    extra_draft: TicketDraft | None = None,
) -> tuple[list[EvidenceChunk], list[SourceConflict], EvidenceGateResult]:
    """Scope session evidence and polarity conflicts to chunks applicable to the draft and pinned ML unit.

    Retains all chunks explicitly referenced by the draft(s) plus same-engine verified chunks
    sharing at least two non-generic technical stems, preserving same-unit sibling conflicts
    while keeping unrelated session Q&A chunks out of the draft verification scope.
    """
    expected_group = resolve_engine_group(engine_model, capability_port)
    gate = evaluate_evidence_gate(
        full_chunks,
        engine_model=engine_model,
        ml=ml,
        capability_port=capability_port,
    )
    referenced_ids = _collect_draft_ref_chunk_ids(draft) | _collect_draft_ref_chunk_ids(extra_draft)
    draft_cited_chunks = [chunk for chunk in full_chunks if chunk.chunk_id in referenced_ids]

    if draft_cited_chunks:
        draft_stems: set[str] = set()
        for chunk in draft_cited_chunks:
            draft_stems.update(_extract_non_generic_stems(f"{chunk.breadcrumb} {chunk.text}"))
        for d_obj in (draft, extra_draft):
            if d_obj is not None:
                for op in d_obj.operations:
                    draft_stems.update(_extract_non_generic_stems(op))

        scoped_by_id: dict[str, EvidenceChunk] = {chunk.chunk_id: chunk for chunk in draft_cited_chunks}
        for chunk in full_chunks:
            if chunk.chunk_id in scoped_by_id:
                continue
            if chunk.engine_group != expected_group or not (chunk.provenance_verified and chunk.citation_eligible):
                continue
            ch_stems = _extract_non_generic_stems(f"{chunk.breadcrumb} {chunk.text}")
            if len(draft_stems & ch_stems) >= 2:
                scoped_by_id[chunk.chunk_id] = chunk
        scoped_chunks = list(scoped_by_id.values())
    else:
        ml_stems = _extract_non_generic_stems(f"{ml.anomaly_title or ''} {ml.description or ''}")
        applicable = list(gate.applicable_chunks)
        if ml_stems and len(applicable) > 1:
            strong = [
                chunk
                for chunk in applicable
                if len(ml_stems & _extract_non_generic_stems(f"{chunk.breadcrumb} {chunk.text}")) >= 2
            ]
            scoped_chunks = strong if strong else applicable
        else:
            scoped_chunks = applicable

    pol_conflicts = detect_polarity_conflicts(
        scoped_chunks,
        engine_model=engine_model,
        capability_port=capability_port,
    )
    scoped_gate = evaluate_evidence_gate(
        scoped_chunks,
        engine_model=engine_model,
        ml=ml,
        capability_port=capability_port,
    )
    return scoped_chunks, pol_conflicts, scoped_gate


def _rebind_patched_operations(
    *,
    candidate_operations: Sequence[str] | None,
    existing: TicketDraft,
    engine_model: str,
    ml: MLDiagnosis,
    full_chunks: Sequence[EvidenceChunk],
    verifier: VerifierPort,
    capability_port: EngineCapabilityPort,
) -> tuple[list[str], list[GroundedItem]]:
    """Bind edited operations strictly to server-verified locked-engine chunks without client proofs."""
    from rag.verifier import classify_grounded_item_kind

    expected_group = resolve_engine_group(engine_model, capability_port)
    locked_chunks = [
        chunk
        for chunk in full_chunks
        if chunk.engine_group == expected_group and chunk.provenance_verified and chunk.citation_eligible
    ]
    chunk_map = {chunk.chunk_id: chunk for chunk in locked_chunks}
    if candidate_operations is None:
        rebound_existing: list[GroundedItem] = []
        for item in existing.operation_evidence:
            refs: list[TicketReference] = []
            for ref in item.references:
                live = chunk_map.get(ref.chunk_id)
                if live is None:
                    raise APIError(
                        status_code=409,
                        code="STALE_DRAFT",
                        message_ru="Доказательная база черновика устарела; сформируйте черновик заново.",
                        retryable=False,
                    )
                refs.append(live.to_ticket_reference(verbatim_quote=ref.verbatim_quote))
            rebound_existing.append(
                GroundedItem(
                    text=item.text,
                    references=refs,
                    item_kind=item.item_kind,
                    required_conditions=list(item.required_conditions),
                )
            )
        return [item.text for item in rebound_existing], rebound_existing

    if not candidate_operations:
        raise APIError(
            status_code=422,
            code="DRAFT_VERIFICATION_FAILED",
            message_ru="Список операций в черновике заявки не может быть пустым.",
            retryable=False,
        )

    existing_by_norm = {_norm_ws(item.text): item for item in existing.operation_evidence}
    extracted = verifier.extract_verified_checks(engine_model, ml, list(locked_chunks), [])
    extracted_by_norm = {_norm_ws(item.text): item for item in extracted}
    atomic_verifier = getattr(verifier, "verify_atomic_claim", None)

    rebound_items: list[GroundedItem] = []
    for raw_op in candidate_operations:
        op = raw_op.strip()
        if (
            not op
            or not is_executable_procedural_step(op)
            or has_inline_citation_leak(op, locked_chunks)
            or detect_tool_override_attempt(op)
            or detect_foreign_engine_mention(op, engine_model)
            or has_unnegated_drive_permission(op)
        ):
            raise APIError(
                status_code=422,
                code="DRAFT_VERIFICATION_FAILED",
                message_ru="Операция в черновике не прошла проверку исполнимости и безопасности.",
                retryable=False,
                details={"invalid_operation": op[:160]},
            )
        detected_kind = classify_grounded_item_kind(op)
        if detected_kind not in {"check", "repair_action"}:
            raise APIError(
                status_code=422,
                code="DRAFT_VERIFICATION_FAILED",
                message_ru="Операция в черновике должна описывать исполнимую проверку или ремонтное действие.",
                retryable=False,
                details={"invalid_operation": op[:160]},
            )

        norm = _norm_ws(op)
        matched_item = existing_by_norm.get(norm) or extracted_by_norm.get(norm)
        if matched_item is not None:
            refs = []
            for ref in matched_item.references:
                live = chunk_map.get(ref.chunk_id)
                if live is not None:
                    refs.append(live.to_ticket_reference(verbatim_quote=ref.verbatim_quote))
            if refs:
                rebound_items.append(
                    GroundedItem(
                        text=op,
                        references=refs,
                        item_kind=matched_item.item_kind if matched_item.item_kind == detected_kind else detected_kind,
                        required_conditions=list(matched_item.required_conditions),
                    )
                )
                continue

        # Bind mechanic-rephrased executable operation strictly to locked-engine live session evidence.
        op_stems = {w[:5] for w in re.findall(r"[a-zа-яё0-9]{4,}", norm)}
        scored_candidates: list[tuple[int, EvidenceChunk]] = []
        for chunk in locked_chunks:
            chunk_low = _norm_ws(chunk.text)
            overlap = sum(1 for st in op_stems if st in chunk_low)
            if overlap >= 2:
                scored_candidates.append((overlap, chunk))
        scored_candidates.sort(key=lambda pair: pair[0], reverse=True)
        if not scored_candidates:
            raise APIError(
                status_code=422,
                code="DRAFT_VERIFICATION_FAILED",
                message_ru="Операция не подтверждается фрагментами руководства текущей сессии.",
                retryable=False,
                details={"unverified_operation": op[:160]},
            )

        best_chunk = scored_candidates[0][1]
        if callable(atomic_verifier):
            for _, cand_chunk in scored_candidates:
                verdict = atomic_verifier(
                    op,
                    engine_model=engine_model,
                    cited_chunks=[cand_chunk],
                    all_retrieved=locked_chunks,
                    ml=ml,
                    require_action=True,
                )
                if getattr(verdict, "attested", False):
                    best_chunk = cand_chunk
                    break

        quote = _select_quote_in_chunk(best_chunk, op)
        if not quote:
            raise APIError(
                status_code=422,
                code="DRAFT_VERIFICATION_FAILED",
                message_ru="Не удалось сопоставить операцию с подтверждённой цитатой руководства.",
                retryable=False,
            )
        rebound_items.append(
            GroundedItem(
                text=op,
                references=[best_chunk.to_ticket_reference(verbatim_quote=quote)],
                item_kind=detected_kind,
                required_conditions=[],
            )
        )

    return [item.text for item in rebound_items], rebound_items


def _rebuild_rationale_for_urgency(
    existing: PriorityRationale,
    target_urgency: UrgencyLevel,
) -> PriorityRationale:
    if target_urgency == existing.urgency:
        return existing
    if existing.explicit_dispatch_prohibition and target_urgency != "high":
        raise APIError(
            status_code=422,
            code="DRAFT_VERIFICATION_FAILED",
            message_ru="Снижение срочности ниже high запрещено при подтверждённом запрете эксплуатации в руководстве.",
            retryable=False,
        )
    note = (
        f"{existing.score_adjustment_note} "
        f"Срочность скорректирована механиком: {existing.urgency} -> {target_urgency}."
    ).strip()
    return PriorityRationale(
        urgency=target_urgency,
        operational_meaning=URGENCY_OPERATIONAL_MEANINGS[target_urgency],
        base_fault_urgency=existing.base_fault_urgency,
        score_adjustment_note=note,
        explicit_dispatch_prohibition=existing.explicit_dispatch_prohibition,
        prohibition_reference=existing.prohibition_reference,
    )


def _record_toir_attempt(
    *,
    state_store: StateStorePort,
    chat_id: str,
    correlation_id: str,
    latency_ms: int,
    succeeded: bool,
    error_code: str | None = None,
) -> None:
    try:
        state_store.record_attempt(
            AttemptRecord(
                attempt_id=f"att-{uuid.uuid4().hex[:12]}",
                chat_id=chat_id,
                scenario_id="toir_confirm",
                correlation_id=correlation_id,
                step_kind="toir_submission",
                provider="toir_api",
                model="toir_api",
                embedding_tokens=0,
                embedding_cost_usd=0.0,
                usage_source="lexical_zero",
                accounting_complete=True,
                latency_ms=max(0, int(latency_ms)),
                succeeded=succeeded,
                error_code=error_code,
                created_at=_utc_now_iso(),
            )
        )
    except Exception:
        pass


def _try_mount_optional_history_router(app: FastAPI, container: _AppContainer) -> None:
    """Auto-discover and mount the optional history router when installed."""
    if importlib.util.find_spec("backend.history_router") is None:
        return
    try:
        module = importlib.import_module("backend.history_router")
        factory = getattr(module, "create_history_router", None)
        require_token = make_token_auth_dependency(container.state_store)
        if callable(factory):
            router = factory(
                catalog=container.catalog,
                state_store=container.state_store,
                history_reader=container.history_reader,
                auth_dependency=require_token,
            )
            app.include_router(router)
        else:
            router = getattr(module, "router", None)
            if router is None:
                return
            app.include_router(router, dependencies=[Depends(require_token)])
        container.history_enabled = True
        container.b3_fleet_enabled = True
    except Exception as exc:
        emit_http_log(
            {
                "event": "optional_history_router_skipped",
                "error_type": type(exc).__name__,
            },
            level=logging.WARNING,
        )


def create_app(
    *,
    settings: Settings | None = None,
    catalog: FleetCatalogPort | None = None,
    ml_client: MLClientPort | None = None,
    toir_client: TOiRClientPort | None = None,
    state_store: StateStorePort | None = None,
    capability_port: EngineCapabilityPort | None = None,
    retriever: RetrieverPort | None = None,
    verifier: VerifierPort | None = None,
    llm_provider: LLMProviderPort | None = None,
    history_reader: HistoryReaderPort | None = None,
    orchestrator: DiagnosticOrchestrator | None = None,
    index_store: IndexStore | None = None,
    enable_api_docs: bool | None = None,
    access_basic_user: str | None = None,
    access_basic_password: str | None = None,
    access_token: str | None = None,
) -> FastAPI:
    """Create and wire the FastAPI HTTP application with all routes and lifespan hooks."""
    cfg = settings or get_settings()
    owned_closables: list[Any] = []

    resolved_catalog = catalog or FleetCatalog(cfg.dm_vehicles_path, cfg.dm_fault_types_path)
    if ml_client is None:
        resolved_ml_client: MLClientPort = MLClient.from_settings(cfg)
        owned_closables.append(resolved_ml_client)
    else:
        resolved_ml_client = ml_client

    if toir_client is None:
        resolved_toir_client: TOiRClientPort = TOiRClient.from_settings(cfg)
        owned_closables.append(resolved_toir_client)
    else:
        resolved_toir_client = toir_client

    resolved_store = state_store or SQLiteStateStore.from_settings(cfg)
    if capability_port is None:
        from rag.manual_registry import ManualRegistry

        resolved_capability: EngineCapabilityPort = ManualRegistry()
    else:
        resolved_capability = capability_port

    resolved_index_store = index_store
    if retriever is None:
        from rag.index_store import IndexStore
        from rag.retriever import BM25ManualRetriever

        if resolved_index_store is None:
            resolved_index_store = IndexStore.load(Path(cfg.dm_index_dir), verify_integrity=True)
        resolved_retriever: RetrieverPort = BM25ManualRetriever(
            resolved_index_store,
            registry=resolved_capability,
        )
    else:
        resolved_retriever = retriever
        if resolved_index_store is None:
            resolved_index_store = getattr(retriever, "_store", None)

    if verifier is None:
        from rag.verifier import GroundingVerifier

        resolved_verifier: VerifierPort = GroundingVerifier(registry=resolved_capability)
    else:
        resolved_verifier = verifier
    from agent.llm_fallback import build_llm_provider

    resolved_llm = llm_provider or build_llm_provider(cfg)
    resolved_history = history_reader or CatalogStoreHistoryReader(
        resolved_catalog,
        resolved_store,
        warning_confidence_threshold=float(cfg.dm_warning_confidence_threshold),
    )
    resolved_orchestrator = orchestrator or DiagnosticOrchestrator(
        ml_client=resolved_ml_client,
        retriever=resolved_retriever,
        verifier=resolved_verifier,
        llm_provider=resolved_llm,
        state_store=resolved_store,
        capability_port=resolved_capability,
        history_reader=resolved_history,
        settings=cfg,
    )

    container = _AppContainer(
        settings=cfg,
        catalog=resolved_catalog,
        ml_client=resolved_ml_client,
        toir_client=resolved_toir_client,
        state_store=resolved_store,
        capability_port=resolved_capability,
        retriever=resolved_retriever,
        verifier=resolved_verifier,
        llm_provider=resolved_llm,
        history_reader=resolved_history,
        orchestrator=resolved_orchestrator,
        index_store=resolved_index_store,
        owned_closables=owned_closables,
    )

    async_turn_jobs: dict[tuple[str, str], dict[str, Any]] = {}

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        recovered = await anyio.to_thread.run_sync(container.state_store.recover_orphaned_submissions)
        application.state.recovered_orphaned_submissions = recovered
        emit_http_log(
            {
                "event": "startup_recovery_complete",
                "recovered_orphaned_submissions": recovered,
            }
        )
        if cfg.dm_token_secret == "dev-only-change-me":
            emit_http_log(
                {
                    "event": "insecure_default_token_secret",
                    "remediation": "Set DM_TOKEN_SECRET to a >=32-byte random hex secret before deployment.",
                },
                level=logging.WARNING,
            )
        try:
            yield
        finally:
            with container._turns_lock:
                events = list(container.active_cancel_events.values())
                container.active_cancel_events.clear()
                container._active_turns.clear()
            for evt in events:
                evt.set()
            pending = [job["task"] for job in async_turn_jobs.values() if not job["task"].done()]
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            await anyio.to_thread.run_sync(container.close_owned_resources)

    docs_enabled = (
        enable_api_docs
        if enable_api_docs is not None
        else os.getenv("DM_ENABLE_API_DOCS", "").strip().lower() in {"1", "true", "yes"}
    )
    resolved_access_user = (
        access_basic_user if access_basic_user is not None else os.getenv("DM_APP_BASIC_AUTH_USER", "")
    )
    resolved_access_password = (
        access_basic_password if access_basic_password is not None else os.getenv("DM_APP_BASIC_AUTH_PASSWORD", "")
    )
    resolved_access_token = (
        access_token if access_token is not None else os.getenv("DM_APP_ACCESS_TOKEN", "")
    )

    app = FastAPI(
        title="Digital Mechanic API",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )
    app.state.container = container
    app.state.active_cancel_events = container.active_cancel_events
    app.state.support_events = container.support_events
    app.state.settings = cfg

    app.add_middleware(
        SecurityAndObservabilityMiddleware,
        rate_limit_per_min=cfg.dm_rate_limit_per_min,
        access_basic_user=resolved_access_user,
        access_basic_password=resolved_access_password,
        access_token=resolved_access_token,
    )
    register_exception_handlers(app)

    repo_root = Path(__file__).resolve().parent.parent
    static_dir = repo_root / "web" / "static"
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    require_chat_owner = make_chat_owner_dependency(container.state_store)
    require_token = make_token_auth_dependency(container.state_store)

    def _build_vehicle_memory_projection(vehicle_id: str | None) -> dict[str, Any] | None:
        if not vehicle_id:
            return None
        try:
            hist = container.history_reader.get_vehicle_history(vehicle_id, limit=5)
        except Exception:
            return None
        if not isinstance(hist, Mapping):
            return None
        series = hist.get("anomaly_score_series") or hist.get("sessions") or []
        tickets = hist.get("submitted_tickets") or []
        trend = hist.get("trend_direction")
        notes = hist.get("comparison_notes")
        if not isinstance(trend, str) or not isinstance(notes, list):
            trend, notes = _summarize_vehicle_history_dynamics(
                series if isinstance(series, Sequence) else (),
                tickets if isinstance(tickets, Sequence) else (),
            )
        return {
            "vehicle_id": vehicle_id,
            "recent_inspections": list(series)[-5:] if isinstance(series, Sequence) else [],
            "submitted_tickets": list(tickets)[-5:] if isinstance(tickets, Sequence) else [],
            "trend_direction": trend,
            "comparison_notes": list(notes),
            "total_inspections": int(hist.get("total_sessions") or len(series)),
            "total_submitted_tickets": int(hist.get("total_submitted_tickets") or len(tickets)),
        }

    def _build_chat_snapshot(chat_id: str, *, restored: bool = False) -> dict[str, Any]:
        session = container.state_store.get_chat_session(chat_id)
        if session is None:
            raise APIError(
                status_code=404,
                code="NOT_FOUND",
                message_ru="Чат-сессия не найдена.",
                retryable=False,
            )
        messages = container.state_store.list_messages(chat_id)
        diagnosis = container.load_pinned_ml(chat_id)
        active_draft: TicketDraft | None = None
        draft_stale = False
        if session.active_draft_id is not None:
            boundary_fn = getattr(container.state_store, "verify_draft_for_boundary", None)
            try:
                if callable(boundary_fn):
                    try:
                        current_idx_ver: str | None = container.current_index_version()
                    except Exception:
                        current_idx_ver = None
                    active_draft = boundary_fn(
                        chat_id,
                        session.active_draft_id,
                        expected_context_version=session.context_version,
                        expected_ml=diagnosis,
                        expected_index_version=current_idx_ver,
                    )
                else:
                    active_draft = container.state_store.load_draft(chat_id, session.active_draft_id)
            except (StaleDraftError, ContextVersionConflictError, DraftNotFoundError):
                active_draft = None
                draft_stale = True
        submissions = container.list_chat_submissions(
            chat_id,
            session.vehicle_id,
            session_id=session.session_id,
            owner_id=session.owner_id,
        )
        list_ctx_fn = getattr(container.state_store, "list_vehicle_contexts", None)
        contexts = (
            list_ctx_fn(chat_id=chat_id, owner_id=session.owner_id)
            if callable(list_ctx_fn)
            else []
        )
        return {
            "chat_id": session.chat_id,
            "conversation_id": session.conversation_id,
            "owner_id": session.owner_id,
            "state": session.state.value,
            "context_version": session.context_version,
            "vehicle_id": session.vehicle_id,
            "session_id": session.session_id,
            "engine_model": session.engine_model,
            "active_draft_id": None if draft_stale else session.active_draft_id,
            "diagnosis": diagnosis.model_dump(mode="json") if diagnosis is not None else None,
            "messages": [_project_message(msg) for msg in messages],
            "active_draft": _project_draft(active_draft),
            "draft_stale": draft_stale,
            "submissions": [_project_submission(sub) for sub in submissions],
            "vehicle_contexts": [ctx.model_dump(mode="json") for ctx in contexts],
            "vehicle_memory": _build_vehicle_memory_projection(session.vehicle_id),
            "active_job": next((
                {"job_id": job["id"], "kind": job["kind"],
                 "poll_url": f"/api/v1/chats/{chat_id}/turn-jobs/{job['id']}"}
                for job in async_turn_jobs.copy().values()
                if job["chat_id"] == chat_id and job["context_version"] == session.context_version
                and not job["task"].done()
            ), None),
            "restored": restored,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
        }

    # ------------------------------------------------------------------
    # Public UI, Anti-Scraping, Health & Catalog Routes
    # ------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    async def get_root_shell() -> HTMLResponse:
        index_html = repo_root / "web" / "index.html"
        if index_html.is_file():
            content = await anyio.to_thread.run_sync(index_html.read_text, "utf-8")
            return HTMLResponse(content=content, status_code=200)
        return HTMLResponse(content=_FALLBACK_HTML_SHELL, status_code=200)

    @app.get("/robots.txt", response_class=PlainTextResponse)
    async def get_robots_txt() -> PlainTextResponse:
        return PlainTextResponse(content="User-agent: *\nDisallow: /\n", status_code=200)

    @app.get("/api/v1/health")
    async def get_health(
        strict: bool = Query(default=False),
    ) -> JSONResponse:
        def _probe() -> tuple[str, bool, bool, bool, bool, dict[str, Any]]:
            try:
                idx_ver = container.current_index_version()
            except Exception:
                idx_ver = ""

            def _check_db() -> bool:
                health_fn = getattr(container.state_store, "health_check", None)
                if callable(health_fn):
                    try:
                        return bool(health_fn())
                    except Exception:
                        return False
                return True

            def _check_ml() -> bool:
                try:
                    return bool(container.ml_client.health_check())
                except Exception:
                    return False

            def _check_toir() -> bool:
                try:
                    return bool(container.toir_client.health_check())
                except Exception:
                    return False

            llm_timeout = 2.0 if strict else 0.6
            db_ok = _check_db()
            with ThreadPoolExecutor(max_workers=3) as pool:
                fut_ml = pool.submit(_check_ml)
                fut_toir = pool.submit(_check_toir)
                fut_llm = pool.submit(container.probe_llm_readiness, timeout_s=llm_timeout)
                ml_ok = fut_ml.result()
                toir_ok = fut_toir.result()
                llm_ok, llm_status = fut_llm.result()
            return idx_ver, db_ok, ml_ok, toir_ok, llm_ok, llm_status

        index_version, db_ok, ml_ok, toir_ok, llm_ok, llm_status = await anyio.to_thread.run_sync(_probe)
        degraded_reasons: list[str] = []
        if not index_version:
            degraded_reasons.append("index_unavailable")
        if not db_ok:
            degraded_reasons.append("state_store_unavailable")
        if not ml_ok:
            degraded_reasons.append("ml_unavailable")
        if not toir_ok:
            degraded_reasons.append("toir_unavailable")
        if not llm_ok:
            degraded_reasons.append(f"llm_{llm_status.get('reason', 'unavailable')}")

        overall_status = "ok" if not degraded_reasons else "degraded"
        body: dict[str, Any] = {
            "status": overall_status,
            "index_version": index_version,
            "db_ok": db_ok,
            "ml_ok": ml_ok,
            "toir_ok": toir_ok,
            "llm_ok": llm_ok,
            "llm": llm_status,
            "degraded_reasons": degraded_reasons,
            "capabilities": {
                "history_enabled": container.history_enabled,
                "b3_fleet_enabled": container.b3_fleet_enabled,
                "voice_enabled": bool(cfg.dm_enable_voice_input),
                "async_turns": True,
            },
            "confidence_policy": get_confidence_policy_metadata(cfg),
        }
        status_code = 503 if (strict and overall_status != "ok") else 200
        return JSONResponse(content=body, status_code=status_code)

    @app.get("/api/v1/vehicles")
    async def list_vehicles() -> dict[str, Any]:
        vehicles = await anyio.to_thread.run_sync(container.catalog.list_vehicles)
        return {
            "vehicles": [card.model_dump(mode="json") for card in vehicles],
            "total": len(vehicles),
        }

    @app.get("/api/v1/vehicles/{vehicle_id}/sessions")
    async def list_vehicle_sessions(vehicle_id: str) -> dict[str, Any]:
        def _load() -> tuple[Any, list[Any]]:
            card = container.catalog.get_vehicle(vehicle_id)
            if card is None:
                return None, []
            return card, container.catalog.list_sessions(card.vehicle_id)

        vehicle, sessions = await anyio.to_thread.run_sync(_load)
        if vehicle is None:
            raise APIError(
                status_code=404,
                code="NOT_FOUND",
                message_ru=f"Транспортное средство '{vehicle_id}' не найдено в каталоге.",
                retryable=False,
            )
        return {
            "vehicle_id": vehicle.vehicle_id,
            "engine_model": vehicle.engine_model,
            "engine_group": vehicle.engine_group,
            "sessions": [sess.model_dump(mode="json") for sess in sessions],
            "total": len(sessions),
        }

    @app.get("/api/v1/fault-types")
    async def list_fault_types() -> dict[str, Any]:
        faults = await anyio.to_thread.run_sync(container.catalog.list_fault_types)
        return {
            "fault_types": [fault.model_dump(mode="json") for fault in faults],
            "total": len(faults),
        }

    # ------------------------------------------------------------------
    # Operator Browser Session Auth (HttpOnly Cookie, Zero Token Exposure)
    # ------------------------------------------------------------------

    @app.post("/api/v1/auth/session")
    async def bootstrap_or_restore_operator_session(
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        verify_same_origin_cookie_request(request)
        raw_cookie = extract_operator_cookie(request)

        def _resolve_or_create() -> tuple[dict[str, Any], str | None, bool]:
            auth_fn = getattr(container.state_store, "authenticate_operator_cookie", None)
            if raw_cookie is not None and callable(auth_fn):
                existing = auth_fn(raw_cookie)
                if existing is not None:
                    active_cid = existing.active_chat_id
                    owns_fn = getattr(container.state_store, "user_owns_chat", None)
                    if (
                        not active_cid
                        or not callable(owns_fn)
                        or not owns_fn(existing.user_id, active_cid)
                        or container.state_store.get_chat_session(active_cid) is None
                    ):
                        create_owned = getattr(container.state_store, "create_owned_chat_session", None)
                        if callable(create_owned):
                            new_chat, _ = create_owned(existing.user_id)
                        else:
                            new_chat, _ = container.state_store.create_chat_session()
                        set_active = getattr(container.state_store, "set_operator_active_chat", None)
                        if callable(set_active):
                            set_active(existing.operator_session_id, new_chat.chat_id)
                        active_cid = new_chat.chat_id
                    snap = _build_chat_snapshot(active_cid, restored=True)
                    return (
                        {
                            "user_id": existing.user_id,
                            "authenticated": True,
                            "auth_mode": "httponly_cookie",
                            **snap,
                        },
                        None,
                        True,
                    )

            create_op = getattr(container.state_store, "create_operator_session", None)
            if not callable(create_op):
                raise APIError(
                    status_code=501,
                    code="AUTH_SESSION_UNSUPPORTED",
                    message_ru="Хранилище не поддерживает cookie-сессии оператора.",
                    retryable=False,
                )
            op_sess, chat_sess, new_cookie = create_op()
            snap = _build_chat_snapshot(chat_sess.chat_id, restored=False)
            return (
                {
                    "user_id": op_sess.user_id,
                    "authenticated": True,
                    "auth_mode": "httponly_cookie",
                    **snap,
                },
                new_cookie,
                False,
            )

        payload_out, issued_cookie, restored_flag = await anyio.to_thread.run_sync(_resolve_or_create)
        if issued_cookie is not None:
            set_operator_auth_cookie(response, request, issued_cookie)
            response.status_code = 201
        else:
            response.status_code = 200
        request.state.authenticated_user_id = payload_out.get("user_id")
        request.state.authenticated_chat_id = payload_out.get("chat_id")
        payload_out["restored"] = restored_flag
        return payload_out

    @app.get("/api/v1/auth/session")
    async def get_operator_session(request: Request) -> dict[str, Any]:
        raw_cookie = extract_operator_cookie(request)
        if raw_cookie is None:
            raise APIError(
                status_code=401,
                code="UNAUTHORIZED",
                message_ru="Активная сессия оператора отсутствует.",
                retryable=False,
            )

        def _load_op() -> dict[str, Any]:
            auth_fn = getattr(container.state_store, "authenticate_operator_cookie", None)
            existing = auth_fn(raw_cookie) if callable(auth_fn) else None
            if existing is None or not existing.active_chat_id:
                raise APIError(
                    status_code=401,
                    code="UNAUTHORIZED",
                    message_ru="Сессия оператора недействительна или истекла.",
                    retryable=False,
                )
            snap = _build_chat_snapshot(existing.active_chat_id, restored=True)
            return {
                "user_id": existing.user_id,
                "authenticated": True,
                "auth_mode": "httponly_cookie",
                **snap,
            }

        payload_out = await anyio.to_thread.run_sync(_load_op)
        request.state.authenticated_user_id = payload_out.get("user_id")
        request.state.authenticated_chat_id = payload_out.get("chat_id")
        return payload_out

    @app.post("/api/v1/auth/logout")
    async def logout_operator_session(
        request: Request,
        response: Response,
    ) -> dict[str, Any]:
        verify_same_origin_cookie_request(request)
        raw_cookie = extract_operator_cookie(request)
        if raw_cookie is not None:
            revoke_fn = getattr(container.state_store, "revoke_operator_cookie", None)
            if callable(revoke_fn):
                await anyio.to_thread.run_sync(revoke_fn, raw_cookie)
        clear_operator_auth_cookie(response, request)
        return {"authenticated": False, "logged_out": True}

    # ------------------------------------------------------------------
    # Chat Session Lifecycle & Selection
    # ------------------------------------------------------------------

    @app.get("/api/v1/chats")
    async def list_authorized_chats(
        request: Request,
        caller_chat_id: str = Depends(require_token),
    ) -> dict[str, Any]:
        user_id = getattr(request.state, "authenticated_user_id", None)

        def _load_list() -> dict[str, Any]:
            if isinstance(user_id, str) and user_id:
                list_chats_fn = getattr(container.state_store, "list_user_chats", None)
                chats = list_chats_fn(user_id) if callable(list_chats_fn) else []
                list_ctx_fn = getattr(container.state_store, "list_vehicle_contexts", None)
                contexts = list_ctx_fn(owner_id=user_id) if callable(list_ctx_fn) else []
            else:
                sess = container.state_store.get_chat_session(caller_chat_id)
                chats = [sess] if sess is not None else []
                list_ctx_fn = getattr(container.state_store, "list_vehicle_contexts", None)
                contexts = list_ctx_fn(chat_id=caller_chat_id) if callable(list_ctx_fn) else []
            return {
                "active_chat_id": caller_chat_id,
                "chats": [
                    {
                        "chat_id": c.chat_id,
                        "conversation_id": c.conversation_id,
                        "state": c.state.value,
                        "context_version": c.context_version,
                        "vehicle_id": c.vehicle_id,
                        "session_id": c.session_id,
                        "engine_model": c.engine_model,
                        "created_at": c.created_at,
                        "updated_at": c.updated_at,
                    }
                    for c in chats
                ],
                "vehicle_contexts": [ctx.model_dump(mode="json") for ctx in contexts],
            }

        return await anyio.to_thread.run_sync(_load_list)

    @app.post("/api/v1/chats", status_code=201)
    async def create_chat() -> dict[str, Any]:
        session, raw_token = await anyio.to_thread.run_sync(container.state_store.create_chat_session)
        return {
            "chat_id": session.chat_id,
            "chat_token": raw_token,
            "state": session.state.value,
            "context_version": session.context_version,
            "created_at": session.created_at,
        }

    @app.get("/api/v1/chats/{chat_id}")
    async def get_chat(
        chat_id: str,
        _owner: str = Depends(require_chat_owner),
    ) -> dict[str, Any]:
        return await anyio.to_thread.run_sync(lambda: _build_chat_snapshot(chat_id, restored=False))

    @app.post("/api/v1/chats/{chat_id}/select")
    async def select_vehicle_session(
        chat_id: str,
        payload: SelectContextRequest,
        request: Request,
        _owner: str = Depends(require_chat_owner),
    ) -> dict[str, Any]:
        def _do_select() -> dict[str, Any]:
            vehicle = container.catalog.get_vehicle(payload.vehicle_id)
            if vehicle is None:
                raise APIError(
                    status_code=404,
                    code="NOT_FOUND",
                    message_ru=f"Транспортное средство '{payload.vehicle_id}' не найдено.",
                    retryable=False,
                )
            sessions = container.catalog.list_sessions(vehicle.vehicle_id)
            if not any(s.session_id == payload.session_id for s in sessions):
                raise APIError(
                    status_code=404,
                    code="NOT_FOUND",
                    message_ru=(
                        f"Сессия записи '{payload.session_id}' не найдена для ТС '{vehicle.vehicle_id}'."
                    ),
                    retryable=False,
                )

            with container.get_chat_lock(chat_id):
                session = container.state_store.get_chat_session(chat_id)
                if session is None:
                    raise APIError(
                        status_code=404,
                        code="NOT_FOUND",
                        message_ru="Чат-сессия не найдена.",
                        retryable=False,
                    )
                if session.state == SessionState.SUBMITTING:
                    raise APIError(
                        status_code=409,
                        code="CONTEXT_SWITCH_FORBIDDEN",
                        message_ru="Смена ТС или сессии запрещена во время отправки заявки в ТОиР.",
                        retryable=False,
                    )
                if session.state == SessionState.CLOSED:
                    raise APIError(
                        status_code=409,
                        code="INVALID_STATE_TRANSITION",
                        message_ru="Невозможно сменить контекст для закрытой чат-сессии.",
                        retryable=False,
                    )
                container.signal_cancel(chat_id)
                select_ctx_fn = getattr(container.state_store, "select_vehicle_context", None)
                try:
                    if callable(select_ctx_fn):
                        updated, restored = select_ctx_fn(
                            chat_id,
                            vehicle_id=vehicle.vehicle_id,
                            session_id=payload.session_id,
                            engine_model=vehicle.engine_model,
                            expected_context_version=session.context_version,
                            reset=payload.reset,
                        )
                    else:
                        updated = container.state_store.transition_state(
                            chat_id,
                            SessionState.SELECTED,
                            expected_context_version=session.context_version,
                            increment_context=True,
                            vehicle_id=vehicle.vehicle_id,
                            session_id=payload.session_id,
                            engine_model=vehicle.engine_model,
                            active_draft_id=None,
                        )
                        restored = False
                except InvalidStateTransitionError as exc:
                    raise APIError(
                        status_code=409,
                        code="INVALID_STATE_TRANSITION",
                        message_ru="Смена контекста недопустима в текущем состоянии сессии.",
                        retryable=False,
                    ) from exc
                except ContextVersionConflictError as exc:
                    raise APIError(
                        status_code=409,
                        code="CONTEXT_VERSION_CONFLICT",
                        message_ru="Контекст сессии был изменён параллельным запросом; повторите выбор.",
                        retryable=True,
                    ) from exc
                container.prune_chat_evidence(chat_id, keep_context_version=updated.context_version)
                op_sid = getattr(request.state, "operator_session_id", None)
                set_active_fn = getattr(container.state_store, "set_operator_active_chat", None)
                if isinstance(op_sid, str) and op_sid and callable(set_active_fn):
                    try:
                        set_active_fn(op_sid, chat_id)
                    except SessionNotFoundError:
                        pass
                return _build_chat_snapshot(chat_id, restored=restored)

        return await anyio.to_thread.run_sync(_do_select)

    # ------------------------------------------------------------------
    # Diagnosis, Chat Messages & Cooperative Cancellation
    # ------------------------------------------------------------------

    @app.post("/api/v1/chats/{chat_id}/diagnose")
    async def diagnose_chat(
        chat_id: str,
        request: Request,
        _owner: str = Depends(require_chat_owner),
        expected_context_version: ExpectedContextVersion = None,
    ) -> dict[str, Any]:
        correlation_id = get_correlation_id(request)
        session = await anyio.to_thread.run_sync(container.state_store.get_chat_session, chat_id)
        if session is None:
            raise APIError(
                status_code=404,
                code="NOT_FOUND",
                message_ru="Чат-сессия не найдена.",
                retryable=False,
            )
        _require_context_version(session, expected_context_version)
        if not session.vehicle_id or not session.session_id or not session.engine_model:
            raise APIError(
                status_code=409,
                code="CONTEXT_NOT_SELECTED",
                message_ru="Сначала выберите транспортное средство и сессию записи.",
                retryable=False,
            )
        if session.state not in _DIAGNOSE_ALLOWED_STATES:
            raise APIError(
                status_code=409,
                code="INVALID_STATE_TRANSITION",
                message_ru=(
                    f"Запуск диагностики недоступен в состоянии '{session.state.value}'. "
                    "Выберите сессию повторно для нового запуска."
                ),
                retryable=False,
                details={"state": session.state.value},
            )

        handle = container.begin_turn(chat_id, kind="diagnose")
        pinned_cv = session.context_version
        try:
            def _run_diag() -> TurnOutcome:
                try:
                    return container.orchestrator.run_diagnosis(
                        chat_id,
                        vehicle_id=session.vehicle_id or "",
                        session_id=session.session_id or "",
                        engine_model=session.engine_model or "",
                        correlation_id=correlation_id,
                        cancel_event=handle.cancel_event,
                        expected_context_version=pinned_cv,
                    )
                except (InvalidStateTransitionError, OrchestratorCancelledError, ToolCancelledError, LLMCancelledError):
                    if handle.cancel_event.is_set():
                        with container.get_chat_lock(chat_id):
                            cur = container.state_store.get_chat_session(chat_id)
                            if (
                                cur is not None
                                and cur.context_version == pinned_cv
                                and cur.state in CANCELLABLE_STATES
                            ):
                                cur = container.state_store.transition_state(
                                    chat_id,
                                    SessionState.CANCELLED,
                                    expected_context_version=pinned_cv,
                                )
                        final_st = cur.state if cur is not None else SessionState.CANCELLED
                        return TurnOutcome(
                            status="cancelled",
                            chat_id=chat_id,
                            context_version=pinned_cv,
                            final_state=final_st,
                            content="Диагностика отменена по запросу механика.",
                            sections=StructuredDiagnosticSections(
                                observations=[],
                                engineering_hypotheses=[],
                                manual_checks=[],
                                manual_repair_actions=[],
                                citations=[],
                                limitations=["Операция прервана по запросу механика."],
                                source_conflicts=[],
                                evidence_gap=None,
                            ),
                            errors=["operation_cancelled"],
                            correlation_id=correlation_id,
                        )
                    raise

            outcome = await anyio.to_thread.run_sync(_run_diag)

            def _post_diag_sync() -> ChatSession | None:
                with container.get_chat_lock(chat_id):
                    cur = container.state_store.get_chat_session(chat_id)
                    if cur is None:
                        return None
                    if outcome.status == "cancelled":
                        if cur.context_version == pinned_cv and cur.state in CANCELLABLE_STATES:
                            cur = container.state_store.transition_state(
                                chat_id,
                                SessionState.CANCELLED,
                                expected_context_version=pinned_cv,
                            )
                        return cur
                    if outcome.status == "timeout" and cur.context_version == pinned_cv:
                        if cur.state == SessionState.FETCHING_DIAGNOSIS:
                            cur = container.state_store.transition_state(
                                chat_id,
                                SessionState.SERVICE_ERROR,
                                expected_context_version=pinned_cv,
                            )
                        return cur
                    if outcome.ml is not None and cur.context_version == pinned_cv:
                        container.save_pinned_ml(chat_id, context_version=pinned_cv, ml=outcome.ml)
                    if outcome.evidence and cur.context_version == pinned_cv:
                        container.record_evidence(chat_id, pinned_cv, outcome.evidence)
                    return container.state_store.get_chat_session(chat_id)

            fresh = await anyio.to_thread.run_sync(_post_diag_sync)
        except (StaleContextError, ContextVersionConflictError) as exc:
            raise APIError(
                status_code=409,
                code="CONTEXT_VERSION_CONFLICT",
                message_ru="Контекст сессии изменился во время выполнения диагностики.",
                retryable=True,
            ) from exc
        except InvalidStateTransitionError as exc:
            raise APIError(
                status_code=409,
                code="INVALID_STATE_TRANSITION",
                message_ru="Недопустимый переход состояния во время диагностики.",
                retryable=False,
            ) from exc
        finally:
            container.end_turn(chat_id, handle)

        final_state = fresh.state if fresh is not None else outcome.final_state

        if outcome.status == "budget_exhausted":
            raise APIError(
                status_code=503,
                code="BUDGET_EXHAUSTED",
                message_ru="Исчерпан лимит бюджета или вызовов LLM для текущего хода.",
                retryable=False,
                details={"state": final_state.value, "errors": outcome.errors},
            )
        if outcome.status == "timeout":
            raise APIError(
                status_code=504,
                code="TURN_TIMEOUT",
                message_ru="Превышено время ожидания операции диагностики. Можно повторить запрос.",
                retryable=True,
                details={"state": final_state.value, "errors": outcome.errors},
            )
        if outcome.status == "error":
            if "MLNotFoundError" in outcome.errors:
                raise APIError(
                    status_code=404,
                    code="ML_DIAGNOSIS_NOT_FOUND",
                    message_ru="Сервис ML не нашёл запись для выбранных ТС и сессии.",
                    retryable=False,
                    details={"state": final_state.value, "errors": outcome.errors},
                )
            if "llm_unavailable" in outcome.errors:
                raise APIError(
                    status_code=503,
                    code="LLM_UNAVAILABLE",
                    message_ru="Сервис языковой модели временно недоступен.",
                    retryable=True,
                    details={"state": final_state.value, "errors": outcome.errors},
                )
            raise APIError(
                status_code=502,
                code="UPSTREAM_DIAGNOSIS_ERROR",
                message_ru=outcome.content or "Ошибка внешнего сервиса диагностики.",
                retryable=True,
                details={"state": final_state.value, "errors": outcome.errors},
            )

        diag_gap = outcome.sections.evidence_gap if outcome.sections is not None else None
        diag_conflicts = outcome.sections.source_conflicts if outcome.sections is not None else []
        if diag_gap is not None or diag_conflicts or final_state == SessionState.INSUFFICIENT_EVIDENCE:
            container.emit_support_escalation(
                correlation_id=correlation_id,
                route="/api/v1/chats/{chat_id}/diagnose",
                chat_id=chat_id,
                context_version=fresh.context_version if fresh is not None else outcome.context_version,
                vehicle_id=fresh.vehicle_id if fresh is not None else session.vehicle_id,
                session_id=fresh.session_id if fresh is not None else session.session_id,
                engine_model=fresh.engine_model if fresh is not None else session.engine_model,
                session_state=final_state.value,
                anomaly_type=outcome.ml.anomaly_type if outcome.ml is not None else None,
                evidence_gap=diag_gap,
                source_conflicts=diag_conflicts,
                cited_pages=[(ev.document_id, ev.pdf_page) for ev in outcome.evidence],
                error_codes=outcome.errors,
            )

        return {
            "status": outcome.status,
            "chat_id": chat_id,
            "conversation_id": fresh.conversation_id if fresh is not None else session.conversation_id,
            "state": final_state.value,
            "context_version": fresh.context_version if fresh is not None else outcome.context_version,
            "content": outcome.content,
            "sections": _project_sections(outcome.sections),
            "evidence": _project_evidence_refs(outcome.evidence),
            "diagnosis": outcome.ml.model_dump(mode="json") if outcome.ml is not None else None,
            "warnings": list(outcome.warnings),
            "errors": list(outcome.errors),
            "correlation_id": correlation_id,
        }

    @app.post("/api/v1/chats/{chat_id}/messages")
    async def post_chat_message(
        chat_id: str,
        payload: ChatMessageRequest,
        request: Request,
        _owner: str = Depends(require_chat_owner),
        expected_context_version: ExpectedContextVersion = None,
    ) -> dict[str, Any]:
        correlation_id = get_correlation_id(request)
        session = await anyio.to_thread.run_sync(container.state_store.get_chat_session, chat_id)
        if session is None:
            raise APIError(
                status_code=404,
                code="NOT_FOUND",
                message_ru="Чат-сессия не найдена.",
                retryable=False,
            )
        _require_context_version(session, expected_context_version)
        if session.state in _CHAT_FORBIDDEN_STATES:
            if session.state == SessionState.CANCELLED:
                forbidden_msg = (
                    "Отправка сообщения недоступна в отменённом состоянии сессии; "
                    "повторите диагностику или выберите ТС и сессию заново."
                )
            elif session.state == SessionState.SERVICE_ERROR:
                forbidden_msg = (
                    "Отправка сообщения недоступна после ошибки сервиса диагностики; "
                    "повторите диагностику или выберите ТС и сессию заново."
                )
            else:
                forbidden_msg = "Отправка сообщения недоступна в текущем состоянии сессии."
            raise APIError(
                status_code=409,
                code="INVALID_STATE_TRANSITION",
                message_ru=forbidden_msg,
                retryable=False,
                details={"state": session.state.value},
            )
        if not session.vehicle_id or not session.session_id or not session.engine_model:
            raise APIError(
                status_code=409,
                code="CONTEXT_NOT_SELECTED",
                message_ru="Сначала выберите транспортное средство и сессию записи.",
                retryable=False,
            )

        handle = container.begin_turn(chat_id, kind="chat")
        pinned_cv = session.context_version
        try:
            def _run_chat() -> TurnOutcome:
                with container.get_chat_lock(chat_id):
                    cur_sess = container.state_store.get_chat_session(chat_id)
                    if cur_sess is None:
                        raise APIError(
                            status_code=404,
                            code="NOT_FOUND",
                            message_ru="Чат-сессия не найдена.",
                            retryable=False,
                        )
                    if cur_sess.context_version != pinned_cv:
                        raise ContextVersionConflictError("Session context changed before message append")
                    if cur_sess.state in _CHAT_FORBIDDEN_STATES:
                        raise InvalidStateTransitionError("Chat message forbidden in current session state")
                    user_msg = ChatMessage(
                        message_id=0,
                        chat_id=chat_id,
                        context_version=pinned_cv,
                        role="user",
                        content=payload.content,
                        sections=None,
                        cited_pages=[],
                        correlation_id=correlation_id,
                        created_at=_utc_now_iso(),
                        vehicle_id=cur_sess.vehicle_id,
                        session_id=cur_sess.session_id,
                        conversation_id=cur_sess.conversation_id,
                    )
                    container.state_store.append_message(chat_id, user_msg)
                existing_ml = container.load_pinned_ml(chat_id)
                existing_chunks = container.collect_session_evidence_chunks(
                    chat_id=chat_id,
                    context_version=pinned_cv,
                    engine_model=session.engine_model,
                    ml=existing_ml,
                    allow_cold_search=False,
                )
                try:
                    return container.orchestrator.handle_message(
                        chat_id,
                        payload.content,
                        vehicle_id=session.vehicle_id or "",
                        session_id=session.session_id,
                        engine_model=session.engine_model or "",
                        existing_ml=existing_ml,
                        existing_chunks=existing_chunks,
                        correlation_id=correlation_id,
                        cancel_event=handle.cancel_event,
                        expected_context_version=pinned_cv,
                    )
                except (InvalidStateTransitionError, OrchestratorCancelledError, ToolCancelledError, LLMCancelledError):
                    if handle.cancel_event.is_set():
                        with container.get_chat_lock(chat_id):
                            cur = container.state_store.get_chat_session(chat_id)
                            if (
                                cur is not None
                                and cur.context_version == pinned_cv
                                and cur.state in CANCELLABLE_STATES
                            ):
                                cur = container.state_store.transition_state(
                                    chat_id,
                                    SessionState.CANCELLED,
                                    expected_context_version=pinned_cv,
                                )
                        final_st = cur.state if cur is not None else SessionState.CANCELLED
                        return TurnOutcome(
                            status="cancelled",
                            chat_id=chat_id,
                            context_version=pinned_cv,
                            final_state=final_st,
                            content="Обработка сообщения отменена по запросу механика.",
                            sections=StructuredDiagnosticSections(
                                observations=[],
                                engineering_hypotheses=[],
                                manual_checks=[],
                                manual_repair_actions=[],
                                citations=[],
                                limitations=["Операция прервана по запросу механика."],
                                source_conflicts=[],
                                evidence_gap=None,
                            ),
                            errors=["operation_cancelled"],
                            correlation_id=correlation_id,
                        )
                    raise

            outcome = await anyio.to_thread.run_sync(_run_chat)

            # Post-turn persistence, scoped evidence verification of any prepared draft, and durable honest history.
            def _post_chat_sync() -> tuple[ChatSession | None, str, str, TicketDraft | None, list[str]]:
                eff_status: str = outcome.status
                eff_content: str = outcome.content
                eff_draft: TicketDraft | None = outcome.prepared_draft
                eff_errors: list[str] = list(outcome.errors)

                with container.get_chat_lock(chat_id):
                    cur = container.state_store.get_chat_session(chat_id)
                    if cur is None:
                        return None, eff_status, eff_content, None, eff_errors

                    if eff_status == "cancelled":
                        if cur.context_version == pinned_cv and cur.state in CANCELLABLE_STATES:
                            cur = container.state_store.transition_state(
                                chat_id,
                                SessionState.CANCELLED,
                                expected_context_version=pinned_cv,
                            )
                        return cur, "cancelled", eff_content, None, eff_errors

                    if eff_status == "timeout":
                        if cur.context_version == pinned_cv and cur.state == SessionState.FETCHING_DIAGNOSIS:
                            cur = container.state_store.transition_state(
                                chat_id,
                                SessionState.SERVICE_ERROR,
                                expected_context_version=pinned_cv,
                            )
                        return cur, "timeout", eff_content, None, eff_errors

                    if outcome.ml is not None and cur.context_version == pinned_cv:
                        container.save_pinned_ml(chat_id, context_version=pinned_cv, ml=outcome.ml)
                    if outcome.evidence and cur.context_version == pinned_cv:
                        container.record_evidence(chat_id, pinned_cv, outcome.evidence)

                    def _persist_corrective_message(cur_session: ChatSession, text: str) -> None:
                        if cur_session.context_version != pinned_cv:
                            return
                        if cur_session.state in {SessionState.CLOSED, SessionState.CANCELLED}:
                            return
                        try:
                            container.state_store.append_message(
                                chat_id,
                                ChatMessage(
                                    message_id=0,
                                    chat_id=chat_id,
                                    context_version=pinned_cv,
                                    role="assistant",
                                    content=text,
                                    sections=StructuredDiagnosticSections(
                                        observations=[],
                                        engineering_hypotheses=[],
                                        manual_checks=[],
                                        manual_repair_actions=[],
                                        citations=[],
                                        limitations=[text],
                                        source_conflicts=[],
                                        evidence_gap=None,
                                    ),
                                    cited_pages=[],
                                    correlation_id=correlation_id,
                                    created_at=_utc_now_iso(),
                                ),
                            )
                        except (InvalidStateTransitionError, ContextVersionConflictError):
                            pass

                    # Fail closed if draft registration/verification or draft tool failed.
                    if eff_draft is not None:
                        rejected_draft_id = eff_draft.draft_id
                        full_chunks = container.collect_session_evidence_chunks(
                            chat_id=chat_id,
                            context_version=pinned_cv,
                            engine_model=cur.engine_model,
                            ml=outcome.ml,
                            draft=eff_draft,
                            allow_cold_search=False,
                        )
                        registration_ok = False
                        reg_error = "DRAFT_REGISTRATION_FAILED"
                        try:
                            persisted = container.state_store.load_draft(chat_id, eff_draft.draft_id)
                            if (
                                persisted is not None
                                and persisted.context_version == pinned_cv
                                and persisted.verify_version_hash()
                                and outcome.ml is not None
                                and cur.engine_model is not None
                            ):
                                scoped_chunks, conflicts, _ = _scope_draft_evidence(
                                    full_chunks=full_chunks,
                                    engine_model=cur.engine_model,
                                    ml=outcome.ml,
                                    capability_port=container.capability_port,
                                    draft=persisted,
                                )
                                ver = container.verifier.verify_ticket_draft(
                                    cur.engine_model,
                                    persisted,
                                    scoped_chunks,
                                    ml=outcome.ml,
                                )
                                if ver.passed and not ver.conflicts and not conflicts and ver.evidence_gap is None:
                                    eff_draft = persisted
                                    registration_ok = True
                                else:
                                    reg_error = ",".join(ver.error_codes) or "DRAFT_VERIFICATION_FAILED"
                            else:
                                reg_error = "DRAFT_NOT_PERSISTED"
                        except Exception:
                            reg_error = "DRAFT_REGISTRATION_EXCEPTION"

                        if not registration_ok:
                            eff_draft = None
                            eff_status = "insufficient_evidence"
                            eff_errors = list(dict.fromkeys([*eff_errors, reg_error]))
                            eff_content = (
                                "Черновик заявки не прошёл серверную проверку регистрации и доказательств; "
                                "черновик не зарегистрирован и отправка в ТОиР недоступна."
                            )
                            if cur.context_version == pinned_cv:
                                if is_transition_allowed(cur.state, SessionState.INSUFFICIENT_EVIDENCE):
                                    cur = container.state_store.transition_state(
                                        chat_id,
                                        SessionState.INSUFFICIENT_EVIDENCE,
                                        expected_context_version=pinned_cv,
                                        active_draft_id="",
                                    )
                                elif (
                                    cur.active_draft_id == rejected_draft_id
                                    and is_transition_allowed(cur.state, cur.state)
                                ):
                                    cur = container.state_store.transition_state(
                                        chat_id,
                                        cur.state,
                                        expected_context_version=pinned_cv,
                                        active_draft_id="",
                                    )
                                _persist_corrective_message(cur, eff_content)
                    elif eff_status == "completed" and (
                        "prepare_ticket_draft" in outcome.trace.tools_failed
                        or "prepare_ticket_draft" in outcome.trace.tools_rejected
                    ):
                        eff_status = "insufficient_evidence"
                        eff_errors = list(dict.fromkeys([*eff_errors, "DRAFT_TOOL_FAILED"]))
                        eff_content = (
                            "Не удалось подготовить и зарегистрировать проверенный черновик заявки; "
                            "выполните очную дефектовку по руководству двигателя."
                        )
                        _persist_corrective_message(cur, eff_content)

                    fresh_cur = container.state_store.get_chat_session(chat_id)
                    return fresh_cur, eff_status, eff_content, eff_draft, eff_errors

            fresh, eff_status, eff_content, verified_draft, eff_errors = await anyio.to_thread.run_sync(
                _post_chat_sync
            )
        except (StaleContextError, ContextVersionConflictError) as exc:
            raise APIError(
                status_code=409,
                code="CONTEXT_VERSION_CONFLICT",
                message_ru="Контекст сессии изменился во время обработки сообщения.",
                retryable=True,
            ) from exc
        except InvalidStateTransitionError as exc:
            raise APIError(
                status_code=409,
                code="INVALID_STATE_TRANSITION",
                message_ru="Операция недопустима в текущем состоянии сессии.",
                retryable=False,
            ) from exc
        finally:
            container.end_turn(chat_id, handle)

        final_state = fresh.state if fresh is not None else outcome.final_state

        if eff_status == "budget_exhausted":
            raise APIError(
                status_code=503,
                code="BUDGET_EXHAUSTED",
                message_ru="Исчерпан лимит бюджета или вызовов LLM для текущего хода.",
                retryable=False,
                details={"state": final_state.value, "errors": eff_errors},
            )
        if eff_status == "timeout":
            raise APIError(
                status_code=504,
                code="TURN_TIMEOUT",
                message_ru="Превышено время ожидания ответа. Сессия сохранена, вы можете продолжить диалог.",
                retryable=True,
                details={"state": final_state.value, "errors": eff_errors},
            )
        if eff_status == "error" and "llm_unavailable" in eff_errors:
            raise APIError(
                status_code=503,
                code="LLM_UNAVAILABLE",
                message_ru="Сервис языковой модели временно недоступен.",
                retryable=True,
                details={"state": final_state.value, "errors": eff_errors},
            )

        msg_gap = outcome.sections.evidence_gap if outcome.sections is not None else None
        msg_conflicts = outcome.sections.source_conflicts if outcome.sections is not None else []
        if (
            eff_status == "insufficient_evidence"
            or msg_gap is not None
            or bool(msg_conflicts)
            or (
                final_state == SessionState.INSUFFICIENT_EVIDENCE
                and session.state != SessionState.INSUFFICIENT_EVIDENCE
            )
        ):
            container.emit_support_escalation(
                correlation_id=correlation_id,
                route="/api/v1/chats/{chat_id}/messages",
                chat_id=chat_id,
                context_version=fresh.context_version if fresh is not None else outcome.context_version,
                vehicle_id=fresh.vehicle_id if fresh is not None else session.vehicle_id,
                session_id=fresh.session_id if fresh is not None else session.session_id,
                engine_model=fresh.engine_model if fresh is not None else session.engine_model,
                session_state=final_state.value,
                anomaly_type=outcome.ml.anomaly_type if outcome.ml is not None else None,
                evidence_gap=msg_gap,
                source_conflicts=msg_conflicts,
                cited_pages=[(ev.document_id, ev.pdf_page) for ev in outcome.evidence],
                question_text=payload.content,
                error_codes=eff_errors,
            )

        return {
            "status": eff_status,
            "chat_id": chat_id,
            "conversation_id": fresh.conversation_id if fresh is not None else session.conversation_id,
            "state": final_state.value,
            "context_version": fresh.context_version if fresh is not None else outcome.context_version,
            "content": eff_content,
            "sections": _project_sections(outcome.sections),
            "evidence": _project_evidence_refs(outcome.evidence),
            "diagnosis": outcome.ml.model_dump(mode="json") if outcome.ml is not None else None,
            "prepared_draft": _project_draft(verified_draft),
            "warnings": list(outcome.warnings),
            "errors": eff_errors,
            "trace": {
                "tools_selected": list(outcome.trace.tools_selected),
                "tools_attempted": list(outcome.trace.tools_attempted),
                "tools_completed": list(outcome.trace.tools_completed),
                "tools_rejected": list(outcome.trace.tools_rejected),
                "tools_failed": list(outcome.trace.tools_failed),
                "llm_calls": outcome.trace.llm_calls,
                "corrective_retries": outcome.trace.corrective_retries,
                "fallback_used": outcome.trace.fallback_used,
            },
            "correlation_id": correlation_id,
        }

    def _turn_job_response(job: dict[str, Any]) -> JSONResponse:
        if not job["task"].done():
            return JSONResponse(status_code=202, content={
                "job_id": job["id"], "kind": job["kind"], "status": "running",
                "poll_url": f"/api/v1/chats/{job['chat_id']}/turn-jobs/{job['id']}",
            }, headers={"Retry-After": "2"})
        if job["task"].cancelled():
            raise APIError(status_code=503, code="TURN_INTERRUPTED",
                           message_ru="Операция прервана. Обновите состояние сессии.", retryable=False)
        result = job["task"].result()
        return JSONResponse(status_code=result[0], content=result[1])

    @app.post("/api/v1/chats/{chat_id}/turn-jobs")
    async def start_turn_job(
        chat_id: str,
        request: Request,
        payload: Annotated[dict[str, Any], Body(...)],
        _owner: str = Depends(require_chat_owner),
        expected_context_version: ExpectedContextVersion = None,
    ) -> JSONResponse:
        job_id = payload.get("request_id")
        kind = payload.get("kind")
        if (not isinstance(job_id, str) or not re.fullmatch(r"[a-fA-F0-9-]{36}", job_id)
                or kind not in ("diagnose", "message")
                or set(payload) - {"request_id", "kind", "content"}):
            raise APIError(status_code=422, code="INVALID_REQUEST",
                           message_ru="Некорректные параметры операции.", retryable=False)
        message: ChatMessageRequest | None = None
        if kind == "message":
            raw_content = payload.get("content")
            if not isinstance(raw_content, str):
                raise APIError(
                    status_code=422,
                    code="INVALID_REQUEST",
                    message_ru="Некорректный текст сообщения.",
                    retryable=False,
                )
            try:
                message = ChatMessageRequest(content=raw_content)
            except ValidationError as exc:
                raise APIError(status_code=422, code="INVALID_REQUEST",
                               message_ru="Некорректный текст сообщения.", retryable=False) from exc
        elif "content" in payload:
            raise APIError(status_code=422, code="INVALID_REQUEST",
                           message_ru="Некорректные параметры диагностики.", retryable=False)
        session = await anyio.to_thread.run_sync(container.state_store.get_chat_session, chat_id)
        if session is None:
            raise APIError(status_code=404, code="NOT_FOUND", message_ru="Сессия не найдена.")
        _require_context_version(session, expected_context_version)
        now = time.monotonic()
        for key, prev_job in list(async_turn_jobs.items()):
            if prev_job["task"].done() and now - prev_job["finished"] > 900:
                async_turn_jobs.pop(key, None)
        existing = async_turn_jobs.get((chat_id, job_id))
        fingerprint = (kind, message.content if message else None)
        if existing is not None:
            if existing["fingerprint"] != fingerprint or existing["context_version"] != session.context_version:
                raise APIError(status_code=409, code="IDEMPOTENCY_KEY_CONFLICT",
                               message_ru="Операция относится к другому запросу или контексту.")
            return _turn_job_response(existing)
        running = [job for job in async_turn_jobs.values() if not job["task"].done()]
        if any(job["chat_id"] == chat_id for job in running):
            raise APIError(status_code=409, code="TURN_IN_PROGRESS",
                           message_ru="Операция уже выполняется.", retryable=True)
        if len(running) >= 2 or len(async_turn_jobs) >= 256:
            raise APIError(status_code=503, code="SERVER_BUSY",
                           message_ru="Сервис занят. Повторите позже.", retryable=True)
        if not session.vehicle_id or not session.session_id or not session.engine_model:
            raise APIError(status_code=409, code="CONTEXT_NOT_SELECTED", message_ru="Выберите ТС и запись.")
        if (kind == "diagnose" and session.state not in _DIAGNOSE_ALLOWED_STATES) or (
                kind == "message" and session.state in _CHAT_FORBIDDEN_STATES):
            raise APIError(status_code=409, code="INVALID_STATE_TRANSITION",
                           message_ru="Состояние сессии изменилось. Обновите её.",
                           details={"state": session.state.value})
        job: dict[str, Any] = {
            "id": job_id,
            "chat_id": chat_id,
            "kind": kind,
            "fingerprint": fingerprint,
            "context_version": session.context_version,
            "finished": now,
        }
        cid = get_correlation_id(request)

        async def _run() -> tuple[int, dict[str, Any]]:
            try:
                current = await anyio.to_thread.run_sync(container.state_store.get_chat_session, chat_id)
                if current is None or current.context_version != job["context_version"]:
                    raise APIError(status_code=409, code="CONTEXT_VERSION_CONFLICT",
                                   message_ru="Контекст сессии изменился.")
                if kind == "diagnose":
                    result = await diagnose_chat(chat_id, request, _owner, job["context_version"])
                else:
                    assert message is not None
                    result = await post_chat_message(chat_id, message, request, _owner, job["context_version"])
                return 200, result
            except APIError as exc:
                return exc.status_code, {"code": exc.code, "message_ru": exc.message_ru,
                    "retryable": exc.retryable, "details": exc.details, "correlation_id": cid}
            except Exception as exc:
                emit_http_log({"event": "async_turn_error", "error_type": type(exc).__name__,
                               "correlation_id": cid}, level=logging.ERROR)
                return 500, {"code": "INTERNAL_ERROR", "message_ru": "Ошибка выполнения операции.",
                             "retryable": False, "details": {}, "correlation_id": cid}
            finally:
                job["finished"] = time.monotonic()

        job["task"] = asyncio.create_task(_run())
        async_turn_jobs[(chat_id, job_id)] = job
        return _turn_job_response(job)

    @app.get("/api/v1/chats/{chat_id}/turn-jobs/{job_id}")
    async def poll_turn_job(chat_id: str, job_id: str,
                            _owner: str = Depends(require_chat_owner)) -> JSONResponse:
        job = async_turn_jobs.get((chat_id, job_id))
        if job is None:
            raise APIError(status_code=404, code="JOB_NOT_FOUND",
                           message_ru="Операция не найдена. Обновите состояние сессии.")
        session = await anyio.to_thread.run_sync(container.state_store.get_chat_session, chat_id)
        if session is None or session.context_version != job["context_version"]:
            raise APIError(status_code=409, code="CONTEXT_VERSION_CONFLICT",
                           message_ru="Контекст сессии изменился.")
        return _turn_job_response(job)

    @app.post("/api/v1/chats/{chat_id}/cancel")
    async def cancel_chat_turn(
        chat_id: str,
        request: Request,
        _owner: str = Depends(require_chat_owner),
        expected_context_version: ExpectedContextVersion = None,
    ) -> dict[str, Any]:
        correlation_id = get_correlation_id(request)

        def _do_cancel() -> tuple[ChatSession, bool]:
            with container.get_chat_lock(chat_id):
                session = container.state_store.get_chat_session(chat_id)
                if session is None:
                    raise APIError(
                        status_code=404,
                        code="NOT_FOUND",
                        message_ru="Чат-сессия не найдена.",
                        retryable=False,
                    )
                _require_context_version(session, expected_context_version)
                if session.state == SessionState.SUBMITTING:
                    raise APIError(
                        status_code=409,
                        code="CANCEL_NOT_ALLOWED_DURING_SUBMIT",
                        message_ru="Отмена невозможна во время отправки заявки в ТОиР.",
                        retryable=False,
                    )
                if session.state == SessionState.CLOSED:
                    raise APIError(
                        status_code=409,
                        code="INVALID_STATE_TRANSITION",
                        message_ru="Чат-сессия уже закрыта.",
                        retryable=False,
                    )

                active_handle = container.signal_cancel(chat_id)
            if active_handle is not None:
                active_handle.done_event.wait(timeout=_CANCEL_WAIT_TIMEOUT_S)

            with container.get_chat_lock(chat_id):
                current = container.state_store.get_chat_session(chat_id)
                if current is None:
                    raise APIError(
                        status_code=404,
                        code="NOT_FOUND",
                        message_ru="Чат-сессия не найдена.",
                        retryable=False,
                    )
                _require_context_version(current, expected_context_version)
                if current.state == SessionState.SUBMITTING:
                    raise APIError(
                        status_code=409,
                        code="CANCEL_NOT_ALLOWED_DURING_SUBMIT",
                        message_ru="Отмена невозможна во время отправки заявки в ТОиР.",
                        retryable=False,
                    )
                if current.state in CANCELLABLE_STATES:
                    updated = container.state_store.transition_state(
                        chat_id,
                        SessionState.CANCELLED,
                        expected_context_version=current.context_version,
                    )
                    return updated, True
                if current.state == SessionState.CANCELLED or active_handle is not None:
                    return current, True
                return current, False

        final_session, was_cancelled = await anyio.to_thread.run_sync(_do_cancel)
        return {
            "chat_id": final_session.chat_id,
            "state": final_session.state.value,
            "context_version": final_session.context_version,
            "cancelled": was_cancelled,
            "correlation_id": correlation_id,
        }

    # ------------------------------------------------------------------
    # Ticket Draft Creation, CAS Patching & Explicit Human Confirmation
    # ------------------------------------------------------------------

    @app.post("/api/v1/chats/{chat_id}/ticket-drafts")
    async def create_ticket_draft_endpoint(
        chat_id: str,
        request: Request,
        payload: Annotated[CreateDraftRequest | None, Body()] = None,
        _owner: str = Depends(require_chat_owner),
        expected_context_version: ExpectedContextVersion = None,
    ) -> dict[str, Any]:
        correlation_id = get_correlation_id(request)
        session = await anyio.to_thread.run_sync(container.state_store.get_chat_session, chat_id)
        if session is None:
            raise APIError(
                status_code=404,
                code="NOT_FOUND",
                message_ru="Чат-сессия не найдена.",
                retryable=False,
            )
        _require_context_version(session, expected_context_version)
        if not session.vehicle_id or not session.session_id or not session.engine_model:
            raise APIError(
                status_code=409,
                code="CONTEXT_NOT_SELECTED",
                message_ru="Сначала выберите транспортное средство и сессию записи.",
                retryable=False,
            )
        if session.state not in _DRAFT_ALLOWED_STATES:
            raise APIError(
                status_code=409,
                code="INVALID_STATE_TRANSITION",
                message_ru=f"Создание черновика заявки недоступно в состоянии '{session.state.value}'.",
                retryable=False,
                details={"state": session.state.value},
            )

        pinned_ml = await anyio.to_thread.run_sync(container.load_pinned_ml, chat_id)
        if pinned_ml is None:
            raise APIError(
                status_code=409,
                code="DIAGNOSIS_REQUIRED",
                message_ru="Перед формированием черновика необходимо выполнить диагностику ML.",
                retryable=False,
            )

        handle = container.begin_turn(chat_id, kind="draft")
        pinned_cv = session.context_version
        req = payload or CreateDraftRequest()

        try:
            def _run_draft() -> tuple[DraftBuildOutcome | None, str]:
                session_chunks = container.collect_session_evidence_chunks(
                    chat_id=chat_id,
                    context_version=pinned_cv,
                    engine_model=session.engine_model,
                    ml=pinned_ml,
                    allow_cold_search=False,
                )
                scoped_draft_chunks, _, _ = _scope_draft_evidence(
                    full_chunks=session_chunks,
                    engine_model=session.engine_model or "",
                    ml=pinned_ml,
                    capability_port=container.capability_port,
                )
                draft_timeout = min(
                    float(cfg.dm_draft_tool_timeout_seconds),
                    float(cfg.dm_turn_timeout_seconds),
                )
                try:
                    outcome = execute_tool_with_deadline(
                        lambda local_cancel: container.orchestrator.create_ticket_draft(
                            chat_id,
                            ml=pinned_ml,
                            engine_model=session.engine_model or "",
                            retrieved_chunks=scoped_draft_chunks or None,
                            candidate_conclusion=req.conclusion,
                            candidate_operations=req.operations,
                            candidate_spare_parts=req.spare_parts,
                            inspection_confirmed=req.inspection_confirmed,
                            inspection_note=req.inspection_note,
                            correlation_id=correlation_id,
                            cancel_event=local_cancel,
                            expected_context_version=pinned_cv,
                        ),
                        timeout_s=draft_timeout,
                        cancel_event=handle.cancel_event,
                        tool_name="create_ticket_draft",
                    )
                    return outcome, "ok"
                except (OrchestratorCancelledError, ToolCancelledError, LLMCancelledError):
                    return None, "cancelled"
                except InvalidStateTransitionError:
                    if handle.cancel_event.is_set():
                        return None, "cancelled"
                    raise
                except (ToolTimeoutError, LLMTimeoutError):
                    return None, "timeout"

            draft_outcome, exec_status = await anyio.to_thread.run_sync(_run_draft)

            def _post_draft_sync() -> ChatSession | None:
                with container.get_chat_lock(chat_id):
                    cur = container.state_store.get_chat_session(chat_id)
                    if exec_status == "cancelled":
                        if cur is not None and cur.context_version == pinned_cv and cur.state in CANCELLABLE_STATES:
                            return container.state_store.transition_state(
                                chat_id,
                                SessionState.CANCELLED,
                                expected_context_version=pinned_cv,
                            )
                    return cur

            fresh = await anyio.to_thread.run_sync(_post_draft_sync)
        except (StaleContextError, ContextVersionConflictError) as exc:
            raise APIError(
                status_code=409,
                code="CONTEXT_VERSION_CONFLICT",
                message_ru="Контекст сессии изменился во время подготовки черновика.",
                retryable=True,
            ) from exc
        except (InvalidStateTransitionError, ValueError) as exc:
            raise APIError(
                status_code=409,
                code="INVALID_STATE_TRANSITION",
                message_ru="Не удалось сохранить черновик в текущем состоянии сессии.",
                retryable=False,
            ) from exc
        except StaleDraftError as exc:
            raise APIError(
                status_code=409,
                code="STALE_DRAFT",
                message_ru="Черновик устарел или не соответствует текущему состоянию сессии; сформируйте его заново.",
                retryable=False,
            ) from exc
        finally:
            container.end_turn(chat_id, handle)

        if exec_status == "cancelled":
            return {
                "status": "cancelled",
                "chat_id": chat_id,
                "state": fresh.state.value if fresh is not None else SessionState.CANCELLED.value,
                "context_version": fresh.context_version if fresh is not None else pinned_cv,
                "draft": None,
                "can_submit": False,
                "requires_ack": False,
                "warnings": ["Подготовка черновика отменена по запросу механика."],
                "evidence_gap": None,
                "conflicts": [],
                "correlation_id": correlation_id,
            }

        if exec_status == "timeout":
            raise APIError(
                status_code=504,
                code="DRAFT_TIMEOUT",
                message_ru="Превышено время ожидания при подготовке черновика заявки.",
                retryable=True,
                details={"state": fresh.state.value if fresh is not None else session.state.value},
            )

        assert draft_outcome is not None
        final_state = fresh.state if fresh is not None else draft_outcome.target_state

        if draft_outcome.can_submit and draft_outcome.draft is not None:
            status_label = "needs_ack" if draft_outcome.draft.requires_ack else "draft_ready"
            return {
                "status": status_label,
                "chat_id": chat_id,
                "state": final_state.value,
                "context_version": fresh.context_version if fresh is not None else pinned_cv,
                "draft": _project_draft(draft_outcome.draft),
                "can_submit": True,
                "requires_ack": draft_outcome.draft.requires_ack,
                "warnings": list(draft_outcome.warnings),
                "evidence_gap": None,
                "conflicts": [],
                "correlation_id": correlation_id,
            }

        policy_blocked_only = (
            draft_outcome.evidence_gap is None
            and not draft_outcome.conflicts
            and draft_outcome.policy is not None
            and not draft_outcome.policy.allow_draft
        )
        if not policy_blocked_only:
            container.emit_support_escalation(
                correlation_id=correlation_id,
                route="/api/v1/chats/{chat_id}/ticket-drafts",
                chat_id=chat_id,
                context_version=fresh.context_version if fresh is not None else pinned_cv,
                vehicle_id=fresh.vehicle_id if fresh is not None else session.vehicle_id,
                session_id=fresh.session_id if fresh is not None else session.session_id,
                engine_model=fresh.engine_model if fresh is not None else session.engine_model,
                session_state=final_state.value,
                anomaly_type=pinned_ml.anomaly_type,
                evidence_gap=draft_outcome.evidence_gap,
                source_conflicts=draft_outcome.conflicts,
            )

        return {
            "status": "blocked_policy" if policy_blocked_only else "insufficient_evidence",
            "chat_id": chat_id,
            "state": final_state.value,
            "context_version": fresh.context_version if fresh is not None else pinned_cv,
            "draft": None,
            "can_submit": False,
            "requires_ack": False,
            "warnings": list(draft_outcome.warnings),
            "evidence_gap": (
                draft_outcome.evidence_gap.model_dump(mode="json")
                if draft_outcome.evidence_gap is not None
                else None
            ),
            "conflicts": [_project_conflict(c) for c in draft_outcome.conflicts],
            "correlation_id": correlation_id,
        }

    @app.patch("/api/v1/chats/{chat_id}/ticket-drafts/{draft_id}")
    async def patch_ticket_draft_endpoint(
        chat_id: str,
        draft_id: str,
        payload: PatchDraftRequest,
        request: Request,
        _owner: str = Depends(require_chat_owner),
    ) -> dict[str, Any]:
        correlation_id = get_correlation_id(request)

        def _do_patch() -> tuple[ChatSession, TicketDraft]:
            with container.get_chat_lock(chat_id):
                session = container.state_store.get_chat_session(chat_id)
                if session is None:
                    raise APIError(
                        status_code=404,
                        code="NOT_FOUND",
                        message_ru="Чат-сессия не найдена.",
                        retryable=False,
                    )
                if session.state in _PATCH_FORBIDDEN_STATES:
                    raise APIError(
                        status_code=409,
                        code="INVALID_STATE_TRANSITION",
                        message_ru=f"Редактирование черновика запрещено в состоянии '{session.state.value}'.",
                        retryable=False,
                        details={"state": session.state.value},
                    )
                if not session.engine_model:
                    raise APIError(
                        status_code=409,
                        code="CONTEXT_NOT_SELECTED",
                        message_ru="Для сессии не закреплена модель двигателя.",
                        retryable=False,
                    )

                try:
                    existing = container.state_store.load_draft(chat_id, draft_id)
                except StaleDraftError as exc:
                    raise APIError(
                        status_code=409,
                        code="STALE_DRAFT",
                        message_ru="Сохранённый черновик повреждён или устарел; сформируйте черновик заново.",
                        retryable=False,
                    ) from exc

                if existing is None:
                    raise APIError(
                        status_code=404,
                        code="NOT_FOUND",
                        message_ru=f"Черновик '{draft_id}' не найден в указанной сессии.",
                        retryable=False,
                    )
                if existing.context_version != session.context_version:
                    raise APIError(
                        status_code=409,
                        code="CONTEXT_VERSION_CONFLICT",
                        message_ru="Черновик относится к устаревшему контексту ТС/сессии.",
                        retryable=False,
                    )
                if session.active_draft_id is not None and session.active_draft_id != draft_id:
                    raise APIError(
                        status_code=409,
                        code="STALE_DRAFT",
                        message_ru="Черновик заменён более новой версией; используйте актуальный черновик.",
                        retryable=False,
                    )
                if existing.draft_version != payload.draft_version or not hmac.compare_digest(
                    existing.version_hash, payload.version_hash
                ):
                    raise APIError(
                        status_code=409,
                        code="DRAFT_VERSION_CONFLICT",
                        message_ru=(
                            "Конфликт версий черновика (CAS): обновите данные и повторите редактирование."
                        ),
                        retryable=True,
                        details={
                            "current_draft_version": existing.draft_version,
                            "current_version_hash": existing.version_hash,
                        },
                    )

                pinned_ml = container.load_pinned_ml(chat_id)
                if pinned_ml is None:
                    raise APIError(
                        status_code=409,
                        code="STALE_DRAFT",
                        message_ru="Отсутствует закреплённый снимок диагностики ML; сформируйте черновик заново.",
                        retryable=False,
                    )

                current_index_ver = container.current_index_version()
                boundary_fn = getattr(container.state_store, "verify_draft_for_boundary", None)
                if callable(boundary_fn):
                    try:
                        boundary_fn(
                            chat_id,
                            draft_id,
                            expected_context_version=session.context_version,
                            expected_ml=pinned_ml,
                            expected_index_version=current_index_ver,
                        )
                    except ContextVersionConflictError as exc:
                        raise APIError(
                            status_code=409,
                            code="CONTEXT_VERSION_CONFLICT",
                            message_ru="Черновик устарел после смены контекста.",
                            retryable=False,
                        ) from exc
                    except StaleDraftError as exc:
                        raise APIError(
                            status_code=409,
                            code="STALE_DRAFT",
                            message_ru="Черновик устарел и требует перегенерации.",
                            retryable=False,
                        ) from exc

                full_chunks = container.collect_session_evidence_chunks(
                    chat_id=chat_id,
                    context_version=session.context_version,
                    engine_model=session.engine_model,
                    ml=pinned_ml,
                    draft=existing,
                    allow_cold_search=True,
                )
                scoped_chunks_existing, existing_pol_conflicts, existing_gate = _scope_draft_evidence(
                    full_chunks=full_chunks,
                    engine_model=session.engine_model,
                    ml=pinned_ml,
                    capability_port=container.capability_port,
                    draft=existing,
                )

                new_conclusion = payload.conclusion if payload.conclusion is not None else existing.conclusion
                safety_issues = validate_diagnosis_safety(new_conclusion)
                if (
                    safety_issues
                    or detect_tool_override_attempt(new_conclusion)
                    or detect_foreign_engine_mention(new_conclusion, session.engine_model)
                    or has_unnegated_drive_permission(new_conclusion)
                    or (pinned_ml.status == "anomaly" and has_false_healthy_clearance(new_conclusion))
                ):
                    raise APIError(
                        status_code=422,
                        code="DRAFT_VERIFICATION_FAILED",
                        message_ru="Текст заключения не прошёл проверку безопасности и соответствия двигателю.",
                        retryable=False,
                        details={"issues": safety_issues},
                    )

                new_operations, new_op_evidence = _rebind_patched_operations(
                    candidate_operations=payload.operations,
                    existing=existing,
                    engine_model=session.engine_model,
                    ml=pinned_ml,
                    full_chunks=scoped_chunks_existing,
                    verifier=container.verifier,
                    capability_port=container.capability_port,
                )
                new_spare_parts = (
                    list(payload.spare_parts) if payload.spare_parts is not None else list(existing.spare_parts)
                )
                for part in new_spare_parts:
                    if detect_tool_override_attempt(part) or detect_foreign_engine_mention(
                        part, session.engine_model
                    ):
                        raise APIError(
                            status_code=422,
                            code="DRAFT_VERIFICATION_FAILED",
                            message_ru="Список запчастей содержит недопустимое значение.",
                            retryable=False,
                        )

                new_urgency = payload.urgency if payload.urgency is not None else existing.urgency
                new_rationale = _rebuild_rationale_for_urgency(existing.urgency_rationale, new_urgency)

                dedup_refs: list[TicketReference] = []
                seen_ref_keys: set[tuple[str, int, str]] = set()
                for item in new_op_evidence:
                    for ref in item.references:
                        rkey = (ref.document_id, ref.pdf_page, ref.chunk_id)
                        if rkey not in seen_ref_keys:
                            seen_ref_keys.add(rkey)
                            dedup_refs.append(ref)
                if new_rationale.explicit_dispatch_prohibition and new_rationale.prohibition_reference is not None:
                    pref = new_rationale.prohibition_reference
                    pkey = (pref.document_id, pref.pdf_page, pref.chunk_id)
                    if pkey not in seen_ref_keys:
                        seen_ref_keys.add(pkey)
                        dedup_refs.append(pref)

                content_changed = (
                    new_conclusion != existing.conclusion
                    or new_operations != existing.operations
                    or new_spare_parts != existing.spare_parts
                    or new_urgency != existing.urgency
                )
                next_ack = (
                    False
                    if content_changed
                    else (
                        payload.inspection_acknowledged
                        if payload.inspection_acknowledged is not None
                        else existing.inspection_acknowledged
                    )
                )
                next_human_edited = True if content_changed else existing.human_edited

                try:
                    candidate = TicketDraft(
                        draft_id=existing.draft_id,
                        draft_version=existing.draft_version + 1,
                        version_hash="0" * 64,
                        context_version=existing.context_version,
                        chat_id=existing.chat_id,
                        vehicle_id=existing.vehicle_id,
                        session_id=existing.session_id,
                        anomaly_type=existing.anomaly_type,
                        conclusion=new_conclusion,
                        urgency=new_urgency,
                        urgency_rationale=new_rationale,
                        operations=new_operations,
                        operation_evidence=new_op_evidence,
                        ml_fact_hash=existing.ml_fact_hash,
                        spare_parts=new_spare_parts,
                        references=dedup_refs,
                        can_submit=existing.can_submit,
                        requires_ack=existing.requires_ack,
                        inspection_acknowledged=next_ack,
                        human_edited=next_human_edited,
                        evidence_gap=existing.evidence_gap,
                    ).with_computed_version_hash()
                except ValidationError as exc:
                    raise APIError(
                        status_code=422,
                        code="DRAFT_VERIFICATION_FAILED",
                        message_ru="Обновлённый черновик нарушает инварианты контракта заявки.",
                        retryable=False,
                    ) from exc

                scoped_chunks, pol_conflicts, _ = _scope_draft_evidence(
                    full_chunks=full_chunks,
                    engine_model=session.engine_model,
                    ml=pinned_ml,
                    capability_port=container.capability_port,
                    draft=candidate,
                    extra_draft=existing,
                )
                ver = container.verifier.verify_patched_draft(
                    session.engine_model,
                    existing,
                    candidate,
                    scoped_chunks,
                    ml=pinned_ml,
                )
                if not ver.passed or ver.conflicts or pol_conflicts or ver.evidence_gap is not None:
                    underlying_evidence_invalid = (
                        not existing_gate.passed
                        or bool(existing_gate.conflicts)
                        or bool(existing_pol_conflicts)
                        or existing_gate.evidence_gap is not None
                    )
                    if not underlying_evidence_invalid and (ver.evidence_gap is not None or ver.conflicts):
                        existing_ver = (
                            container.verifier.verify_patched_draft(
                                session.engine_model,
                                existing,
                                existing,
                                scoped_chunks_existing,
                                ml=pinned_ml,
                            )
                            if existing.human_edited
                            else container.verifier.verify_ticket_draft(
                                session.engine_model,
                                existing,
                                scoped_chunks_existing,
                                ml=pinned_ml,
                            )
                        )
                        underlying_evidence_invalid = bool(
                            existing_ver.conflicts or existing_ver.evidence_gap is not None
                        )

                    if underlying_evidence_invalid and is_transition_allowed(
                        session.state, SessionState.INSUFFICIENT_EVIDENCE
                    ):
                        container.state_store.transition_state(
                            chat_id,
                            SessionState.INSUFFICIENT_EVIDENCE,
                            expected_context_version=session.context_version,
                            active_draft_id="",
                        )
                        container.emit_support_escalation(
                            correlation_id=correlation_id,
                            route="/api/v1/chats/{chat_id}/ticket-drafts/{draft_id}",
                            chat_id=chat_id,
                            context_version=session.context_version,
                            vehicle_id=session.vehicle_id,
                            session_id=session.session_id,
                            engine_model=session.engine_model,
                            session_state=SessionState.INSUFFICIENT_EVIDENCE.value,
                            anomaly_type=pinned_ml.anomaly_type,
                            evidence_gap=ver.evidence_gap or existing_gate.evidence_gap,
                            source_conflicts=[*ver.conflicts, *pol_conflicts],
                            error_codes=ver.error_codes,
                        )
                        raise APIError(
                            status_code=422,
                            code="INSUFFICIENT_EVIDENCE",
                            message_ru=(
                                "Правка черновика не прошла проверку применимых доказательств или "
                                "обнаружено неразрешённое противоречие руководств."
                            ),
                            retryable=False,
                            details={
                                "error_codes": list(ver.error_codes),
                                "warnings": list(ver.warnings),
                                "state": SessionState.INSUFFICIENT_EVIDENCE.value,
                            },
                        )
                    if ver.evidence_gap is not None or ver.conflicts or pol_conflicts:
                        container.emit_support_escalation(
                            correlation_id=correlation_id,
                            route="/api/v1/chats/{chat_id}/ticket-drafts/{draft_id}",
                            chat_id=chat_id,
                            context_version=session.context_version,
                            vehicle_id=session.vehicle_id,
                            session_id=session.session_id,
                            engine_model=session.engine_model,
                            session_state=session.state.value,
                            anomaly_type=pinned_ml.anomaly_type,
                            evidence_gap=ver.evidence_gap,
                            source_conflicts=[*ver.conflicts, *pol_conflicts],
                            error_codes=ver.error_codes,
                        )
                        raise APIError(
                            status_code=422,
                            code="INSUFFICIENT_EVIDENCE",
                            message_ru=(
                                "Предложенная правка черновика не прошла проверку применимых доказательств "
                                "или противоречит руководствам; прежний черновик сохранён."
                            ),
                            retryable=False,
                            details={
                                "error_codes": list(ver.error_codes),
                                "warnings": list(ver.warnings),
                                "state": session.state.value,
                            },
                        )
                    raise APIError(
                        status_code=422,
                        code="DRAFT_VERIFICATION_FAILED",
                        message_ru="Изменения черновика отклонены проверкой достоверности.",
                        retryable=False,
                        details={
                            "error_codes": list(ver.error_codes),
                            "warnings": list(ver.warnings),
                        },
                    )

                try:
                    updated_draft = container.state_store.patch_draft(
                        chat_id,
                        draft_id,
                        payload.draft_version,
                        payload.version_hash,
                        candidate,
                    )
                except DraftVersionConflictError as exc:
                    raise APIError(
                        status_code=409,
                        code="DRAFT_VERSION_CONFLICT",
                        message_ru="Конфликт версий при сохранении черновика (CAS).",
                        retryable=True,
                    ) from exc
                except ContextVersionConflictError as exc:
                    raise APIError(
                        status_code=409,
                        code="CONTEXT_VERSION_CONFLICT",
                        message_ru="Контекст сессии изменился во время редактирования черновика.",
                        retryable=False,
                    ) from exc
                except StaleDraftError as exc:
                    raise APIError(
                        status_code=409,
                        code="STALE_DRAFT",
                        message_ru="Черновик устарел или не прошёл проверку актуальности; сформируйте его заново.",
                        retryable=False,
                    ) from exc
                except InvalidStateTransitionError as exc:
                    raise APIError(
                        status_code=409,
                        code="INVALID_STATE_TRANSITION",
                        message_ru="Редактирование черновика недопустимо в текущем состоянии сессии.",
                        retryable=False,
                    ) from exc

                # Synchronize FSM state cleanly after successful patch.
                target_state: SessionState | None = None
                if session.state == SessionState.NEEDS_ACK and updated_draft.inspection_acknowledged:
                    target_state = SessionState.DRAFT_READY
                elif (
                    session.state == SessionState.DRAFT_READY
                    and updated_draft.requires_ack
                    and not updated_draft.inspection_acknowledged
                ):
                    target_state = SessionState.NEEDS_ACK
                elif session.state == SessionState.SUBMIT_FAILED:
                    target_state = (
                        SessionState.NEEDS_ACK
                        if (updated_draft.requires_ack and not updated_draft.inspection_acknowledged)
                        else SessionState.DRAFT_READY
                    )
                if target_state is not None and is_transition_allowed(session.state, target_state):
                    session = container.state_store.transition_state(
                        chat_id,
                        target_state,
                        expected_context_version=session.context_version,
                        active_draft_id=updated_draft.draft_id,
                    )
                else:
                    reloaded = container.state_store.get_chat_session(chat_id)
                    if reloaded is not None:
                        session = reloaded

                return session, updated_draft

        fresh_session, updated_draft = await anyio.to_thread.run_sync(_do_patch)
        return {
            "chat_id": fresh_session.chat_id,
            "state": fresh_session.state.value,
            "context_version": fresh_session.context_version,
            "draft": _project_draft(updated_draft),
            "correlation_id": correlation_id,
        }

    @app.post("/api/v1/chats/{chat_id}/ticket-drafts/{draft_id}/confirm", status_code=201)
    async def confirm_ticket_draft_endpoint(
        chat_id: str,
        draft_id: str,
        request: Request,
        idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
        _owner: str = Depends(require_chat_owner),
    ) -> dict[str, Any]:
        correlation_id = get_correlation_id(request)
        try:
            raw_body = await request.json()
        except Exception as exc:
            raise APIError(
                status_code=422,
                code="VALIDATION_ERROR",
                message_ru="Тело запроса подтверждения должно быть валидным JSON-объектом.",
                retryable=False,
            ) from exc

        if not isinstance(raw_body, Mapping):
            raise APIError(
                status_code=422,
                code="VALIDATION_ERROR",
                message_ru="Тело запроса подтверждения должно быть JSON-объектом.",
                retryable=False,
            )
        if "inspection_acknowledged" in raw_body and "warning_acknowledged" in raw_body:
            if bool(raw_body["inspection_acknowledged"]) != bool(raw_body["warning_acknowledged"]):
                raise APIError(
                    status_code=422,
                    code="VALIDATION_ERROR",
                    message_ru="Поля inspection_acknowledged и warning_acknowledged содержат противоречивые значения.",
                    retryable=False,
                )
            normalized_body = dict(raw_body)
            normalized_body.pop("warning_acknowledged", None)
        else:
            normalized_body = dict(raw_body)

        try:
            confirm_req = ConfirmDraftRequest.model_validate(normalized_body)
        except ValidationError as exc:
            err_items = [
                {"loc": [str(x) for x in e.get("loc", ())], "msg": str(e.get("msg", ""))}
                for e in exc.errors()[:5]
            ]
            raise APIError(
                status_code=422,
                code="VALIDATION_ERROR",
                message_ru="Параметры подтверждения не соответствуют схеме контракта.",
                retryable=False,
                details={"errors": err_items},
            ) from exc

        clean_idem_header: str | None = None
        if isinstance(idempotency_key_header, str) and idempotency_key_header.strip():
            candidate_key = idempotency_key_header.strip()
            if not _IDEMPOTENCY_KEY_RE.match(candidate_key):
                raise APIError(
                    status_code=422,
                    code="VALIDATION_ERROR",
                    message_ru="Недопустимый формат заголовка Idempotency-Key.",
                    retryable=False,
                )
            clean_idem_header = candidate_key

        # Phase 1: Validate all policy, CAS, proof, freshness, and uniqueness preconditions BEFORE network POST.
        def _prepare_and_lock() -> tuple[SubmissionRecord, TicketDraft, dict[str, Any]]:
            with container.get_chat_lock(chat_id):
                session = container.state_store.get_chat_session(chat_id)
                if session is None:
                    raise APIError(
                        status_code=404,
                        code="NOT_FOUND",
                        message_ru="Чат-сессия не найдена.",
                        retryable=False,
                    )

                try:
                    draft = container.state_store.load_draft(chat_id, draft_id)
                except StaleDraftError as exc:
                    raise APIError(
                        status_code=409,
                        code="STALE_DRAFT",
                        message_ru="Сохранённый черновик не прошёл проверку целостности и требует перегенерации.",
                        retryable=False,
                    ) from exc

                if draft is None:
                    raise APIError(
                        status_code=404,
                        code="NOT_FOUND",
                        message_ru=f"Черновик '{draft_id}' не найден в чат-сессии.",
                        retryable=False,
                    )

                if session.state == SessionState.SUBMITTED:
                    raise APIError(
                        status_code=409,
                        code="DUPLICATE_SUBMISSION",
                        message_ru="Заявка для данной сессии уже была успешно отправлена в ТОиР.",
                        retryable=False,
                    )
                if session.state == SessionState.SUBMIT_UNKNOWN:
                    raise APIError(
                        status_code=409,
                        code="SUBMISSION_OUTCOME_UNKNOWN",
                        message_ru=(
                            "Исход предыдущей отправки в ТОиР неизвестен; повторная отправка заблокирована "
                            "во избежание дубля."
                        ),
                        retryable=False,
                    )
                if session.state == SessionState.SUBMITTING:
                    raise APIError(
                        status_code=409,
                        code="SUBMISSION_IN_PROGRESS",
                        message_ru="Отправка заявки в ТОиР уже выполняется.",
                        retryable=False,
                    )
                if session.state == SessionState.INSUFFICIENT_EVIDENCE:
                    raise APIError(
                        status_code=422,
                        code="INSUFFICIENT_EVIDENCE",
                        message_ru="Недостаточно подтверждённых доказательств в руководстве; отправка невозможна.",
                        retryable=False,
                    )
                if session.state in {SessionState.CANCELLED, SessionState.CLOSED}:
                    raise APIError(
                        status_code=409,
                        code="STALE_DRAFT",
                        message_ru=f"Подтверждение запрещено в состоянии '{session.state.value}'.",
                        retryable=False,
                    )

                if not draft.can_submit or draft.evidence_gap is not None:
                    raise APIError(
                        status_code=422,
                        code="INSUFFICIENT_EVIDENCE",
                        message_ru="Черновик не подлежит отправке в ТОиР из-за отсутствия достаточных доказательств.",
                        retryable=False,
                    )

                if draft.context_version != session.context_version:
                    raise APIError(
                        status_code=409,
                        code="CONTEXT_VERSION_CONFLICT",
                        message_ru="Черновик относится к устаревшему контексту; сформируйте черновик заново.",
                        retryable=False,
                    )
                if session.active_draft_id is not None and session.active_draft_id != draft_id:
                    raise APIError(
                        status_code=409,
                        code="STALE_DRAFT",
                        message_ru=(
                            "Черновик заменён более новой версией; "
                            "подтверждение устаревшего черновика запрещено."
                        ),
                        retryable=False,
                    )

                if (
                    confirm_req.draft_version != draft.draft_version
                    or not draft.verify_version_hash()
                    or not hmac.compare_digest(confirm_req.version_hash, draft.version_hash)
                ):
                    raise APIError(
                        status_code=409,
                        code="DRAFT_VERSION_CONFLICT",
                        message_ru="Версия или хэш черновика изменились; обновите черновик перед подтверждением.",
                        retryable=False,
                        details={
                            "current_draft_version": draft.draft_version,
                            "current_version_hash": draft.version_hash,
                        },
                    )

                # Conscious mechanic confirmation gate: strictly 0 TOiR POSTs when unacknowledged.
                if draft.requires_ack and not confirm_req.inspection_acknowledged:
                    raise APIError(
                        status_code=409,
                        code="WARNING_ACK_REQUIRED",
                        message_ru=(
                            "Требуется явное подтверждение предупреждения о качестве записи "
                            "или уверенности ML механиком."
                        ),
                        retryable=False,
                        details={
                            "requires_ack": True,
                            "draft_id": draft.draft_id,
                            "draft_version": draft.draft_version,
                        },
                    )

                if not session.engine_model:
                    raise APIError(
                        status_code=409,
                        code="STALE_DRAFT",
                        message_ru="Не закреплена модель двигателя для проверки черновика.",
                        retryable=False,
                    )

                pinned_ml = container.load_pinned_ml(chat_id)
                if pinned_ml is None:
                    raise APIError(
                        status_code=409,
                        code="STALE_DRAFT",
                        message_ru="Закреплённый снимок диагностики ML отсутствует; пересоздайте черновик.",
                        retryable=False,
                    )

                current_index_ver = container.current_index_version()
                boundary_fn = getattr(container.state_store, "verify_draft_for_boundary", None)
                if callable(boundary_fn):
                    try:
                        boundary_fn(
                            chat_id,
                            draft_id,
                            expected_context_version=session.context_version,
                            expected_ml=pinned_ml,
                            expected_index_version=current_index_ver,
                        )
                    except ContextVersionConflictError as exc:
                        raise APIError(
                            status_code=409,
                            code="CONTEXT_VERSION_CONFLICT",
                            message_ru="Черновик устарел после смены контекста.",
                            retryable=False,
                        ) from exc
                    except StaleDraftError as exc:
                        raise APIError(
                            status_code=409,
                            code="STALE_DRAFT",
                            message_ru="Черновик устарел и должен быть сформирован заново.",
                            retryable=False,
                        ) from exc
                else:
                    if not hmac.compare_digest(draft.ml_fact_hash, pinned_ml.canonical_fact_hash()):
                        raise APIError(
                            status_code=409,
                            code="STALE_DRAFT",
                            message_ru="Хэш ML-диагностики в черновике не совпадает с актуальным снимком.",
                            retryable=False,
                        )
                    for ref in draft.references:
                        if ref.index_version != current_index_ver:
                            raise APIError(
                                status_code=409,
                                code="STALE_DRAFT",
                                message_ru="Версия индекса в ссылках черновика устарела; пересоздайте черновик.",
                                retryable=False,
                            )

                policy = assess_diagnosis_policy(
                    pinned_ml,
                    session.engine_model,
                    settings=cfg,
                    capability_port=container.capability_port,
                )
                policy_errors = validate_confirmation_policy(confirm_req, draft, assessment=policy)
                if policy_errors:
                    if any(
                        "inspection_acknowledged" in err or "подтверждение предупреждения" in err.lower()
                        for err in policy_errors
                    ):
                        raise APIError(
                            status_code=409,
                            code="WARNING_ACK_REQUIRED",
                            message_ru=(
                                "Требуется явное подтверждение предупреждения о качестве записи "
                                "или уверенности ML механиком."
                            ),
                            retryable=False,
                        )
                    raise APIError(
                        status_code=422,
                        code="INSUFFICIENT_EVIDENCE",
                        message_ru=policy_errors[0],
                        retryable=False,
                        details={"errors": policy_errors},
                    )

                full_chunks = container.collect_session_evidence_chunks(
                    chat_id=chat_id,
                    context_version=session.context_version,
                    engine_model=session.engine_model,
                    ml=pinned_ml,
                    draft=draft,
                    allow_cold_search=True,
                )
                scoped_chunks, pol_conflicts, _ = _scope_draft_evidence(
                    full_chunks=full_chunks,
                    engine_model=session.engine_model,
                    ml=pinned_ml,
                    capability_port=container.capability_port,
                    draft=draft,
                )
                if draft.human_edited:
                    ver = container.verifier.verify_patched_draft(
                        session.engine_model,
                        draft,
                        draft,
                        scoped_chunks,
                        ml=pinned_ml,
                    )
                else:
                    ver = container.verifier.verify_ticket_draft(
                        session.engine_model,
                        draft,
                        scoped_chunks,
                        ml=pinned_ml,
                    )
                if not ver.passed or ver.conflicts or pol_conflicts or ver.evidence_gap is not None:
                    stale_codes = {"STALE_INDEX_VERSION", "ML_FACT_HASH_MISMATCH", "UNATTESTED_REFERENCE"}
                    if stale_codes.intersection(ver.error_codes):
                        raise APIError(
                            status_code=409,
                            code="STALE_DRAFT",
                            message_ru="Доказательства черновика устарели или не подтверждены текущим индексом.",
                            retryable=False,
                            details={"error_codes": list(ver.error_codes)},
                        )
                    if ver.evidence_gap is not None or ver.conflicts or pol_conflicts:
                        container.emit_support_escalation(
                            correlation_id=correlation_id,
                            route="/api/v1/chats/{chat_id}/ticket-drafts/{draft_id}/confirm",
                            chat_id=chat_id,
                            context_version=session.context_version,
                            vehicle_id=session.vehicle_id,
                            session_id=session.session_id,
                            engine_model=session.engine_model,
                            session_state=session.state.value,
                            anomaly_type=pinned_ml.anomaly_type,
                            evidence_gap=ver.evidence_gap,
                            source_conflicts=[*ver.conflicts, *pol_conflicts],
                            error_codes=ver.error_codes,
                        )
                    raise APIError(
                        status_code=422,
                        code="INSUFFICIENT_EVIDENCE",
                        message_ru="Черновик не прошёл финальную верификацию доказательств перед отправкой.",
                        retryable=False,
                        details={"error_codes": list(ver.error_codes), "warnings": list(ver.warnings)},
                    )

                if not is_transition_allowed(session.state, SessionState.SUBMITTING):
                    raise APIError(
                        status_code=409,
                        code="INVALID_STATE_TRANSITION",
                        message_ru=f"Подтверждение заявки недопустимо в состоянии '{session.state.value}'.",
                        retryable=False,
                    )

                try:
                    wire_payload = draft.to_toir_payload()
                except ValueError as exc:
                    raise APIError(
                        status_code=422,
                        code="INSUFFICIENT_EVIDENCE",
                        message_ru="Черновик не соответствует требованиям формата заявки ТОиР.",
                        retryable=False,
                    ) from exc

                idem_key = (
                    clean_idem_header
                    or f"{chat_id}:{draft.draft_id}:v{draft.draft_version}:{uuid.uuid4().hex[:12]}"
                )
                try:
                    lease = container.state_store.acquire_submission_lock(
                        chat_id,
                        draft,
                        idem_key,
                        correlation_id,
                    )
                except SubmissionConflictError as exc:
                    if exc.code == "DRAFT_NOT_SUBMITTABLE":
                        raise APIError(
                            status_code=422,
                            code="INSUFFICIENT_EVIDENCE",
                            message_ru="Черновик не подлежит отправке в ТОиР.",
                            retryable=False,
                        ) from exc
                    raise APIError(
                        status_code=409,
                        code=exc.code,
                        message_ru=(
                            "Повторная отправка заявки для данной сессии заблокирована."
                            if exc.code != "SUBMISSION_OUTCOME_UNKNOWN"
                            else "Исход предыдущей отправки неизвестен; повторная отправка заблокирована."
                        ),
                        retryable=False,
                        details={
                            "existing_status": exc.existing_status.value if exc.existing_status else None,
                            "existing_submission_id": exc.existing_submission_id,
                        },
                    ) from exc
                except DraftVersionConflictError as exc:
                    raise APIError(
                        status_code=409,
                        code="DRAFT_VERSION_CONFLICT",
                        message_ru="Конфликт версий черновика при блокировке отправки.",
                        retryable=False,
                    ) from exc
                except ContextVersionConflictError as exc:
                    raise APIError(
                        status_code=409,
                        code="CONTEXT_VERSION_CONFLICT",
                        message_ru="Контекст сессии изменился перед отправкой заявки.",
                        retryable=False,
                    ) from exc
                except StaleDraftError as exc:
                    raise APIError(
                        status_code=409,
                        code="STALE_DRAFT",
                        message_ru=(
                            "Черновик устарел или не прошёл проверку целостности перед отправкой; "
                            "сформируйте его заново."
                        ),
                        retryable=False,
                    ) from exc
                except InvalidStateTransitionError as exc:
                    raise APIError(
                        status_code=409,
                        code="INVALID_STATE_TRANSITION",
                        message_ru="Подтверждение заявки недопустимо в текущем состоянии сессии.",
                        retryable=False,
                    ) from exc
                except (SessionNotFoundError, DraftNotFoundError) as exc:
                    raise APIError(
                        status_code=404,
                        code="NOT_FOUND",
                        message_ru="Чат-сессия или черновик не найдены.",
                        retryable=False,
                    ) from exc

                return lease, draft, wire_payload

        lease, locked_draft, wire_payload = await anyio.to_thread.run_sync(_prepare_and_lock)

        # Phase 2: Strictly zero-retry POST /tickets dispatch and fenced SQLite finalization.
        def _dispatch_and_finalize() -> dict[str, Any]:
            t0 = time.monotonic()
            try:
                toir_resp = container.toir_client.create_ticket(wire_payload)
            except TOiRRejectedError as exc:
                lat_ms = max(0, int((time.monotonic() - t0) * 1000))
                err_code = f"TOIR_HTTP_{exc.http_status}"
                try:
                    container.state_store.finalize_submission(
                        lease.submission_id,
                        lease.lease_generation,
                        SubmissionStatus.SUBMIT_FAILED,
                        http_status=exc.http_status,
                        error_code=err_code,
                    )
                except LeaseFencingError:
                    pass
                _record_toir_attempt(
                    state_store=container.state_store,
                    chat_id=chat_id,
                    correlation_id=correlation_id,
                    latency_ms=lat_ms,
                    succeeded=False,
                    error_code=err_code,
                )
                raise APIError(
                    status_code=502,
                    code="TOIR_REJECTED",
                    message_ru=(
                        "Сервис ТОиР отклонил заявку; проверьте данные и при необходимости повторите отправку."
                    ),
                    retryable=True,
                    details={
                        "http_status": exc.http_status,
                        "submission_id": lease.submission_id,
                        "state": SessionState.SUBMIT_FAILED.value,
                    },
                ) from exc
            except TOiRPayloadValidationError as exc:
                lat_ms = max(0, int((time.monotonic() - t0) * 1000))
                try:
                    container.state_store.finalize_submission(
                        lease.submission_id,
                        lease.lease_generation,
                        SubmissionStatus.SUBMIT_FAILED,
                        error_code="TOIR_PAYLOAD_INVALID",
                    )
                except LeaseFencingError:
                    pass
                _record_toir_attempt(
                    state_store=container.state_store,
                    chat_id=chat_id,
                    correlation_id=correlation_id,
                    latency_ms=lat_ms,
                    succeeded=False,
                    error_code="TOIR_PAYLOAD_INVALID",
                )
                raise APIError(
                    status_code=422,
                    code="TOIR_PAYLOAD_INVALID",
                    message_ru="Сформированный пакет заявки не соответствует требованиям ТОиР.",
                    retryable=False,
                    details={"state": SessionState.SUBMIT_FAILED.value},
                ) from exc
            except (TOiRUnknownOutcomeError, Exception) as exc:
                lat_ms = max(0, int((time.monotonic() - t0) * 1000))
                try:
                    container.state_store.finalize_submission(
                        lease.submission_id,
                        lease.lease_generation,
                        SubmissionStatus.SUBMIT_UNKNOWN,
                        error_code="TOIR_OUTCOME_UNKNOWN",
                    )
                except LeaseFencingError:
                    pass
                _record_toir_attempt(
                    state_store=container.state_store,
                    chat_id=chat_id,
                    correlation_id=correlation_id,
                    latency_ms=lat_ms,
                    succeeded=False,
                    error_code="TOIR_OUTCOME_UNKNOWN",
                )
                raise APIError(
                    status_code=504,
                    code="TOIR_OUTCOME_UNKNOWN",
                    message_ru=(
                        "Ответ от ТОиР не получен (статус неизвестен). Повторная отправка заблокирована "
                        "во избежание дубля — проверьте заявку в ТОиР."
                    ),
                    retryable=False,
                    details={
                        "submission_id": lease.submission_id,
                        "state": SessionState.SUBMIT_UNKNOWN.value,
                    },
                ) from exc

            lat_ms = max(0, int((time.monotonic() - t0) * 1000))
            final_sub = container.state_store.finalize_submission(
                lease.submission_id,
                lease.lease_generation,
                SubmissionStatus.SUBMITTED,
                external_ticket_id=toir_resp.ticket_id,
                http_status=201,
            )
            _record_toir_attempt(
                state_store=container.state_store,
                chat_id=chat_id,
                correlation_id=correlation_id,
                latency_ms=lat_ms,
                succeeded=True,
            )
            return {
                "status": SubmissionStatus.SUBMITTED.value,
                "ticket_id": toir_resp.ticket_id,
                "submission_id": final_sub.submission_id,
                "chat_id": chat_id,
                "draft_id": locked_draft.draft_id,
                "draft_version": locked_draft.draft_version,
                "lease_generation": final_sub.lease_generation,
                "state": SessionState.SUBMITTED.value,
                "correlation_id": correlation_id,
            }

        return await anyio.to_thread.run_sync(_dispatch_and_finalize)

    # Mount cited-pages-only manual viewer and optional history router.
    app.include_router(
        create_manual_pages_router(
            state_store=container.state_store,
            retriever=container.retriever,
            capability_port=container.capability_port,
        )
    )
    _try_mount_optional_history_router(app, container)

    return app


__all__ = [
    "CatalogStoreHistoryReader",
    "ChatMessageRequest",
    "CreateDraftRequest",
    "PatchDraftRequest",
    "SelectContextRequest",
    "create_app",
]
