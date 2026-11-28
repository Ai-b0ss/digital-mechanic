"""Authenticated HTTP router for B2 vehicle check history/trend and B3 Chief Mechanic fleet summary."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any, Literal

import anyio
from fastapi import APIRouter, Depends, Query, Request
from fastapi import Path as PathParam
from pydantic import BaseModel, ConfigDict, Field

from backend.middleware import APIError, get_correlation_id, make_token_auth_dependency
from contracts.models import DiagnosisStatus, EngineGroup, SignalQuality, UrgencyLevel
from contracts.ports import FleetCatalogPort, HistoryReaderPort, StateStorePort

TriageBucket = Literal["normal", "attention", "quarantine"]
TrendDirection = Literal["increasing", "decreasing", "stable", "insufficient_data"]


class HistoryVehicleSummary(BaseModel):
    """Vehicle metadata included in vehicle history responses (handles nullable model safely)."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    plate: str | None = None
    model: str | None = None
    display_model: str
    engine_model: str
    engine_group: EngineGroup
    session_count: int = Field(..., ge=0)


class HistoryScorePoint(BaseModel):
    """Single chronological check point for B2 charting (null score preserved on recording failure)."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    recorded_at: str
    status: DiagnosisStatus | None = None
    signal_quality: SignalQuality | None = None
    anomaly_score: float | None = None
    confidence: float | None = None
    anomaly_type: str | None = None
    anomaly_title: str | None = None
    is_gap: bool
    requires_repeat_recording: bool
    has_submitted_ticket: bool = False
    ticket_ids: list[str] = Field(default_factory=list)


class HistoryTrendSummary(BaseModel):
    """Explicit non-predictive trend explanation across valid chronological checks."""

    model_config = ConfigDict(extra="forbid")

    direction: TrendDirection
    direction_label_ru: str
    delta: float | None = None
    latest_step_delta: float | None = None
    valid_points_count: int = Field(..., ge=0)
    gap_points_count: int = Field(..., ge=0)
    first_valid_score: float | None = None
    last_valid_score: float | None = None
    min_score: float | None = None
    max_score: float | None = None
    latest_check_failed: bool
    has_anomaly_in_window: bool
    consecutive_anomalies: int = Field(..., ge=0)
    explanation_ru: str
    no_failure_prediction_note: str
    forecast_included: Literal[False] = False


class VehicleTriageSummary(BaseModel):
    """Policy-aligned triage status and rationale for a vehicle."""

    model_config = ConfigDict(extra="forbid")

    triage_status: TriageBucket
    triage_label_ru: str
    triage_reason_code: str
    triage_reason_ru: str
    urgency: UrgencyLevel | None = None
    base_urgency: UrgencyLevel | None = None
    priority_score: int = Field(..., ge=0, le=100)
    requires_repeat_recording: bool
    requires_ack_warning: bool


class HistorySubmittedTicket(BaseModel):
    """Submitted TOiR ticket linked to the vehicle history."""

    model_config = ConfigDict(extra="forbid")

    submission_id: str
    external_ticket_id: str | None = None
    session_id: str | None = None
    draft_id: str
    status: str
    anomaly_type: str | None = None
    urgency: UrgencyLevel | None = None
    conclusion: str | None = None
    created_at: str


class VehicleHistoryResponse(BaseModel):
    """Authenticated B2 vehicle history payload with chronological points, trend, and tickets."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    found: Literal[True] = True
    vehicle: HistoryVehicleSummary
    sessions: list[dict[str, Any]]
    anomaly_score_series: list[HistoryScorePoint]
    trend: HistoryTrendSummary
    triage: VehicleTriageSummary
    submitted_tickets: list[HistorySubmittedTicket]
    trend_direction: str | None = None
    comparison_notes: list[str] = Field(default_factory=list)
    total_sessions: int = Field(..., ge=0)
    total_submitted_tickets: int = Field(..., ge=0)
    correlation_id: str


class FleetTriageCounts(BaseModel):
    """Fleet-wide counts across the three Chief Mechanic buckets."""

    model_config = ConfigDict(extra="forbid")

    normal: int = Field(..., ge=0)
    attention: int = Field(..., ge=0)
    quarantine: int = Field(..., ge=0)


class FleetAttentionBreakdown(BaseModel):
    """Breakdown of the attention bucket distinguishing anomalies from repeat recordings and missing data."""

    model_config = ConfigDict(extra="forbid")

    anomaly: int = Field(..., ge=0)
    repeat_recording: int = Field(..., ge=0)
    missing_data: int = Field(..., ge=0)


class FleetTriagePolicy(BaseModel):
    """Transparent documentation of B3 triage rules returned alongside fleet summaries."""

    model_config = ConfigDict(extra="forbid")

    rule_version: str
    score_escalation_threshold: float
    high_base_faults: list[str]
    bad_recording_is_quarantine: Literal[False] = False
    quarantine_rule_ru: str
    attention_rule_ru: str
    normal_rule_ru: str
    dispatch_permission_note_ru: str


class FleetVehicleItem(BaseModel):
    """Prioritized vehicle row for the Chief Mechanic dashboard."""

    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    plate: str | None = None
    model: str | None = None
    display_model: str
    engine_model: str
    engine_group: EngineGroup
    session_count: int = Field(..., ge=0)
    triage_status: TriageBucket
    triage_label_ru: str
    triage_reason_code: str
    triage_reason_ru: str
    urgency: UrgencyLevel | None = None
    base_urgency: UrgencyLevel | None = None
    priority_score: int = Field(..., ge=0, le=100)
    priority_rank: int = Field(..., ge=1)
    requires_repeat_recording: bool
    requires_ack_warning: bool
    latest_session_id: str | None = None
    latest_recorded_at: str | None = None
    latest_status: DiagnosisStatus | None = None
    latest_signal_quality: SignalQuality | None = None
    latest_anomaly_type: str | None = None
    latest_anomaly_title: str | None = None
    latest_anomaly_score: float | None = None
    latest_confidence: float | None = None
    trend_direction: TrendDirection
    trend_delta: float | None = None
    submitted_tickets_count: int = Field(..., ge=0)
    latest_ticket_id: str | None = None


class FleetSummaryResponse(BaseModel):
    """Authenticated B3 Chief Mechanic fleet overview payload."""

    model_config = ConfigDict(extra="forbid")

    total_vehicles: int = Field(..., ge=0)
    filtered_total: int = Field(..., ge=0)
    counts: FleetTriageCounts
    attention_breakdown: FleetAttentionBreakdown
    engine_groups: dict[str, int]
    latest_status_counts: dict[str, int]
    triage_policy: FleetTriagePolicy
    vehicles: list[FleetVehicleItem]
    correlation_id: str


def _ensure_rich_reader(
    *,
    catalog: FleetCatalogPort,
    state_store: StateStorePort,
    history_reader: HistoryReaderPort | None,
) -> HistoryReaderPort:
    if history_reader is not None:
        return history_reader
    from backend.api import CatalogStoreHistoryReader

    return CatalogStoreHistoryReader(catalog, state_store)


def create_history_router(
    *,
    catalog: FleetCatalogPort,
    state_store: StateStorePort,
    history_reader: HistoryReaderPort | None = None,
    auth_dependency: Callable[..., Any] | None = None,
) -> APIRouter:
    """Create the authenticated B2/B3 history and Chief Mechanic fleet router.

    Auto-discovered and mounted by ``backend.api._try_mount_optional_history_router``.
    All routes enforce ``X-Chat-Token`` authentication via ``auth_dependency``.
    """
    router = APIRouter(tags=["history", "fleet"])
    require_token = auth_dependency or make_token_auth_dependency(state_store)
    reader = _ensure_rich_reader(
        catalog=catalog,
        state_store=state_store,
        history_reader=history_reader,
    )

    def _fallback_reader() -> HistoryReaderPort:
        from backend.api import CatalogStoreHistoryReader

        return CatalogStoreHistoryReader(catalog, state_store)

    @router.get(
        "/api/v1/vehicles/{vehicle_id}/history",
        response_model=VehicleHistoryResponse,
        dependencies=[Depends(require_token)],
    )
    async def get_vehicle_history(
        request: Request,
        vehicle_id: Annotated[str, PathParam(min_length=1, max_length=128)],
        limit: Annotated[int, Query(ge=1, le=20)] = 5,
    ) -> VehicleHistoryResponse:
        cleaned_id = vehicle_id.strip()
        if not cleaned_id or ".." in cleaned_id or "/" in cleaned_id or "\\" in cleaned_id:
            raise APIError(
                status_code=404,
                code="NOT_FOUND",
                message_ru=f"Транспортное средство '{vehicle_id}' не найдено в каталоге.",
                retryable=False,
            )

        def _load() -> dict[str, Any]:
            data = reader.get_vehicle_history(cleaned_id, limit=limit)
            if not isinstance(data, dict) or not data.get("found"):
                return {"found": False}
            if "trend" not in data or "triage" not in data or data.get("triage") is None:
                return _fallback_reader().get_vehicle_history(cleaned_id, limit=limit)
            return data

        payload = await anyio.to_thread.run_sync(_load)
        if not payload.get("found") or payload.get("vehicle") is None:
            raise APIError(
                status_code=404,
                code="NOT_FOUND",
                message_ru=f"Транспортное средство '{cleaned_id}' не найдено в каталоге.",
                retryable=False,
            )

        return VehicleHistoryResponse.model_validate(
            {
                **payload,
                "correlation_id": get_correlation_id(request),
            }
        )

    @router.get(
        "/api/v1/fleet/summary",
        response_model=FleetSummaryResponse,
        dependencies=[Depends(require_token)],
    )
    async def get_fleet_summary(
        request: Request,
        status: Annotated[TriageBucket | None, Query()] = None,
        engine_group: Annotated[EngineGroup | None, Query()] = None,
        q: Annotated[str | None, Query(max_length=120)] = None,
    ) -> FleetSummaryResponse:
        def _load() -> dict[str, Any]:
            try:
                data = reader.get_fleet_summary(  # type: ignore[call-arg]
                    status=status,
                    engine_group=engine_group,
                    query=q,
                )
            except TypeError:
                data = _fallback_reader().get_fleet_summary(  # type: ignore[call-arg]
                    status=status,
                    engine_group=engine_group,
                    query=q,
                )
            if not isinstance(data, dict) or "counts" not in data or "vehicles" not in data:
                data = _fallback_reader().get_fleet_summary(  # type: ignore[call-arg]
                    status=status,
                    engine_group=engine_group,
                    query=q,
                )
            return data

        payload = await anyio.to_thread.run_sync(_load)
        return FleetSummaryResponse.model_validate(
            {
                **payload,
                "correlation_id": get_correlation_id(request),
            }
        )

    return router


__all__ = [
    "FleetAttentionBreakdown",
    "FleetSummaryResponse",
    "FleetTriageCounts",
    "FleetTriagePolicy",
    "FleetVehicleItem",
    "HistoryScorePoint",
    "HistorySubmittedTicket",
    "HistoryTrendSummary",
    "HistoryVehicleSummary",
    "TrendDirection",
    "TriageBucket",
    "VehicleHistoryResponse",
    "VehicleTriageSummary",
    "create_history_router",
]
