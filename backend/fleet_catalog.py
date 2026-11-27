"""Fleet vehicle, inspection session, and fault-type catalog loader."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from contracts.models import (
    OFFICIAL_FAULT_TYPES,
    OFFICIAL_MANUALS,
    EngineGroup,
    FaultType,
    SessionSummary,
    VehicleCard,
)
from contracts.ports import FleetCatalogPort

ENGINE_MODEL_TO_GROUP: dict[str, EngineGroup] = {
    engine_model: manual.engine_group
    for manual in OFFICIAL_MANUALS
    for engine_model in manual.engine_models
}

_OFFICIAL_FAULTS_BY_CODE: dict[str, FaultType] = {
    fault.code: fault for fault in OFFICIAL_FAULT_TYPES
}


class FleetCatalogError(ValueError):
    """Raised when fleet vehicle or fault catalog data fails validation."""


def _reject_non_finite_json(token: str) -> Any:
    raise FleetCatalogError(f"Non-standard JSON numeric constant is not allowed: {token}")


def _parse_iso_timestamp_utc(raw_timestamp: str, *, context: str) -> datetime:
    if not isinstance(raw_timestamp, str) or not raw_timestamp.strip():
        raise FleetCatalogError(f"{context}: recorded_at timestamp must be a non-empty string")
    cleaned = raw_timestamp.strip()
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise FleetCatalogError(f"{context}: invalid ISO-8601 timestamp {raw_timestamp!r}") from exc
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _load_json_file(path: Path) -> Any:
    if not path.is_file():
        raise FleetCatalogError(f"Catalog file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite_json)
    except json.JSONDecodeError as exc:
        raise FleetCatalogError(f"Malformed JSON in {path}: {exc}") from exc


class FleetCatalog(FleetCatalogPort):
    """In-memory validated catalog implementing FleetCatalogPort."""

    def __init__(
        self,
        vehicles_path: str | Path,
        fault_types_path: str | Path | None = None,
    ) -> None:
        self._vehicles_path = Path(vehicles_path)
        self._fault_types_path = Path(fault_types_path) if fault_types_path is not None else None

        raw_vehicles = _load_json_file(self._vehicles_path)
        raw_fault_types = (
            _load_json_file(self._fault_types_path)
            if self._fault_types_path is not None
            else None
        )
        self._vehicles, self._sessions_by_vehicle = self._parse_vehicles(raw_vehicles)
        self._fault_types = self._parse_fault_types(raw_fault_types)

    @classmethod
    def from_raw(
        cls,
        raw_vehicles: Any,
        raw_fault_types: Any | None = None,
    ) -> FleetCatalog:
        """Build a validated FleetCatalog directly from parsed JSON objects."""
        instance = cls.__new__(cls)
        instance._vehicles_path = Path("<memory>")
        instance._fault_types_path = None
        instance._vehicles, instance._sessions_by_vehicle = cls._parse_vehicles(raw_vehicles)
        instance._fault_types = cls._parse_fault_types(raw_fault_types)
        return instance

    @staticmethod
    def _parse_vehicles(
        raw_data: Any,
    ) -> tuple[dict[str, VehicleCard], dict[str, list[SessionSummary]]]:
        if isinstance(raw_data, Mapping):
            raw_list = raw_data.get("vehicles")
            if not isinstance(raw_list, list):
                raise FleetCatalogError("Vehicles catalog object must contain a 'vehicles' list")
        elif isinstance(raw_data, list):
            raw_list = raw_data
        else:
            raise FleetCatalogError("Vehicles catalog must be a JSON array or {'vehicles': [...]}")

        vehicles: dict[str, VehicleCard] = {}
        sessions_by_vehicle: dict[str, list[SessionSummary]] = {}
        seen_session_ids: dict[str, str] = {}

        for idx, item in enumerate(raw_list):
            if not isinstance(item, Mapping):
                raise FleetCatalogError(f"Vehicle entry #{idx} must be a JSON object")

            raw_vehicle_id = item.get("vehicle_id")
            if not isinstance(raw_vehicle_id, str) or not raw_vehicle_id.strip():
                raise FleetCatalogError(f"Vehicle entry #{idx} is missing a valid vehicle_id")
            vehicle_id = raw_vehicle_id.strip()
            if vehicle_id in vehicles:
                raise FleetCatalogError(f"Duplicate vehicle_id in catalog: {vehicle_id!r}")

            raw_engine = item.get("engine_model") or item.get("engine") or item.get("engine_designation")
            if not isinstance(raw_engine, str) or not raw_engine.strip():
                raise FleetCatalogError(f"Vehicle {vehicle_id!r} is missing engine_model")
            engine_model = raw_engine.strip()
            expected_group = ENGINE_MODEL_TO_GROUP.get(engine_model)
            if expected_group is None:
                raise FleetCatalogError(
                    f"Vehicle {vehicle_id!r} uses unsupported engine_model: {engine_model!r}"
                )

            raw_group = item.get("engine_group")
            if raw_group is not None and raw_group != expected_group:
                raise FleetCatalogError(
                    f"Vehicle {vehicle_id!r} engine_group {raw_group!r} does not match "
                    f"{engine_model!r} ({expected_group!r})"
                )

            raw_model = item.get("model")
            if raw_model is None:
                model_value: str | None = None
            elif isinstance(raw_model, str):
                stripped_model = raw_model.strip()
                model_value = stripped_model if stripped_model else None
            else:
                raise FleetCatalogError(f"Vehicle {vehicle_id!r} model must be a string or null")

            if "plate" in item:
                raw_plate = item["plate"]
                if raw_plate is None:
                    plate_value: str | None = None
                elif isinstance(raw_plate, str):
                    stripped_plate = raw_plate.strip()
                    plate_value = stripped_plate if stripped_plate else None
                else:
                    raise FleetCatalogError(f"Vehicle {vehicle_id!r} plate must be a string or null")
            else:
                raw_plate_alt = item.get("plate_number")
                if isinstance(raw_plate_alt, str) and raw_plate_alt.strip():
                    plate_value = raw_plate_alt.strip()
                else:
                    plate_value = vehicle_id

            raw_sessions = item.get("sessions", [])
            if not isinstance(raw_sessions, list):
                raise FleetCatalogError(f"Vehicle {vehicle_id!r} sessions must be a list")

            sortable_sessions: list[tuple[datetime, str, SessionSummary]] = []
            for s_idx, raw_session in enumerate(raw_sessions):
                if not isinstance(raw_session, Mapping):
                    raise FleetCatalogError(
                        f"Vehicle {vehicle_id!r} session #{s_idx} must be a JSON object"
                    )
                session_vehicle_id = raw_session.get("vehicle_id")
                if session_vehicle_id is not None and str(session_vehicle_id).strip() != vehicle_id:
                    raise FleetCatalogError(
                        f"Session #{s_idx} vehicle_id {session_vehicle_id!r} does not match "
                        f"parent vehicle {vehicle_id!r}"
                    )

                recorded_at = raw_session.get("recorded_at") or raw_session.get("checked_at")
                parsed_dt = _parse_iso_timestamp_utc(
                    str(recorded_at) if recorded_at is not None else "",
                    context=f"Vehicle {vehicle_id!r} session #{s_idx}",
                )

                try:
                    summary = SessionSummary(
                        session_id=raw_session.get("session_id"),  # type: ignore[arg-type]
                        vehicle_id=vehicle_id,
                        recorded_at=str(recorded_at).strip(),
                        status=raw_session.get("status"),
                        signal_quality=raw_session.get("signal_quality"),
                        anomaly_score=raw_session.get("anomaly_score"),
                        confidence=raw_session.get("confidence"),
                        anomaly_type=raw_session.get("anomaly_type"),
                    )
                except ValidationError as exc:
                    raise FleetCatalogError(
                        f"Invalid session #{s_idx} for vehicle {vehicle_id!r}: {exc}"
                    ) from exc

                previous_owner = seen_session_ids.get(summary.session_id)
                if previous_owner is not None:
                    raise FleetCatalogError(
                        f"Duplicate session_id {summary.session_id!r} across vehicles "
                        f"{previous_owner!r} and {vehicle_id!r}"
                    )
                seen_session_ids[summary.session_id] = vehicle_id
                sortable_sessions.append((parsed_dt, summary.session_id, summary))

            # Order oldest -> newest so UI defaults cleanly to sessions[-1].
            sortable_sessions.sort(key=lambda entry: (entry[0], entry[1]))
            ordered_sessions = [entry[2] for entry in sortable_sessions]

            try:
                card = VehicleCard(
                    vehicle_id=vehicle_id,
                    plate=plate_value,
                    model=model_value,
                    engine_model=engine_model,
                    engine_group=expected_group,
                    session_count=len(ordered_sessions),
                )
            except ValidationError as exc:
                raise FleetCatalogError(f"Invalid vehicle entry {vehicle_id!r}: {exc}") from exc

            vehicles[vehicle_id] = card
            sessions_by_vehicle[vehicle_id] = ordered_sessions

        return vehicles, sessions_by_vehicle

    @staticmethod
    def _parse_fault_types(raw_data: Any | None) -> dict[str, FaultType]:
        if raw_data is None:
            return dict(_OFFICIAL_FAULTS_BY_CODE)

        if isinstance(raw_data, Mapping):
            raw_list = raw_data.get("fault_types")
            if not isinstance(raw_list, list):
                raise FleetCatalogError("Fault types object must contain a 'fault_types' list")
        elif isinstance(raw_data, list):
            raw_list = raw_data
        else:
            raise FleetCatalogError("Fault types catalog must be a JSON array or {'fault_types': [...]}")

        parsed: dict[str, FaultType] = {}
        for idx, item in enumerate(raw_list):
            if not isinstance(item, Mapping):
                raise FleetCatalogError(f"Fault type entry #{idx} must be a JSON object")

            raw_code = item.get("code")
            if not isinstance(raw_code, str) or not raw_code.strip():
                raise FleetCatalogError(f"Fault type entry #{idx} is missing code")
            code = raw_code.strip().upper()
            if code in parsed:
                raise FleetCatalogError(f"Duplicate fault code in catalog: {code!r}")

            official_default = _OFFICIAL_FAULTS_BY_CODE.get(code)
            title = item.get("title")
            description = item.get("description")
            base_urgency = item.get("base_urgency")

            if official_default is not None:
                if description is None or (isinstance(description, str) and not description.strip()):
                    description = official_default.description
                if base_urgency is None or (isinstance(base_urgency, str) and not base_urgency.strip()):
                    base_urgency = official_default.base_urgency

            try:
                fault = FaultType(
                    code=code,
                    title=title,  # type: ignore[arg-type]
                    description=description,  # type: ignore[arg-type]
                    base_urgency=base_urgency,  # type: ignore[arg-type]
                )
            except ValidationError as exc:
                raise FleetCatalogError(f"Invalid fault type {code!r}: {exc}") from exc

            parsed[fault.code] = fault

        return parsed

    def list_vehicles(self) -> list[VehicleCard]:
        """Return all vehicles in catalog order."""
        return list(self._vehicles.values())

    def get_vehicle(self, vehicle_id: str) -> VehicleCard | None:
        """Return a single vehicle card or None if not found."""
        if not isinstance(vehicle_id, str):
            return None
        return self._vehicles.get(vehicle_id.strip())

    def list_sessions(self, vehicle_id: str) -> list[SessionSummary]:
        """Return recorded sessions for a vehicle ordered oldest -> newest."""
        if not isinstance(vehicle_id, str):
            return []
        sessions = self._sessions_by_vehicle.get(vehicle_id.strip())
        return list(sessions) if sessions is not None else []

    def get_fault_type(self, code: str) -> FaultType | None:
        """Return a fault taxonomy entry by code (F01..F14) or None."""
        if not isinstance(code, str) or not code.strip():
            return None
        return self._fault_types.get(code.strip().upper())

    def list_fault_types(self) -> list[FaultType]:
        """Return all fault types ordered by code."""
        return [self._fault_types[code] for code in sorted(self._fault_types)]
