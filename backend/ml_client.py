"""Synchronous HTTP client adapter for the acoustic ML diagnosis service."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from config.settings import Settings
from contracts.models import MLDiagnosis
from contracts.ports import MLClientPort

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_FAULT_CODE_RE = re.compile(r"^F(0[1-9]|1[0-4])$")


class MLClientError(RuntimeError):
    """Base error for acoustic ML client operations."""


class MLNotFoundError(MLClientError):
    """Raised when the ML service returns HTTP 404 for a vehicle/session pair."""

    def __init__(self, vehicle_id: str, session_id: str, detail: str = "") -> None:
        self.vehicle_id = vehicle_id
        self.session_id = session_id
        self.http_status = 404
        self.detail = detail
        msg = f"ML diagnosis not found for ({vehicle_id}, {session_id})"
        if detail:
            msg = f"{msg}: {detail}"
        super().__init__(msg)


class MLContractError(MLClientError):
    """Raised when an ML service response violates the expected data contract."""


class MLServiceUnavailableError(MLClientError):
    """Raised when the ML service is unreachable, times out, or returns 5xx."""


class MLRequestCancelledError(MLClientError):
    """Raised when an ML request is cancelled before dispatch."""


def _validate_base_url(raw_url: str) -> str:
    cleaned = (raw_url or "").strip().rstrip("/")
    if not cleaned or any(ord(ch) < 32 or ch.isspace() for ch in cleaned):
        raise MLContractError(f"Invalid ML API base URL: {raw_url!r}")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise MLContractError(f"ML API base URL must use http or https with a host: {raw_url!r}")
    return cleaned


def _reject_non_finite_json(token: str) -> Any:
    raise MLContractError(f"Non-standard JSON numeric constant is not allowed: {token}")


def _extract_error_detail(response: httpx.Response) -> str:
    text = response.text.strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
        if isinstance(parsed, Mapping) and "detail" in parsed:
            return str(parsed["detail"])
    except ValueError:
        pass
    return text[:300]


class MLClient(MLClientPort):
    """Synchronous ML diagnosis client enforcing strict parsing and no proxy/redirect leakage."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._base_url = _validate_base_url(base_url)
        self._timeout_seconds = float(timeout_seconds)
        timeout = httpx.Timeout(
            connect=min(5.0, self._timeout_seconds),
            read=self._timeout_seconds,
            write=min(5.0, self._timeout_seconds),
            pool=min(5.0, self._timeout_seconds),
        )
        self._client = httpx.Client(
            base_url=self._base_url,
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
            transport=transport,
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> MLClient:
        """Create an MLClient configured from application Settings."""
        return cls(
            base_url=settings.dm_ml_api_url,
            timeout_seconds=settings.dm_http_timeout_seconds,
            transport=transport,
        )

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @property
    def client(self) -> httpx.Client:
        return self._client

    def close(self) -> None:
        """Close the underlying synchronous HTTP client."""
        self._client.close()

    def __enter__(self) -> MLClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def diagnose(
        self,
        vehicle_id: str,
        session_id: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> MLDiagnosis:
        """Fetch and validate an acoustic diagnosis for a (vehicle_id, session_id) pair."""
        if not isinstance(vehicle_id, str) or not vehicle_id.strip():
            raise ValueError("vehicle_id must be a non-blank string")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-blank string")
        if cancel_event is not None and cancel_event.is_set():
            raise MLRequestCancelledError("ML diagnosis request cancelled before dispatch")

        clean_vehicle_id = vehicle_id.strip()
        clean_session_id = session_id.strip()

        try:
            response = self._client.post(
                "/diagnose",
                json={"vehicle_id": clean_vehicle_id, "session_id": clean_session_id},
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise MLServiceUnavailableError(
                f"ML service request failed for ({clean_vehicle_id}, {clean_session_id}): {exc}"
            ) from exc

        status_code = response.status_code
        if status_code == 404:
            raise MLNotFoundError(
                clean_vehicle_id,
                clean_session_id,
                detail=_extract_error_detail(response),
            )
        if 300 <= status_code < 400:
            raise MLContractError(
                f"Unexpected redirect HTTP {status_code} from ML service (redirects are disabled)"
            )
        if 500 <= status_code < 600:
            raise MLServiceUnavailableError(
                f"ML service returned HTTP {status_code}: {_extract_error_detail(response)}"
            )
        if status_code != 200:
            raise MLContractError(
                f"ML service returned unexpected HTTP {status_code}: {_extract_error_detail(response)}"
            )

        raw_text = response.text
        if not raw_text.strip():
            raise MLContractError("ML service returned an empty 200 response body")

        try:
            raw_payload = json.loads(raw_text, parse_constant=_reject_non_finite_json)
        except ValueError as exc:
            raise MLContractError(f"ML service returned invalid JSON: {exc}") from exc

        if not isinstance(raw_payload, Mapping):
            raise MLContractError("ML diagnosis payload must be a JSON object")

        try:
            diagnosis = MLDiagnosis.model_validate(dict(raw_payload))
        except ValidationError as exc:
            raise MLContractError(f"ML diagnosis payload failed schema validation: {exc}") from exc

        self._validate_diagnosis_semantics(
            diagnosis,
            expected_vehicle_id=clean_vehicle_id,
            expected_session_id=clean_session_id,
        )
        return diagnosis

    @staticmethod
    def _validate_diagnosis_semantics(
        diagnosis: MLDiagnosis,
        *,
        expected_vehicle_id: str,
        expected_session_id: str,
    ) -> None:
        if diagnosis.vehicle_id != expected_vehicle_id:
            raise MLContractError(
                f"ML diagnosis vehicle_id mismatch: expected {expected_vehicle_id!r}, "
                f"got {diagnosis.vehicle_id!r}"
            )
        if diagnosis.session_id != expected_session_id:
            raise MLContractError(
                f"ML diagnosis session_id mismatch: expected {expected_session_id!r}, "
                f"got {diagnosis.session_id!r}"
            )
        if diagnosis.anomaly_score is not None and not (0.0 <= diagnosis.anomaly_score <= 1.0):
            raise MLContractError(
                f"ML diagnosis anomaly_score out of [0, 1] range: {diagnosis.anomaly_score!r}"
            )
        if diagnosis.confidence is not None and not (0.0 <= diagnosis.confidence <= 1.0):
            raise MLContractError(
                f"ML diagnosis confidence out of [0, 1] range: {diagnosis.confidence!r}"
            )
        if diagnosis.anomaly_type is not None and not _FAULT_CODE_RE.match(diagnosis.anomaly_type):
            raise MLContractError(
                f"ML diagnosis anomaly_type is outside F01..F14: {diagnosis.anomaly_type!r}"
            )
        if diagnosis.status == "anomaly" and diagnosis.anomaly_type is None:
            raise MLContractError("ML diagnosis with status='anomaly' must include anomaly_type")

    def health_check(self) -> bool:
        """Check whether the ML service responds with HTTP 200 on /health."""
        try:
            response = self._client.get("/health", headers={"Accept": "application/json"})
        except (httpx.TimeoutException, httpx.TransportError):
            return False
        if response.status_code != 200:
            return False
        try:
            payload = json.loads(response.text, parse_constant=_reject_non_finite_json)
        except (ValueError, MLContractError):
            return False
        if not isinstance(payload, Mapping):
            return False
        status = payload.get("status")
        return status is None or str(status).lower() == "ok"
