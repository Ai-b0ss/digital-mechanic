"""Synchronous zero-retry HTTP client adapter for TOiR ticket submission."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from config.settings import Settings
from contracts.models import TicketDraft, TOiRTicketResponse
from contracts.ports import TOiRClientPort

_ALLOWED_SCHEMES = frozenset({"http", "https"})

INTERNAL_FORBIDDEN_WIRE_KEYS: frozenset[str] = frozenset(
    {
        "draft_id",
        "draft_version",
        "version_hash",
        "context_version",
        "chat_id",
        "urgency_rationale",
        "operation_evidence",
        "ml_fact_hash",
        "can_submit",
        "requires_ack",
        "inspection_acknowledged",
        "human_edited",
        "evidence_gap",
        "verbatim_quote",
        "document_id",
        "chunk_id",
        "document_sha256",
        "document_version",
        "index_version",
    }
)


class TOiRClientError(RuntimeError):
    """Base error for TOiR HTTP client operations."""


class TOiRPayloadValidationError(TOiRClientError, ValueError):
    """Raised before network dispatch if internal/non-serializable fields appear in payload."""


class TOiRRejectedError(TOiRClientError):
    """Raised when TOiR explicitly rejects a submission with an HTTP 4xx/5xx/3xx response."""

    def __init__(
        self,
        http_status: int,
        detail: str = "",
        *,
        legacy_fields: tuple[str, ...] = (),
    ) -> None:
        self.http_status = int(http_status)
        self.detail = detail
        self.legacy_fields = legacy_fields
        msg = f"TOiR rejected ticket submission with HTTP {self.http_status}"
        if detail:
            msg = f"{msg}: {detail}"
        super().__init__(msg)


class TOiRUnknownOutcomeError(TOiRClientError):
    """Raised when network timeout, connection drop, or malformed 201 leaves outcome uncertain."""


class TOiRRequestCancelledError(TOiRClientError):
    """Raised when submission is cancelled prior to network dispatch."""


def _validate_base_url(raw_url: str) -> str:
    cleaned = (raw_url or "").strip().rstrip("/")
    if not cleaned or any(ord(ch) < 32 or ch.isspace() for ch in cleaned):
        raise TOiRPayloadValidationError(f"Invalid TOiR API base URL: {raw_url!r}")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise TOiRPayloadValidationError(
            f"TOiR API base URL must use http or https with a host: {raw_url!r}"
        )
    return cleaned


def _reject_non_finite_json(token: str) -> Any:
    raise TOiRUnknownOutcomeError(f"Non-standard JSON numeric constant in TOiR response: {token}")


def _assert_no_internal_wire_fields(payload: Mapping[str, Any]) -> None:
    leaked_top = INTERNAL_FORBIDDEN_WIRE_KEYS.intersection(payload.keys())
    if leaked_top:
        raise TOiRPayloadValidationError(
            f"Internal proof/state fields cannot be transmitted to TOiR: {sorted(leaked_top)}"
        )
    refs = payload.get("references")
    if isinstance(refs, list):
        for idx, ref in enumerate(refs):
            if isinstance(ref, Mapping):
                leaked_ref = INTERNAL_FORBIDDEN_WIRE_KEYS.intersection(ref.keys())
                if leaked_ref:
                    raise TOiRPayloadValidationError(
                        f"Internal reference fields in references[{idx}] cannot be transmitted "
                        f"to TOiR: {sorted(leaked_ref)}"
                    )


def _extract_error_info(response: httpx.Response) -> tuple[str, tuple[str, ...]]:
    text = response.text.strip()
    if not text:
        return "", ()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, Mapping):
            detail = str(parsed.get("detail", text[:300]))
            raw_legacy = parsed.get("legacy_fields")
            legacy = (
                tuple(str(item) for item in raw_legacy)
                if isinstance(raw_legacy, list)
                else ()
            )
            return detail, legacy
    except ValueError:
        pass
    return text[:300], ()


class TOiRClient(TOiRClientPort):
    """Synchronous zero-retry client for TOiR ticket creation."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float = 10.0,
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
        effective_transport = transport if transport is not None else httpx.HTTPTransport(retries=0)
        self._client = httpx.Client(
            base_url=self._base_url,
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
            transport=effective_transport,
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> TOiRClient:
        """Create a TOiRClient configured from application Settings."""
        return cls(
            base_url=settings.dm_toir_api_url,
            timeout_seconds=settings.dm_toir_timeout_seconds,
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

    def __enter__(self) -> TOiRClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def submit_draft(
        self,
        draft: TicketDraft,
        *,
        cancel_event: threading.Event | None = None,
    ) -> TOiRTicketResponse:
        """Serialize a validated TicketDraft to the 8-field wire schema and submit it once."""
        payload = draft.to_toir_payload()
        return self.create_ticket(payload, cancel_event=cancel_event)

    def create_ticket(
        self,
        payload: dict[str, Any],
        *,
        cancel_event: threading.Event | None = None,
    ) -> TOiRTicketResponse:
        """POST a ticket payload to /tickets with strictly zero retries."""
        if not isinstance(payload, Mapping):
            raise TOiRPayloadValidationError("TOiR ticket payload must be a JSON object")
        _assert_no_internal_wire_fields(payload)

        try:
            body_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise TOiRPayloadValidationError(f"TOiR ticket payload is not valid JSON: {exc}") from exc

        if cancel_event is not None and cancel_event.is_set():
            raise TOiRRequestCancelledError("TOiR ticket submission cancelled before network dispatch")

        try:
            response = self._client.post(
                "/tickets",
                content=body_bytes,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise TOiRUnknownOutcomeError(
                f"TOiR ticket submission outcome is unknown due to transport/timeout failure: {exc}"
            ) from exc

        status_code = response.status_code
        if status_code == 201:
            raw_text = response.text
            if not raw_text.strip():
                raise TOiRUnknownOutcomeError("TOiR returned HTTP 201 with an empty response body")
            try:
                raw_body = json.loads(raw_text, parse_constant=_reject_non_finite_json)
            except ValueError as exc:
                raise TOiRUnknownOutcomeError(
                    f"TOiR returned HTTP 201 with malformed JSON: {exc}"
                ) from exc
            if not isinstance(raw_body, Mapping):
                raise TOiRUnknownOutcomeError("TOiR returned HTTP 201 with a non-object JSON body")
            try:
                return TOiRTicketResponse.model_validate(dict(raw_body))
            except ValidationError as exc:
                raise TOiRUnknownOutcomeError(
                    f"TOiR returned HTTP 201 with invalid response schema: {exc}"
                ) from exc

        if 400 <= status_code < 600:
            detail, legacy = _extract_error_info(response)
            raise TOiRRejectedError(status_code, detail, legacy_fields=legacy)

        if 300 <= status_code < 400:
            raise TOiRRejectedError(
                status_code,
                "Unexpected redirect response from TOiR (redirects are disabled)",
            )

        raise TOiRUnknownOutcomeError(
            f"TOiR returned unexpected HTTP {status_code}: {response.text[:300]}"
        )

    def health_check(self) -> bool:
        """Check whether the TOiR service responds with HTTP 200 on /health."""
        try:
            response = self._client.get("/health", headers={"Accept": "application/json"})
        except (httpx.TimeoutException, httpx.TransportError):
            return False
        if response.status_code != 200:
            return False
        try:
            payload = json.loads(response.text, parse_constant=_reject_non_finite_json)
        except (ValueError, TOiRUnknownOutcomeError):
            return False
        if not isinstance(payload, Mapping):
            return False
        status = payload.get("status")
        return status is None or str(status).lower() == "ok"
