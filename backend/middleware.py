"""HTTP correlation, security headers, rate limiting, token authentication, and structured logging."""

from __future__ import annotations

import base64
import hmac
import json
import logging
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from typing import Any

import anyio
from fastapi import FastAPI, Header, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware

from contracts.models import ApiErrorEnvelope
from contracts.ports import StateStorePort
from economics.redaction import TelemetrySanitizer

CORRELATION_HEADER = "X-Correlation-ID"
CHAT_TOKEN_HEADER = "X-Chat-Token"
ACCESS_TOKEN_HEADER = "X-Access-Token"

STRICT_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "object-src 'none'; "
    "frame-ancestors 'none'"
)
ROBOTS_NOINDEX_HEADER = "noindex, nofollow"

_CORRELATION_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._\-]+")
_FORBIDDEN_LOG_KEYS: frozenset[str] = frozenset(
    {
        "text",
        "excerpt",
        "verbatim_quote",
        "content",
        "draft_json",
        "sections_json",
        "chat_token",
        "x-chat-token",
        "x-access-token",
        "access_token",
        "authorization",
        "api_key",
        "token_secret",
        "raw_token",
        "password",
        "basic_auth_password",
        "claim_a",
        "claim_b",
        "recommendation_text",
    }
)

http_logger = logging.getLogger("digital_mechanic.http")


class APIError(Exception):
    """Structured HTTP domain error serialized as ApiErrorEnvelope."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message_ru: str,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message_ru)
        self.status_code = int(status_code)
        self.code = code
        self.message_ru = message_ru
        self.retryable = bool(retryable)
        self.details = dict(details or {})
        self.extra_headers = dict(extra_headers or {})


def sanitize_correlation_id(raw_value: str | None) -> str:
    """Return a sanitized correlation ID or a newly generated UUIDv4 hex string."""
    if isinstance(raw_value, str):
        cleaned = _CORRELATION_SANITIZE_RE.sub("", raw_value.strip())[:64]
        if cleaned:
            return cleaned
    return uuid.uuid4().hex


def get_correlation_id(request: Request) -> str:
    """Retrieve or lazily initialize the correlation ID attached to request.state."""
    existing = getattr(request.state, "correlation_id", None)
    if isinstance(existing, str) and existing:
        return existing
    resolved = sanitize_correlation_id(request.headers.get(CORRELATION_HEADER))
    request.state.correlation_id = resolved
    return resolved


def apply_security_headers(
    response: Response,
    *,
    correlation_id: str,
    request_path: str = "",
) -> Response:
    """Attach correlation, anti-scraping, CSP, and content-type hardening headers."""
    response.headers[CORRELATION_HEADER] = correlation_id
    response.headers["Content-Security-Policy"] = STRICT_CSP_HEADER
    response.headers["X-Robots-Tag"] = ROBOTS_NOINDEX_HEADER
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request_path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


def build_error_response(
    *,
    status_code: int,
    code: str,
    message_ru: str,
    correlation_id: str,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
    request_path: str = "",
    extra_headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """Build a canonical ApiErrorEnvelope JSONResponse with security and correlation headers."""
    envelope = ApiErrorEnvelope(
        code=code,
        message_ru=message_ru,
        retryable=retryable,
        details=details or {},
        correlation_id=correlation_id,
    )
    response = JSONResponse(
        status_code=status_code,
        content=envelope.model_dump(mode="json"),
        headers=dict(extra_headers or {}),
    )
    apply_security_headers(response, correlation_id=correlation_id, request_path=request_path)
    return response


def sanitize_log_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Strip sensitive tokens and manual text keys before emitting a structured JSON log record."""
    clean: dict[str, Any] = {}
    for key, value in payload.items():
        if key.lower() in _FORBIDDEN_LOG_KEYS:
            continue
        if isinstance(value, Mapping):
            clean[key] = sanitize_log_payload(value)
        elif isinstance(value, list):
            clean[key] = [
                sanitize_log_payload(item)
                if isinstance(item, Mapping)
                else (
                    TelemetrySanitizer.redact_text(item)
                    if isinstance(item, str)
                    else item
                )
                for item in value[:32]
            ]
        elif isinstance(value, str):
            clean[key] = TelemetrySanitizer.redact_text(value)
        elif isinstance(value, (int, float, bool)) or value is None:
            clean[key] = value
        else:
            clean[key] = TelemetrySanitizer.redact_text(str(value))[:120]
    return clean


def emit_http_log(payload: Mapping[str, Any], *, level: int = logging.INFO) -> None:
    """Write a single-line JSON structured access log containing zero manual excerpts or tokens."""
    safe_record = sanitize_log_payload(
        {
            "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            **payload,
        }
    )
    http_logger.log(level, json.dumps(safe_record, ensure_ascii=False, separators=(",", ":")))


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding-window HTTP rate limiter."""

    def __init__(self, *, max_requests: int, window_seconds: float = 60.0) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if window_seconds <= 0.0:
            raise ValueError("window_seconds must be > 0")
        self._max_requests = int(max_requests)
        self._window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}
        self._ops = 0

    def allow(self, client_key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for the given client key."""
        now = time.monotonic()
        cutoff = now - self._window_seconds
        with self._lock:
            self._ops += 1
            if self._ops % 256 == 0:
                stale_keys = [
                    key
                    for key, stamps in self._buckets.items()
                    if not stamps or stamps[-1] <= cutoff
                ]
                for key in stale_keys:
                    self._buckets.pop(key, None)

            bucket = self._buckets.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                retry_after = max(1, int(self._window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


class SecurityAndObservabilityMiddleware(BaseHTTPMiddleware):
    """Attach correlation IDs, enforce optional access auth & per-IP rate limiting, harden headers, emit JSON logs."""

    def __init__(
        self,
        app: Any,
        *,
        rate_limit_per_min: int = 60,
        rate_limit_exempt_paths: frozenset[str] = frozenset({"/api/v1/health"}),
        access_basic_user: str = "",
        access_basic_password: str = "",
        access_token: str = "",
        access_auth_exempt_paths: frozenset[str] = frozenset({"/api/v1/health", "/robots.txt"}),
    ) -> None:
        super().__init__(app)
        self._limiter = SlidingWindowRateLimiter(max_requests=rate_limit_per_min, window_seconds=60.0)
        self._exempt_paths = rate_limit_exempt_paths
        self._access_basic_user = (access_basic_user or "").strip()
        self._access_basic_password = access_basic_password or ""
        self._access_token = (access_token or "").strip()
        self._access_auth_exempt_paths = access_auth_exempt_paths
        self._basic_enabled = bool(self._access_basic_user and self._access_basic_password)
        self._token_enabled = bool(self._access_token)

    def _is_access_authorized(self, request: Request) -> bool:
        if not self._basic_enabled and not self._token_enabled:
            return True
        if request.url.path in self._access_auth_exempt_paths:
            return True

        auth_header = request.headers.get("Authorization", "")
        if self._token_enabled:
            x_token = request.headers.get(ACCESS_TOKEN_HEADER, "").strip()
            if x_token and hmac.compare_digest(x_token, self._access_token):
                return True
            if auth_header.lower().startswith("bearer "):
                bearer = auth_header[7:].strip()
                if bearer and hmac.compare_digest(bearer, self._access_token):
                    return True

        if self._basic_enabled and auth_header.lower().startswith("basic "):
            encoded = auth_header[6:].strip()
            try:
                decoded = base64.b64decode(encoded.encode("ascii"), validate=True).decode("utf-8")
            except Exception:
                return False
            if ":" in decoded:
                user, pwd = decoded.split(":", 1)
                if hmac.compare_digest(user, self._access_basic_user) and hmac.compare_digest(
                    pwd, self._access_basic_password
                ):
                    return True

        return False

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        started = time.monotonic()
        correlation_id = sanitize_correlation_id(request.headers.get(CORRELATION_HEADER))
        request.state.correlation_id = correlation_id
        request.state.authenticated_chat_id = None
        request.state.error_code = None

        path = request.url.path
        client_ip = request.client.host if request.client is not None else "unknown"

        response: Response
        if not self._is_access_authorized(request):
            request.state.error_code = "ACCESS_AUTH_REQUIRED"
            auth_headers: dict[str, str] = {}
            if self._basic_enabled:
                auth_headers["WWW-Authenticate"] = 'Basic realm="Digital Mechanic", charset="UTF-8"'
            response = build_error_response(
                status_code=401,
                code="ACCESS_AUTH_REQUIRED",
                message_ru="Требуется аутентификация для доступа к стенду.",
                correlation_id=correlation_id,
                retryable=False,
                request_path=path,
                extra_headers=auth_headers,
            )
            self._log_request(request, response.status_code, started, client_ip)
            return response

        if path not in self._exempt_paths:
            allowed, retry_after = self._limiter.allow(client_ip)
            if not allowed:
                request.state.error_code = "RATE_LIMITED"
                response = build_error_response(
                    status_code=429,
                    code="RATE_LIMITED",
                    message_ru="Превышен лимит частоты запросов. Повторите попытку позже.",
                    correlation_id=correlation_id,
                    retryable=True,
                    details={"retry_after_seconds": retry_after},
                    request_path=path,
                    extra_headers={"Retry-After": str(retry_after)},
                )
                self._log_request(request, response.status_code, started, client_ip)
                return response

        try:
            response = await call_next(request)
        except Exception as exc:
            request.state.error_code = "INTERNAL_ERROR"
            response = build_error_response(
                status_code=500,
                code="INTERNAL_ERROR",
                message_ru="Внутренняя ошибка сервиса при обработке запроса.",
                correlation_id=correlation_id,
                retryable=False,
                details={"error_type": type(exc).__name__},
                request_path=path,
            )
            self._log_request(request, response.status_code, started, client_ip, level=logging.ERROR)
            return response

        apply_security_headers(response, correlation_id=correlation_id, request_path=path)
        self._log_request(request, response.status_code, started, client_ip)
        return response

    @staticmethod
    def _log_request(
        request: Request,
        status_code: int,
        started: float,
        client_ip: str,
        *,
        level: int = logging.INFO,
    ) -> None:
        latency_ms = max(0, int((time.monotonic() - started) * 1000))
        emit_http_log(
            {
                "event": "http_request",
                "correlation_id": get_correlation_id(request),
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "latency_ms": latency_ms,
                "client_ip": client_ip,
                "chat_id": getattr(request.state, "authenticated_chat_id", None),
                "error_code": getattr(request.state, "error_code", None),
            },
            level=level,
        )


async def authenticate_chat_token_header(
    request: Request,
    state_store: StateStorePort,
    raw_token: str | None,
) -> str:
    """Authenticate X-Chat-Token via StateStorePort.authenticate_token or raise 401 UNAUTHORIZED."""
    if not isinstance(raw_token, str) or not raw_token.strip():
        request.state.error_code = "UNAUTHORIZED"
        raise APIError(
            status_code=401,
            code="UNAUTHORIZED",
            message_ru="Требуется действительный заголовок X-Chat-Token.",
            retryable=False,
        )
    authenticated_chat_id = await anyio.to_thread.run_sync(
        state_store.authenticate_token,
        raw_token.strip(),
    )
    if authenticated_chat_id is None:
        request.state.error_code = "UNAUTHORIZED"
        raise APIError(
            status_code=401,
            code="UNAUTHORIZED",
            message_ru="Недействительный токен доступа X-Chat-Token.",
            retryable=False,
        )
    request.state.authenticated_chat_id = authenticated_chat_id
    return authenticated_chat_id


async def authorize_chat_access(
    request: Request,
    chat_id: str,
    state_store: StateStorePort,
    raw_token: str | None,
) -> str:
    """Authenticate X-Chat-Token and enforce strict chat_id ownership (401 vs 403)."""
    authenticated_chat_id = await authenticate_chat_token_header(request, state_store, raw_token)
    if authenticated_chat_id != chat_id:
        request.state.error_code = "FORBIDDEN"
        raise APIError(
            status_code=403,
            code="FORBIDDEN",
            message_ru="Токен доступа не принадлежит указанной чат-сессии.",
            retryable=False,
        )
    return authenticated_chat_id


def make_token_auth_dependency(
    state_store: StateStorePort,
) -> Callable[..., Awaitable[str]]:
    """Build a reusable FastAPI dependency returning the authenticated chat_id."""

    async def _dependency(
        request: Request,
        x_chat_token: str | None = Header(default=None, alias=CHAT_TOKEN_HEADER),
    ) -> str:
        return await authenticate_chat_token_header(request, state_store, x_chat_token)

    return _dependency


def make_chat_owner_dependency(
    state_store: StateStorePort,
) -> Callable[..., Awaitable[str]]:
    """Build a FastAPI dependency verifying X-Chat-Token owns the path chat_id."""

    async def _dependency(
        chat_id: str,
        request: Request,
        x_chat_token: str | None = Header(default=None, alias=CHAT_TOKEN_HEADER),
    ) -> str:
        return await authorize_chat_access(request, chat_id, state_store, x_chat_token)

    return _dependency


def _sanitize_validation_errors(errors: list[Any]) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for err in errors[:10]:
        if isinstance(err, Mapping):
            loc = [str(part) for part in err.get("loc", ())]
            sanitized.append(
                {
                    "loc": loc,
                    "type": str(err.get("type", "validation_error")),
                    "msg": str(err.get("msg", "Invalid value"))[:200],
                }
            )
    return sanitized


def _http_status_to_code(status_code: int) -> str:
    mapping = {
        400: "BAD_REQUEST",
        401: "UNAUTHORIZED",
        403: "FORBIDDEN",
        404: "NOT_FOUND",
        405: "METHOD_NOT_ALLOWED",
        409: "CONFLICT",
        422: "VALIDATION_ERROR",
        429: "RATE_LIMITED",
        502: "UPSTREAM_ERROR",
        503: "SERVICE_UNAVAILABLE",
        504: "GATEWAY_TIMEOUT",
    }
    return mapping.get(status_code, f"HTTP_{status_code}")


def register_exception_handlers(app: FastAPI) -> None:
    """Register unified ApiErrorEnvelope exception handlers across the FastAPI application."""

    @app.exception_handler(APIError)
    async def _handle_api_error(request: Request, exc: APIError) -> JSONResponse:
        correlation_id = get_correlation_id(request)
        request.state.error_code = exc.code
        return build_error_response(
            status_code=exc.status_code,
            code=exc.code,
            message_ru=exc.message_ru,
            correlation_id=correlation_id,
            retryable=exc.retryable,
            details=exc.details,
            request_path=request.url.path,
            extra_headers=exc.extra_headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        correlation_id = get_correlation_id(request)
        request.state.error_code = "VALIDATION_ERROR"
        return build_error_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message_ru="Некорректные параметры или формат запроса.",
            correlation_id=correlation_id,
            retryable=False,
            details={"errors": _sanitize_validation_errors(list(exc.errors()))},
            request_path=request.url.path,
        )

    @app.exception_handler(ValidationError)
    async def _handle_pydantic_validation_error(
        request: Request,
        exc: ValidationError,
    ) -> JSONResponse:
        correlation_id = get_correlation_id(request)
        request.state.error_code = "VALIDATION_ERROR"
        return build_error_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message_ru="Данные не соответствуют схеме контракта.",
            correlation_id=correlation_id,
            retryable=False,
            details={"errors": _sanitize_validation_errors(list(exc.errors()))},
            request_path=request.url.path,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        correlation_id = get_correlation_id(request)
        code = _http_status_to_code(exc.status_code)
        request.state.error_code = code
        default_messages = {
            400: "Некорректный HTTP-запрос.",
            401: "Требуется авторизация.",
            403: "Доступ к ресурсу запрещён.",
            404: "Запрошенный ресурс не найден.",
            405: "HTTP-метод не поддерживается для данного маршрута.",
            409: "Конфликт состояния ресурса.",
            413: "Размер запроса превышает допустимый предел.",
            415: "Неподдерживаемый тип содержимого запроса.",
            422: "Некорректные параметры запроса.",
            429: "Превышен лимит частоты запросов.",
            502: "Ошибка внешнего сервиса.",
            503: "Сервис временно недоступен.",
            504: "Превышено время ожидания внешнего сервиса.",
        }
        detail_text = exc.detail.strip() if isinstance(exc.detail, str) else ""
        has_cyrillic = bool(re.search(r"[А-Яа-яЁё]", detail_text))
        message_ru = (
            detail_text
            if has_cyrillic
            else default_messages.get(exc.status_code, "Ошибка HTTP-запроса.")
        )
        return build_error_response(
            status_code=exc.status_code,
            code=code,
            message_ru=message_ru,
            correlation_id=correlation_id,
            retryable=exc.status_code in {429, 502, 503, 504},
            request_path=request.url.path,
        )
