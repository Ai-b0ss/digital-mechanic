"""HTTP correlation, security headers, rate limiting, token authentication, and structured logging."""

from __future__ import annotations

import base64
import hmac
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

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
CHAT_ID_HEADER = "X-Chat-ID"
ACCESS_TOKEN_HEADER = "X-Access-Token"
OPERATOR_COOKIE_NAME = "dm_session"
OPERATOR_SECURE_COOKIE_NAME = "__Host-dm_session"
OPERATOR_COOKIE_TTL_SECONDS = 30 * 86400
_STATE_CHANGING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})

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
        "cookie",
        "set-cookie",
        "dm_session",
        "__host-dm_session",
        "cookie_hash",
        "operator_cookie",
        "session_cookie",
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
        headers={"Content-Type": "application/json; charset=utf-8", **dict(extra_headers or {})},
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
        self._asset_limiter = SlidingWindowRateLimiter(
            max_requests=max(600, rate_limit_per_min * 10),
            window_seconds=60.0,
        )
        self._poll_limiter = SlidingWindowRateLimiter(
            max_requests=max(240, rate_limit_per_min * 4),
            window_seconds=60.0,
        )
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
        request.state.authenticated_user_id = None
        request.state.operator_session_id = None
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
            method = request.method.upper()
            is_read = method in {"GET", "HEAD"}
            is_asset = is_read and (path in {"/", "/favicon.ico", "/robots.txt"} or path.startswith("/static/"))
            # A single page load can request dozens of assets. Keep that traffic
            # in a separate bounded bucket, and isolate API reads from writes.
            if is_asset:
                allowed, retry_after = self._asset_limiter.allow(client_ip)
            elif is_read and "/turn-jobs/" in path and path.startswith("/api/v1/chats/"):
                allowed, retry_after = self._poll_limiter.allow(client_ip)
            else:
                allowed, retry_after = self._limiter.allow(client_ip + (":read" if is_read else ":write"))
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


def _configured_public_origin(request: Request) -> bool:
    """Only accept the exact deployment-owned HTTPS origin, never arbitrary proxy headers."""
    public = os.environ.get("DM_PUBLIC_HTTPS_ORIGIN", "").strip()
    origin = request.headers.get("origin", "").strip()
    if not public or origin != public:
        return False
    parsed = urlparse(public)
    return bool(parsed.scheme == "https" and parsed.hostname and not parsed.username
                and not parsed.password and not parsed.path and not parsed.params
                and not parsed.query and not parsed.fragment)


def is_https_request(request: Request) -> bool:
    """Return True when the incoming request arrived over HTTPS directly or via reverse proxy."""
    if request.url.scheme.lower() == "https" or _configured_public_origin(request):
        return True
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    first_proto = forwarded_proto.split(",")[0].strip().lower()
    return first_proto == "https"


def operator_cookie_name_for_request(request: Request) -> str:
    """Use __Host-dm_session over HTTPS and dm_session over local HTTP loopback."""
    return OPERATOR_SECURE_COOKIE_NAME if is_https_request(request) else OPERATOR_COOKIE_NAME


def extract_operator_cookie(request: Request) -> str | None:
    """Extract the HttpOnly operator session cookie without exposing it to JS or logs."""
    cookies = request.cookies or {}
    if is_https_request(request):
        val = cookies.get(OPERATOR_SECURE_COOKIE_NAME) or cookies.get(OPERATOR_COOKIE_NAME)
    else:
        val = cookies.get(OPERATOR_COOKIE_NAME) or cookies.get(OPERATOR_SECURE_COOKIE_NAME)
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def set_operator_auth_cookie(
    response: Response,
    request: Request,
    raw_cookie: str,
    *,
    max_age: int = OPERATOR_COOKIE_TTL_SECONDS,
) -> None:
    """Set a hardened HttpOnly, SameSite=Lax operator session cookie (Secure + __Host- on HTTPS)."""
    secure = is_https_request(request)
    cookie_name = OPERATOR_SECURE_COOKIE_NAME if secure else OPERATOR_COOKIE_NAME
    response.set_cookie(
        key=cookie_name,
        value=raw_cookie,
        max_age=max(60, int(max_age)),
        path="/",
        httponly=True,
        samesite="lax",
        secure=secure,
    )


def clear_operator_auth_cookie(response: Response, request: Request) -> None:
    """Expire operator session cookies and emit Clear-Site-Data for browser logout hygiene."""
    secure = is_https_request(request)
    response.set_cookie(
        key=OPERATOR_COOKIE_NAME,
        value="",
        max_age=0,
        expires=0,
        path="/",
        httponly=True,
        samesite="lax",
        secure=secure,
    )
    if secure:
        response.set_cookie(
            key=OPERATOR_SECURE_COOKIE_NAME,
            value="",
            max_age=0,
            expires=0,
            path="/",
            httponly=True,
            samesite="lax",
            secure=True,
        )
    response.headers["Clear-Site-Data"] = '"cookies", "storage"'


def verify_same_origin_cookie_request(request: Request) -> None:
    """Reject cross-site state-changing cookie requests via Fetch Metadata and Origin verification."""
    if request.method.upper() not in _STATE_CHANGING_METHODS:
        return
    sec_fetch_site = request.headers.get("sec-fetch-site")
    if sec_fetch_site is not None:
        cleaned_site = sec_fetch_site.strip().lower()
        if cleaned_site not in {"same-origin", "none"}:
            request.state.error_code = "CSRF_FORBIDDEN"
            raise APIError(
                status_code=403,
                code="CSRF_FORBIDDEN",
                message_ru="Кросс-сайтовый запрос отклонён политикой безопасности.",
                retryable=False,
            )
    origin = request.headers.get("origin")
    if origin is not None:
        cleaned_origin = origin.strip()
        if not cleaned_origin or cleaned_origin.lower() == "null":
            request.state.error_code = "CSRF_FORBIDDEN"
            raise APIError(
                status_code=403,
                code="CSRF_FORBIDDEN",
                message_ru="Недопустимый заголовок Origin для авторизованного запроса.",
                retryable=False,
            )
        parsed_origin = urlparse(cleaned_origin)
        expected_host = (request.headers.get("host") or request.url.netloc or "").strip().lower()
        origin_host = (parsed_origin.netloc or "").strip().lower()
        if not origin_host or (
            expected_host and origin_host != expected_host and not _configured_public_origin(request)
        ):
            request.state.error_code = "CSRF_FORBIDDEN"
            raise APIError(
                status_code=403,
                code="CSRF_FORBIDDEN",
                message_ru="Источник запроса (Origin) не совпадает с хостом сервиса.",
                retryable=False,
            )


async def _authenticate_operator_cookie_request(
    request: Request,
    state_store: StateStorePort,
) -> Any | None:
    """Authenticate an HttpOnly operator session cookie if present; returns OperatorSession or None."""
    raw_cookie = extract_operator_cookie(request)
    if raw_cookie is None:
        return None
    verify_same_origin_cookie_request(request)
    auth_fn = getattr(state_store, "authenticate_operator_cookie", None)
    if not callable(auth_fn):
        return None
    op_session = await anyio.to_thread.run_sync(auth_fn, raw_cookie)
    if op_session is None:
        request.state.error_code = "UNAUTHORIZED"
        raise APIError(
            status_code=401,
            code="UNAUTHORIZED",
            message_ru="Сессия оператора недействительна или истекла.",
            retryable=False,
        )
    request.state.authenticated_user_id = op_session.user_id
    request.state.operator_session_id = op_session.operator_session_id
    return op_session


async def authenticate_chat_token_header(
    request: Request,
    state_store: StateStorePort,
    raw_token: str | None,
) -> str:
    """Authenticate X-Chat-Token (when supplied) or HttpOnly operator session cookie, returning chat_id."""
    if raw_token is not None:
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

    op_session = await _authenticate_operator_cookie_request(request, state_store)
    if op_session is not None:
        requested_chat = request.headers.get(CHAT_ID_HEADER)
        if isinstance(requested_chat, str) and requested_chat.strip():
            target_chat = requested_chat.strip()
            owns_fn = getattr(state_store, "user_owns_chat", None)
            if not callable(owns_fn) or not await anyio.to_thread.run_sync(
                owns_fn, op_session.user_id, target_chat
            ):
                request.state.error_code = "FORBIDDEN"
                raise APIError(
                    status_code=403,
                    code="FORBIDDEN",
                    message_ru="Текущая сессия оператора не имеет доступа к указанному чату.",
                    retryable=False,
                )
            request.state.authenticated_chat_id = target_chat
            return target_chat
        if op_session.active_chat_id:
            request.state.authenticated_chat_id = op_session.active_chat_id
            return str(op_session.active_chat_id)

    request.state.error_code = "UNAUTHORIZED"
    raise APIError(
        status_code=401,
        code="UNAUTHORIZED",
        message_ru="Требуется авторизация (X-Chat-Token или сессия оператора).",
        retryable=False,
    )


async def authorize_chat_access(
    request: Request,
    chat_id: str,
    state_store: StateStorePort,
    raw_token: str | None,
) -> str:
    """Authenticate caller and enforce strict chat_id ownership (401 unauthenticated vs 403 forbidden)."""
    if raw_token is not None:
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

    op_session = await _authenticate_operator_cookie_request(request, state_store)
    if op_session is None:
        request.state.error_code = "UNAUTHORIZED"
        raise APIError(
            status_code=401,
            code="UNAUTHORIZED",
            message_ru="Требуется авторизация (X-Chat-Token или сессия оператора).",
            retryable=False,
        )

    owns_fn = getattr(state_store, "user_owns_chat", None)
    is_owner = bool(
        callable(owns_fn)
        and await anyio.to_thread.run_sync(owns_fn, op_session.user_id, chat_id)
    )
    if not is_owner:
        request.state.error_code = "FORBIDDEN"
        raise APIError(
            status_code=403,
            code="FORBIDDEN",
            message_ru="Текущая сессия оператора не имеет доступа к указанной чат-сессии.",
            retryable=False,
        )
    request.state.authenticated_chat_id = chat_id
    return chat_id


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
