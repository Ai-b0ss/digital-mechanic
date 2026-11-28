"""Fail-closed egress-safe LLMProviderPort implementation with context packing, budgets, and circuit breaker."""

from __future__ import annotations

import ipaddress
import json
import re
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx

from config.settings import Settings
from contracts.models import LLMResponse, LLMToolCall
from economics.estimation import EstimateCalibrator, ExactTokenizer, pack_messages_to_window
from economics.hooks import LedgerAttemptObserver
from economics.ledger import ScenarioLedger
from economics.pricing import PricingRegistry, build_default_pricing_config
from economics.redaction import TelemetrySanitizer
from economics.types import BUDGET_COST_EPSILON, LedgerBudgetExceededError, StepStage
from economics.usage import parse_provider_usage

RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})
DEFAULT_TEMPERATURE = 0.0
_ALLOWED_LLM_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)
_INNERMOST_THINK_BLOCK_RE = re.compile(
    r"<think(?:\s+[^>]*)?>(?:(?!</?think\b).)*?</think\s*>",
    flags=re.DOTALL | re.IGNORECASE,
)
_OPEN_THINK_TAG_RE = re.compile(r"<think(?:\s+[^>]*)?(?:>|$)", flags=re.IGNORECASE)
_CLOSE_THINK_TAG_RE = re.compile(r"</think\s*>", flags=re.IGNORECASE)


class LLMError(RuntimeError):
    """Base error for LLM provider failures."""

    def __init__(self, message: str, *, error_code: str = "llm_error", pre_dispatch: bool = False) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.pre_dispatch = pre_dispatch


class EgressBlockedError(LLMError):
    """Raised before socket open when endpoint URL or external host violates egress policy."""

    def __init__(self, message: str, *, error_code: str = "egress_blocked") -> None:
        super().__init__(message, error_code=error_code, pre_dispatch=True)


class BudgetExhaustedError(LLMError):
    """Raised pre-HTTP when context window, turn call/token cap, or daily USD budget is exceeded."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "budget_exhausted",
        error_code: str | None = None,
    ) -> None:
        super().__init__(message, error_code=error_code or reason, pre_dispatch=True)
        self.reason = reason


class LLMCancelledError(LLMError):
    """Raised when an LLM request is aborted via cooperative cancel_event."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "llm_cancelled",
        pre_dispatch: bool = False,
    ) -> None:
        super().__init__(message, error_code=error_code, pre_dispatch=pre_dispatch)


class LLMTimeoutError(LLMError):
    """Raised when an LLM request exceeds its connect/read/call/turn deadline."""

    def __init__(
        self,
        message: str,
        *,
        timeout_kind: str = "read",
        error_code: str | None = None,
        pre_dispatch: bool = False,
    ) -> None:
        super().__init__(message, error_code=error_code or f"timeout_{timeout_kind}", pre_dispatch=pre_dispatch)
        self.timeout_kind = timeout_kind


class LLMUnavailableError(LLMError):
    """Raised when upstream LLM returns 5xx, transport error, redirect/4xx, or circuit breaker is open."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "llm_unavailable",
        http_status: int | None = None,
        pre_dispatch: bool = False,
    ) -> None:
        super().__init__(message, error_code=error_code, pre_dispatch=pre_dispatch)
        self.http_status = http_status


class LLMSchemaError(LLMError, ValueError):
    """Raised when LLM output cannot be parsed into valid structured JSON, preserving observed usage."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "llm_schema_error",
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        usage_source: str = "unknown_missing",
        latency_ms: int = 0,
    ) -> None:
        super().__init__(message, error_code=error_code, pre_dispatch=False)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.usage_source = usage_source
        self.latency_ms = latency_ms


def _unwrap_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return _unwrap_ip(ipaddress.ip_address(host))
    except ValueError:
        return None


def _is_unsafe_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    # Python marks IPv6 ::1 as both loopback and IETF-reserved (::/8); loopback is explicitly permitted.
    if ip.is_loopback:
        return False
    return bool(ip.is_unspecified or ip.is_link_local or ip.is_multicast or ip.is_reserved)


def _is_loopback_or_rfc1918(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if _is_unsafe_ip(ip):
        return False
    if ip.is_loopback:
        return True
    if isinstance(ip, ipaddress.IPv4Address):
        return any(ip in net for net in _RFC1918_NETWORKS)
    return False


def _parse_validated_http_endpoint(url: str) -> tuple[str, str] | None:
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        parsed = urlsplit(url.strip())
        _ = parsed.port
    except ValueError:
        return None
    scheme = (parsed.scheme or "").strip().lower()
    if scheme not in _ALLOWED_LLM_SCHEMES:
        return None
    host = (parsed.hostname or "").strip().lower().strip("[]")
    if not host or any(ch.isspace() for ch in host):
        return None
    return scheme, host


def is_trusted_local_host(url: str, trusted_hosts: Sequence[str]) -> bool:
    """Return True iff URL uses http/https and targets a trusted local host or loopback/RFC1918 IP."""
    validated = _parse_validated_http_endpoint(url)
    if validated is None:
        return False
    _, host = validated
    ip = _parse_ip_literal(host)
    if ip is not None:
        return _is_loopback_or_rfc1918(ip)
    normalized_trusted = {
        h.strip().lower().strip("[]")
        for h in trusted_hosts
        if h.strip() and _parse_ip_literal(h.strip().lower().strip("[]")) is None
    }
    return host in normalized_trusted


def strip_closed_think_blocks(raw: str) -> str:
    """Strip BOM, nested closed <think>...</think> blocks, and stray </think>; fail closed on unclosed <think>."""
    if not isinstance(raw, str) or not raw.strip():
        return ""
    cleaned = raw.lstrip("\ufeff")
    while True:
        stripped = _INNERMOST_THINK_BLOCK_RE.sub("", cleaned)
        if stripped == cleaned:
            break
        cleaned = stripped
    if _OPEN_THINK_TAG_RE.search(cleaned):
        raise LLMSchemaError(
            "LLM response contains an unclosed <think> block.",
            error_code="unclosed_think",
        )
    if _CLOSE_THINK_TAG_RE.search(cleaned):
        parts = _CLOSE_THINK_TAG_RE.split(cleaned)
        after = parts[-1].strip()
        cleaned = after if after else parts[0]
    return cleaned.strip()


def extract_json_object(raw: str) -> dict[str, Any]:
    """Extract first balanced JSON object after stripping BOM, closed <think> blocks, stray </think>, and fences.

    Fails closed with LLMSchemaError (a ValueError subclass) whenever content is empty,
    contains any unclosed <think> block, or lacks a valid JSON object.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise LLMSchemaError("LLM returned empty content.", error_code="empty_content")
    cleaned = strip_closed_think_blocks(raw)
    if not cleaned:
        raise LLMSchemaError(
            "LLM response contained no JSON content after stripping <think> tags.",
            error_code="empty_after_think",
        )
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise LLMSchemaError(
        f"LLM did not return a valid JSON object: {cleaned[:160]}",
        error_code="invalid_json",
    )


class CircuitBreaker:
    """Upstream failure circuit breaker that never trips on EgressBlockedError, 4xx, budget, or cancel."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 30.0,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout_s < 0.0:
            raise ValueError("recovery_timeout_s must be >= 0.0")
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._opened_at: float | None = None

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive_failures

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if (time.monotonic() - self._opened_at) >= self.recovery_timeout_s:
                return "half_open"
            return "open"

    def allow_request(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._opened_at = None

    def record_upstream_failure(self) -> None:
        """Record a 5xx or transport/timeout upstream failure."""
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._opened_at = time.monotonic()

    def record_non_tripping_error(self) -> None:
        """Explicit no-op for EgressBlockedError, 4xx, BudgetExhaustedError, and cancellation."""
        return None


@dataclass
class _TurnBinding:
    cancel_event: threading.Event | None = None
    turn_deadline: float | None = None
    ledger: ScenarioLedger | None = None
    stage: StepStage = "answer_generation"
    operation: str = "complete_with_tools"
    calls_used: int = 0
    tokens_used: int = 0


class EgressSafeLLMProvider:
    """Synchronous OpenAI-compatible LLMProviderPort with fail-closed egress, packing, and cancellation."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        calibrator: EstimateCalibrator | None = None,
        tokenizer: ExactTokenizer | None = None,
        pricing: PricingRegistry | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_retries: int = 1,
    ) -> None:
        self._settings = settings or Settings(_env_file=None)
        self._transport = transport
        self._circuit_breaker = circuit_breaker or CircuitBreaker()
        self._calibrator = calibrator if calibrator is not None else EstimateCalibrator()
        self._tokenizer = tokenizer
        self._pricing = pricing if pricing is not None else PricingRegistry(build_default_pricing_config())
        self._temperature = float(temperature)
        self._max_retries = max(0, int(max_retries))
        self._spend_day_utc = datetime.now(UTC).date()
        self._daily_spend_usd = 0.0
        self._daily_committed_usd = 0.0
        self._daily_reserved_in_flight_usd = 0.0
        self._spend_lock = threading.Lock()
        self._tls = threading.local()

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        return self._circuit_breaker

    @property
    def calibrator(self) -> EstimateCalibrator:
        return self._calibrator

    @property
    def daily_spend_usd(self) -> float:
        """Observed USD spend settled today from known provider usage or compute latency."""
        with self._spend_lock:
            self._reset_daily_budget_if_new_utc_day_locked()
            return self._daily_spend_usd

    @property
    def daily_budget_committed_usd(self) -> float:
        """Daily USD budget commitment including conservative reservations for unreported priced calls."""
        with self._spend_lock:
            self._reset_daily_budget_if_new_utc_day_locked()
            return self._daily_committed_usd

    def _reset_daily_budget_if_new_utc_day_locked(self) -> None:
        today = datetime.now(UTC).date()
        if today != self._spend_day_utc:
            self._spend_day_utc = today
            self._daily_spend_usd = 0.0
            self._daily_committed_usd = 0.0

    @contextmanager
    def bind_turn_context(
        self,
        *,
        cancel_event: threading.Event | None = None,
        turn_deadline: float | None = None,
        ledger: ScenarioLedger | None = None,
        stage: StepStage = "answer_generation",
        operation: str = "complete_with_tools",
    ) -> Iterator[_TurnBinding]:
        prev = getattr(self._tls, "binding", None)
        binding = _TurnBinding(
            cancel_event=cancel_event,
            turn_deadline=turn_deadline,
            ledger=ledger,
            stage=stage,
            operation=operation,
        )
        self._tls.binding = binding
        try:
            yield binding
        finally:
            self._tls.binding = prev

    def _endpoint_url(self) -> str:
        trimmed = self._settings.dm_llm_base_url.rstrip("/")
        if trimmed.endswith("/chat/completions"):
            return trimmed
        return f"{trimmed}/chat/completions"

    def _models_probe_url(self) -> str:
        trimmed = self._settings.dm_llm_base_url.rstrip("/")
        if trimmed.endswith("/chat/completions"):
            return f"{trimmed[:-len('/chat/completions')]}/models"
        return f"{trimmed}/models"

    def _origin_health_probe_url(self) -> str:
        parsed = urlsplit(self._settings.dm_llm_base_url.strip())
        return f"{parsed.scheme}://{parsed.netloc}/health"

    def _is_external_endpoint(self) -> bool:
        return not is_trusted_local_host(
            self._settings.dm_llm_base_url,
            self._settings.trusted_local_hosts(),
        )

    def _record_egress_block(
        self,
        observer: LedgerAttemptObserver | None,
        stage: StepStage,
        operation: str,
        *,
        reason: str,
        message: str,
    ) -> None:
        if observer is not None:
            observer.on_policy_blocked(
                provider_name=self._settings.dm_llm_provider,
                model=self._settings.dm_llm_model,
                wire_mode="tools",
                stage=stage,
                operation=operation,
                reason=reason,
                error_message=message,
            )
        self._circuit_breaker.record_non_tripping_error()

    def _enforce_egress_guard(
        self,
        *,
        observer: LedgerAttemptObserver | None,
        stage: StepStage,
        operation: str,
    ) -> None:
        validated = _parse_validated_http_endpoint(self._settings.dm_llm_base_url)
        if validated is None:
            msg = "LLM endpoint URL must use http or https with a valid host and port."
            self._record_egress_block(observer, stage, operation, reason="egress_invalid_url", message=msg)
            raise EgressBlockedError(msg, error_code="egress_invalid_url")

        _, host = validated
        ip = _parse_ip_literal(host)
        if ip is not None and _is_unsafe_ip(ip):
            msg = f"LLM endpoint IP '{host}' is in a disallowed unspecified, link-local, multicast, or reserved range."
            self._record_egress_block(observer, stage, operation, reason="egress_unsafe_ip", message=msg)
            raise EgressBlockedError(msg, error_code="egress_unsafe_ip")

        if self._is_external_endpoint() and not self._settings.dm_allow_external_manual_egress:
            msg = (
                f"External LLM host '{host}' blocked: DM_ALLOW_EXTERNAL_MANUAL_EGRESS=0 "
                "permits only trusted local or private-network hosts."
            )
            self._record_egress_block(observer, stage, operation, reason="egress_blocked", message=msg)
            raise EgressBlockedError(msg, error_code="egress_blocked")

    def _dispatch_with_cancel(
        self,
        *,
        client: httpx.Client,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        deadline: float,
        timeout_kind: str,
        cancel_event: threading.Event | None,
    ) -> httpx.Response:
        if cancel_event is not None and cancel_event.is_set():
            raise LLMCancelledError("LLM request cancelled before dispatch.", pre_dispatch=True)
        initial_rem = deadline - time.monotonic()
        if initial_rem <= 0.0:
            raise LLMTimeoutError(
                "LLM request exceeded remaining deadline.",
                timeout_kind=timeout_kind,
                pre_dispatch=True,
            )

        done = threading.Event()
        holder: dict[str, Any] = {}

        def _worker() -> None:
            try:
                holder["resp"] = client.post(url, json=payload, headers=headers)
            except BaseException as exc:  # noqa: BLE001
                holder["exc"] = exc
            finally:
                done.set()

        worker = threading.Thread(target=_worker, daemon=True, name="dm-llm-post")
        worker.start()

        while not done.is_set():
            if cancel_event is not None and cancel_event.is_set():
                try:
                    client.close()
                except Exception:
                    pass
                raise LLMCancelledError("LLM request cancelled while in flight.")
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                try:
                    client.close()
                except Exception:
                    pass
                raise LLMTimeoutError(
                    f"LLM request timed out after {initial_rem:.2f}s.",
                    timeout_kind=timeout_kind,
                )
            done.wait(timeout=min(0.015, rem))

        if cancel_event is not None and cancel_event.is_set():
            raise LLMCancelledError("LLM request cancelled upon completion.")
        if "exc" in holder:
            raise holder["exc"]
        return holder["resp"]

    @staticmethod
    def _parse_tool_calls(message: Mapping[str, Any]) -> list[LLMToolCall]:
        raw_calls = message.get("tool_calls")
        if not isinstance(raw_calls, list):
            return []
        parsed_calls: list[LLMToolCall] = []
        for idx, entry in enumerate(raw_calls):
            if not isinstance(entry, Mapping):
                continue
            call_id = str(entry.get("id") or f"call-{idx + 1}")
            function = entry.get("function")
            fn_block = function if isinstance(function, Mapping) else entry
            name = str(fn_block.get("name") or "").strip()
            if not name:
                continue
            raw_args = fn_block.get("arguments")
            if isinstance(raw_args, Mapping):
                args_dict = dict(raw_args)
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    loaded = json.loads(raw_args)
                    args_dict = loaded if isinstance(loaded, dict) else {"_raw": raw_args}
                except json.JSONDecodeError:
                    args_dict = {"_raw": raw_args}
            else:
                args_dict = {}
            parsed_calls.append(LLMToolCall(call_id=call_id, name=name, arguments=args_dict))
        return parsed_calls

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_s: float,
        *,
        correlation_id: str,
        cancel_event: threading.Event | None = None,
        turn_deadline: float | None = None,
        ledger: ScenarioLedger | None = None,
        stage: StepStage | None = None,
        operation: str | None = None,
    ) -> LLMResponse:
        """Execute a single egress-checked, context-packed, cancellation-aware LLM completion."""
        binding: _TurnBinding | None = getattr(self._tls, "binding", None)
        eff_cancel = cancel_event if cancel_event is not None else (binding.cancel_event if binding else None)
        eff_turn_deadline = turn_deadline if turn_deadline is not None else (binding.turn_deadline if binding else None)
        eff_ledger = ledger if ledger is not None else (binding.ledger if binding else None)
        eff_stage: StepStage = stage or (binding.stage if binding else "answer_generation")
        eff_op = operation or (binding.operation if binding else "complete_with_tools")

        observer = (
            LedgerAttemptObserver(
                eff_ledger,
                default_stage=eff_stage,
                default_operation=eff_op,
                context_window_limit=self._settings.dm_llm_context_window,
                tokenizer=self._tokenizer,
                require_tariff_for_external=False,
            )
            if eff_ledger is not None
            else None
        )

        # 1. Fail-closed egress check BEFORE socket open or circuit breaker mutation.
        self._enforce_egress_guard(observer=observer, stage=eff_stage, operation=eff_op)

        # 2. Cooperative cancellation check pre-dispatch.
        if eff_cancel is not None and eff_cancel.is_set():
            raise LLMCancelledError("LLM request cancelled before dispatch.", pre_dispatch=True)

        # 3. Circuit breaker check pre-dispatch.
        if not self._circuit_breaker.allow_request():
            raise LLMUnavailableError(
                "LLM circuit breaker is open after repeated upstream failures.",
                error_code="circuit_breaker_open",
                pre_dispatch=True,
            )

        # 4. Pack messages into DM_LLM_CONTEXT_WINDOW with DM_LLM_MAX_TOKENS output headroom.
        max_out = int(self._settings.dm_llm_max_tokens)
        ctx_window = int(self._settings.dm_llm_context_window)
        packed_messages, token_est, _ = pack_messages_to_window(
            messages,
            context_window_limit=ctx_window,
            max_output_tokens=max_out,
            tools=tools or None,
            tokenizer=self._tokenizer,
            calibrator=self._calibrator,
        )
        if token_est.context_overflow_risk:
            self._circuit_breaker.record_non_tripping_error()
            raise BudgetExhaustedError(
                f"Estimated request tokens ({token_est.estimated_total_tokens}) exceed "
                f"context window ({ctx_window}).",
                reason="context_window_limit",
            )

        # 5. Enforce per-turn call/token caps pre-HTTP.
        if binding is not None:
            if binding.calls_used >= self._settings.dm_max_llm_calls_per_turn:
                self._circuit_breaker.record_non_tripping_error()
                raise BudgetExhaustedError(
                    f"Turn LLM call limit reached ({binding.calls_used}/{self._settings.dm_max_llm_calls_per_turn}).",
                    reason="max_llm_calls_per_turn",
                )
            if (binding.tokens_used + token_est.estimated_total_tokens) > self._settings.dm_max_tokens_per_turn:
                self._circuit_breaker.record_non_tripping_error()
                raise BudgetExhaustedError(
                    f"Turn token cap exceeded ({binding.tokens_used + token_est.estimated_total_tokens}"
                    f"/{self._settings.dm_max_tokens_per_turn}).",
                    reason="max_tokens_per_turn",
                )

        # 6. Anchor a single absolute monotonic deadline shared across all retry attempts.
        call_started_mono = time.monotonic()
        eff_timeout = min(float(timeout_s), float(self._settings.dm_llm_timeout_seconds))
        if eff_timeout <= 0.0:
            raise LLMTimeoutError(
                "LLM call timeout must be positive.",
                timeout_kind="call_deadline",
                pre_dispatch=True,
            )
        call_deadline = call_started_mono + eff_timeout
        deadline_kind = "read"
        if eff_turn_deadline is not None:
            if eff_turn_deadline <= call_started_mono:
                raise LLMTimeoutError(
                    "Turn deadline expired before LLM dispatch.",
                    timeout_kind="turn_deadline",
                    pre_dispatch=True,
                )
            if eff_turn_deadline < call_deadline:
                call_deadline = eff_turn_deadline
                deadline_kind = "turn_deadline"
                eff_timeout = call_deadline - call_started_mono

        # 7. Enforce daily USD budget pre-HTTP and reserve estimated spend.
        active_pricing = eff_ledger.pricing if eff_ledger is not None else self._pricing
        tariff = active_pricing.resolve(
            provider_name=self._settings.dm_llm_provider,
            model=self._settings.dm_llm_model,
            strict=False,
        )
        est_call_cost_usd: float | None = None
        if tariff is not None:
            est_call_cost_usd, _ = active_pricing.price_llm_attempt_usd(
                tariff=tariff,
                input_tokens=token_est.estimated_input_tokens,
                output_tokens=max_out,
                cached_input_tokens=0,
                latency_ms=max(1, int(eff_timeout * 1000)),
            )

        daily_cap = float(self._settings.dm_llm_daily_budget_usd)
        reserved_usd = est_call_cost_usd or 0.0
        with self._spend_lock:
            self._reset_daily_budget_if_new_utc_day_locked()
            if daily_cap == 0.0:
                if (tariff is not None and reserved_usd > BUDGET_COST_EPSILON) or (
                    tariff is None and self._is_external_endpoint()
                ):
                    self._circuit_breaker.record_non_tripping_error()
                    raise BudgetExhaustedError(
                        "Daily LLM budget is $0.00; priced or unpriced external call rejected.",
                        reason="daily_budget_usd",
                    )
            else:
                projected_daily = self._daily_committed_usd + self._daily_reserved_in_flight_usd + reserved_usd
                if (
                    self._daily_committed_usd >= daily_cap - BUDGET_COST_EPSILON
                    or projected_daily > daily_cap + BUDGET_COST_EPSILON
                ):
                    self._circuit_breaker.record_non_tripping_error()
                    raise BudgetExhaustedError(
                        f"Daily LLM budget exhausted (${self._daily_committed_usd:.6f} + "
                        f"est. ${reserved_usd:.6f} > ${daily_cap:.6f}).",
                        reason="daily_budget_usd",
                    )
            self._daily_reserved_in_flight_usd = round(self._daily_reserved_in_flight_usd + reserved_usd, 12)

        payload: dict[str, Any] = {
            "model": self._settings.dm_llm_model,
            "temperature": self._temperature,
            "max_tokens": max_out,
            "messages": packed_messages,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Correlation-ID": correlation_id,
        }
        if self._settings.dm_llm_api_key:
            headers["Authorization"] = f"Bearer {self._settings.dm_llm_api_key}"

        url = self._endpoint_url()
        raw_uncalibrated_in = (
            max(1, int(round(token_est.estimated_input_tokens / token_est.safety_multiplier)))
            if token_est.safety_multiplier > 0.0 and token_est.estimated_input_tokens > 0
            else token_est.estimated_input_tokens
        )

        reservation_settled = False
        last_exc: Exception | None = None
        try:
            for attempt in range(self._max_retries + 1):
                if eff_cancel is not None and eff_cancel.is_set():
                    raise LLMCancelledError(
                        "LLM request cancelled before attempt.",
                        pre_dispatch=(attempt == 0),
                    )
                if not self._circuit_breaker.allow_request():
                    raise LLMUnavailableError(
                        "LLM circuit breaker is open after repeated upstream failures.",
                        error_code="circuit_breaker_open",
                        pre_dispatch=(attempt == 0),
                    )
                rem_call = call_deadline - time.monotonic()
                if rem_call <= 0.0:
                    raise LLMTimeoutError(
                        "Deadline expired before retry." if attempt > 0 else "Deadline expired before dispatch.",
                        timeout_kind=deadline_kind,
                        pre_dispatch=(attempt == 0),
                    )

                obs_handle = None
                if observer is not None:
                    try:
                        obs_handle = observer.on_attempt_start(
                            provider_name=self._settings.dm_llm_provider,
                            model=self._settings.dm_llm_model,
                            attempt_kind="retry" if attempt > 0 else "initial",
                            wire_mode="tools" if tools else "none",
                            is_external=self._is_external_endpoint(),
                            messages=packed_messages,
                            tools=tools or None,
                            max_output_tokens=max_out,
                            remaining_deadline_ms=max(1, int(rem_call * 1000)),
                            call_envelope_id=correlation_id,
                            call_elapsed_ms=max(0, int((time.monotonic() - call_started_mono) * 1000)),
                            stage=eff_stage,
                            operation=eff_op,
                        )
                    except LedgerBudgetExceededError as exc:
                        self._circuit_breaker.record_non_tripping_error()
                        raise BudgetExhaustedError(str(exc), reason=exc.reason or "budget_exhausted") from exc

                t0 = time.monotonic()
                rem_http = max(0.001, call_deadline - t0)
                http_timeout = httpx.Timeout(
                    connect=min(5.0, rem_http),
                    read=rem_http,
                    write=min(5.0, rem_http),
                    pool=min(5.0, rem_http),
                )
                try:
                    with httpx.Client(
                        trust_env=False,
                        follow_redirects=False,
                        timeout=http_timeout,
                        transport=self._transport,
                    ) as client:
                        resp = self._dispatch_with_cancel(
                            client=client,
                            url=url,
                            payload=payload,
                            headers=headers,
                            deadline=call_deadline,
                            timeout_kind=deadline_kind,
                            cancel_event=eff_cancel,
                        )
                except LLMCancelledError as exc:
                    self._circuit_breaker.record_non_tripping_error()
                    if observer is not None and obs_handle is not None:
                        observer.on_attempt_end(
                            obs_handle, outcome="cancelled", error_code="cancelled", error_message=str(exc)
                        )
                    raise
                except (httpx.TimeoutException, LLMTimeoutError) as exc:
                    if eff_cancel is not None and eff_cancel.is_set():
                        self._circuit_breaker.record_non_tripping_error()
                        if observer is not None and obs_handle is not None:
                            observer.on_attempt_end(obs_handle, outcome="cancelled", error_code="cancelled")
                        raise LLMCancelledError("LLM request cancelled while in flight.") from exc
                    self._circuit_breaker.record_upstream_failure()
                    t_kind = exc.timeout_kind if isinstance(exc, LLMTimeoutError) else deadline_kind
                    if observer is not None and obs_handle is not None:
                        observer.on_attempt_end(
                            obs_handle,
                            outcome="timeout",
                            error_code=f"timeout_{t_kind}",
                            error_message=TelemetrySanitizer.redact_text(str(exc)),
                        )
                    last_exc = LLMTimeoutError(f"LLM request timed out ({t_kind}).", timeout_kind=t_kind)
                    if attempt < self._max_retries and (call_deadline - time.monotonic()) > 0.0:
                        continue
                    raise last_exc from exc
                except httpx.TransportError as exc:
                    if eff_cancel is not None and eff_cancel.is_set():
                        self._circuit_breaker.record_non_tripping_error()
                        if observer is not None and obs_handle is not None:
                            observer.on_attempt_end(obs_handle, outcome="cancelled", error_code="cancelled")
                        raise LLMCancelledError("LLM request cancelled while in flight.") from exc
                    self._circuit_breaker.record_upstream_failure()
                    if observer is not None and obs_handle is not None:
                        observer.on_attempt_end(
                            obs_handle,
                            outcome="transport_error",
                            error_code=type(exc).__name__,
                            error_message=TelemetrySanitizer.redact_text(str(exc)),
                        )
                    last_exc = LLMUnavailableError(
                        f"Transport error contacting LLM: {type(exc).__name__}",
                        error_code="transport_error",
                    )
                    if attempt < self._max_retries and (call_deadline - time.monotonic()) > 0.0:
                        continue
                    raise last_exc from exc

                latency_ms = max(0, int((time.monotonic() - t0) * 1000))

                if resp.status_code in RETRYABLE_HTTP_STATUSES:
                    if resp.status_code >= 500:
                        self._circuit_breaker.record_upstream_failure()
                    else:
                        # 429 is a 4xx rate/budget response and must not trip the upstream 5xx circuit breaker.
                        self._circuit_breaker.record_non_tripping_error()
                    if observer is not None and obs_handle is not None:
                        observer.on_attempt_end(
                            obs_handle,
                            outcome="http_retryable",
                            http_status=resp.status_code,
                            error_code=f"HTTP_{resp.status_code}",
                        )
                    last_exc = LLMUnavailableError(
                        f"Upstream LLM HTTP {resp.status_code}",
                        error_code=f"http_{resp.status_code}",
                        http_status=resp.status_code,
                    )
                    if attempt < self._max_retries and (call_deadline - time.monotonic()) > 0.0:
                        continue
                    raise last_exc

                if 300 <= resp.status_code < 400:
                    self._circuit_breaker.record_non_tripping_error()
                    if observer is not None and obs_handle is not None:
                        observer.on_attempt_end(
                            obs_handle,
                            outcome="http_error",
                            http_status=resp.status_code,
                            error_code=f"HTTP_{resp.status_code}",
                        )
                    raise LLMUnavailableError(
                        f"Redirects are disabled (HTTP {resp.status_code}).",
                        error_code=f"http_{resp.status_code}",
                        http_status=resp.status_code,
                    )

                if 400 <= resp.status_code < 500:
                    self._circuit_breaker.record_non_tripping_error()
                    if observer is not None and obs_handle is not None:
                        observer.on_attempt_end(
                            obs_handle,
                            outcome="http_error",
                            http_status=resp.status_code,
                            error_code=f"HTTP_{resp.status_code}",
                        )
                    raise LLMUnavailableError(
                        f"Client error from LLM provider (HTTP {resp.status_code}).",
                        error_code=f"http_{resp.status_code}",
                        http_status=resp.status_code,
                    )

                if resp.status_code >= 500:
                    self._circuit_breaker.record_upstream_failure()
                    if observer is not None and obs_handle is not None:
                        observer.on_attempt_end(
                            obs_handle,
                            outcome="http_error",
                            http_status=resp.status_code,
                            error_code=f"HTTP_{resp.status_code}",
                        )
                    raise LLMUnavailableError(
                        f"Upstream LLM server error (HTTP {resp.status_code}).",
                        error_code=f"http_{resp.status_code}",
                        http_status=resp.status_code,
                    )

                try:
                    body = resp.json()
                except ValueError as exc:
                    if observer is not None and obs_handle is not None:
                        observer.on_attempt_end(
                            obs_handle,
                            outcome="malformed_body",
                            http_status=resp.status_code,
                            error_code="malformed_json",
                        )
                    raise LLMSchemaError(
                        "Malformed JSON response body from LLM.",
                        error_code="malformed_json",
                        latency_ms=latency_ms,
                    ) from exc

                if not isinstance(body, dict):
                    if observer is not None and obs_handle is not None:
                        observer.on_attempt_end(
                            obs_handle,
                            outcome="malformed_body",
                            http_status=resp.status_code,
                            error_code="malformed_body",
                        )
                    raise LLMSchemaError(
                        "LLM HTTP response body must be a JSON object.",
                        error_code="malformed_body",
                        latency_ms=latency_ms,
                    )

                self._circuit_breaker.record_success()
                parsed_usage = parse_provider_usage(body.get("usage"))
                prompt_tok, completion_tok, usage_source, _ = parsed_usage.to_contract_usage()

                # Avoid double-counting when the bound ledger shares the same calibrator instance.
                ledger_records_calibrator = (
                    observer is not None
                    and obs_handle is not None
                    and eff_ledger is not None
                    and eff_ledger.calibrator is self._calibrator
                )
                if (
                    not ledger_records_calibrator
                    and parsed_usage.valid_input
                    and parsed_usage.reported_input_tokens is not None
                    and raw_uncalibrated_in > 0
                ):
                    self._calibrator.record_observation(
                        estimated_tokens=raw_uncalibrated_in,
                        observed_tokens=parsed_usage.reported_input_tokens,
                    )

                choices = body.get("choices")
                choice0 = (
                    choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else {}
                )
                raw_message = choice0.get("message")
                message = raw_message if isinstance(raw_message, Mapping) else {}
                raw_content = message.get("content")
                content = raw_content if isinstance(raw_content, str) else ""
                finish_reason = str(choice0.get("finish_reason") or "stop")
                tool_calls = self._parse_tool_calls(message)

                observed_cost_usd: float | None = None
                committed_cost_usd = 0.0
                if observer is not None and obs_handle is not None:
                    settled = observer.on_attempt_end(
                        obs_handle,
                        outcome="ok",
                        http_status=resp.status_code,
                        raw_usage=body.get("usage"),
                        raw_timings=body.get("timings"),
                        finish_reason=finish_reason,
                    )
                    observed_cost_usd = settled.actual_cost_usd
                    committed_cost_usd = (
                        settled.actual_cost_usd
                        if settled.actual_cost_usd is not None
                        else (settled.upper_bound_cost_usd or 0.0)
                    )
                elif tariff is not None:
                    if tariff.billing_mode == "token_api":
                        if parsed_usage.is_complete:
                            observed_cost_usd, _ = active_pricing.price_llm_attempt_usd(
                                tariff=tariff,
                                input_tokens=parsed_usage.reported_input_tokens,
                                output_tokens=parsed_usage.reported_output_tokens,
                                cached_input_tokens=parsed_usage.reported_cached_input_tokens,
                                latency_ms=latency_ms,
                            )
                            committed_cost_usd = observed_cost_usd or 0.0
                        elif parsed_usage.is_partial:
                            ub_in = (
                                parsed_usage.reported_input_tokens
                                if parsed_usage.reported_input_tokens is not None
                                else token_est.estimated_input_tokens
                            )
                            ub_out = (
                                parsed_usage.reported_output_tokens
                                if parsed_usage.reported_output_tokens is not None
                                else max_out
                            )
                            ub_cached = (
                                parsed_usage.reported_cached_input_tokens
                                if parsed_usage.reported_input_tokens is not None
                                else 0
                            )
                            ub_cost, _ = active_pricing.price_llm_attempt_usd(
                                tariff=tariff,
                                input_tokens=ub_in,
                                output_tokens=ub_out,
                                cached_input_tokens=ub_cached,
                                latency_ms=latency_ms,
                            )
                            committed_cost_usd = max(reserved_usd, ub_cost or 0.0)
                        else:
                            # Unknown usage never invents observed spend, while retaining pre-call budget reserve.
                            committed_cost_usd = reserved_usd
                    else:
                        observed_cost_usd, _ = active_pricing.price_llm_attempt_usd(
                            tariff=tariff,
                            input_tokens=parsed_usage.reported_input_tokens,
                            output_tokens=parsed_usage.reported_output_tokens,
                            cached_input_tokens=parsed_usage.reported_cached_input_tokens,
                            latency_ms=latency_ms,
                        )
                        committed_cost_usd = observed_cost_usd if observed_cost_usd is not None else reserved_usd

                with self._spend_lock:
                    self._reset_daily_budget_if_new_utc_day_locked()
                    self._daily_reserved_in_flight_usd = max(
                        0.0, round(self._daily_reserved_in_flight_usd - reserved_usd, 12)
                    )
                    if observed_cost_usd is not None:
                        self._daily_spend_usd = round(self._daily_spend_usd + observed_cost_usd, 12)
                    if committed_cost_usd > 0.0:
                        self._daily_committed_usd = round(self._daily_committed_usd + committed_cost_usd, 12)
                    reservation_settled = True

                if binding is not None:
                    binding.calls_used += 1
                    used_in = prompt_tok if prompt_tok is not None else token_est.estimated_input_tokens
                    used_out = completion_tok if completion_tok is not None else max_out
                    binding.tokens_used += used_in + used_out

                return LLMResponse(
                    content=content,
                    tool_calls=tool_calls,
                    provider=self._settings.dm_llm_provider,
                    model=self._settings.dm_llm_model,
                    prompt_tokens=prompt_tok,
                    completion_tokens=completion_tok,
                    usage_source=usage_source,
                    latency_ms=latency_ms,
                    finish_reason=finish_reason,
                    correlation_id=correlation_id,
                )

            assert last_exc is not None
            raise last_exc
        finally:
            if not reservation_settled:
                with self._spend_lock:
                    self._daily_reserved_in_flight_usd = max(
                        0.0, round(self._daily_reserved_in_flight_usd - reserved_usd, 12)
                    )

    def readiness_status(self, *, timeout_s: float = 2.0) -> dict[str, Any]:
        """Probe actual LLM endpoint readiness, egress policy, circuit breaker, and daily budget.

        Executes a zero-generation-token probe (GET /models with /health fallback on 404/405),
        never mutates circuit breaker or budget counters, and never exposes API keys or secrets.
        """
        validated = _parse_validated_http_endpoint(self._settings.dm_llm_base_url)
        circuit_state = self._circuit_breaker.state
        daily_cap = float(self._settings.dm_llm_daily_budget_usd)

        with self._spend_lock:
            self._reset_daily_budget_if_new_utc_day_locked()
            committed_usd = float(self._daily_committed_usd)

        remaining_usd = max(0.0, round(daily_cap - committed_usd, 6))

        def _payload(
            *,
            ready: bool,
            reason: str,
            probe: str,
            host: str | None,
            is_external: bool,
            egress_allowed: bool,
            budget_ok: bool,
        ) -> dict[str, Any]:
            return {
                "ready": ready,
                "status": "ok" if ready else "degraded",
                "reason": reason,
                "probe": probe,
                "provider": self._settings.dm_llm_provider,
                "model": self._settings.dm_llm_model,
                "endpoint_host": host,
                "is_external": is_external,
                "egress_allowed": egress_allowed,
                "circuit_state": circuit_state,
                "budget_ok": budget_ok,
                "daily_budget_usd": round(daily_cap, 6),
                "daily_budget_committed_usd": round(committed_usd, 6),
                "daily_budget_remaining_usd": remaining_usd,
            }

        if validated is None:
            return _payload(
                ready=False,
                reason="egress_invalid_url",
                probe="none",
                host=None,
                is_external=True,
                egress_allowed=False,
                budget_ok=False,
            )

        scheme, host = validated
        ip = _parse_ip_literal(host)
        if ip is not None and _is_unsafe_ip(ip):
            return _payload(
                ready=False,
                reason="egress_unsafe_ip",
                probe="none",
                host=host,
                is_external=True,
                egress_allowed=False,
                budget_ok=False,
            )

        is_external = self._is_external_endpoint()
        egress_allowed = (not is_external) or bool(self._settings.dm_allow_external_manual_egress)
        if not egress_allowed:
            return _payload(
                ready=False,
                reason="egress_blocked",
                probe="none",
                host=host,
                is_external=is_external,
                egress_allowed=False,
                budget_ok=True,
            )

        tariff = self._pricing.resolve(
            provider_name=self._settings.dm_llm_provider,
            model=self._settings.dm_llm_model,
            strict=False,
        )
        zero_cap_blocked = daily_cap == 0.0 and (
            (tariff is not None and tariff.billing_mode != "lexical_zero")
            or (tariff is None and is_external)
        )
        budget_ok = (not zero_cap_blocked) and (
            daily_cap == 0.0 or committed_usd < daily_cap - BUDGET_COST_EPSILON
        )

        if circuit_state == "open":
            return _payload(
                ready=False,
                reason="circuit_breaker_open",
                probe="none",
                host=host,
                is_external=is_external,
                egress_allowed=egress_allowed,
                budget_ok=budget_ok,
            )

        if not budget_ok:
            return _payload(
                ready=False,
                reason="daily_budget_exhausted",
                probe="none",
                host=host,
                is_external=is_external,
                egress_allowed=egress_allowed,
                budget_ok=False,
            )

        eff_timeout = max(0.1, min(float(timeout_s), float(self._settings.dm_llm_timeout_seconds)))
        http_timeout = httpx.Timeout(
            connect=min(0.45, eff_timeout),
            read=eff_timeout,
            write=min(0.45, eff_timeout),
            pool=min(0.45, eff_timeout),
        )
        headers = {"Accept": "application/json"}
        if self._settings.dm_llm_api_key:
            headers["Authorization"] = f"Bearer {self._settings.dm_llm_api_key}"

        models_url = self._models_probe_url()
        health_url = self._origin_health_probe_url()
        client_kwargs: dict[str, Any] = {
            "trust_env": False,
            "follow_redirects": False,
            "timeout": http_timeout,
            "transport": self._transport,
        }
        # Avoid loading TLS CA bundles for plain http:// probes while keeping full TLS verification for https://.
        if scheme == "http" and self._transport is None:
            client_kwargs["verify"] = False
        try:
            with httpx.Client(**client_kwargs) as client:
                resp = client.get(models_url, headers=headers)
                if resp.status_code == 200:
                    try:
                        parsed_body = resp.json()
                    except ValueError:
                        return _payload(
                            ready=False,
                            reason="invalid_response",
                            probe="models",
                            host=host,
                            is_external=is_external,
                            egress_allowed=egress_allowed,
                            budget_ok=budget_ok,
                        )
                    if isinstance(parsed_body, Mapping):
                        if "error" in parsed_body and parsed_body.get("error") is not None:
                            return _payload(
                                ready=False,
                                reason="error_payload",
                                probe="models",
                                host=host,
                                is_external=is_external,
                                egress_allowed=egress_allowed,
                                budget_ok=budget_ok,
                            )
                        raw_status = parsed_body.get("status")
                        if raw_status is not None:
                            status_val = str(raw_status).strip().lower()
                            unhealthy_tokens = (
                                "error",
                                "degraded",
                                "loading",
                                "unhealthy",
                                "starting",
                                "down",
                                "fail",
                            )
                            if any(
                                status_val == tok
                                or status_val.startswith(f"{tok}_")
                                or status_val.startswith(f"{tok} ")
                                for tok in unhealthy_tokens
                            ):
                                return _payload(
                                    ready=False,
                                    reason=f"unhealthy_{status_val.replace(' ', '_')}",
                                    probe="models",
                                    host=host,
                                    is_external=is_external,
                                    egress_allowed=egress_allowed,
                                    budget_ok=budget_ok,
                                )
                        models_data = parsed_body.get("data")
                        if isinstance(models_data, list) and len(models_data) == 0:
                            return _payload(
                                ready=False,
                                reason="no_models_loaded",
                                probe="models",
                                host=host,
                                is_external=is_external,
                                egress_allowed=egress_allowed,
                                budget_ok=budget_ok,
                            )
                        if models_data is None:
                            alt_models = parsed_body.get("models")
                            if isinstance(alt_models, list) and len(alt_models) == 0:
                                return _payload(
                                    ready=False,
                                    reason="no_models_loaded",
                                    probe="models",
                                    host=host,
                                    is_external=is_external,
                                    egress_allowed=egress_allowed,
                                    budget_ok=budget_ok,
                                )
                        return _payload(
                            ready=True,
                            reason="ok",
                            probe="models",
                            host=host,
                            is_external=is_external,
                            egress_allowed=egress_allowed,
                            budget_ok=budget_ok,
                        )
                    return _payload(
                        ready=False,
                        reason="invalid_response",
                        probe="models",
                        host=host,
                        is_external=is_external,
                        egress_allowed=egress_allowed,
                        budget_ok=budget_ok,
                    )

                if resp.status_code in (404, 405):
                    h_resp = client.get(health_url, headers=headers)
                    if h_resp.status_code == 200:
                        raw_txt = h_resp.text.strip()
                        if not raw_txt:
                            return _payload(
                                ready=True,
                                reason="ok",
                                probe="health",
                                host=host,
                                is_external=is_external,
                                egress_allowed=egress_allowed,
                                budget_ok=budget_ok,
                            )
                        try:
                            h_body = h_resp.json()
                        except ValueError:
                            ok_txt = raw_txt.lower() in {"ok", "healthy", "ready"}
                            return _payload(
                                ready=ok_txt,
                                reason="ok" if ok_txt else "invalid_response",
                                probe="health",
                                host=host,
                                is_external=is_external,
                                egress_allowed=egress_allowed,
                                budget_ok=budget_ok,
                            )
                        if isinstance(h_body, Mapping):
                            status_val = str(h_body.get("status", "ok")).strip().lower()
                            unhealthy_tokens = (
                                "error",
                                "degraded",
                                "loading",
                                "unhealthy",
                                "starting",
                                "down",
                                "fail",
                            )
                            is_unhealthy = any(
                                status_val == tok
                                or status_val.startswith(f"{tok}_")
                                or status_val.startswith(f"{tok} ")
                                for tok in unhealthy_tokens
                            )
                            is_ok = (not is_unhealthy) and ("error" not in h_body)
                            return _payload(
                                ready=is_ok,
                                reason="ok" if is_ok else f"unhealthy_{status_val.replace(' ', '_')}",
                                probe="health",
                                host=host,
                                is_external=is_external,
                                egress_allowed=egress_allowed,
                                budget_ok=budget_ok,
                            )
                    if 300 <= h_resp.status_code < 400:
                        return _payload(
                            ready=False,
                            reason="redirect_blocked",
                            probe="health",
                            host=host,
                            is_external=is_external,
                            egress_allowed=egress_allowed,
                            budget_ok=budget_ok,
                        )
                    return _payload(
                        ready=False,
                        reason=f"http_{h_resp.status_code}",
                        probe="health",
                        host=host,
                        is_external=is_external,
                        egress_allowed=egress_allowed,
                        budget_ok=budget_ok,
                    )

                if 300 <= resp.status_code < 400:
                    return _payload(
                        ready=False,
                        reason="redirect_blocked",
                        probe="models",
                        host=host,
                        is_external=is_external,
                        egress_allowed=egress_allowed,
                        budget_ok=budget_ok,
                    )
                return _payload(
                    ready=False,
                    reason=f"http_{resp.status_code}",
                    probe="models",
                    host=host,
                    is_external=is_external,
                    egress_allowed=egress_allowed,
                    budget_ok=budget_ok,
                )
        except httpx.TimeoutException:
            return _payload(
                ready=False,
                reason="timeout",
                probe="models",
                host=host,
                is_external=is_external,
                egress_allowed=egress_allowed,
                budget_ok=budget_ok,
            )
        except httpx.TransportError:
            return _payload(
                ready=False,
                reason="unreachable",
                probe="models",
                host=host,
                is_external=is_external,
                egress_allowed=egress_allowed,
                budget_ok=budget_ok,
            )

    def health_check(self, *, timeout_s: float = 2.0) -> bool:
        """Return True iff the LLM endpoint passes egress, circuit, budget, and HTTP readiness checks."""
        return bool(self.readiness_status(timeout_s=timeout_s)["ready"])

    def provider_metadata(self) -> dict[str, Any]:
        """Return secret-free provider configuration and circuit-breaker telemetry."""
        parsed = urlsplit(self._settings.dm_llm_base_url)
        return {
            "provider": self._settings.dm_llm_provider,
            "model": self._settings.dm_llm_model,
            "endpoint_host": parsed.hostname,
            "is_external": self._is_external_endpoint(),
            "allow_external_manual_egress": self._settings.dm_allow_external_manual_egress,
            "context_window": self._settings.dm_llm_context_window,
            "max_tokens": self._settings.dm_llm_max_tokens,
            "temperature": self._temperature,
            "circuit_state": self._circuit_breaker.state,
            "consecutive_failures": self._circuit_breaker.consecutive_failures,
        }
