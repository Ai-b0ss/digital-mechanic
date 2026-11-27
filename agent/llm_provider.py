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
from typing import Any
from urllib.parse import urlsplit

import httpx

from config.settings import Settings
from contracts.models import LLMResponse, LLMToolCall
from economics.estimation import EstimateCalibrator, ExactTokenizer, pack_messages_to_window
from economics.hooks import LedgerAttemptObserver
from economics.ledger import ScenarioLedger
from economics.redaction import TelemetrySanitizer
from economics.types import LedgerBudgetExceededError, StepStage
from economics.usage import parse_provider_usage

RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})
DEFAULT_TEMPERATURE = 0.0


class LLMError(RuntimeError):
    """Base error for LLM provider failures."""


class EgressBlockedError(LLMError):
    """Raised before socket open when external manual egress is disabled for an untrusted host."""


class BudgetExhaustedError(LLMError):
    """Raised pre-HTTP when context window, turn call/token cap, or daily USD budget is exceeded."""

    def __init__(self, message: str, *, reason: str = "budget_exhausted") -> None:
        super().__init__(message)
        self.reason = reason


class LLMCancelledError(LLMError):
    """Raised when an LLM request is aborted via cooperative cancel_event."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request exceeds its connect/read/call/turn deadline."""

    def __init__(self, message: str, *, timeout_kind: str = "read") -> None:
        super().__init__(message)
        self.timeout_kind = timeout_kind


class LLMUnavailableError(LLMError):
    """Raised when upstream LLM returns 5xx, transport error, or circuit breaker is open."""


class LLMSchemaError(LLMError):
    """Raised when LLM output cannot be parsed into valid structured JSON, preserving observed usage."""

    def __init__(
        self,
        message: str,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        usage_source: str = "unknown_missing",
        latency_ms: int = 0,
    ) -> None:
        super().__init__(message)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.usage_source = usage_source
        self.latency_ms = latency_ms


def is_trusted_local_host(url: str, trusted_hosts: Sequence[str]) -> bool:
    """Return True iff URL hostname is explicitly trusted local host or loopback/RFC1918 IP."""
    parsed = urlsplit(url)
    host = (parsed.hostname or "").strip().lower().strip("[]")
    if not host:
        return False
    normalized_trusted = {h.strip().lower().strip("[]") for h in trusted_hosts if h.strip()}
    if host in normalized_trusted:
        return True
    try:
        ip = ipaddress.ip_address(host)
        return bool(ip.is_loopback or ip.is_private)
    except ValueError:
        return False


def extract_json_object(raw: str) -> dict[str, Any]:
    """Extract first balanced JSON object after stripping BOM, <think>...</think>, stray </think>, and fences.

    Fails closed with ValueError if content is truncated inside an unclosed <think> block without JSON.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("LLM returned empty content")
    cleaned = raw.lstrip("\ufeff")
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
    elif "</think>" in cleaned.lower():
        parts = re.split(r"</think>", cleaned, flags=re.IGNORECASE)
        after = parts[-1].strip()
        cleaned = after if after else parts[0]
    cleaned = cleaned.strip()
    if not cleaned:
        raise ValueError("LLM response truncated inside <think> block before JSON output")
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
    raise ValueError(f"LLM did not return a valid JSON object: {cleaned[:160]}")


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
        temperature: float = DEFAULT_TEMPERATURE,
        max_retries: int = 1,
    ) -> None:
        self._settings = settings or Settings(_env_file=None)
        self._transport = transport
        self._circuit_breaker = circuit_breaker or CircuitBreaker()
        self._calibrator = calibrator if calibrator is not None else EstimateCalibrator()
        self._tokenizer = tokenizer
        self._temperature = float(temperature)
        self._max_retries = max(0, int(max_retries))
        self._daily_spend_usd = 0.0
        self._spend_lock = threading.Lock()
        self._tls = threading.local()

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        return self._circuit_breaker

    @property
    def calibrator(self) -> EstimateCalibrator:
        return self._calibrator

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

    def _is_external_endpoint(self) -> bool:
        return not is_trusted_local_host(
            self._settings.dm_llm_base_url,
            self._settings.trusted_local_hosts(),
        )

    def _enforce_egress_guard(
        self,
        *,
        observer: LedgerAttemptObserver | None,
        stage: StepStage,
        operation: str,
    ) -> None:
        if self._is_external_endpoint() and not self._settings.dm_allow_external_manual_egress:
            host = urlsplit(self._settings.dm_llm_base_url).hostname or "<unknown>"
            msg = (
                f"External LLM host '{host}' blocked: DM_ALLOW_EXTERNAL_MANUAL_EGRESS=0 "
                "permits only trusted local or private-network hosts."
            )
            if observer is not None:
                observer.on_policy_blocked(
                    provider_name=self._settings.dm_llm_provider,
                    model=self._settings.dm_llm_model,
                    wire_mode="tools",
                    stage=stage,
                    operation=operation,
                    reason="egress_blocked",
                    error_message=msg,
                )
            self._circuit_breaker.record_non_tripping_error()
            raise EgressBlockedError(msg)

    def _dispatch_with_cancel(
        self,
        *,
        client: httpx.Client,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: float,
        cancel_event: threading.Event | None,
    ) -> httpx.Response:
        if cancel_event is not None and cancel_event.is_set():
            raise LLMCancelledError("LLM request cancelled before dispatch.")
        if timeout_s <= 0.0:
            raise LLMTimeoutError("LLM request exceeded remaining deadline.", timeout_kind="turn_deadline")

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

        wall_deadline = time.monotonic() + timeout_s
        while not done.is_set():
            if cancel_event is not None and cancel_event.is_set():
                try:
                    client.close()
                except Exception:
                    pass
                raise LLMCancelledError("LLM request cancelled while in flight.")
            rem = wall_deadline - time.monotonic()
            if rem <= 0.0:
                try:
                    client.close()
                except Exception:
                    pass
                raise LLMTimeoutError(
                    f"LLM request timed out after {timeout_s:.2f}s.",
                    timeout_kind="read",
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
            fn_block = entry.get("function") if isinstance(entry.get("function"), Mapping) else entry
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
            raise LLMCancelledError("LLM request cancelled before dispatch.")

        # 3. Circuit breaker check.
        if not self._circuit_breaker.allow_request():
            raise LLMUnavailableError("LLM circuit breaker is open after repeated upstream failures.")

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

        # 5. Enforce per-turn call/token caps and daily USD spend cap pre-HTTP.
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

        with self._spend_lock:
            daily_cap = self._settings.dm_llm_daily_budget_usd
            if daily_cap > 0.0 and self._daily_spend_usd >= daily_cap:
                self._circuit_breaker.record_non_tripping_error()
                raise BudgetExhaustedError(
                    f"Daily LLM budget exhausted (${self._daily_spend_usd:.4f} >= ${daily_cap:.4f}).",
                    reason="daily_budget_usd",
                )

        eff_timeout = min(float(timeout_s), float(self._settings.dm_llm_timeout_seconds))
        if eff_turn_deadline is not None:
            rem_turn = eff_turn_deadline - time.monotonic()
            if rem_turn <= 0.0:
                raise LLMTimeoutError("Turn deadline expired before LLM dispatch.", timeout_kind="turn_deadline")
            eff_timeout = min(eff_timeout, rem_turn)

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

        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            if eff_cancel is not None and eff_cancel.is_set():
                raise LLMCancelledError("LLM request cancelled before attempt.")
            if eff_turn_deadline is None:
                rem_call = eff_timeout
            else:
                rem_call = min(eff_timeout, eff_turn_deadline - time.monotonic())
            if rem_call <= 0.0:
                raise LLMTimeoutError("Deadline expired before retry.", timeout_kind="turn_deadline")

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
                        stage=eff_stage,
                        operation=eff_op,
                    )
                except LedgerBudgetExceededError as exc:
                    self._circuit_breaker.record_non_tripping_error()
                    raise BudgetExhaustedError(str(exc), reason=exc.reason or "budget_exhausted") from exc

            t0 = time.monotonic()
            http_timeout = httpx.Timeout(
                connect=min(5.0, rem_call),
                read=rem_call,
                write=min(5.0, rem_call),
                pool=min(5.0, rem_call),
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
                        timeout_s=rem_call,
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
                t_kind = exc.timeout_kind if isinstance(exc, LLMTimeoutError) else "read"
                if observer is not None and obs_handle is not None:
                    observer.on_attempt_end(
                        obs_handle,
                        outcome="timeout",
                        error_code=f"timeout_{t_kind}",
                        error_message=TelemetrySanitizer.redact_text(str(exc)),
                    )
                last_exc = LLMTimeoutError(f"LLM request timed out ({t_kind}).", timeout_kind=t_kind)
                if attempt < self._max_retries:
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
                last_exc = LLMUnavailableError(f"Transport error contacting LLM: {type(exc).__name__}")
                if attempt < self._max_retries:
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
                last_exc = LLMUnavailableError(f"Upstream LLM HTTP {resp.status_code}")
                if attempt < self._max_retries:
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
                raise LLMUnavailableError(f"Redirects are disabled (HTTP {resp.status_code}).")

            if 400 <= resp.status_code < 500:
                self._circuit_breaker.record_non_tripping_error()
                if observer is not None and obs_handle is not None:
                    observer.on_attempt_end(
                        obs_handle,
                        outcome="http_error",
                        http_status=resp.status_code,
                        error_code=f"HTTP_{resp.status_code}",
                    )
                raise LLMUnavailableError(f"Client error from LLM provider (HTTP {resp.status_code}).")

            if resp.status_code >= 500:
                self._circuit_breaker.record_upstream_failure()
                if observer is not None and obs_handle is not None:
                    observer.on_attempt_end(
                        obs_handle,
                        outcome="http_error",
                        http_status=resp.status_code,
                        error_code=f"HTTP_{resp.status_code}",
                    )
                raise LLMUnavailableError(f"Upstream LLM server error (HTTP {resp.status_code}).")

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
                raise LLMSchemaError("Malformed JSON response body from LLM.", latency_ms=latency_ms) from exc

            if not isinstance(body, dict):
                if observer is not None and obs_handle is not None:
                    observer.on_attempt_end(
                        obs_handle,
                        outcome="malformed_body",
                        http_status=resp.status_code,
                        error_code="malformed_body",
                    )
                raise LLMSchemaError("LLM HTTP response body must be a JSON object.", latency_ms=latency_ms)

            self._circuit_breaker.record_success()
            parsed_usage = parse_provider_usage(body.get("usage"))
            prompt_tok, completion_tok, usage_source, _ = parsed_usage.to_contract_usage()

            if parsed_usage.valid_input and parsed_usage.reported_input_tokens is not None and raw_uncalibrated_in > 0:
                self._calibrator.record_observation(
                    estimated_tokens=raw_uncalibrated_in,
                    observed_tokens=parsed_usage.reported_input_tokens,
                )

            choices = body.get("choices")
            choice0 = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else {}
            message = choice0.get("message") if isinstance(choice0.get("message"), Mapping) else {}
            raw_content = message.get("content")
            content = raw_content if isinstance(raw_content, str) else ""
            finish_reason = str(choice0.get("finish_reason") or "stop")
            tool_calls = self._parse_tool_calls(message)

            if observer is not None and obs_handle is not None:
                settled = observer.on_attempt_end(
                    obs_handle,
                    outcome="ok",
                    http_status=resp.status_code,
                    raw_usage=body.get("usage"),
                    raw_timings=body.get("timings"),
                    finish_reason=finish_reason,
                )
                if settled.actual_cost_usd is not None:
                    with self._spend_lock:
                        self._daily_spend_usd += settled.actual_cost_usd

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
