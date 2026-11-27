"""Core types, monotonic clocks, and exceptions for the stdlib economics ledger.

Invariants:
  - Pure Python standard library only.
  - Unknown/missing token counts and unpriced models remain None rather than 0 or $0.00.
  - Raw prompts, manual excerpts, and secrets are excluded from telemetry records.
  - Durations are derived from monotonic nanoseconds.
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

MAX_SANE_TOKENS = 10_000_000
BUDGET_COST_EPSILON = 1e-12
LEDGER_SCHEMA_VERSION = "dm.economics_ledger.v1"

StepStage = Literal[
    "ml_diagnosis",
    "policy_gate",
    "tool_selection",
    "rag_search",
    "query_embedding",
    "evidence_verification",
    "answer_generation",
    "ticket_drafting",
    "retry_correction",
    "fallback_execution",
    "toir_submission",
]

AttemptRole = Literal["primary", "fallback"]
AttemptKind = Literal["initial", "retry", "repair", "repair_retry", "fallback"]
WireMode = Literal["tools", "json_schema", "json_object", "none", "unknown"]
AttemptOutcome = Literal[
    "reserved",
    "ok",
    "schema_error",
    "malformed_body",
    "http_retryable",
    "http_error",
    "timeout",
    "transport_error",
    "cancelled",
    "budget_rejected",
    "policy_blocked",
]
ToolStatus = Literal["ok", "error", "blocked", "cancelled", "timeout"]
UsageStatus = Literal["complete", "partial", "unknown_missing", "unknown_invalid", "not_applicable"]
UsageProvenance = Literal[
    "provider_observed",
    "provider_partial",
    "estimated_fallback",
    "lexical_zero",
    "unknown",
    "not_applicable",
]
BillingMode = Literal[
    "token_api",
    "local_gpu_amortization_energy",
    "local_gpu_rental",
    "embedding_api",
    "lexical_zero",
]
TariffStatus = Literal[
    "authoritative_verified",
    "provisional_local_estimate",
    "provisional_parametric_band",
    "unpriced_unknown",
]
CostBasis = Literal[
    "observed_tokens",
    "observed_latency_compute",
    "partial_tokens_only",
    "estimated_proxy",
    "unknown_unreported_usage",
    "unknown_missing_tariff",
    "not_applicable_zero",
]
EmbeddingMode = Literal["lexical_zero", "local_embedding", "api_embedding"]
DataMode = Literal["fixture", "local_llm", "customer_unverified", "customer_verified"]
CurrencyCode = Literal["USD", "RUB"]
EstimateBoundBasis = Literal["heuristic_script_aware", "empirical_calibrated", "exact_tokenizer"]


class EconomicsError(RuntimeError):
    """Base exception for economics and telemetry accounting."""

    def __init__(self, message: str, *, reason: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason


class LedgerBudgetExceededError(EconomicsError):
    """Raised pre-dispatch when a request exceeds configured call, token, window, or spend limits."""


class LedgerFinalizedError(EconomicsError):
    """Raised when attempting to mutate a finalized ledger or apply a conflicting settlement."""


class PricingConfigError(EconomicsError):
    """Raised when a pricing configuration is malformed or missing required fields."""


class TelemetryPolicyError(EconomicsError):
    """Raised when a telemetry safety or accounting invariant is violated."""


def is_valid_token_count(raw: Any, *, max_tokens: int = MAX_SANE_TOKENS) -> bool:
    """Return True only for exact non-bool integers within [0, max_tokens]."""
    return type(raw) is int and 0 <= raw <= max_tokens


def require_non_bool_int(name: str, value: Any, *, min_value: int = 0) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an exact int (not bool/float), got {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def require_finite_non_neg_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number (not bool), got {type(value).__name__}")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflowed IEEE 754 float range") from exc
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if val < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {val}")
    return val


def checked_finite_add(name: str, left: float, right: float) -> float:
    if not math.isfinite(left) or not math.isfinite(right):
        raise ValueError(f"{name} received non-finite operand: left={left!r}, right={right!r}")
    total = left + right
    if not math.isfinite(total):
        raise ValueError(f"{name} overflowed IEEE 754 float range: {left!r} + {right!r}")
    return total


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class MonotonicClock(Protocol):
    """Monotonic nanosecond clock interface for elapsed latency measurement."""

    def monotonic_ns(self) -> int: ...


class SystemMonotonicClock:
    """System monotonic clock backed by time.monotonic_ns()."""

    def monotonic_ns(self) -> int:
        return time.monotonic_ns()


@dataclass
class FakeMonotonicClock:
    """Deterministic monotonic clock for testing."""

    now_ns: int = 1_000_000_000

    def monotonic_ns(self) -> int:
        return self.now_ns

    def advance_ms(self, ms: int) -> int:
        safe_ms = require_non_bool_int("ms", ms, min_value=0)
        self.now_ns += safe_ms * 1_000_000
        return self.now_ns

    def advance_ns(self, ns: int) -> int:
        safe_ns = require_non_bool_int("ns", ns, min_value=0)
        self.now_ns += safe_ns
        return self.now_ns


@dataclass(frozen=True)
class CorrelationContext:
    """Secret-free correlation metadata linking a diagnostic workflow scenario."""

    correlation_id: str = field(default_factory=lambda: f"corr-{uuid.uuid4().hex[:12]}")
    scenario_id: str = field(default_factory=lambda: f"scen-{uuid.uuid4().hex[:12]}")
    session_id: str = "chat-default"
    turn_id: str | None = None
    vehicle_id: str | None = None
    check_session_id: str | None = None
    engine_group: str | None = None
    context_version: int = 1
    data_mode: DataMode = "fixture"

    def with_turn(self, turn_id: str) -> CorrelationContext:
        return CorrelationContext(
            correlation_id=self.correlation_id,
            scenario_id=self.scenario_id,
            session_id=self.session_id,
            turn_id=turn_id,
            vehicle_id=self.vehicle_id,
            check_session_id=self.check_session_id,
            engine_group=self.engine_group,
            context_version=self.context_version,
            data_mode=self.data_mode,
        )


@dataclass(frozen=True)
class BudgetLimits:
    """Per-turn and per-scenario safety caps enforced atomically before dispatch."""

    max_tool_calls: int = 20
    max_llm_attempts: int = 8
    max_total_tokens: int = 40_000
    max_cost_usd: float | None = 10.0
    settle_completed_reserves: bool = True

    def __post_init__(self) -> None:
        require_non_bool_int("max_tool_calls", self.max_tool_calls, min_value=1)
        require_non_bool_int("max_llm_attempts", self.max_llm_attempts, min_value=1)
        require_non_bool_int("max_total_tokens", self.max_total_tokens, min_value=1)
        if self.max_cost_usd is not None:
            require_finite_non_neg_float("max_cost_usd", self.max_cost_usd)


@dataclass(frozen=True)
class TokenEstimate:
    """Structured script-aware pre-call token estimate storing zero raw prompt text."""

    estimated_input_tokens: int
    estimated_output_tokens: int
    bound_basis: EstimateBoundBasis
    is_provable_upper_bound: bool
    safety_multiplier: float = 1.0
    tokenizer_id: str | None = None
    system_tokens_est: int = 0
    history_context_tokens_est: int = 0
    manual_evidence_tokens_est: int = 0
    user_query_tokens_est: int = 0
    tool_schema_tokens_est: int = 0
    framing_tokens_est: int = 0
    cyrillic_char_ratio: float = 0.0
    context_window_limit: int | None = None
    context_utilization_ratio: float | None = None
    context_overflow_risk: bool = False
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_non_bool_int("estimated_input_tokens", self.estimated_input_tokens, min_value=0)
        require_non_bool_int("estimated_output_tokens", self.estimated_output_tokens, min_value=0)
        if self.is_provable_upper_bound and (self.bound_basis != "exact_tokenizer" or not self.tokenizer_id):
            raise ValueError(
                "TokenEstimate cannot claim is_provable_upper_bound=True without an exact tokenizer."
            )

    @property
    def estimated_total_tokens(self) -> int:
        return self.estimated_input_tokens + self.estimated_output_tokens


@dataclass
class BudgetReservationEvent:
    """Audit record of a pre-call budget admission decision."""

    seq: int
    kind: Literal["tool", "llm", "embedding"]
    stage: StepStage
    target: str
    provider_name: str | None
    model: str | None
    attempt_kind: AttemptKind | None
    reserved_input_tokens: int
    reserved_output_tokens: int
    reserved_total_tokens: int
    reserved_latency_ms: int
    reserved_cost_usd: float | None
    accepted: bool
    rejection_reason: str | None = None
    settled: bool = False
    settled_tokens: int | None = None
    settled_cost_usd: float | None = None
    provider_usage_complete: bool | None = None
    recorded_at_utc: str = field(default_factory=utc_now_iso)


@dataclass
class ToolCallEvent:
    """Monotonic-timed record of a non-LLM tool call."""

    event_id: str
    seq: int
    correlation_id: str
    scenario_id: str
    turn_id: str | None
    stage: StepStage
    tool_name: str
    status: ToolStatus
    started_mono_ns: int
    ended_mono_ns: int
    duration_ms: int
    attempts: int = 1
    http_status: int | None = None
    error_code: str | None = None
    error_summary: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    recorded_at_utc: str = field(default_factory=utc_now_iso)


@dataclass
class EmbeddingCallEvent:
    """Explicit query embedding record (0 tokens / $0.00 for lexical retrieval; None when unknown)."""

    event_id: str
    seq: int
    correlation_id: str
    scenario_id: str
    turn_id: str | None
    stage: StepStage
    embedding_mode: EmbeddingMode
    provider_name: str
    model: str
    query_count: int
    usage_status: UsageStatus
    reported_tokens: int | None
    estimated_tokens: int | None
    started_mono_ns: int
    ended_mono_ns: int
    duration_ms: int
    tariff_id: str | None
    tariff_status: TariffStatus
    cost_basis: CostBasis
    actual_cost_usd: float | None
    estimated_cost_usd: float | None
    recorded_at_utc: str = field(default_factory=utc_now_iso)


@dataclass
class LLMAttemptEvent:
    """Privacy-safe record of one physical or pre-dispatch LLM attempt."""

    event_id: str
    seq: int
    attempt_seq: int
    call_envelope_id: str | None
    correlation_id: str
    scenario_id: str
    turn_id: str | None
    stage: StepStage
    operation: str
    provider_name: str
    model: str
    model_version: str
    wire_mode: WireMode
    role: AttemptRole
    attempt_kind: AttemptKind
    dispatched: bool
    outcome: AttemptOutcome
    started_mono_ns: int
    ended_mono_ns: int | None = None
    latency_ms: int = 0
    http_status: int | None = None
    prompt_id: str | None = None
    prompt_version: str | None = None
    prompt_hash: str | None = None
    reservation_seq: int | None = None
    reserved_input_tokens: int = 0
    reserved_output_tokens: int = 0
    reserved_latency_ms: int = 0
    reserved_cost_usd: float | None = None
    estimate_bound_basis: EstimateBoundBasis | None = None
    estimate_is_provable_bound: bool = False
    cyrillic_char_ratio: float | None = None
    context_utilization_ratio: float | None = None
    usage_status: UsageStatus = "unknown_missing"
    usage_provenance: UsageProvenance = "unknown"
    reported_input_tokens: int | None = None
    reported_output_tokens: int | None = None
    reported_cached_input_tokens: int | None = None
    reported_total_tokens: int | None = None
    usage_zero_explicit: bool = False
    estimated_input_tokens: int | None = None
    estimated_output_tokens: int | None = None
    finish_reason: str | None = None
    prompt_ms: float | None = None
    predicted_ms: float | None = None
    tokens_per_second: float | None = None
    pricing_config_version: str | None = None
    tariff_id: str | None = None
    billing_mode: BillingMode | None = None
    tariff_status: TariffStatus = "unpriced_unknown"
    cost_basis: CostBasis = "unknown_unreported_usage"
    actual_cost_usd: float | None = None
    partial_observed_cost_usd: float | None = None
    estimated_cost_usd: float | None = None
    upper_bound_cost_usd: float | None = None
    under_reserved: bool = False
    settled: bool = False
    error_code: str | None = None
    error_summary: str | None = None
    recorded_at_utc: str = field(default_factory=utc_now_iso)
