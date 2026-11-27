"""Pure-stdlib observation hooks connecting LLM and tool pipelines to ScenarioLedger."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .estimation import ExactTokenizer
from .ledger import ScenarioLedger
from .types import (
    AttemptKind,
    AttemptOutcome,
    AttemptRole,
    BudgetReservationEvent,
    EmbeddingMode,
    LLMAttemptEvent,
    StepStage,
    ToolStatus,
    WireMode,
)
from .usage import ContractUsageSource, parse_provider_usage


@dataclass(frozen=True)
class AttemptHandle:
    """Opaque reservation handle passed between on_attempt_start and on_attempt_end."""

    reservation: BudgetReservationEvent
    attempt: LLMAttemptEvent


class LedgerAttemptObserver:
    """Stdlib observer translating LLM attempt lifecycle callbacks into ScenarioLedger events."""

    def __init__(
        self,
        ledger: ScenarioLedger,
        *,
        default_stage: StepStage = "answer_generation",
        default_operation: str = "complete_with_tools",
        turn_id: str | None = None,
        context_window_limit: int | None = None,
        tokenizer: ExactTokenizer | None = None,
        require_tariff_for_external: bool = True,
    ) -> None:
        self.ledger = ledger
        self.default_stage: StepStage = default_stage
        self.default_operation = default_operation
        self.turn_id = turn_id
        self.context_window_limit = context_window_limit
        self.tokenizer = tokenizer
        self.require_tariff_for_external = require_tariff_for_external

    def on_policy_blocked(
        self,
        *,
        provider_name: str,
        model: str,
        model_version: str = "unspecified",
        role: AttemptRole = "primary",
        wire_mode: WireMode = "unknown",
        stage: StepStage | None = None,
        operation: str | None = None,
        reason: str = "external_manual_egress_blocked",
        error_message: str | None = None,
    ) -> LLMAttemptEvent:
        return self.ledger.record_llm_policy_blocked(
            stage=stage or self.default_stage,
            operation=operation or self.default_operation,
            provider_name=provider_name,
            model=model,
            model_version=model_version,
            wire_mode=wire_mode,
            role=role,
            reason=reason,
            error_message=error_message,
            turn_id=self.turn_id,
        )

    def on_attempt_start(
        self,
        *,
        provider_name: str,
        model: str,
        model_version: str = "unspecified",
        role: AttemptRole = "primary",
        attempt_kind: AttemptKind = "initial",
        wire_mode: WireMode = "tools",
        is_external: bool = False,
        messages: Sequence[Mapping[str, Any]] | None = None,
        json_schema: Mapping[str, Any] | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        schema_billed_in_prompt: bool = False,
        max_output_tokens: int = 1024,
        remaining_deadline_ms: int = 60_000,
        call_envelope_id: str | None = None,
        call_elapsed_ms: int = 0,
        stage: StepStage | None = None,
        operation: str | None = None,
        prompt_id: str | None = None,
        prompt_version: str | None = None,
    ) -> AttemptHandle:
        resolved_stage: StepStage = stage or self.default_stage
        if attempt_kind in ("repair", "repair_retry") and stage is None:
            resolved_stage = "retry_correction"
        elif role == "fallback" and stage is None:
            resolved_stage = "fallback_execution"
        res, att = self.ledger.reserve_llm_attempt(
            stage=resolved_stage,
            operation=operation or self.default_operation,
            provider_name=provider_name,
            model=model,
            model_version=model_version,
            wire_mode=wire_mode,
            role=role,
            attempt_kind=attempt_kind,
            is_external=is_external,
            messages=messages,
            json_schema=json_schema,
            tools=tools,
            schema_billed_in_prompt=schema_billed_in_prompt,
            context_window_limit=self.context_window_limit,
            tokenizer=self.tokenizer,
            max_output_tokens=max_output_tokens,
            remaining_deadline_ms=remaining_deadline_ms,
            call_envelope_id=call_envelope_id,
            call_elapsed_ms=call_elapsed_ms,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            turn_id=self.turn_id,
            require_tariff_for_external=self.require_tariff_for_external,
        )
        return AttemptHandle(reservation=res, attempt=att)

    def on_attempt_end(
        self,
        handle: AttemptHandle,
        *,
        outcome: AttemptOutcome,
        http_status: int | None = None,
        raw_usage: Any = None,
        raw_timings: Any = None,
        finish_reason: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> LLMAttemptEvent:
        return self.ledger.settle_llm_attempt(
            handle.reservation,
            handle.attempt,
            outcome=outcome,
            http_status=http_status,
            raw_usage=raw_usage,
            raw_timings=raw_timings,
            finish_reason=finish_reason,
            error_code=error_code,
            error_message=error_message,
        )


def attempt_event_to_record_dict(
    att: LLMAttemptEvent,
    *,
    chat_id: str,
) -> dict[str, Any]:
    """Convert an LLMAttemptEvent to a plain dictionary matching AttemptRecord fields.

    Preserves None for all token and cost fields whenever usage is unknown.
    """
    usage_source: ContractUsageSource
    if att.usage_status in ("unknown_missing", "unknown_invalid"):
        usage_source = att.usage_status
        prompt_tokens = None
        completion_tokens = None
        embedding_tokens = None
        llm_cost_usd = None
        embedding_cost_usd = None
        accounting_complete = False
    elif att.usage_status == "complete":
        usage_source = "provider_observed"
        prompt_tokens = att.reported_input_tokens
        completion_tokens = att.reported_output_tokens
        embedding_tokens = None
        llm_cost_usd = att.actual_cost_usd
        embedding_cost_usd = None
        accounting_complete = att.actual_cost_usd is not None
    elif att.usage_status == "partial":
        usage_source = "provider_observed"
        prompt_tokens = att.reported_input_tokens
        completion_tokens = att.reported_output_tokens
        embedding_tokens = None
        llm_cost_usd = None
        embedding_cost_usd = None
        accounting_complete = False
    else:
        parsed = parse_provider_usage(None)
        prompt_tokens, completion_tokens, usage_source, accounting_complete = parsed.to_contract_usage()
        embedding_tokens = None
        llm_cost_usd = None
        embedding_cost_usd = None

    return {
        "attempt_id": att.event_id,
        "chat_id": chat_id,
        "scenario_id": att.scenario_id,
        "correlation_id": att.correlation_id,
        "step_kind": att.stage,
        "provider": att.provider_name,
        "model": att.model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "embedding_tokens": embedding_tokens,
        "llm_cost_usd": llm_cost_usd,
        "embedding_cost_usd": embedding_cost_usd,
        "usage_source": usage_source,
        "accounting_complete": accounting_complete,
        "latency_ms": max(0, att.latency_ms),
        "succeeded": att.outcome == "ok",
        "error_code": att.error_code,
        "created_at": att.recorded_at_utc,
    }


@contextmanager
def record_tool_step(
    ledger: ScenarioLedger,
    *,
    stage: StepStage,
    tool_name: str,
    turn_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    emit_lexical_embedding: bool = False,
    embedding_mode: EmbeddingMode = "lexical_zero",
) -> Iterator[dict[str, Any]]:
    """Context manager recording monotonic duration and sanitized metadata for one tool step."""
    start_ns = ledger.clock.monotonic_ns()
    extra_meta: dict[str, Any] = dict(metadata or {})
    status: ToolStatus = "ok"
    http_status: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    try:
        yield extra_meta
        raw_http = extra_meta.pop("_http_status", None)
        if type(raw_http) is int:
            http_status = raw_http
        raw_status = extra_meta.pop("_status", None)
        if raw_status in ("ok", "error", "blocked", "cancelled", "timeout"):
            status = raw_status
    except Exception as exc:
        status = "timeout" if "timeout" in type(exc).__name__.lower() else "error"
        error_code = type(exc).__name__
        error_message = str(exc)
        raise
    finally:
        end_ns = ledger.clock.monotonic_ns()
        ledger.record_tool_call(
            stage=stage,
            tool_name=tool_name,
            status=status,
            started_mono_ns=start_ns,
            ended_mono_ns=end_ns,
            http_status=http_status,
            error_code=error_code,
            error_message=error_message,
            metadata=extra_meta,
            turn_id=turn_id,
        )
        if emit_lexical_embedding:
            ledger.record_query_embedding(
                embedding_mode=embedding_mode,
                query_count=1,
                started_mono_ns=start_ns,
                ended_mono_ns=start_ns,
                turn_id=turn_id,
            )
