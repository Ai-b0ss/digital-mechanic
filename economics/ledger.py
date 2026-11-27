"""Thread-safe full-cycle ScenarioLedger and ConcurrentLedgerRegistry.

Invariants:
  - Pure Python stdlib only.
  - Monotonic nanosecond timing for every recorded event.
  - Zero raw prompts, manual excerpts, or secrets persisted in any event or summary.
  - Two-phase atomic reserve/settle budget accounting.
  - Unknown usage and unpriced models remain None rather than 0 or $0.00.
  - Idempotent settlement and finalization across concurrent traces.
"""

from __future__ import annotations

import copy
import json
import math
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .estimation import EstimateCalibrator, ExactTokenizer, estimate_request_tokens
from .pricing import ModelTariff, PricingRegistry, build_default_pricing_config
from .redaction import TelemetrySanitizer
from .types import (
    BUDGET_COST_EPSILON,
    LEDGER_SCHEMA_VERSION,
    AttemptKind,
    AttemptOutcome,
    AttemptRole,
    BudgetLimits,
    BudgetReservationEvent,
    CorrelationContext,
    CostBasis,
    EmbeddingCallEvent,
    EmbeddingMode,
    LedgerBudgetExceededError,
    LedgerFinalizedError,
    LLMAttemptEvent,
    MonotonicClock,
    StepStage,
    SystemMonotonicClock,
    TariffStatus,
    TokenEstimate,
    ToolCallEvent,
    ToolStatus,
    UsageStatus,
    WireMode,
    checked_finite_add,
    require_non_bool_int,
    utc_now_iso,
)
from .usage import parse_provider_timings, parse_provider_usage


def _is_clean_http200(http_status: int | None, outcome: AttemptOutcome) -> bool:
    return http_status == 200 and outcome in ("ok", "schema_error", "malformed_body")


def _duration_ms(start_ns: int, end_ns: int) -> int:
    return max(0, (end_ns - start_ns) // 1_000_000)


class ScenarioLedger:
    """Thread-safe full-cycle telemetry, budget, and cost ledger for one scenario."""

    def __init__(
        self,
        *,
        context: CorrelationContext | None = None,
        pricing: PricingRegistry | None = None,
        budget_limits: BudgetLimits | None = None,
        clock: MonotonicClock | None = None,
        calibrator: EstimateCalibrator | None = None,
        scenario_kind: str = "diagnostic_workflow",
    ) -> None:
        raw_ctx = context or CorrelationContext()
        self.context = CorrelationContext(
            correlation_id=TelemetrySanitizer.sanitize_correlation_id(raw_ctx.correlation_id, fallback_prefix="corr")
            or f"corr-{uuid.uuid4().hex[:12]}",
            scenario_id=TelemetrySanitizer.sanitize_correlation_id(raw_ctx.scenario_id, fallback_prefix="scen")
            or f"scen-{uuid.uuid4().hex[:12]}",
            session_id=TelemetrySanitizer.sanitize_correlation_id(raw_ctx.session_id, fallback_prefix="sess")
            or "chat-default",
            turn_id=TelemetrySanitizer.sanitize_correlation_id(raw_ctx.turn_id, fallback_prefix="turn"),
            vehicle_id=TelemetrySanitizer.sanitize_correlation_id(raw_ctx.vehicle_id, fallback_prefix="veh"),
            check_session_id=TelemetrySanitizer.sanitize_correlation_id(
                raw_ctx.check_session_id, fallback_prefix="chk"
            ),
            engine_group=TelemetrySanitizer.sanitize_correlation_id(raw_ctx.engine_group, fallback_prefix="grp"),
            context_version=require_non_bool_int("context_version", raw_ctx.context_version, min_value=0),
            data_mode=raw_ctx.data_mode,
        )
        self.scenario_kind = (
            TelemetrySanitizer.sanitize_correlation_id(scenario_kind, fallback_prefix="kind") or "workflow"
        )
        self.pricing = pricing or PricingRegistry(build_default_pricing_config())
        self.limits = budget_limits or BudgetLimits()
        self.clock: MonotonicClock = clock or SystemMonotonicClock()
        self.calibrator = calibrator

        self.started_at_utc = utc_now_iso()
        self.started_mono_ns = self.clock.monotonic_ns()
        self.ended_at_utc: str | None = None
        self.ended_mono_ns: int | None = None
        self.final_status: str = "in_progress"

        self.tool_events: list[ToolCallEvent] = []
        self.embedding_events: list[EmbeddingCallEvent] = []
        self.llm_attempts: list[LLMAttemptEvent] = []
        self.reservations: list[BudgetReservationEvent] = []

        self.tool_calls_count: int = 0
        self.rejected_tool_calls: int = 0
        self.rejected_llm_calls: int = 0
        self.gross_reserved_attempts: int = 0
        self.gross_reserved_input_tokens: int = 0
        self.gross_reserved_output_tokens: int = 0
        self.gross_reserved_tokens: int = 0
        self.gross_reserved_cost_usd: float = 0.0
        self.effective_committed_tokens: int = 0
        self.effective_committed_cost_usd: float = 0.0
        self.post_settlement_overrun: bool = False

        self._lock = threading.RLock()
        self._event_seq: int = 0
        self._attempt_seq: int = 0
        self._local_deadline_envelopes_ms: dict[str, int] = {}
        self._attempt_commit_state: dict[int, tuple[int, float, int]] = {}
        self._attempt_raw_input_est: dict[int, int] = {}
        self._settlement_fingerprints: dict[int, tuple[Any, ...]] = {}
        self._finalized: bool = False
        self._finalized_summary: dict[str, Any] | None = None

    @property
    def is_finalized(self) -> bool:
        with self._lock:
            return self._finalized

    def _require_mutable(self, op: str) -> None:
        if self._finalized:
            raise LedgerFinalizedError(
                f"Cannot perform '{op}' on finalized ScenarioLedger ({self.context.scenario_id})."
            )

    def _next_event_seq(self) -> int:
        self._event_seq += 1
        return self._event_seq

    def _next_attempt_seq(self) -> int:
        self._attempt_seq += 1
        return self._attempt_seq

    def _next_res_seq(self) -> int:
        return len(self.reservations) + 1

    def _make_event_id(self, prefix: str) -> str:
        return f"{prefix}-{self.context.scenario_id[-6:]}-{self._event_seq:04d}"

    def _resolve_turn_id(self, turn_id: str | None) -> str | None:
        if turn_id is not None:
            return TelemetrySanitizer.sanitize_correlation_id(turn_id, fallback_prefix="turn")
        return self.context.turn_id

    def record_tool_call(
        self,
        *,
        stage: StepStage,
        tool_name: str,
        status: ToolStatus,
        started_mono_ns: int,
        ended_mono_ns: int | None = None,
        attempts: int = 1,
        http_status: int | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        turn_id: str | None = None,
        enforce_budget: bool = True,
    ) -> ToolCallEvent:
        """Record a non-LLM tool invocation with monotonic duration and sanitized metadata."""
        with self._lock:
            self._require_mutable("record_tool_call")
            safe_attempts = require_non_bool_int("attempts", attempts, min_value=0)
            end_ns = ended_mono_ns if ended_mono_ns is not None else self.clock.monotonic_ns()
            dur_ms = _duration_ms(started_mono_ns, end_ns)

            if enforce_budget and self.tool_calls_count >= self.limits.max_tool_calls:
                self.rejected_tool_calls += 1
                self.reservations.append(
                    BudgetReservationEvent(
                        seq=self._next_res_seq(),
                        kind="tool",
                        stage=stage,
                        target=tool_name,
                        provider_name=None,
                        model=None,
                        attempt_kind=None,
                        reserved_input_tokens=0,
                        reserved_output_tokens=0,
                        reserved_total_tokens=0,
                        reserved_latency_ms=0,
                        reserved_cost_usd=0.0,
                        accepted=False,
                        rejection_reason="max_tool_calls",
                    )
                )
                raise LedgerBudgetExceededError(
                    f"Tool call budget exhausted ({self.tool_calls_count}/{self.limits.max_tool_calls}) "
                    f"at '{tool_name}'.",
                    reason="max_tool_calls",
                )

            if enforce_budget:
                self.tool_calls_count += 1
                self.reservations.append(
                    BudgetReservationEvent(
                        seq=self._next_res_seq(),
                        kind="tool",
                        stage=stage,
                        target=tool_name,
                        provider_name=None,
                        model=None,
                        attempt_kind=None,
                        reserved_input_tokens=0,
                        reserved_output_tokens=0,
                        reserved_total_tokens=0,
                        reserved_latency_ms=0,
                        reserved_cost_usd=0.0,
                        accepted=True,
                        settled=True,
                        settled_tokens=0,
                        settled_cost_usd=0.0,
                    )
                )

            seq = self._next_event_seq()
            ev = ToolCallEvent(
                event_id=self._make_event_id("tool"),
                seq=seq,
                correlation_id=self.context.correlation_id,
                scenario_id=self.context.scenario_id,
                turn_id=self._resolve_turn_id(turn_id),
                stage=stage,
                tool_name=tool_name,
                status=status,
                started_mono_ns=started_mono_ns,
                ended_mono_ns=end_ns,
                duration_ms=dur_ms,
                attempts=safe_attempts,
                http_status=http_status,
                error_code=TelemetrySanitizer.sanitize_correlation_id(error_code, fallback_prefix="err"),
                error_summary=TelemetrySanitizer.sanitize_error_summary(error_message),
                metadata=TelemetrySanitizer.sanitize_metadata(metadata),
            )
            self.tool_events.append(ev)
            return ev

    def record_query_embedding(
        self,
        *,
        embedding_mode: EmbeddingMode = "lexical_zero",
        provider_name: str = "local_lexical_rag",
        model: str = "bm25_plus",
        query_count: int = 1,
        raw_usage: Any = None,
        estimated_tokens: int | None = None,
        started_mono_ns: int | None = None,
        ended_mono_ns: int | None = None,
        turn_id: str | None = None,
    ) -> EmbeddingCallEvent:
        """Record query embedding usage (explicit 0 / $0.00 for lexical BM25+, None when unknown)."""
        with self._lock:
            self._require_mutable("record_query_embedding")
            safe_qcount = require_non_bool_int("query_count", query_count, min_value=0)
            start_ns = started_mono_ns if started_mono_ns is not None else self.clock.monotonic_ns()
            end_ns = ended_mono_ns if ended_mono_ns is not None else self.clock.monotonic_ns()
            dur_ms = _duration_ms(start_ns, end_ns)

            tariff = self.pricing.resolve(provider_name=provider_name, model=model, strict=False)
            if embedding_mode == "lexical_zero":
                usage_status: UsageStatus = "not_applicable"
                rep_tokens: int | None = 0
                est_tokens: int | None = 0
                actual_cost: float | None = 0.0
                est_cost: float | None = 0.0
                cost_basis: CostBasis = "not_applicable_zero"
                tariff_status: TariffStatus = tariff.tariff_status if tariff else "authoritative_verified"
                tariff_id: str | None = tariff.tariff_id if tariff else "lexical_bm25_zero_embedding"
            else:
                rep_tokens = None
                if isinstance(raw_usage, Mapping):
                    for key in ("prompt_tokens", "input_tokens", "total_tokens"):
                        raw_val = raw_usage.get(key)
                        if type(raw_val) is int and raw_val >= 0:
                            rep_tokens = raw_val
                            break
                elif type(raw_usage) is int and raw_usage >= 0:
                    rep_tokens = raw_usage

                est_tokens = (
                    require_non_bool_int("estimated_tokens", estimated_tokens, min_value=0)
                    if estimated_tokens is not None
                    else None
                )
                if rep_tokens is not None:
                    usage_status = "complete"
                elif raw_usage is None:
                    usage_status = "unknown_missing"
                else:
                    usage_status = "unknown_invalid"

                tariff_id = tariff.tariff_id if tariff else None
                tariff_status = tariff.tariff_status if tariff else "unpriced_unknown"
                actual_cost, cost_basis = self.pricing.price_llm_attempt_usd(
                    tariff=tariff,
                    input_tokens=rep_tokens,
                    output_tokens=0,
                    cached_input_tokens=0,
                    latency_ms=dur_ms,
                    allow_partial_tokens=False,
                )
                est_cost = None
                if actual_cost is None and est_tokens is not None and tariff is not None:
                    est_cost, _ = self.pricing.price_llm_attempt_usd(
                        tariff=tariff,
                        input_tokens=est_tokens,
                        output_tokens=0,
                        cached_input_tokens=0,
                        latency_ms=dur_ms,
                    )

            seq = self._next_event_seq()
            ev = EmbeddingCallEvent(
                event_id=self._make_event_id("emb"),
                seq=seq,
                correlation_id=self.context.correlation_id,
                scenario_id=self.context.scenario_id,
                turn_id=self._resolve_turn_id(turn_id),
                stage="query_embedding",
                embedding_mode=embedding_mode,
                provider_name=provider_name,
                model=model,
                query_count=safe_qcount,
                usage_status=usage_status,
                reported_tokens=rep_tokens,
                estimated_tokens=est_tokens,
                started_mono_ns=start_ns,
                ended_mono_ns=end_ns,
                duration_ms=dur_ms,
                tariff_id=tariff_id,
                tariff_status=tariff_status,
                cost_basis=cost_basis,
                actual_cost_usd=actual_cost,
                estimated_cost_usd=est_cost,
            )
            self.embedding_events.append(ev)
            return ev

    def _attempt_upper_bound_components(
        self,
        att: LLMAttemptEvent,
        tariff: ModelTariff | None,
    ) -> tuple[int, float | None]:
        if not att.dispatched:
            return 0, 0.0
        if tariff is None:
            obs_known = (att.reported_input_tokens or 0) + (att.reported_output_tokens or 0)
            return max(obs_known, att.reserved_input_tokens + att.reserved_output_tokens), None

        clean_200 = _is_clean_http200(att.http_status, att.outcome)
        if tariff.billing_mode == "token_api":
            if att.usage_status == "complete" and clean_200:
                assert att.reported_input_tokens is not None and att.reported_output_tokens is not None
                cost, _ = self.pricing.price_llm_attempt_usd(
                    tariff=tariff,
                    input_tokens=att.reported_input_tokens,
                    output_tokens=att.reported_output_tokens,
                    cached_input_tokens=att.reported_cached_input_tokens,
                    latency_ms=att.latency_ms,
                )
                return att.reported_input_tokens + att.reported_output_tokens, cost

            if att.usage_status == "partial":
                if clean_200:
                    ub_in = (
                        att.reported_input_tokens
                        if att.reported_input_tokens is not None
                        else att.reserved_input_tokens
                    )
                    ub_out = (
                        att.reported_output_tokens
                        if att.reported_output_tokens is not None
                        else att.reserved_output_tokens
                    )
                    ub_cached = att.reported_cached_input_tokens if att.reported_input_tokens is not None else 0
                else:
                    ub_in = max(att.reported_input_tokens or 0, att.reserved_input_tokens)
                    ub_out = max(att.reported_output_tokens or 0, att.reserved_output_tokens)
                    ub_cached = (
                        att.reported_cached_input_tokens
                        if (
                            att.reported_input_tokens is not None
                            and att.reported_input_tokens >= att.reserved_input_tokens
                        )
                        else 0
                    )
                comp_ub, _ = self.pricing.price_llm_attempt_usd(
                    tariff=tariff,
                    input_tokens=ub_in,
                    output_tokens=ub_out,
                    cached_input_tokens=ub_cached,
                    latency_ms=att.latency_ms,
                )
                obs_part = att.partial_observed_cost_usd or 0.0
                ub_c = max(obs_part, comp_ub or 0.0)
                obs_sum = (att.reported_input_tokens or 0) + (att.reported_output_tokens or 0)
                return max(obs_sum, ub_in + ub_out), round(ub_c, 8)

            res_cost, _ = self.pricing.price_llm_attempt_usd(
                tariff=tariff,
                input_tokens=att.reserved_input_tokens,
                output_tokens=att.reserved_output_tokens,
                cached_input_tokens=0,
                latency_ms=att.reserved_latency_ms,
            )
            ub_tokens = max(
                (att.reported_input_tokens or 0) + (att.reported_output_tokens or 0),
                att.reserved_input_tokens + att.reserved_output_tokens,
            )
            ub_cost = max(res_cost or 0.0, att.reserved_cost_usd or 0.0)
            return ub_tokens, round(ub_cost, 8)

        obs_cost = att.actual_cost_usd
        if att.usage_status == "complete" and att.latency_ms > 0 and clean_200 and obs_cost is not None:
            assert att.reported_input_tokens is not None and att.reported_output_tokens is not None
            return att.reported_input_tokens + att.reported_output_tokens, obs_cost

        res_cost = (
            self.pricing.price_llm_attempt_usd(
                tariff=tariff,
                input_tokens=0,
                output_tokens=0,
                cached_input_tokens=0,
                latency_ms=att.reserved_latency_ms,
            )[0]
            if att.reserved_latency_ms > 0
            else 0.0
        )
        ub_tokens = max(
            (att.reported_input_tokens or 0) + (att.reported_output_tokens or 0),
            att.reserved_input_tokens + att.reserved_output_tokens,
        )
        ub_cost = max(obs_cost or 0.0, res_cost or 0.0, att.reserved_cost_usd or 0.0)
        return ub_tokens, round(ub_cost, 8)

    def _record_budget_rejection(
        self,
        *,
        stage: StepStage,
        operation: str,
        provider_name: str,
        model: str,
        model_version: str,
        wire_mode: WireMode,
        role: AttemptRole,
        attempt_kind: AttemptKind,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        cost_usd: float | None,
        reason: str,
        tariff: ModelTariff | None,
        turn_id: str | None,
        estimate: TokenEstimate | None,
    ) -> None:
        self.rejected_llm_calls += 1
        res = BudgetReservationEvent(
            seq=self._next_res_seq(),
            kind="llm",
            stage=stage,
            target=f"{provider_name}/{model}",
            provider_name=provider_name,
            model=model,
            attempt_kind=attempt_kind,
            reserved_input_tokens=input_tokens,
            reserved_output_tokens=output_tokens,
            reserved_total_tokens=input_tokens + output_tokens,
            reserved_latency_ms=latency_ms,
            reserved_cost_usd=round(cost_usd, 10) if (cost_usd is not None and math.isfinite(cost_usd)) else None,
            accepted=False,
            rejection_reason=reason,
        )
        self.reservations.append(res)
        now_ns = self.clock.monotonic_ns()
        seq = self._next_event_seq()
        att = LLMAttemptEvent(
            event_id=self._make_event_id("llm"),
            seq=seq,
            attempt_seq=self._next_attempt_seq(),
            call_envelope_id=None,
            correlation_id=self.context.correlation_id,
            scenario_id=self.context.scenario_id,
            turn_id=self._resolve_turn_id(turn_id),
            stage=stage,
            operation=operation,
            provider_name=provider_name,
            model=model,
            model_version=model_version,
            wire_mode=wire_mode,
            role=role,
            attempt_kind=attempt_kind,
            dispatched=False,
            outcome="budget_rejected",
            started_mono_ns=now_ns,
            ended_mono_ns=now_ns,
            latency_ms=0,
            reservation_seq=res.seq,
            reserved_input_tokens=0,
            reserved_output_tokens=0,
            reserved_latency_ms=0,
            reserved_cost_usd=0.0,
            estimate_bound_basis=estimate.bound_basis if estimate else None,
            estimate_is_provable_bound=estimate.is_provable_upper_bound if estimate else False,
            cyrillic_char_ratio=estimate.cyrillic_char_ratio if estimate else None,
            context_utilization_ratio=estimate.context_utilization_ratio if estimate else None,
            usage_status="not_applicable",
            usage_provenance="not_applicable",
            pricing_config_version=self.pricing.config.config_version,
            tariff_id=tariff.tariff_id if tariff else None,
            billing_mode=tariff.billing_mode if tariff else None,
            tariff_status=tariff.tariff_status if tariff else "unpriced_unknown",
            cost_basis="not_applicable_zero",
            actual_cost_usd=0.0,
            upper_bound_cost_usd=0.0,
            settled=True,
            error_code=reason,
            error_summary=f"Rejected by budget guard: {reason}",
        )
        self.llm_attempts.append(att)

    def record_llm_policy_blocked(
        self,
        *,
        stage: StepStage,
        operation: str,
        provider_name: str,
        model: str,
        model_version: str = "unspecified",
        wire_mode: WireMode = "unknown",
        role: AttemptRole = "primary",
        attempt_kind: AttemptKind = "initial",
        reason: str = "policy_blocked",
        error_message: str | None = None,
        turn_id: str | None = None,
    ) -> LLMAttemptEvent:
        """Record a zero-HTTP pre-dispatch policy block (such as blocked external manual egress)."""
        with self._lock:
            self._require_mutable("record_llm_policy_blocked")
            tariff = self.pricing.resolve(provider_name=provider_name, model=model, strict=False)
            now_ns = self.clock.monotonic_ns()
            seq = self._next_event_seq()
            att = LLMAttemptEvent(
                event_id=self._make_event_id("llm"),
                seq=seq,
                attempt_seq=self._next_attempt_seq(),
                call_envelope_id=None,
                correlation_id=self.context.correlation_id,
                scenario_id=self.context.scenario_id,
                turn_id=self._resolve_turn_id(turn_id),
                stage=stage,
                operation=operation,
                provider_name=provider_name,
                model=model,
                model_version=model_version,
                wire_mode=wire_mode,
                role=role,
                attempt_kind=attempt_kind,
                dispatched=False,
                outcome="policy_blocked",
                started_mono_ns=now_ns,
                ended_mono_ns=now_ns,
                latency_ms=0,
                usage_status="not_applicable",
                usage_provenance="not_applicable",
                pricing_config_version=self.pricing.config.config_version,
                tariff_id=tariff.tariff_id if tariff else None,
                billing_mode=tariff.billing_mode if tariff else None,
                tariff_status=tariff.tariff_status if tariff else "unpriced_unknown",
                cost_basis="not_applicable_zero",
                actual_cost_usd=0.0,
                upper_bound_cost_usd=0.0,
                settled=True,
                error_code=TelemetrySanitizer.sanitize_correlation_id(reason, fallback_prefix="pol"),
                error_summary=TelemetrySanitizer.sanitize_error_summary(error_message or reason),
            )
            self.llm_attempts.append(att)
            return att

    def reserve_llm_attempt(
        self,
        *,
        stage: StepStage,
        operation: str,
        provider_name: str,
        model: str,
        model_version: str = "unspecified",
        wire_mode: WireMode = "tools",
        role: AttemptRole = "primary",
        attempt_kind: AttemptKind = "initial",
        is_external: bool = False,
        messages: Sequence[Mapping[str, Any]] | None = None,
        json_schema: Mapping[str, Any] | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        schema_billed_in_prompt: bool = False,
        context_window_limit: int | None = None,
        tokenizer: ExactTokenizer | None = None,
        input_tokens: int | None = None,
        max_output_tokens: int = 1024,
        remaining_deadline_ms: int = 60_000,
        call_envelope_id: str | None = None,
        call_elapsed_ms: int = 0,
        prompt_id: str | None = None,
        prompt_version: str | None = None,
        prompt_hash: str | None = None,
        turn_id: str | None = None,
        require_tariff_for_external: bool = True,
    ) -> tuple[BudgetReservationEvent, LLMAttemptEvent]:
        """Atomically validate budget and context window, reserve headroom, and register pending attempt."""
        with self._lock:
            self._require_mutable("reserve_llm_attempt")
            safe_out = require_non_bool_int("max_output_tokens", max_output_tokens, min_value=0)
            safe_rem = require_non_bool_int("remaining_deadline_ms", remaining_deadline_ms, min_value=0)
            safe_elapsed = require_non_bool_int("call_elapsed_ms", call_elapsed_ms, min_value=0)

            estimate: TokenEstimate | None = None
            raw_heuristic_in = 0
            if input_tokens is not None:
                safe_in = require_non_bool_int("input_tokens", input_tokens, min_value=0)
                raw_heuristic_in = safe_in
            elif messages is not None:
                estimate = estimate_request_tokens(
                    messages,
                    max_output_tokens=safe_out,
                    json_schema=json_schema,
                    tools=tools,
                    schema_billed_in_prompt=schema_billed_in_prompt,
                    context_window_limit=context_window_limit,
                    tokenizer=tokenizer,
                    calibrator=self.calibrator,
                )
                safe_in = estimate.estimated_input_tokens
                raw_heuristic_in = (
                    max(1, int(round(safe_in / estimate.safety_multiplier)))
                    if estimate.safety_multiplier > 0.0 and safe_in > 0
                    else safe_in
                )
                if prompt_hash is None:
                    digest_src = json.dumps(
                        [{"role": str(m.get("role", "")), "content": str(m.get("content", ""))} for m in messages],
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    prompt_hash = TelemetrySanitizer.sha256_text(digest_src)[:16]
            else:
                safe_in = 0

            tariff = self.pricing.resolve(provider_name=provider_name, model=model, strict=False)

            if context_window_limit is not None and (safe_in + safe_out) > context_window_limit:
                self._record_budget_rejection(
                    stage=stage,
                    operation=operation,
                    provider_name=provider_name,
                    model=model,
                    model_version=model_version,
                    wire_mode=wire_mode,
                    role=role,
                    attempt_kind=attempt_kind,
                    input_tokens=safe_in,
                    output_tokens=safe_out,
                    latency_ms=safe_rem,
                    cost_usd=None,
                    reason="context_window_limit",
                    tariff=tariff,
                    turn_id=turn_id,
                    estimate=estimate,
                )
                raise LedgerBudgetExceededError(
                    f"Estimated tokens ({safe_in + safe_out}) exceed context_window_limit ({context_window_limit}).",
                    reason="context_window_limit",
                )

            if is_external and require_tariff_for_external and (tariff is None or tariff.billing_mode != "token_api"):
                self._record_budget_rejection(
                    stage=stage,
                    operation=operation,
                    provider_name=provider_name,
                    model=model,
                    model_version=model_version,
                    wire_mode=wire_mode,
                    role=role,
                    attempt_kind=attempt_kind,
                    input_tokens=safe_in,
                    output_tokens=safe_out,
                    latency_ms=safe_rem,
                    cost_usd=None,
                    reason="external_tariff_missing",
                    tariff=tariff,
                    turn_id=turn_id,
                    estimate=estimate,
                )
                raise LedgerBudgetExceededError(
                    f"External provider '{provider_name}/{model}' requires an explicit token_api tariff.",
                    reason="external_tariff_missing",
                )

            incremental_lat_ms = safe_rem
            if (
                tariff is not None
                and tariff.billing_mode in ("local_gpu_amortization_energy", "local_gpu_rental")
                and call_envelope_id is not None
            ):
                active_env = self._local_deadline_envelopes_ms.get(call_envelope_id, 0)
                incremental_lat_ms = max(0, (safe_elapsed + safe_rem) - active_env)

            res_cost_usd: float | None = None
            cost_for_budget = 0.0
            if tariff is not None:
                is_local_gpu = tariff.billing_mode in ("local_gpu_amortization_energy", "local_gpu_rental")
                if is_local_gpu and incremental_lat_ms == 0:
                    res_cost_usd = 0.0
                else:
                    res_cost_usd, _ = self.pricing.price_llm_attempt_usd(
                        tariff=tariff,
                        input_tokens=safe_in,
                        output_tokens=safe_out,
                        cached_input_tokens=0,
                        latency_ms=incremental_lat_ms,
                    )
                cost_for_budget = res_cost_usd or 0.0
            elif self.limits.max_cost_usd is not None and self.limits.max_cost_usd == 0.0 and is_external:
                self._record_budget_rejection(
                    stage=stage,
                    operation=operation,
                    provider_name=provider_name,
                    model=model,
                    model_version=model_version,
                    wire_mode=wire_mode,
                    role=role,
                    attempt_kind=attempt_kind,
                    input_tokens=safe_in,
                    output_tokens=safe_out,
                    latency_ms=incremental_lat_ms,
                    cost_usd=None,
                    reason="unpriced_external_under_zero_cap",
                    tariff=None,
                    turn_id=turn_id,
                    estimate=estimate,
                )
                raise LedgerBudgetExceededError(
                    "Unpriced external call rejected under max_cost_usd=0.0 cap.",
                    reason="unpriced_external_under_zero_cap",
                )

            try:
                projected_cost = round(
                    checked_finite_add(
                        "effective_committed_cost_usd", self.effective_committed_cost_usd, cost_for_budget
                    ),
                    12,
                )
                gross_projected_cost = round(
                    checked_finite_add("gross_reserved_cost_usd", self.gross_reserved_cost_usd, cost_for_budget),
                    12,
                )
            except ValueError as exc:
                self._record_budget_rejection(
                    stage=stage,
                    operation=operation,
                    provider_name=provider_name,
                    model=model,
                    model_version=model_version,
                    wire_mode=wire_mode,
                    role=role,
                    attempt_kind=attempt_kind,
                    input_tokens=safe_in,
                    output_tokens=safe_out,
                    latency_ms=incremental_lat_ms,
                    cost_usd=None,
                    reason="non_finite_cost",
                    tariff=tariff,
                    turn_id=turn_id,
                    estimate=estimate,
                )
                raise LedgerBudgetExceededError(str(exc), reason="non_finite_cost") from exc

            req_tokens = safe_in + safe_out
            projected_tokens = self.effective_committed_tokens + req_tokens

            if self.gross_reserved_attempts >= self.limits.max_llm_attempts:
                self._record_budget_rejection(
                    stage=stage,
                    operation=operation,
                    provider_name=provider_name,
                    model=model,
                    model_version=model_version,
                    wire_mode=wire_mode,
                    role=role,
                    attempt_kind=attempt_kind,
                    input_tokens=safe_in,
                    output_tokens=safe_out,
                    latency_ms=incremental_lat_ms,
                    cost_usd=res_cost_usd,
                    reason="max_llm_attempts",
                    tariff=tariff,
                    turn_id=turn_id,
                    estimate=estimate,
                )
                raise LedgerBudgetExceededError(
                    f"LLM attempt cap reached ({self.gross_reserved_attempts}/{self.limits.max_llm_attempts}).",
                    reason="max_llm_attempts",
                )

            if projected_tokens > self.limits.max_total_tokens:
                self._record_budget_rejection(
                    stage=stage,
                    operation=operation,
                    provider_name=provider_name,
                    model=model,
                    model_version=model_version,
                    wire_mode=wire_mode,
                    role=role,
                    attempt_kind=attempt_kind,
                    input_tokens=safe_in,
                    output_tokens=safe_out,
                    latency_ms=incremental_lat_ms,
                    cost_usd=res_cost_usd,
                    reason="max_total_tokens",
                    tariff=tariff,
                    turn_id=turn_id,
                    estimate=estimate,
                )
                raise LedgerBudgetExceededError(
                    f"Token reservation ({projected_tokens}) exceeds limit ({self.limits.max_total_tokens}).",
                    reason="max_total_tokens",
                )

            if self.limits.max_cost_usd is not None and projected_cost > self.limits.max_cost_usd + BUDGET_COST_EPSILON:
                self._record_budget_rejection(
                    stage=stage,
                    operation=operation,
                    provider_name=provider_name,
                    model=model,
                    model_version=model_version,
                    wire_mode=wire_mode,
                    role=role,
                    attempt_kind=attempt_kind,
                    input_tokens=safe_in,
                    output_tokens=safe_out,
                    latency_ms=incremental_lat_ms,
                    cost_usd=res_cost_usd,
                    reason="max_cost_usd",
                    tariff=tariff,
                    turn_id=turn_id,
                    estimate=estimate,
                )
                raise LedgerBudgetExceededError(
                    f"Cost reservation (${projected_cost:.6f}) exceeds limit (${self.limits.max_cost_usd:.6f}).",
                    reason="max_cost_usd",
                )

            self.gross_reserved_attempts += 1
            self.gross_reserved_input_tokens += safe_in
            self.gross_reserved_output_tokens += safe_out
            self.gross_reserved_tokens += req_tokens
            self.gross_reserved_cost_usd = gross_projected_cost
            self.effective_committed_tokens = projected_tokens
            self.effective_committed_cost_usd = projected_cost

            envelope_contrib = 0
            if (
                tariff is not None
                and tariff.billing_mode in ("local_gpu_amortization_energy", "local_gpu_rental")
                and call_envelope_id is not None
            ):
                envelope_contrib = incremental_lat_ms
                self._local_deadline_envelopes_ms[call_envelope_id] = (
                    self._local_deadline_envelopes_ms.get(call_envelope_id, 0) + envelope_contrib
                )

            res = BudgetReservationEvent(
                seq=self._next_res_seq(),
                kind="llm",
                stage=stage,
                target=f"{provider_name}/{model}",
                provider_name=provider_name,
                model=model,
                attempt_kind=attempt_kind,
                reserved_input_tokens=safe_in,
                reserved_output_tokens=safe_out,
                reserved_total_tokens=req_tokens,
                reserved_latency_ms=incremental_lat_ms,
                reserved_cost_usd=round(res_cost_usd, 10) if res_cost_usd is not None else None,
                accepted=True,
                provider_usage_complete=False,
            )
            self.reservations.append(res)

            now_ns = self.clock.monotonic_ns()
            seq = self._next_event_seq()
            att = LLMAttemptEvent(
                event_id=self._make_event_id("llm"),
                seq=seq,
                attempt_seq=self._next_attempt_seq(),
                call_envelope_id=call_envelope_id,
                correlation_id=self.context.correlation_id,
                scenario_id=self.context.scenario_id,
                turn_id=self._resolve_turn_id(turn_id),
                stage=stage,
                operation=operation,
                provider_name=provider_name,
                model=model,
                model_version=model_version,
                wire_mode=wire_mode,
                role=role,
                attempt_kind=attempt_kind,
                dispatched=True,
                outcome="reserved",
                started_mono_ns=now_ns,
                prompt_id=TelemetrySanitizer.sanitize_correlation_id(prompt_id, fallback_prefix="prm"),
                prompt_version=TelemetrySanitizer.sanitize_correlation_id(prompt_version, fallback_prefix="ver"),
                prompt_hash=TelemetrySanitizer.sanitize_correlation_id(prompt_hash, fallback_prefix="sha"),
                reservation_seq=res.seq,
                reserved_input_tokens=safe_in,
                reserved_output_tokens=safe_out,
                reserved_latency_ms=incremental_lat_ms,
                reserved_cost_usd=res.reserved_cost_usd,
                estimate_bound_basis=estimate.bound_basis if estimate else None,
                estimate_is_provable_bound=estimate.is_provable_upper_bound if estimate else False,
                cyrillic_char_ratio=estimate.cyrillic_char_ratio if estimate else None,
                context_utilization_ratio=estimate.context_utilization_ratio if estimate else None,
                usage_status="unknown_missing",
                usage_provenance="unknown",
                pricing_config_version=self.pricing.config.config_version,
                tariff_id=tariff.tariff_id if tariff else None,
                billing_mode=tariff.billing_mode if tariff else None,
                tariff_status=tariff.tariff_status if tariff else "unpriced_unknown",
                cost_basis="unknown_missing_tariff" if tariff is None else "unknown_unreported_usage",
                actual_cost_usd=None,
                upper_bound_cost_usd=res.reserved_cost_usd,
            )
            self.llm_attempts.append(att)
            self._attempt_commit_state[att.attempt_seq] = (req_tokens, cost_for_budget, envelope_contrib)
            self._attempt_raw_input_est[att.attempt_seq] = raw_heuristic_in
            return res, att

    def settle_llm_attempt(
        self,
        res: BudgetReservationEvent,
        att: LLMAttemptEvent,
        *,
        outcome: AttemptOutcome,
        http_status: int | None = None,
        raw_usage: Any = None,
        raw_timings: Any = None,
        finish_reason: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        ended_mono_ns: int | None = None,
        estimated_fallback_output_tokens: int | None = None,
    ) -> LLMAttemptEvent:
        """Atomically and idempotently settle a reserved LLM attempt without coercing unknown usage to 0."""
        with self._lock:
            if att.attempt_seq not in self._attempt_commit_state:
                raise ValueError(f"Attempt {att.attempt_seq} does not belong to this ScenarioLedger.")
            if att.reservation_seq != res.seq:
                raise ValueError(f"Reservation seq mismatch: {att.reservation_seq} != {res.seq}")

            end_ns = ended_mono_ns if ended_mono_ns is not None else self.clock.monotonic_ns()
            lat_ms = _duration_ms(att.started_mono_ns, end_ns)
            parsed = parse_provider_usage(raw_usage)
            timings = parse_provider_timings(raw_timings, reported_output_tokens=parsed.reported_output_tokens)
            clean_200 = _is_clean_http200(http_status, outcome)

            effective_usage_status: UsageStatus = parsed.usage_status
            if not clean_200 and effective_usage_status == "complete":
                effective_usage_status = "partial"

            usage_zero_explicit = bool(parsed.usage_zero_explicit and clean_200)
            clean_err_code = TelemetrySanitizer.sanitize_correlation_id(error_code, fallback_prefix="err")
            clean_err_summary = TelemetrySanitizer.sanitize_error_summary(error_message)

            fingerprint = (
                outcome,
                http_status,
                effective_usage_status,
                parsed.reported_input_tokens,
                parsed.reported_output_tokens,
                parsed.reported_cached_input_tokens,
                finish_reason,
                clean_err_code,
                clean_err_summary,
            )
            if att.settled:
                if self._settlement_fingerprints.get(att.attempt_seq) == fingerprint:
                    return att
                raise LedgerFinalizedError(
                    f"Attempt {att.attempt_seq} is already settled with conflicting outcome/usage."
                )

            self._require_mutable("settle_llm_attempt")

            att.outcome = outcome
            att.http_status = http_status
            att.ended_mono_ns = end_ns
            att.latency_ms = lat_ms
            att.finish_reason = TelemetrySanitizer.sanitize_correlation_id(finish_reason, fallback_prefix="fr")
            att.prompt_ms = timings.prompt_ms
            att.predicted_ms = timings.predicted_ms
            att.tokens_per_second = timings.tokens_per_second
            att.error_code = clean_err_code
            att.error_summary = clean_err_summary

            att.usage_status = effective_usage_status
            att.reported_input_tokens = parsed.reported_input_tokens
            att.reported_output_tokens = parsed.reported_output_tokens
            att.reported_cached_input_tokens = parsed.reported_cached_input_tokens
            att.reported_total_tokens = (
                parsed.reported_total_tokens if effective_usage_status == "complete" else None
            )
            att.usage_zero_explicit = usage_zero_explicit

            if effective_usage_status == "complete":
                att.usage_provenance = "provider_observed"
            elif effective_usage_status == "partial":
                att.usage_provenance = "provider_partial"
            else:
                att.usage_provenance = "unknown"

            if effective_usage_status != "complete":
                att.estimated_input_tokens = (
                    parsed.reported_input_tokens
                    if parsed.reported_input_tokens is not None
                    else att.reserved_input_tokens
                )
                if parsed.reported_output_tokens is not None:
                    att.estimated_output_tokens = parsed.reported_output_tokens
                elif estimated_fallback_output_tokens is not None:
                    att.estimated_output_tokens = require_non_bool_int(
                        "estimated_fallback_output_tokens", estimated_fallback_output_tokens, min_value=0
                    )
                else:
                    att.estimated_output_tokens = None

            usage_is_complete = effective_usage_status == "complete" and clean_200
            res.provider_usage_complete = usage_is_complete

            raw_in_est = self._attempt_raw_input_est.get(att.attempt_seq, att.reserved_input_tokens)
            if (
                self.calibrator is not None
                and parsed.valid_input
                and parsed.reported_input_tokens is not None
                and raw_in_est > 0
            ):
                self.calibrator.record_observation(
                    estimated_tokens=raw_in_est,
                    observed_tokens=parsed.reported_input_tokens,
                )

            tariff = self.pricing.resolve(provider_name=att.provider_name, model=att.model, strict=False)
            att.tariff_id = tariff.tariff_id if tariff else None
            att.billing_mode = tariff.billing_mode if tariff else None
            att.tariff_status = tariff.tariff_status if tariff else "unpriced_unknown"

            if tariff is None:
                att.actual_cost_usd = None
                att.partial_observed_cost_usd = None
                att.estimated_cost_usd = None
                att.cost_basis = "unknown_missing_tariff"
            elif tariff.billing_mode == "token_api":
                if usage_is_complete:
                    att.actual_cost_usd, att.cost_basis = self.pricing.price_llm_attempt_usd(
                        tariff=tariff,
                        input_tokens=att.reported_input_tokens,
                        output_tokens=att.reported_output_tokens,
                        cached_input_tokens=att.reported_cached_input_tokens,
                        latency_ms=lat_ms,
                    )
                    att.partial_observed_cost_usd = None
                    att.estimated_cost_usd = att.actual_cost_usd
                elif effective_usage_status == "partial":
                    att.actual_cost_usd = None
                    att.partial_observed_cost_usd, att.cost_basis = self.pricing.price_llm_attempt_usd(
                        tariff=tariff,
                        input_tokens=att.reported_input_tokens,
                        output_tokens=att.reported_output_tokens,
                        cached_input_tokens=att.reported_cached_input_tokens,
                        latency_ms=lat_ms,
                        allow_partial_tokens=True,
                    )
                    est_out = (
                        att.estimated_output_tokens
                        if att.estimated_output_tokens is not None
                        else att.reserved_output_tokens
                    )
                    att.estimated_cost_usd, _ = self.pricing.price_llm_attempt_usd(
                        tariff=tariff,
                        input_tokens=att.estimated_input_tokens,
                        output_tokens=est_out,
                        cached_input_tokens=att.reported_cached_input_tokens,
                        latency_ms=lat_ms,
                    )
                else:
                    att.actual_cost_usd = None
                    att.partial_observed_cost_usd = None
                    att.cost_basis = "unknown_unreported_usage"
                    est_out = (
                        att.estimated_output_tokens
                        if att.estimated_output_tokens is not None
                        else att.reserved_output_tokens
                    )
                    att.estimated_cost_usd, _ = self.pricing.price_llm_attempt_usd(
                        tariff=tariff,
                        input_tokens=att.estimated_input_tokens,
                        output_tokens=est_out,
                        cached_input_tokens=0,
                        latency_ms=lat_ms,
                    )
            else:
                att.actual_cost_usd, att.cost_basis = self.pricing.price_llm_attempt_usd(
                    tariff=tariff,
                    input_tokens=att.reported_input_tokens,
                    output_tokens=att.reported_output_tokens,
                    cached_input_tokens=att.reported_cached_input_tokens,
                    latency_ms=lat_ms,
                )
                att.estimated_cost_usd = att.actual_cost_usd
                if effective_usage_status == "partial":
                    att.partial_observed_cost_usd = att.actual_cost_usd

            if (parsed.valid_input and (parsed.reported_input_tokens or 0) > att.reserved_input_tokens) or (
                parsed.valid_output and (parsed.reported_output_tokens or 0) > att.reserved_output_tokens
            ):
                att.under_reserved = True

            ub_tokens, ub_cost = self._attempt_upper_bound_components(att, tariff)
            att.upper_bound_cost_usd = ub_cost

            prev_committed_tokens, prev_committed_cost, prev_envelope_ms = self._attempt_commit_state[att.attempt_seq]
            if self.limits.settle_completed_reserves and usage_is_complete and att.actual_cost_usd is not None:
                assert att.reported_input_tokens is not None and att.reported_output_tokens is not None
                new_committed_tokens = att.reported_input_tokens + att.reported_output_tokens
                new_committed_cost = att.actual_cost_usd
                new_envelope_ms = (
                    lat_ms
                    if (
                        tariff is not None
                        and tariff.billing_mode in ("local_gpu_amortization_energy", "local_gpu_rental")
                        and att.call_envelope_id is not None
                    )
                    else 0
                )
                res.settled = True
                res.settled_tokens = new_committed_tokens
                res.settled_cost_usd = att.actual_cost_usd
            else:
                new_committed_tokens = max(res.reserved_total_tokens, ub_tokens)
                new_committed_cost = max(res.reserved_cost_usd or 0.0, ub_cost or 0.0)
                new_envelope_ms = prev_envelope_ms

            token_delta = new_committed_tokens - prev_committed_tokens
            cost_delta = new_committed_cost - prev_committed_cost
            next_committed_cost = checked_finite_add(
                "effective_committed_cost_usd", self.effective_committed_cost_usd, cost_delta
            )
            self.effective_committed_tokens = max(0, self.effective_committed_tokens + token_delta)
            self.effective_committed_cost_usd = max(0.0, round(next_committed_cost, 12))

            if (
                tariff is not None
                and tariff.billing_mode in ("local_gpu_amortization_energy", "local_gpu_rental")
                and att.call_envelope_id is not None
            ):
                env_delta = new_envelope_ms - prev_envelope_ms
                cur_env = self._local_deadline_envelopes_ms.get(att.call_envelope_id, 0)
                self._local_deadline_envelopes_ms[att.call_envelope_id] = max(0, cur_env + env_delta)

            self._attempt_commit_state[att.attempt_seq] = (new_committed_tokens, new_committed_cost, new_envelope_ms)
            self._settlement_fingerprints[att.attempt_seq] = fingerprint
            att.settled = True

            if self.effective_committed_tokens > self.limits.max_total_tokens or (
                self.limits.max_cost_usd is not None
                and self.effective_committed_cost_usd > self.limits.max_cost_usd + BUDGET_COST_EPSILON
            ):
                self.post_settlement_overrun = True

            return att

    def _compute_summary_unlocked(self) -> dict[str, Any]:
        end_ns = self.ended_mono_ns if self.ended_mono_ns is not None else self.clock.monotonic_ns()
        total_dur_ms = _duration_ms(self.started_mono_ns, end_ns)

        dispatched = [a for a in self.llm_attempts if a.dispatched]
        tool_dur_ms = sum(t.duration_ms for t in self.tool_events)
        emb_dur_ms = sum(e.duration_ms for e in self.embedding_events)
        llm_dur_ms = sum(a.latency_ms for a in dispatched)

        obs_in = 0
        obs_out = 0
        obs_cached = 0
        part_in = 0
        part_out = 0
        est_fb_in = 0
        est_fb_out = 0
        complete_att = 0
        partial_att = 0
        unknown_missing_att = 0
        unknown_invalid_att = 0
        explicit_zero_att = 0
        unpriced_att = 0
        retry_att = 0
        repair_att = 0
        fallback_att = 0
        failed_att = 0
        cancelled_att = 0
        policy_blocked_att = sum(1 for a in self.llm_attempts if a.outcome == "policy_blocked")
        budget_rejected_att = sum(1 for a in self.llm_attempts if a.outcome == "budget_rejected")

        known_obs_llm_cost = 0.0
        partial_obs_llm_cost = 0.0
        est_fb_llm_cost = 0.0
        ub_llm_cost = 0.0
        all_llm_costs_known = True
        all_llm_ub_known = True

        per_pm: dict[str, dict[str, Any]] = {}
        stage_map: dict[str, dict[str, Any]] = {}

        def _stage_bucket(st: str) -> dict[str, Any]:
            if st not in stage_map:
                stage_map[st] = {
                    "stage": st,
                    "tool_calls": 0,
                    "embedding_calls": 0,
                    "llm_attempts_dispatched": 0,
                    "retries_and_repairs": 0,
                    "fallbacks": 0,
                    "failed_or_cancelled_attempts": 0,
                    "observed_input_tokens": 0,
                    "observed_output_tokens": 0,
                    "partial_input_tokens": 0,
                    "partial_output_tokens": 0,
                    "unknown_usage_attempts": 0,
                    "embedding_tokens": 0,
                    "duration_ms": 0,
                    "known_cost_usd": 0.0,
                    "upper_bound_cost_usd": 0.0,
                    "cost_complete": True,
                }
            return stage_map[st]

        for t in self.tool_events:
            b = _stage_bucket(t.stage)
            b["tool_calls"] += 1
            b["duration_ms"] += t.duration_ms

        emb_tokens_total: int | None = 0
        emb_cost_total: float | None = 0.0
        emb_unknown_count = 0
        for e in self.embedding_events:
            b = _stage_bucket(e.stage)
            b["embedding_calls"] += 1
            b["duration_ms"] += e.duration_ms
            if e.reported_tokens is not None:
                b["embedding_tokens"] += e.reported_tokens
                if emb_tokens_total is not None:
                    emb_tokens_total += e.reported_tokens
            else:
                emb_tokens_total = None
                emb_unknown_count += 1
            if e.actual_cost_usd is not None:
                b["known_cost_usd"] = round(
                    checked_finite_add("stage_known_cost", b["known_cost_usd"], e.actual_cost_usd), 8
                )
                b["upper_bound_cost_usd"] = round(
                    checked_finite_add("stage_ub_cost", b["upper_bound_cost_usd"], e.actual_cost_usd), 8
                )
                if emb_cost_total is not None:
                    emb_cost_total = checked_finite_add("emb_cost_total", emb_cost_total, e.actual_cost_usd)
            else:
                emb_cost_total = None
                b["cost_complete"] = False

        for att in dispatched:
            b = _stage_bucket(att.stage)
            b["llm_attempts_dispatched"] += 1
            b["duration_ms"] += att.latency_ms

            if att.attempt_kind in ("retry", "repair_retry"):
                retry_att += 1
                b["retries_and_repairs"] += 1
            if att.attempt_kind in ("repair", "repair_retry"):
                repair_att += 1
                if att.attempt_kind == "repair":
                    b["retries_and_repairs"] += 1
            if att.role == "fallback" or att.attempt_kind == "fallback":
                fallback_att += 1
                b["fallbacks"] += 1
            if att.outcome == "cancelled":
                cancelled_att += 1
                failed_att += 1
                b["failed_or_cancelled_attempts"] += 1
            elif att.outcome != "ok":
                failed_att += 1
                b["failed_or_cancelled_attempts"] += 1

            if att.usage_status == "complete":
                complete_att += 1
                assert att.reported_input_tokens is not None and att.reported_output_tokens is not None
                obs_in += att.reported_input_tokens
                obs_out += att.reported_output_tokens
                obs_cached += att.reported_cached_input_tokens or 0
                b["observed_input_tokens"] += att.reported_input_tokens
                b["observed_output_tokens"] += att.reported_output_tokens
                if att.usage_zero_explicit:
                    explicit_zero_att += 1
            elif att.usage_status == "partial":
                partial_att += 1
                if att.reported_input_tokens is not None:
                    part_in += att.reported_input_tokens
                    b["partial_input_tokens"] += att.reported_input_tokens
                if att.reported_output_tokens is not None:
                    part_out += att.reported_output_tokens
                    b["partial_output_tokens"] += att.reported_output_tokens
                b["unknown_usage_attempts"] += 1
                est_fb_in += att.estimated_input_tokens or 0
                est_fb_out += att.estimated_output_tokens or 0
            else:
                if att.usage_status == "unknown_missing":
                    unknown_missing_att += 1
                else:
                    unknown_invalid_att += 1
                b["unknown_usage_attempts"] += 1
                est_fb_in += att.estimated_input_tokens or 0
                est_fb_out += att.estimated_output_tokens or 0

            pm_key = f"{att.provider_name}/{att.model}"
            pm_rec = per_pm.setdefault(
                pm_key,
                {
                    "provider_name": att.provider_name,
                    "model": att.model,
                    "tariff_id": att.tariff_id,
                    "billing_mode": att.billing_mode,
                    "tariff_status": att.tariff_status,
                    "dispatched_attempts": 0,
                    "observed_input_tokens": 0,
                    "observed_output_tokens": 0,
                    "latency_ms": 0,
                    "known_cost_usd": 0.0,
                    "upper_bound_cost_usd": 0.0,
                    "cost_complete": True,
                },
            )
            pm_rec["dispatched_attempts"] += 1
            pm_rec["latency_ms"] += att.latency_ms
            if att.usage_status == "complete":
                pm_rec["observed_input_tokens"] += att.reported_input_tokens or 0
                pm_rec["observed_output_tokens"] += att.reported_output_tokens or 0

            if att.tariff_status == "unpriced_unknown":
                unpriced_att += 1

            if att.actual_cost_usd is not None:
                known_obs_llm_cost = checked_finite_add("known_obs_llm_cost", known_obs_llm_cost, att.actual_cost_usd)
                b["known_cost_usd"] = round(
                    checked_finite_add("stage_known_cost", b["known_cost_usd"], att.actual_cost_usd), 8
                )
                pm_rec["known_cost_usd"] = round(
                    checked_finite_add("pm_known_cost", pm_rec["known_cost_usd"], att.actual_cost_usd), 8
                )
            else:
                all_llm_costs_known = False
                b["cost_complete"] = False
                pm_rec["cost_complete"] = False

            if att.partial_observed_cost_usd is not None:
                partial_obs_llm_cost = checked_finite_add(
                    "partial_obs_llm_cost", partial_obs_llm_cost, att.partial_observed_cost_usd
                )
            if att.estimated_cost_usd is not None:
                est_fb_llm_cost = checked_finite_add("est_fb_llm_cost", est_fb_llm_cost, att.estimated_cost_usd)
            if att.upper_bound_cost_usd is not None:
                ub_llm_cost = checked_finite_add("ub_llm_cost", ub_llm_cost, att.upper_bound_cost_usd)
                b["upper_bound_cost_usd"] = round(
                    checked_finite_add("stage_ub_cost", b["upper_bound_cost_usd"], att.upper_bound_cost_usd), 8
                )
                pm_rec["upper_bound_cost_usd"] = round(
                    checked_finite_add("pm_ub_cost", pm_rec["upper_bound_cost_usd"], att.upper_bound_cost_usd), 8
                )
            else:
                all_llm_ub_known = False

        unknown_usage_total = partial_att + unknown_missing_att + unknown_invalid_att
        observed_tokens_complete = (unknown_usage_total == 0) and (emb_unknown_count == 0)
        total_observed_tokens_exact: int | None = (obs_in + obs_out) if observed_tokens_complete else None

        accounting_complete = (
            observed_tokens_complete
            and all_llm_costs_known
            and (emb_cost_total is not None)
            and (unpriced_att == 0)
        )

        total_actual_usd: float | None = None
        total_actual_rub: float | None = None
        if all_llm_costs_known and emb_cost_total is not None:
            total_actual_usd = round(checked_finite_add("total_actual_usd", known_obs_llm_cost, emb_cost_total), 8)
            total_actual_rub = round(self.pricing.config.from_usd(total_actual_usd, "RUB"), 6)

        known_lower_bound_usd = round(
            checked_finite_add(
                "known_lower_bound_usd", known_obs_llm_cost + partial_obs_llm_cost, emb_cost_total or 0.0
            ),
            8,
        )
        upper_bound_total_usd: float | None = None
        upper_bound_total_rub: float | None = None
        if all_llm_ub_known and emb_cost_total is not None:
            upper_bound_total_usd = round(checked_finite_add("upper_bound_total_usd", ub_llm_cost, emb_cost_total), 8)
            upper_bound_total_rub = round(self.pricing.config.from_usd(upper_bound_total_usd, "RUB"), 6)

        return {
            "schema_version": LEDGER_SCHEMA_VERSION,
            "pricing_config_version": self.pricing.config.config_version,
            "fx_rub_per_usd": float(self.pricing.config.fx_rates_per_usd.get("RUB", 95.0)),
            "scenario_kind": self.scenario_kind,
            "final_status": self.final_status,
            "finalized": self._finalized,
            "context": asdict(self.context),
            "timing": {
                "started_at_utc": self.started_at_utc,
                "ended_at_utc": self.ended_at_utc,
                "started_mono_ns": self.started_mono_ns,
                "ended_mono_ns": end_ns,
                "total_duration_ms": total_dur_ms,
                "llm_duration_ms": llm_dur_ms,
                "tool_duration_ms": tool_dur_ms,
                "embedding_duration_ms": emb_dur_ms,
            },
            "counts": {
                "tool_calls": len(self.tool_events),
                "embedding_calls": len(self.embedding_events),
                "llm_attempts_total_events": len(self.llm_attempts),
                "llm_attempts_dispatched": len(dispatched),
                "llm_attempts_reserved": self.gross_reserved_attempts,
                "complete_usage_attempts": complete_att,
                "partial_usage_attempts": partial_att,
                "unknown_missing_usage_attempts": unknown_missing_att,
                "unknown_invalid_usage_attempts": unknown_invalid_att,
                "explicit_zero_usage_attempts": explicit_zero_att,
                "unpriced_attempts": unpriced_att,
                "retry_attempts": retry_att,
                "repair_attempts": repair_att,
                "fallback_attempts": fallback_att,
                "failed_attempts": failed_att,
                "cancelled_attempts": cancelled_att,
                "policy_blocked_attempts": policy_blocked_att,
                "budget_rejected_attempts": budget_rejected_att,
                "budget_rejections_total": self.rejected_tool_calls + self.rejected_llm_calls,
            },
            "tokens": {
                "observed_input_tokens": obs_in,
                "observed_output_tokens": obs_out,
                "observed_cached_input_tokens": obs_cached,
                "observed_total_tokens": obs_in + obs_out,
                "total_observed_tokens_exact": total_observed_tokens_exact,
                "observed_tokens_complete": observed_tokens_complete,
                "partial_input_tokens": part_in,
                "partial_output_tokens": part_out,
                "estimated_fallback_input_tokens": est_fb_in,
                "estimated_fallback_output_tokens": est_fb_out,
                "query_embedding_tokens": emb_tokens_total,
                "gross_reserved_input_tokens": self.gross_reserved_input_tokens,
                "gross_reserved_output_tokens": self.gross_reserved_output_tokens,
                "gross_reserved_tokens": self.gross_reserved_tokens,
                "effective_committed_tokens": self.effective_committed_tokens,
            },
            "costs": {
                "currency_base": "USD",
                "known_observed_llm_cost_usd": round(known_obs_llm_cost, 8),
                "partial_observed_llm_cost_usd": round(partial_obs_llm_cost, 8),
                "query_embedding_cost_usd": round(emb_cost_total, 8) if emb_cost_total is not None else None,
                "total_actual_cost_usd": total_actual_usd,
                "total_actual_cost_rub": total_actual_rub,
                "known_lower_bound_cost_usd": known_lower_bound_usd,
                "estimated_fallback_cost_usd": round(est_fb_llm_cost + (emb_cost_total or 0.0), 8),
                "upper_bound_cost_usd": upper_bound_total_usd,
                "upper_bound_cost_rub": upper_bound_total_rub,
                "gross_reserved_cost_usd": round(self.gross_reserved_cost_usd, 8),
                "effective_committed_cost_usd": round(self.effective_committed_cost_usd, 8),
            },
            "accounting": {
                "accounting_complete": accounting_complete,
                "has_unknown_usage": unknown_usage_total > 0 or emb_unknown_count > 0,
                "has_unpriced_models": unpriced_att > 0,
                "post_settlement_overrun": self.post_settlement_overrun,
            },
            "step_breakdown": list(stage_map.values()),
            "per_provider_model": list(per_pm.values()),
        }

    def summarize(self) -> dict[str, Any]:
        with self._lock:
            if self._finalized and self._finalized_summary is not None:
                return copy.deepcopy(self._finalized_summary)
            return self._compute_summary_unlocked()

    def finalize(self, *, final_status: str = "ok") -> dict[str, Any]:
        with self._lock:
            if not self._finalized:
                self.final_status = (
                    TelemetrySanitizer.sanitize_correlation_id(final_status, fallback_prefix="st") or "ok"
                )
                self.ended_at_utc = utc_now_iso()
                self.ended_mono_ns = self.clock.monotonic_ns()
                self._finalized = True
                self._finalized_summary = self._compute_summary_unlocked()
            assert self._finalized_summary is not None
            return copy.deepcopy(self._finalized_summary)

    def reprice_counterfactual(self, tariff_id: str) -> dict[str, Any]:
        with self._lock:
            tariff = self.pricing.get_by_id(tariff_id)
            dispatched = [a for a in self.llm_attempts if a.dispatched]
            known_cost = 0.0
            ub_cost = 0.0
            all_known = True
            for att in dispatched:
                if tariff.billing_mode == "token_api":
                    if att.usage_status == "complete":
                        c, _ = self.pricing.price_llm_attempt_usd(
                            tariff=tariff,
                            input_tokens=att.reported_input_tokens,
                            output_tokens=att.reported_output_tokens,
                            cached_input_tokens=att.reported_cached_input_tokens,
                            latency_ms=att.latency_ms,
                        )
                        assert c is not None
                        known_cost = checked_finite_add("cf_known", known_cost, c)
                        ub_cost = checked_finite_add("cf_ub", ub_cost, c)
                    else:
                        all_known = False
                        _, c_ub = self._attempt_upper_bound_components(att, tariff)
                        ub_cost = checked_finite_add("cf_ub", ub_cost, c_ub or 0.0)
                else:
                    c, _ = self.pricing.price_llm_attempt_usd(
                        tariff=tariff,
                        input_tokens=att.reported_input_tokens,
                        output_tokens=att.reported_output_tokens,
                        cached_input_tokens=att.reported_cached_input_tokens,
                        latency_ms=att.latency_ms,
                    )
                    if c is not None:
                        known_cost = checked_finite_add("cf_known", known_cost, c)
                        ub_cost = checked_finite_add("cf_ub", ub_cost, c)
                    else:
                        all_known = False
                        _, c_ub = self._attempt_upper_bound_components(att, tariff)
                        ub_cost = checked_finite_add("cf_ub", ub_cost, c_ub or 0.0)

            actual_usd = round(known_cost, 8) if all_known else None
            return {
                "is_counterfactual": True,
                "tariff_id": tariff.tariff_id,
                "display_name": tariff.display_name,
                "billing_mode": tariff.billing_mode,
                "tariff_status": tariff.tariff_status,
                "requires_external_egress_clearance": tariff.requires_external_egress_clearance,
                "dispatched_attempts": len(dispatched),
                "known_cost_usd": round(known_cost, 8),
                "actual_cost_usd": actual_usd,
                "actual_cost_rub": round(self.pricing.config.from_usd(actual_usd, "RUB"), 6)
                if actual_usd is not None
                else None,
                "upper_bound_cost_usd": round(ub_cost, 8),
                "upper_bound_cost_rub": round(self.pricing.config.from_usd(ub_cost, "RUB"), 6),
                "accounting_complete": all_known,
            }

    def to_turn_economics_contract(self) -> dict[str, Any]:
        """Export structured turn-economics summary preserving unknown totals as None."""
        summary = self.summarize()
        dispatched = [a for a in self.llm_attempts if a.dispatched]
        models = list(dict.fromkeys(a.model for a in dispatched))
        wire_modes = list(dict.fromkeys(a.wire_mode for a in dispatched))
        return {
            "schema_version": "dm.turn_economics.v1",
            "correlation_id": self.context.correlation_id,
            "scenario_id": self.context.scenario_id,
            "model": models[0] if len(models) == 1 else (",".join(models) if models else "none_policy_gate"),
            "wire_mode": wire_modes[0] if wire_modes else "none",
            "llm_attempts": summary["counts"]["llm_attempts_dispatched"],
            "llm_failed_attempts": summary["counts"]["failed_attempts"],
            "tool_calls": [t.tool_name for t in self.tool_events],
            "prompt_tokens": (
                summary["tokens"]["observed_input_tokens"] if summary["tokens"]["observed_tokens_complete"] else None
            ),
            "completion_tokens": (
                summary["tokens"]["observed_output_tokens"] if summary["tokens"]["observed_tokens_complete"] else None
            ),
            "observed_input_tokens": summary["tokens"]["observed_input_tokens"],
            "observed_output_tokens": summary["tokens"]["observed_output_tokens"],
            "unknown_usage_attempts": (
                summary["counts"]["partial_usage_attempts"]
                + summary["counts"]["unknown_missing_usage_attempts"]
                + summary["counts"]["unknown_invalid_usage_attempts"]
            ),
            "query_embedding_tokens": summary["tokens"]["query_embedding_tokens"],
            "query_embedding_cost_usd": summary["costs"]["query_embedding_cost_usd"],
            "actual_cost_usd": summary["costs"]["total_actual_cost_usd"],
            "upper_bound_cost_usd": summary["costs"]["upper_bound_cost_usd"],
            "accounting_complete": summary["accounting"]["accounting_complete"],
            "total_latency_ms": summary["timing"]["total_duration_ms"],
            "degraded_mode": summary["counts"]["fallback_attempts"] > 0 or summary["counts"]["failed_attempts"] > 0,
            "steps": summary["step_breakdown"],
        }

    def to_event_records(self) -> list[dict[str, Any]]:
        with self._lock:
            records: list[dict[str, Any]] = [
                {
                    "event_type": "scenario_start",
                    "seq": 0,
                    "schema_version": LEDGER_SCHEMA_VERSION,
                    "pricing_config_version": self.pricing.config.config_version,
                    "scenario_kind": self.scenario_kind,
                    "started_at_utc": self.started_at_utc,
                    "started_mono_ns": self.started_mono_ns,
                    "context": asdict(self.context),
                }
            ]
            timed_events: list[tuple[int, dict[str, Any]]] = []
            for t in self.tool_events:
                timed_events.append((t.seq, {"event_type": "tool_call", **asdict(t)}))
            for e in self.embedding_events:
                timed_events.append((e.seq, {"event_type": "query_embedding", **asdict(e)}))
            for a in self.llm_attempts:
                timed_events.append((a.seq, {"event_type": "llm_attempt", **asdict(a)}))
            timed_events.sort(key=lambda item: item[0])
            records.extend(ev for _, ev in timed_events)
            summary_payload = (
                self._compute_summary_unlocked() if not self._finalized else copy.deepcopy(self._finalized_summary)
            )
            records.append(
                {
                    "event_type": "scenario_summary",
                    "seq": self._event_seq + 1,
                    "summary": summary_payload,
                }
            )
            return records

    def write_jsonl(self, path: Path | str, *, append: bool = False) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with out_path.open(mode, encoding="utf-8", newline="\n") as fh:
            for rec in self.to_event_records():
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return out_path


class ConcurrentLedgerRegistry:
    """Thread-safe registry isolating concurrent scenario ledgers across chat sessions."""

    def __init__(
        self,
        *,
        pricing: PricingRegistry | None = None,
        default_limits: BudgetLimits | None = None,
        clock: MonotonicClock | None = None,
    ) -> None:
        self.pricing = pricing or PricingRegistry(build_default_pricing_config())
        self.default_limits = default_limits or BudgetLimits()
        self.clock: MonotonicClock = clock or SystemMonotonicClock()
        self._lock = threading.RLock()
        self._ledgers: dict[str, ScenarioLedger] = {}

    def start_scenario(
        self,
        *,
        context: CorrelationContext | None = None,
        budget_limits: BudgetLimits | None = None,
        scenario_kind: str = "diagnostic_workflow",
    ) -> ScenarioLedger:
        ledger = ScenarioLedger(
            context=context,
            pricing=self.pricing,
            budget_limits=budget_limits or self.default_limits,
            clock=self.clock,
            scenario_kind=scenario_kind,
        )
        with self._lock:
            sid = ledger.context.scenario_id
            if sid in self._ledgers:
                raise ValueError(f"ScenarioLedger with scenario_id={sid!r} already exists in registry.")
            self._ledgers[sid] = ledger
        return ledger

    def get(self, scenario_id: str) -> ScenarioLedger | None:
        with self._lock:
            return self._ledgers.get(scenario_id)

    def list_ledgers(self) -> list[ScenarioLedger]:
        with self._lock:
            return list(self._ledgers.values())

    def summarize_all(self) -> dict[str, Any]:
        ledgers = self.list_ledgers()
        summaries = [lg.summarize() for lg in ledgers]
        total_obs_in = sum(s["tokens"]["observed_input_tokens"] for s in summaries)
        total_obs_out = sum(s["tokens"]["observed_output_tokens"] for s in summaries)
        all_complete = all(s["accounting"]["accounting_complete"] for s in summaries)
        all_actual_known = all(s["costs"]["total_actual_cost_usd"] is not None for s in summaries)
        all_ub_known = all(s["costs"]["upper_bound_cost_usd"] is not None for s in summaries)

        total_actual_usd = (
            round(sum(float(s["costs"]["total_actual_cost_usd"]) for s in summaries), 8)
            if all_actual_known
            else None
        )
        total_ub_usd = (
            round(sum(float(s["costs"]["upper_bound_cost_usd"]) for s in summaries), 8)
            if all_ub_known
            else None
        )
        known_lower_usd = round(sum(float(s["costs"]["known_lower_bound_cost_usd"]) for s in summaries), 8)
        return {
            "schema_version": LEDGER_SCHEMA_VERSION,
            "pricing_config_version": self.pricing.config.config_version,
            "scenarios_count": len(summaries),
            "unique_sessions": len({s["context"]["session_id"] for s in summaries}),
            "dispatched_llm_attempts": sum(s["counts"]["llm_attempts_dispatched"] for s in summaries),
            "tool_calls": sum(s["counts"]["tool_calls"] for s in summaries),
            "observed_input_tokens": total_obs_in,
            "observed_output_tokens": total_obs_out,
            "observed_total_tokens": total_obs_in + total_obs_out,
            "total_actual_cost_usd": total_actual_usd,
            "total_actual_cost_rub": round(self.pricing.config.from_usd(total_actual_usd, "RUB"), 6)
            if total_actual_usd is not None
            else None,
            "known_lower_bound_cost_usd": known_lower_usd,
            "upper_bound_cost_usd": total_ub_usd,
            "accounting_complete": all_complete,
            "scenarios": summaries,
        }
