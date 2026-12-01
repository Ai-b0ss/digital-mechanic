"""Cloud-first routing, with mandatory egress opt-in and local fallback."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import httpx

from agent.llm_provider import (
    EgressSafeLLMProvider,
    LLMCancelledError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from config.settings import Settings
from contracts.models import LLMResponse
from economics.ledger import ScenarioLedger
from economics.types import StepStage


class CloudWithLocalFallback(EgressSafeLLMProvider):
    """Routes to an optional cloud endpoint when egress is cleared, falling back to local."""

    def __init__(
        self,
        cloud_settings: Settings,
        local_settings: Settings,
        *,
        cloud_transport: httpx.BaseTransport | None = None,
        local_transport: httpx.BaseTransport | None = None,
        cloud_timeout: float = 20.0,
    ) -> None:
        super().__init__(cloud_settings, transport=cloud_transport, max_retries=0)
        self.local = EgressSafeLLMProvider(local_settings, transport=local_transport, max_retries=0)
        self._route_lock = threading.Lock()
        self._cloud_until = 0.0
        self._cloud_timeout = float(cloud_timeout)
        self._cloud_busy = False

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
        start = time.monotonic()
        binding = getattr(self._tls, "binding", None)
        cancel = cancel_event or (binding.cancel_event if binding else None)
        deadline = turn_deadline or (binding.turn_deadline if binding else None)
        if cancel is not None and cancel.is_set():
            raise LLMCancelledError("Cancelled before routing", pre_dispatch=True)
        with self._route_lock:
            use_cloud = (
                self._settings.dm_allow_external_manual_egress
                and not self._cloud_busy
                and start >= self._cloud_until
            )
            if use_cloud:
                self._cloud_busy = True
        if use_cloud:
            try:
                return super().complete_with_tools(
                    messages,
                    tools,
                    min(self._cloud_timeout, timeout_s),
                    correlation_id=correlation_id,
                    cancel_event=cancel_event,
                    turn_deadline=turn_deadline,
                    ledger=ledger,
                    stage=stage,
                    operation=operation,
                )
            except (LLMUnavailableError, LLMTimeoutError) as err:
                if isinstance(err, LLMTimeoutError) and err.timeout_kind == "turn_deadline":
                    raise
                if cancel is not None and cancel.is_set():
                    raise LLMCancelledError("Cancelled before fallback") from err
                cooldown = 60 if getattr(err, "http_status", None) == 429 else 20
                with self._route_lock:
                    self._cloud_until = max(self._cloud_until, time.monotonic() + cooldown)
                logging.getLogger(__name__).warning("cloud_fallback reason=%s", err.error_code)
            finally:
                with self._route_lock:
                    self._cloud_busy = False
        remain = timeout_s - (time.monotonic() - start)
        if deadline is not None:
            remain = min(remain, deadline - time.monotonic())
        if remain <= 0:
            raise LLMTimeoutError("No time left for fallback", timeout_kind="turn_deadline")
        resolved_ledger = ledger or (binding.ledger if binding else None)
        resolved_stage: StepStage = stage or (binding.stage if binding else "answer_generation")
        resolved_op = operation or (binding.operation if binding else "complete_with_tools")
        with self.local.bind_turn_context(
            cancel_event=cancel,
            turn_deadline=deadline,
            ledger=resolved_ledger,
            stage=resolved_stage,
            operation=resolved_op,
        ):
            return self.local.complete_with_tools(messages, tools, remain, correlation_id=correlation_id)

    def readiness_status(self, *, timeout_s: float = 2.0) -> dict[str, Any]:
        local = self.local.readiness_status(timeout_s=timeout_s)
        if local.get("ready"):
            return dict(local, routing="cloud_first_local_fallback")
        if not self._settings.dm_allow_external_manual_egress:
            return local
        return super().readiness_status(timeout_s=timeout_s)


def build_llm_provider(settings: Settings) -> EgressSafeLLMProvider:
    """Optional cloud endpoint; never dispatch to it without egress clearance."""
    if not settings.dm_llm_cloud_base_url or not settings.dm_llm_cloud_model:
        return EgressSafeLLMProvider(settings=settings)
    cloud = settings.model_copy(
        update={
            "dm_llm_base_url": settings.dm_llm_cloud_base_url,
            "dm_llm_model": settings.dm_llm_cloud_model,
            "dm_llm_api_key": settings.dm_llm_cloud_api_key,
        }
    )
    return CloudWithLocalFallback(cloud, settings, cloud_timeout=settings.dm_llm_cloud_timeout_seconds)
