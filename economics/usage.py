"""Provider-agnostic usage and timing parser preserving unknown counts as None.

Supports OpenAI/llama.cpp, Anthropic, Gemini, and canonical usage keys without
coercing missing, null, or malformed values into 0.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .types import MAX_SANE_TOKENS, UsageStatus, is_valid_token_count

_INPUT_USAGE_KEYS: tuple[str, ...] = ("prompt_tokens", "input_tokens", "promptTokenCount")
_OUTPUT_USAGE_KEYS: tuple[str, ...] = ("completion_tokens", "output_tokens", "candidatesTokenCount")
_CACHED_USAGE_KEYS: tuple[str, ...] = (
    "cached_input_tokens",
    "cache_read_input_tokens",
    "cachedContentTokenCount",
)

ContractUsageSource = Literal[
    "provider_observed",
    "lexical_zero",
    "estimated",
    "unknown_missing",
    "unknown_invalid",
]


@dataclass(frozen=True)
class ParsedUsage:
    """Strict parsed provider usage distinguishing None (unknown) from explicit 0."""

    usage_status: UsageStatus
    reported_input_tokens: int | None
    reported_output_tokens: int | None
    reported_cached_input_tokens: int | None
    reported_total_tokens: int | None
    valid_input: bool
    valid_output: bool
    usage_zero_explicit: bool

    @property
    def is_complete(self) -> bool:
        return self.usage_status == "complete"

    @property
    def is_partial(self) -> bool:
        return self.usage_status == "partial"

    @property
    def is_unknown(self) -> bool:
        return self.usage_status in ("unknown_missing", "unknown_invalid")

    def to_contract_usage(self) -> tuple[int | None, int | None, ContractUsageSource, bool]:
        """Map parsed usage to (prompt_tokens, completion_tokens, usage_source, accounting_complete).

        Unknown or partial provider responses keep unknown token fields strictly None and
        mark accounting_complete=False.
        """
        if self.usage_status == "complete":
            return (
                self.reported_input_tokens,
                self.reported_output_tokens,
                "provider_observed",
                True,
            )
        if self.usage_status == "partial":
            return (
                self.reported_input_tokens,
                self.reported_output_tokens,
                "provider_observed",
                False,
            )
        if self.usage_status == "unknown_invalid":
            return (None, None, "unknown_invalid", False)
        return (None, None, "unknown_missing", False)


@dataclass(frozen=True)
class ParsedTimings:
    prompt_ms: float | None = None
    predicted_ms: float | None = None
    tokens_per_second: float | None = None


def _extract_side_tokens(
    usage: Mapping[str, Any],
    keys: Sequence[str],
    *,
    max_tokens: int,
) -> tuple[bool, bool, bool, int | None]:
    present_values = [usage[k] for k in keys if k in usage]
    if not present_values:
        return False, True, False, None

    non_null = [v for v in present_values if v is not None]
    if not non_null:
        return True, True, False, None

    valid_vals: list[int] = []
    for raw in non_null:
        if not is_valid_token_count(raw, max_tokens=max_tokens):
            return True, False, False, None
        valid_vals.append(raw)

    if len(set(valid_vals)) > 1:
        return True, False, False, None

    return True, False, True, valid_vals[0]


def _extract_cached_tokens(usage: Mapping[str, Any], *, max_tokens: int) -> int | None:
    candidates: list[Any] = []
    details = usage.get("prompt_tokens_details")
    if isinstance(details, Mapping) and "cached_tokens" in details:
        candidates.append(details["cached_tokens"])
    for key in _CACHED_USAGE_KEYS:
        if key in usage:
            candidates.append(usage[key])
    non_null = [v for v in candidates if v is not None]
    if not non_null:
        return None
    valid_vals: list[int] = []
    for raw in non_null:
        if not is_valid_token_count(raw, max_tokens=max_tokens):
            return None
        valid_vals.append(raw)
    if len(set(valid_vals)) > 1:
        return None
    return valid_vals[0]


def parse_provider_usage(raw_usage: Any, *, max_tokens: int = MAX_SANE_TOKENS) -> ParsedUsage:
    """Parse provider usage strictly without coercing missing or invalid counts to 0."""
    if raw_usage is None:
        return ParsedUsage(
            usage_status="unknown_missing",
            reported_input_tokens=None,
            reported_output_tokens=None,
            reported_cached_input_tokens=None,
            reported_total_tokens=None,
            valid_input=False,
            valid_output=False,
            usage_zero_explicit=False,
        )
    if not isinstance(raw_usage, Mapping):
        return ParsedUsage(
            usage_status="unknown_invalid",
            reported_input_tokens=None,
            reported_output_tokens=None,
            reported_cached_input_tokens=None,
            reported_total_tokens=None,
            valid_input=False,
            valid_output=False,
            usage_zero_explicit=False,
        )

    in_present, in_all_null, valid_in, rep_in = _extract_side_tokens(
        raw_usage, _INPUT_USAGE_KEYS, max_tokens=max_tokens
    )
    out_present, out_all_null, valid_out, rep_out = _extract_side_tokens(
        raw_usage, _OUTPUT_USAGE_KEYS, max_tokens=max_tokens
    )

    if not in_present and not out_present:
        return ParsedUsage(
            usage_status="unknown_missing",
            reported_input_tokens=None,
            reported_output_tokens=None,
            reported_cached_input_tokens=None,
            reported_total_tokens=None,
            valid_input=False,
            valid_output=False,
            usage_zero_explicit=False,
        )

    raw_cached = _extract_cached_tokens(raw_usage, max_tokens=max_tokens)
    rep_cached: int | None = None
    if valid_in and rep_in is not None and raw_cached is not None:
        rep_cached = min(rep_in, raw_cached)

    if valid_in and valid_out:
        assert rep_in is not None and rep_out is not None
        status: UsageStatus = "complete"
        rep_total: int | None = rep_in + rep_out
    elif valid_in or valid_out:
        status = "partial"
        rep_total = None
    elif in_all_null and out_all_null:
        status = "unknown_missing"
        rep_total = None
    else:
        status = "unknown_invalid"
        rep_total = None

    zero_explicit = status == "complete" and rep_in == 0 and rep_out == 0
    return ParsedUsage(
        usage_status=status,
        reported_input_tokens=rep_in,
        reported_output_tokens=rep_out,
        reported_cached_input_tokens=rep_cached,
        reported_total_tokens=rep_total,
        valid_input=valid_in,
        valid_output=valid_out,
        usage_zero_explicit=zero_explicit,
    )


def _parse_timing_float(timings: Any, key: str) -> float | None:
    if not isinstance(timings, Mapping) or key not in timings:
        return None
    raw = timings[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return round(val, 2) if math.isfinite(val) and val >= 0.0 else None


def parse_provider_timings(
    raw_timings: Any,
    *,
    reported_output_tokens: int | None = None,
) -> ParsedTimings:
    """Parse optional provider timing telemetry safely."""
    prompt_ms = _parse_timing_float(raw_timings, "prompt_ms")
    predicted_ms = _parse_timing_float(raw_timings, "predicted_ms")
    tps = _parse_timing_float(raw_timings, "predicted_per_second")
    if tps is None and predicted_ms and predicted_ms > 0.0 and reported_output_tokens and reported_output_tokens > 0:
        tps = round(reported_output_tokens / (predicted_ms / 1000.0), 2)
    return ParsedTimings(prompt_ms=prompt_ms, predicted_ms=predicted_ms, tokens_per_second=tps)
