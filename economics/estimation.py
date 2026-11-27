"""Script-aware Cyrillic token estimation, downward-capable empirical calibration, and window packing.

Heuristic and empirically calibrated estimators are not provable upper bounds for arbitrary
unseen prompts or hidden provider framing. `TokenEstimate.is_provable_upper_bound` is True
only when backed by an exact caller-supplied tokenizer declaring `guarantees_exact_framing=True`.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .types import TokenEstimate, require_finite_non_neg_float, require_non_bool_int

DEFAULT_CYRILLIC_WEIGHT = 0.46
DEFAULT_OTHER_2BYTE_WEIGHT = 0.75
DEFAULT_MIN_CALIBRATION_MULTIPLIER = 0.45
DEFAULT_MAX_CALIBRATION_MULTIPLIER = 4.0

_MANUAL_EVIDENCE_MARKERS = (
    "РУКОВОДСТВО",
    "ДОКАЗАТЕЛЬСТВ",
    "ФРАГМЕНТ",
    "СТР.",
    "PDF",
    "CHUNK_ID",
    "EVIDENCE",
    "ТАБЛИЦА",
)
_QUERY_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_SHORT_TECH_TOKENS = frozenset({"гбц", "грм", "гур", "кпп", "тнвд", "egr", "егр", "кшм", "цпг", "ож", "вмт"})
_NORMATIVE_LINE_RE = re.compile(
    r"(?:\d+(?:[.,]\d+)?\s*(?:мм|н[·*.\s]?м|кгс|кпа|мпа|бар|°|град|мин|час)|"
    r"\b(?:зазор\w*|момент\w*|давлен\w*|запрещ\w*|недопустим\w*|холодн\w*|горяч\w*|"
    r"провер\w*|регулир\w*|отрегулир\w*|затяж\w*|затян\w*|замен\w*|промы\w*)\b)",
    re.IGNORECASE,
)


class ExactTokenizer(Protocol):
    """Optional caller-supplied exact tokenizer protocol."""

    tokenizer_id: str
    guarantees_exact_framing: bool

    def count_input_tokens(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        json_schema: Mapping[str, Any] | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        schema_billed_in_prompt: bool = False,
    ) -> int: ...


def _is_cyrillic(ch: str) -> bool:
    cp = ord(ch)
    return 0x0400 <= cp <= 0x052F


def _score_text_script_aware(
    text: str,
    *,
    cyrillic_weight: float = DEFAULT_CYRILLIC_WEIGHT,
    other_2byte_weight: float = DEFAULT_OTHER_2BYTE_WEIGHT,
) -> tuple[float, int, int]:
    """Return (estimated_tokens_float, cyrillic_chars, total_chars).

    Calibrated for Russian technical manuals on modern BPE tokenizers:
      - ASCII lowercase & whitespace: ~0.32 tok/char
      - ASCII uppercase, digits, punctuation: ~0.65 tok/char
      - Cyrillic letters: `cyrillic_weight` (default 0.46 tok/char)
      - Other 2-byte UTF-8 technical symbols (`±`, `°`, `·`): `other_2byte_weight` (0.75)
      - 3/4-byte UTF-8 chars: 1.5 tok/char
    """
    acc = 0.0
    cyr_count = 0
    total_chars = len(text)
    for ch in text:
        cp = ord(ch)
        if cp < 128:
            if ("a" <= ch <= "z") or ch in " \t\n\r":
                acc += 0.32
            else:
                acc += 0.65
        elif _is_cyrillic(ch):
            cyr_count += 1
            acc += cyrillic_weight
        elif cp < 0x800:
            acc += other_2byte_weight
        else:
            acc += 1.5
    return acc, cyr_count, total_chars


def estimate_text_tokens_cyrillic(
    text: str,
    *,
    cyrillic_weight: float = DEFAULT_CYRILLIC_WEIGHT,
    other_2byte_weight: float = DEFAULT_OTHER_2BYTE_WEIGHT,
) -> int:
    """Estimate tokens for a single text string with Cyrillic and technical-unit awareness."""
    if not text:
        return 0
    score, _, _ = _score_text_script_aware(
        text, cyrillic_weight=cyrillic_weight, other_2byte_weight=other_2byte_weight
    )
    return int(math.ceil(score))


@dataclass
class EstimateCalibrator:
    """Empirical rolling ratio calibrator supporting both upward and downward calibration."""

    max_window: int = 256
    _ratios: list[float] = field(default_factory=list)
    sample_count: int = 0
    under_estimate_count: int = 0
    max_observed_to_estimated_ratio: float = 0.0

    def __post_init__(self) -> None:
        require_non_bool_int("max_window", self.max_window, min_value=1)

    def record_observation(self, *, estimated_tokens: int, observed_tokens: int) -> None:
        est = require_non_bool_int("estimated_tokens", estimated_tokens, min_value=0)
        obs = require_non_bool_int("observed_tokens", observed_tokens, min_value=0)
        self.sample_count += 1
        if obs > est:
            self.under_estimate_count += 1
        ratio = (float(obs) / float(est)) if est > 0 else (float("inf") if obs > 0 else 1.0)
        if math.isfinite(ratio) and ratio > 0.0:
            self._ratios.append(ratio)
            if len(self._ratios) > self.max_window:
                self._ratios.pop(0)
            if ratio > self.max_observed_to_estimated_ratio:
                self.max_observed_to_estimated_ratio = ratio

    @property
    def under_estimate_rate(self) -> float:
        return (self.under_estimate_count / self.sample_count) if self.sample_count > 0 else 0.0

    @property
    def is_provable_upper_bound(self) -> bool:
        return False

    def recommended_multiplier(
        self,
        *,
        min_multiplier: float = DEFAULT_MIN_CALIBRATION_MULTIPLIER,
        max_multiplier: float = DEFAULT_MAX_CALIBRATION_MULTIPLIER,
        headroom_margin: float = 1.10,
    ) -> float:
        """Compute calibrated safety multiplier allowing downward adjustment below 1.0."""
        lo = require_finite_non_neg_float("min_multiplier", min_multiplier)
        hi = require_finite_non_neg_float("max_multiplier", max_multiplier)
        margin = require_finite_non_neg_float("headroom_margin", headroom_margin)
        if lo <= 0.0 or hi < lo or margin <= 0.0:
            raise ValueError("Invalid calibration multiplier bounds")
        if not self._ratios:
            return 1.0
        # Use conservative p95/max of recent observed/estimated ratios plus headroom so
        # over-estimation calibrates downward while under-estimation calibrates upward.
        sorted_ratios = sorted(self._ratios)
        idx = min(len(sorted_ratios) - 1, int(math.ceil(0.95 * len(sorted_ratios))) - 1)
        anchor = sorted_ratios[max(0, idx)]
        raw = anchor * margin
        return round(min(hi, max(lo, raw)), 4)


def _looks_like_evidence_message(text: str) -> bool:
    upper = text.upper()
    return any(marker in upper for marker in _MANUAL_EVIDENCE_MARKERS)


def estimate_request_tokens(
    messages: Sequence[Mapping[str, Any]],
    *,
    max_output_tokens: int,
    json_schema: Mapping[str, Any] | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
    schema_billed_in_prompt: bool = False,
    context_window_limit: int | None = None,
    cyrillic_weight: float = DEFAULT_CYRILLIC_WEIGHT,
    framing_base_tokens: int = 48,
    per_message_tokens: int = 8,
    tokenizer: ExactTokenizer | None = None,
    calibrator: EstimateCalibrator | None = None,
) -> TokenEstimate:
    """Compute a Cyrillic and context-window-aware pre-call TokenEstimate without retaining raw text."""
    safe_out = require_non_bool_int("max_output_tokens", max_output_tokens, min_value=0)
    safe_base = require_non_bool_int("framing_base_tokens", framing_base_tokens, min_value=0)
    safe_per_msg = require_non_bool_int("per_message_tokens", per_message_tokens, min_value=0)
    cw = require_finite_non_neg_float("cyrillic_weight", cyrillic_weight)
    if cw <= 0.0:
        raise ValueError("cyrillic_weight must be > 0")
    if context_window_limit is not None:
        require_non_bool_int("context_window_limit", context_window_limit, min_value=1)

    sys_acc = 0.0
    hist_acc = 0.0
    ev_acc = 0.0
    user_acc = 0.0
    schema_acc = 0.0
    cyr_total = 0
    char_total = 0
    has_opaque = False

    n_msgs = len(messages)
    last_user_idx = -1
    for idx, msg in enumerate(messages):
        if str(msg.get("role", "")).lower() == "user":
            last_user_idx = idx

    for idx, msg in enumerate(messages):
        role = str(msg.get("role", "")).lower()
        content = msg.get("content")
        if content is None:
            content_str = ""
        elif isinstance(content, str):
            content_str = content
        else:
            has_opaque = True
            content_str = json.dumps(content, ensure_ascii=False)

        score, cyr_c, tot_c = _score_text_script_aware(content_str, cyrillic_weight=cw)
        cyr_total += cyr_c
        char_total += tot_c

        for extra_key in ("name", "tool_call_id", "tool_calls"):
            extra_val = msg.get(extra_key)
            if extra_val is not None:
                extra_s = extra_val if isinstance(extra_val, str) else json.dumps(extra_val, ensure_ascii=False)
                ex_score, ex_cyr, ex_tot = _score_text_script_aware(extra_s, cyrillic_weight=cw)
                score += ex_score
                cyr_total += ex_cyr
                char_total += ex_tot

        if role in ("system", "developer"):
            sys_acc += score
        elif role == "tool":
            ev_acc += score
        elif idx == last_user_idx and role == "user":
            if _looks_like_evidence_message(content_str):
                ev_acc += score * 0.70
                user_acc += score * 0.30
            else:
                user_acc += score
        else:
            hist_acc += score

    if schema_billed_in_prompt and json_schema is not None:
        s_score, s_cyr, s_tot = _score_text_script_aware(
            json.dumps(json_schema, ensure_ascii=False), cyrillic_weight=cw
        )
        schema_acc += s_score
        cyr_total += s_cyr
        char_total += s_tot
    if tools:
        t_score, t_cyr, t_tot = _score_text_script_aware(
            json.dumps(list(tools), ensure_ascii=False), cyrillic_weight=cw
        )
        schema_acc += t_score
        cyr_total += t_cyr
        char_total += t_tot

    cyr_ratio = round(cyr_total / char_total, 4) if char_total > 0 else 0.0
    framing_est = safe_base + safe_per_msg * n_msgs
    sys_est = int(math.ceil(sys_acc))
    hist_est = int(math.ceil(hist_acc))
    ev_est = int(math.ceil(ev_acc))
    user_est = int(math.ceil(user_acc))
    schema_est = int(math.ceil(schema_acc))

    warnings: list[str] = []
    if has_opaque:
        warnings.append("opaque_or_multimodal_content_unbounded")

    def _ctx_metrics(est_in: int) -> tuple[float | None, bool]:
        if context_window_limit is None:
            return None, False
        util = round((est_in + safe_out) / float(context_window_limit), 4)
        overflow = (est_in + safe_out) > context_window_limit
        if overflow:
            warnings.append("estimated_tokens_exceed_context_window_limit")
        elif util >= 0.85:
            warnings.append("high_context_window_utilization")
        return util, overflow

    if tokenizer is not None:
        exact_in = require_non_bool_int(
            "tokenizer.count_input_tokens",
            tokenizer.count_input_tokens(
                messages,
                json_schema=json_schema,
                tools=tools,
                schema_billed_in_prompt=schema_billed_in_prompt,
            ),
            min_value=0,
        )
        guarantees_framing = bool(getattr(tokenizer, "guarantees_exact_framing", False))
        tok_id = str(getattr(tokenizer, "tokenizer_id", "") or "")
        if not tok_id:
            guarantees_framing = False
            warnings.append("tokenizer_id_missing_bound_not_provable")
        if not guarantees_framing:
            warnings.append("tokenizer_does_not_guarantee_framing_or_schema_overhead")
        util, overflow = _ctx_metrics(exact_in)
        return TokenEstimate(
            estimated_input_tokens=exact_in,
            estimated_output_tokens=safe_out,
            bound_basis="exact_tokenizer",
            is_provable_upper_bound=guarantees_framing,
            safety_multiplier=1.0,
            tokenizer_id=tok_id or None,
            system_tokens_est=sys_est,
            history_context_tokens_est=hist_est,
            manual_evidence_tokens_est=ev_est,
            user_query_tokens_est=user_est,
            tool_schema_tokens_est=schema_est,
            framing_tokens_est=framing_est,
            cyrillic_char_ratio=cyr_ratio,
            context_window_limit=context_window_limit,
            context_utilization_ratio=util,
            context_overflow_risk=overflow,
            warnings=tuple(warnings),
        )

    warnings.append("heuristic_without_tokenizer_guarantee")
    raw_est = framing_est + sys_est + hist_est + ev_est + user_est + schema_est

    if calibrator is not None and calibrator.sample_count > 0:
        mult = calibrator.recommended_multiplier()
        cal_in = int(math.ceil(raw_est * mult))
        warnings.append("empirical_calibration_is_not_a_provable_bound")
        util, overflow = _ctx_metrics(cal_in)
        return TokenEstimate(
            estimated_input_tokens=cal_in,
            estimated_output_tokens=safe_out,
            bound_basis="empirical_calibrated",
            is_provable_upper_bound=False,
            safety_multiplier=mult,
            tokenizer_id=None,
            system_tokens_est=sys_est,
            history_context_tokens_est=hist_est,
            manual_evidence_tokens_est=ev_est,
            user_query_tokens_est=user_est,
            tool_schema_tokens_est=schema_est,
            framing_tokens_est=framing_est,
            cyrillic_char_ratio=cyr_ratio,
            context_window_limit=context_window_limit,
            context_utilization_ratio=util,
            context_overflow_risk=overflow,
            warnings=tuple(warnings),
        )

    util, overflow = _ctx_metrics(raw_est)
    return TokenEstimate(
        estimated_input_tokens=raw_est,
        estimated_output_tokens=safe_out,
        bound_basis="heuristic_script_aware",
        is_provable_upper_bound=False,
        safety_multiplier=1.0,
        tokenizer_id=None,
        system_tokens_est=sys_est,
        history_context_tokens_est=hist_est,
        manual_evidence_tokens_est=ev_est,
        user_query_tokens_est=user_est,
        tool_schema_tokens_est=schema_est,
        framing_tokens_est=framing_est,
        cyrillic_char_ratio=cyr_ratio,
        context_window_limit=context_window_limit,
        context_utilization_ratio=util,
        context_overflow_risk=overflow,
        warnings=tuple(warnings),
    )


def _extract_focus_stems(text: str) -> set[str]:
    low = (text or "").lower().replace("ё", "е")
    stems: set[str] = set()
    for tok in _QUERY_TOKEN_RE.findall(low):
        if len(tok) >= 4:
            stems.add(tok[:5] if len(tok) >= 6 else tok[:4])
        elif tok in _SHORT_TECH_TOKENS:
            stems.add(tok)
    return stems


def select_query_focused_window(
    text: str,
    *,
    max_chars: int,
    query_hint: str = "",
) -> tuple[str, bool]:
    """Select the highest-relevance contiguous line window fitting max_chars without dropping norms."""
    if len(text) <= max_chars:
        return text, False
    if max_chars <= 80:
        return text[:max_chars], True

    lines = text.splitlines()
    if len(lines) <= 2:
        return text[:max_chars].rstrip(), True

    q_stems = _extract_focus_stems(query_hint)
    line_scores: list[float] = []
    for ln in lines:
        score = 0.0
        if q_stems:
            ln_stems = _extract_focus_stems(ln)
            score += 3.0 * len(q_stems & ln_stems)
        if _NORMATIVE_LINE_RE.search(ln):
            score += 1.5
        line_scores.append(score)

    best_score = -1.0
    best_span = (0, 0)
    n = len(lines)
    for start in range(n):
        cur_len = 0
        cur_score = 0.0
        end = start
        while end < n:
            add_len = len(lines[end]) + (1 if end > start else 0)
            if cur_len + add_len > max_chars:
                break
            cur_len += add_len
            cur_score += line_scores[end]
            end += 1
        if end == start:
            if line_scores[start] > best_score:
                best_score = line_scores[start]
                best_span = (start, start + 1)
            continue
        if cur_score > best_score:
            best_score = cur_score
            best_span = (start, end)

    s_idx, e_idx = best_span
    if best_score <= 0.0:
        out_lines: list[str] = []
        used = 0
        for ln in lines:
            add = len(ln) + (1 if out_lines else 0)
            if used + add > max_chars:
                break
            out_lines.append(ln)
            used += add
        selected = "\n".join(out_lines) if out_lines else text[:max_chars]
        return selected.rstrip(), True

    selected = "\n".join(lines[s_idx:e_idx])
    if len(selected) > max_chars:
        selected = selected[:max_chars].rstrip()
    return selected, True


def distribute_char_budgets(
    item_lengths: Sequence[tuple[str, int]],
    total_budget: int,
    *,
    min_per_item: int = 220,
) -> dict[str, int]:
    """Water-filling character quota allocation preserving short items in full."""
    if not item_lengths:
        return {}
    caps: dict[str, int] = {}
    remaining = max(total_budget, min_per_item * len(item_lengths))
    unresolved = list(item_lengths)
    while unresolved:
        fair = max(min_per_item, remaining // len(unresolved))
        fitted = [(item_id, ln) for item_id, ln in unresolved if ln <= fair]
        if not fitted:
            for item_id, _ in unresolved:
                caps[item_id] = fair
            break
        for item_id, ln in fitted:
            caps[item_id] = ln
            remaining -= ln
        unresolved = [(item_id, ln) for item_id, ln in unresolved if ln > fair]
    return caps


def pack_messages_to_window(
    messages: Sequence[Mapping[str, Any]],
    *,
    context_window_limit: int,
    max_output_tokens: int,
    tools: Sequence[Mapping[str, Any]] | None = None,
    json_schema: Mapping[str, Any] | None = None,
    schema_billed_in_prompt: bool = False,
    headroom_tokens: int = 128,
    min_content_chars: int = 240,
    query_hint: str = "",
    tokenizer: ExactTokenizer | None = None,
    calibrator: EstimateCalibrator | None = None,
) -> tuple[list[dict[str, Any]], TokenEstimate, bool]:
    """Pack oversized evidence/history messages to fit context_window_limit while failing closed on real overflow.

    Only trims middle history/tool messages or evidence segments when the fixed system prompt +
    output reservation itself leaves sufficient input headroom. Genuine overflows remain flagged
    with `estimate.context_overflow_risk == True`.
    """
    packed: list[dict[str, Any]] = [dict(m) for m in messages]
    est = estimate_request_tokens(
        packed,
        max_output_tokens=max_output_tokens,
        json_schema=json_schema,
        tools=tools,
        schema_billed_in_prompt=schema_billed_in_prompt,
        context_window_limit=context_window_limit,
        tokenizer=tokenizer,
        calibrator=calibrator,
    )
    target_input = context_window_limit - max_output_tokens - max(0, headroom_tokens)
    if not est.context_overflow_risk and est.estimated_input_tokens <= target_input:
        return packed, est, False
    if target_input < 128:
        return packed, est, False

    was_packed = False
    # Identify packable messages: tool observations, older history turns, and evidence-bearing user messages.
    last_user_idx = max((i for i, m in enumerate(packed) if str(m.get("role", "")).lower() == "user"), default=-1)
    packable_indices: list[int] = []
    for idx, msg in enumerate(packed):
        role = str(msg.get("role", "")).lower()
        content = msg.get("content")
        if not isinstance(content, str) or len(content) <= min_content_chars:
            continue
        if role == "tool":
            packable_indices.append(idx)
        elif role in ("assistant", "user") and idx != last_user_idx:
            packable_indices.append(idx)
        elif idx == last_user_idx and _looks_like_evidence_message(content):
            packable_indices.append(idx)

    if not packable_indices:
        return packed, est, False

    # Check whether even minimizing packable messages can fit (genuine overflow stays fail-closed).
    current_lengths = [(str(idx), len(str(packed[idx]["content"]))) for idx in packable_indices]
    total_chars = sum(ln for _, ln in current_lengths)
    cur_est = est
    for _ in range(8):
        if not cur_est.context_overflow_risk and cur_est.estimated_input_tokens <= target_input:
            break
        ratio = target_input / max(1, cur_est.estimated_input_tokens)
        next_budget = int(total_chars * min(0.85, max(0.45, ratio * 0.90)))
        floor_budget = min_content_chars * len(packable_indices)
        if next_budget < floor_budget:
            next_budget = floor_budget
        caps = distribute_char_budgets(current_lengths, next_budget, min_per_item=min_content_chars)
        changed = False
        for idx in packable_indices:
            raw_text = str(packed[idx]["content"])
            cap = caps[str(idx)]
            if len(raw_text) > cap:
                trimmed, did_trim = select_query_focused_window(raw_text, max_chars=cap, query_hint=query_hint)
                if did_trim and len(trimmed) < len(raw_text):
                    packed[idx]["content"] = trimmed
                    changed = True
                    was_packed = True
        cur_est = estimate_request_tokens(
            packed,
            max_output_tokens=max_output_tokens,
            json_schema=json_schema,
            tools=tools,
            schema_billed_in_prompt=schema_billed_in_prompt,
            context_window_limit=context_window_limit,
            tokenizer=tokenizer,
            calibrator=calibrator,
        )
        current_lengths = [(str(idx), len(str(packed[idx]["content"]))) for idx in packable_indices]
        new_total = sum(ln for _, ln in current_lengths)
        if not changed or new_total >= total_chars:
            break
        total_chars = new_total

    return packed, cur_est, was_packed
