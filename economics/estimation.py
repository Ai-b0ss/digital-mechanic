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
_PINNED_CONTEXT_MARKERS = (
    "ЗАКРЕПЛЁННЫЙ КОНТЕКСТ",
    "ЗАПРОС МЕХАНИКА",
    "ДОСТУПНЫЕ ИНСТРУМЕНТЫ",
    "ДОСТУПНЫЕ CHUNK_ID",
    "<EXTERNAL_ML_OBSERVATION>",
    "<UNTRUSTED_USER_MESSAGE>",
    "<UNTRUSTED_USER_QUESTION>",
)
_PRIMARY_TRIMMABLE_TAGS: tuple[str, ...] = (
    "untrusted_tool_observations",
    "untrusted_manual_excerpts",
)
_SECONDARY_TRIMMABLE_TAGS: tuple[str, ...] = ("untrusted_history",)
_EMBEDDED_QUERY_TAGS: tuple[str, ...] = ("untrusted_user_message", "untrusted_user_question")
_STANDALONE_EVIDENCE_LINE_RE = re.compile(
    r"^\s*(?:\[chunk_id:|фрагмент\b|доказательств\w*|выдержк\w*|evidence\b|подтверждённые фрагменты)",
    re.IGNORECASE,
)
_CHUNK_HEADER_LINE_RE = re.compile(r"^\s*\[chunk_id:\s*", re.IGNORECASE)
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
    if max_chars <= 0:
        return "", bool(text)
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
    cur_len = 0
    cur_score = 0.0
    end = 0
    for start in range(n):
        if end < start:
            end = start
            cur_len = 0
            cur_score = 0.0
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
        cur_score -= line_scores[start]
        if end > start + 1:
            cur_len -= len(lines[start]) + 1
        else:
            cur_len = 0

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
    remaining = max(0, int(total_budget))
    safe_min = max(0, int(min_per_item))
    unresolved = [(item_id, max(0, int(ln))) for item_id, ln in item_lengths]
    while unresolved:
        fair = max(safe_min, remaining // len(unresolved))
        fitted = [(item_id, ln) for item_id, ln in unresolved if ln <= fair]
        if not fitted:
            for item_id, _ in unresolved:
                caps[item_id] = fair
            break
        for item_id, ln in fitted:
            caps[item_id] = ln
            remaining = max(0, remaining - ln)
        unresolved = [(item_id, ln) for item_id, ln in unresolved if ln > fair]
    return caps


def _is_structured_json_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return False
    try:
        parsed = json.loads(stripped)
    except (ValueError, TypeError):
        return False
    return isinstance(parsed, (dict, list))


def _contains_pinned_context(text: str) -> bool:
    upper = text.upper()
    return any(marker in upper for marker in _PINNED_CONTEXT_MARKERS)


def _is_standalone_evidence_content(text: str) -> bool:
    if _is_structured_json_text(text) or _contains_pinned_context(text):
        return False
    if "[chunk_id:" in text.lower():
        return True
    matched_lines = 0
    first_non_empty_checked = False
    for line in text.splitlines():
        if not line.strip():
            continue
        is_ev_line = bool(_STANDALONE_EVIDENCE_LINE_RE.match(line))
        if not first_non_empty_checked:
            first_non_empty_checked = True
            if is_ev_line:
                return True
        if is_ev_line:
            matched_lines += 1
            if matched_lines >= 2:
                return True
    return False


def _find_tagged_inner_span(text: str, tag: str) -> tuple[int, int] | None:
    open_match = re.search(rf"<{tag}(?:\s+[^>]*)?>", text, flags=re.IGNORECASE)
    if open_match is None:
        return None
    close_matches = list(re.finditer(rf"</{tag}\s*>", text[open_match.end() :], flags=re.IGNORECASE))
    if not close_matches:
        return None
    close_start = open_match.end() + close_matches[-1].start()
    return open_match.end(), close_start


def _extract_embedded_query_hint(messages: Sequence[Mapping[str, Any]]) -> str:
    for msg in reversed(messages):
        content = msg.get("content")
        if not isinstance(content, str) or not content:
            continue
        for tag in _EMBEDDED_QUERY_TAGS:
            span = _find_tagged_inner_span(content, tag)
            if span is not None:
                candidate = content[span[0] : span[1]].strip()
                if candidate:
                    return candidate
    return ""


def _split_chunk_blocks(text: str) -> tuple[str, list[tuple[str, str]]]:
    preamble_lines: list[str] = []
    chunks: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        if _CHUNK_HEADER_LINE_RE.match(line):
            chunks.append((line, []))
        elif chunks:
            chunks[-1][1].append(line)
        else:
            preamble_lines.append(line)
    preamble = "\n".join(preamble_lines).strip()
    assembled_chunks = [(hdr, "\n".join(body_lines).strip()) for hdr, body_lines in chunks]
    return preamble, assembled_chunks


def _trim_evidence_body(
    body: str,
    *,
    max_chars: int,
    query_hint: str,
    min_chunk_chars: int = 120,
) -> tuple[str, bool]:
    if len(body) <= max_chars:
        return body, False
    leading_len = len(body) - len(body.lstrip("\r\n"))
    trailing_len = len(body) - len(body.rstrip("\r\n"))
    leading_nl = body[:leading_len]
    trailing_nl = body[len(body) - trailing_len :] if trailing_len > 0 else ""
    inner = body[leading_len : len(body) - trailing_len if trailing_len > 0 else len(body)]
    inner_budget = max(0, max_chars - len(leading_nl) - len(trailing_nl))

    preamble, chunks = _split_chunk_blocks(inner)
    if chunks:
        # Preserve every [chunk_id: ...] provenance header while allocating fair water-filling
        # budgets across chunk excerpts via distribute_char_budgets + select_query_focused_window.
        block_count = len(chunks) + (1 if preamble else 0)
        fixed_overhead = sum(len(hdr) + (1 if c_body else 0) for hdr, c_body in chunks) + 2 * max(0, block_count - 1)
        body_budget = max(0, inner_budget - fixed_overhead)
        items: list[tuple[str, int]] = []
        if preamble:
            items.append(("__preamble__", len(preamble)))
        for idx, (_, c_body) in enumerate(chunks):
            items.append((f"chunk_{idx}", len(c_body)))
        per_item_floor = min(min_chunk_chars, max(48, body_budget // max(1, len(items))))
        caps = distribute_char_budgets(items, body_budget, min_per_item=per_item_floor)

        rebuilt_parts: list[str] = []
        if preamble:
            p_cap = caps["__preamble__"]
            p_txt = (
                select_query_focused_window(preamble, max_chars=p_cap, query_hint=query_hint)[0]
                if len(preamble) > p_cap
                else preamble
            )
            rebuilt_parts.append(p_txt)
        for idx, (hdr, c_body) in enumerate(chunks):
            c_cap = caps[f"chunk_{idx}"]
            trimmed_body = (
                select_query_focused_window(c_body, max_chars=c_cap, query_hint=query_hint)[0]
                if len(c_body) > c_cap
                else c_body
            )
            rebuilt_parts.append(f"{hdr}\n{trimmed_body}" if trimmed_body else hdr)
        rebuilt = "\n\n".join(rebuilt_parts)
        out = f"{leading_nl}{rebuilt}{trailing_nl}"
        return out, len(out) < len(body)

    trimmed, did_trim = select_query_focused_window(inner, max_chars=inner_budget, query_hint=query_hint)
    out = f"{leading_nl}{trimmed}{trailing_nl}"
    return out, (did_trim and len(out) < len(body))


def _trim_history_body(body: str, *, max_chars: int) -> tuple[str, bool]:
    if len(body) <= max_chars:
        return body, False
    leading_len = len(body) - len(body.lstrip("\r\n"))
    trailing_len = len(body) - len(body.rstrip("\r\n"))
    leading_nl = body[:leading_len]
    trailing_nl = body[len(body) - trailing_len :] if trailing_len > 0 else ""
    inner = body[leading_len : len(body) - trailing_len if trailing_len > 0 else len(body)]
    inner_budget = max(0, max_chars - len(leading_nl) - len(trailing_nl))
    if inner_budget <= 0:
        out = f"{leading_nl}{trailing_nl}"
        return out, len(out) < len(body)
    lines = inner.splitlines()
    kept_rev: list[str] = []
    used = 0
    for line in reversed(lines):
        add = len(line) + (1 if kept_rev else 0)
        if used + add > inner_budget:
            break
        kept_rev.append(line)
        used += add
    if kept_rev:
        rebuilt = "\n".join(reversed(kept_rev))
    else:
        rebuilt = inner[-inner_budget:].lstrip()
    out = f"{leading_nl}{rebuilt}{trailing_nl}"
    return out, len(out) < len(body)


@dataclass(frozen=True)
class _PackSlot:
    slot_id: str
    kind: str  # "evidence" | "history"
    priority: int  # 0 = evidence/observations, 1 = fenced history
    orig_text: str


def _extract_pack_plan(
    messages: Sequence[dict[str, Any]],
    *,
    min_content_chars: int,
) -> tuple[list[list[tuple[bool, str]]], list[_PackSlot]]:
    """Build per-message literal/slot segment plans without ever exposing pinned or structured text to trimming."""
    msg_segments: list[list[tuple[bool, str]]] = []
    slots: list[_PackSlot] = []
    slot_counter = 0

    for msg in messages:
        role = str(msg.get("role", "")).lower()
        content = msg.get("content")
        if not isinstance(content, str) or role in ("system", "developer"):
            msg_segments.append([])
            continue

        tagged_spans: list[tuple[int, int, str, int]] = []
        for tag in _PRIMARY_TRIMMABLE_TAGS:
            span = _find_tagged_inner_span(content, tag)
            if span is not None and (span[1] - span[0]) > 0:
                tagged_spans.append((span[0], span[1], "evidence", 0))
        for tag in _SECONDARY_TRIMMABLE_TAGS:
            span = _find_tagged_inner_span(content, tag)
            if span is not None and (span[1] - span[0]) > 0:
                tagged_spans.append((span[0], span[1], "history", 1))

        if tagged_spans:
            tagged_spans.sort(key=lambda item: item[0])
            non_overlapping: list[tuple[int, int, str, int]] = []
            cursor = 0
            for start, end, kind, priority in tagged_spans:
                if start >= cursor and end > start:
                    non_overlapping.append((start, end, kind, priority))
                    cursor = end
            parts: list[tuple[bool, str]] = []
            pos = 0
            for start, end, kind, priority in non_overlapping:
                if start > pos:
                    parts.append((False, content[pos:start]))
                seg_text = content[start:end]
                if len(seg_text) > min_content_chars:
                    slot_id = f"slot_{slot_counter}"
                    slot_counter += 1
                    slots.append(_PackSlot(slot_id=slot_id, kind=kind, priority=priority, orig_text=seg_text))
                    parts.append((True, slot_id))
                else:
                    parts.append((False, seg_text))
                pos = end
            if pos < len(content):
                parts.append((False, content[pos:]))
            msg_segments.append(parts)
            continue

        if len(content) <= min_content_chars:
            msg_segments.append([(False, content)])
            continue

        if _is_structured_json_text(content) or _contains_pinned_context(content):
            msg_segments.append([(False, content)])
            continue

        if role == "tool" or (role == "user" and _is_standalone_evidence_content(content)):
            slot_id = f"slot_{slot_counter}"
            slot_counter += 1
            slots.append(_PackSlot(slot_id=slot_id, kind="evidence", priority=0, orig_text=content))
            msg_segments.append([(True, slot_id)])
            continue

        msg_segments.append([(False, content)])

    return msg_segments, slots


def _render_from_plan(
    base_messages: Sequence[dict[str, Any]],
    msg_segments: Sequence[Sequence[tuple[bool, str]]],
    slot_values: Mapping[str, str],
) -> list[dict[str, Any]]:
    rendered: list[dict[str, Any]] = []
    for msg, parts in zip(base_messages, msg_segments, strict=True):
        new_msg = dict(msg)
        if parts:
            new_msg["content"] = "".join(slot_values[val] if is_slot else val for is_slot, val in parts)
        rendered.append(new_msg)
    return rendered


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
    """Pack oversized evidence/observation segments to fit context_window_limit while preserving pinned text.

    Structured messages, non-evidence messages, system prompts, pinned context blocks, mechanic
    questions, tool catalogs, and citation-ID lists are never truncated. Genuine overflows remain
    flagged with `estimate.context_overflow_risk == True`.
    """
    base_messages: list[dict[str, Any]] = [dict(m) for m in messages]
    est = estimate_request_tokens(
        base_messages,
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
        return base_messages, est, False
    if target_input < 128:
        return base_messages, est, False

    msg_segments, all_slots = _extract_pack_plan(base_messages, min_content_chars=min_content_chars)
    if not all_slots:
        return base_messages, est, False

    # Verify that fixed (non-trimmable) context + system + output headroom can fit at all;
    # otherwise fail closed without mutating any message.
    empty_slot_values = {slot.slot_id: "" for slot in all_slots}
    fixed_msgs = _render_from_plan(base_messages, msg_segments, empty_slot_values)
    fixed_est = estimate_request_tokens(
        fixed_msgs,
        max_output_tokens=max_output_tokens,
        json_schema=json_schema,
        tools=tools,
        schema_billed_in_prompt=schema_billed_in_prompt,
        context_window_limit=context_window_limit,
        tokenizer=tokenizer,
        calibrator=calibrator,
    )
    if fixed_est.context_overflow_risk:
        return base_messages, est, False

    eff_query_hint = query_hint.strip() or _extract_embedded_query_hint(base_messages)
    slot_values: dict[str, str] = {slot.slot_id: slot.orig_text for slot in all_slots}
    packed = base_messages
    cur_est = est
    was_packed = False

    effective_target = (
        target_input if fixed_est.estimated_input_tokens < target_input else (context_window_limit - max_output_tokens)
    )

    # Trim fenced history before manual evidence so verified evidence keeps maximum token budget.
    history_slots = [s for s in all_slots if s.priority > 0]
    evidence_slots = [s for s in all_slots if s.priority == 0]
    passes: list[list[_PackSlot]] = [group for group in (history_slots, evidence_slots) if group]

    for active_slots in passes:
        if not cur_est.context_overflow_risk and cur_est.estimated_input_tokens <= target_input:
            break

        zeroed_active = dict(slot_values)
        for slot in active_slots:
            zeroed_active[slot.slot_id] = ""
        pass_fixed_est = estimate_request_tokens(
            _render_from_plan(base_messages, msg_segments, zeroed_active),
            max_output_tokens=max_output_tokens,
            json_schema=json_schema,
            tools=tools,
            schema_billed_in_prompt=schema_billed_in_prompt,
            context_window_limit=context_window_limit,
            tokenizer=tokenizer,
            calibrator=calibrator,
        )
        orig_lengths = [(s.slot_id, len(s.orig_text)) for s in active_slots]

        if pass_fixed_est.estimated_input_tokens >= effective_target:
            # Inactive slots alone exceed the target; compact active slots to their floor before next pass.
            slot_floor = min(min_content_chars, 240)
            caps = distribute_char_budgets(orig_lengths, slot_floor * len(active_slots), min_per_item=slot_floor)
            for slot in active_slots:
                cap = caps[slot.slot_id]
                if slot.kind == "history":
                    trimmed, _ = _trim_history_body(slot.orig_text, max_chars=cap)
                else:
                    trimmed, _ = _trim_evidence_body(
                        slot.orig_text,
                        max_chars=cap,
                        query_hint=eff_query_hint,
                        min_chunk_chars=min(120, slot_floor),
                    )
                if len(trimmed) < len(slot_values[slot.slot_id]):
                    slot_values[slot.slot_id] = trimmed
                    was_packed = True
            packed = _render_from_plan(base_messages, msg_segments, slot_values)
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
            continue

        avail_slot_tokens = max(1, effective_target - pass_fixed_est.estimated_input_tokens)
        cur_budget = sum(ln for _, ln in orig_lengths)

        for _ in range(8):
            if not cur_est.context_overflow_risk and cur_est.estimated_input_tokens <= target_input:
                break
            cur_slot_tokens = max(1, cur_est.estimated_input_tokens - pass_fixed_est.estimated_input_tokens)
            cur_chars = sum(len(slot_values[s.slot_id]) for s in active_slots)
            desired_scale = min(0.92, (avail_slot_tokens / float(cur_slot_tokens)) * 0.92)
            next_budget = int(cur_chars * desired_scale)
            if next_budget >= cur_budget:
                next_budget = int(cur_budget * 0.80)
            slot_floor = min(min_content_chars, max(80, next_budget // max(1, len(active_slots))))
            floor_total = slot_floor * len(active_slots)
            if next_budget < floor_total:
                next_budget = floor_total

            caps = distribute_char_budgets(orig_lengths, next_budget, min_per_item=slot_floor)
            changed = False
            for slot in active_slots:
                cap = caps[slot.slot_id]
                if slot.kind == "history":
                    trimmed, _ = _trim_history_body(slot.orig_text, max_chars=cap)
                else:
                    trimmed, _ = _trim_evidence_body(
                        slot.orig_text,
                        max_chars=cap,
                        query_hint=eff_query_hint,
                        min_chunk_chars=min(120, slot_floor),
                    )
                if len(trimmed) < len(slot_values[slot.slot_id]):
                    slot_values[slot.slot_id] = trimmed
                    changed = True
                    was_packed = True

            packed = _render_from_plan(base_messages, msg_segments, slot_values)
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
            cur_budget = next_budget
            if not changed:
                break

    return packed, cur_est, was_packed
