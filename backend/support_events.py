"""Structured unresolved-question and source-conflict support escalation events.

Strict privacy and IP hygiene invariants:
  - Zero raw manual text, excerpts, verbatim quotes, or source claim prose.
  - Zero raw mechanic prompt text (only SHA-256 prefix + character length).
  - Zero tokens, API keys, passwords, or authorization headers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import uuid
from collections import deque
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from backend.middleware import sanitize_log_payload
from contracts.models import ManualEvidenceGap, SourceConflict
from economics.redaction import TelemetrySanitizer

SUPPORT_EVENT_SCHEMA_VERSION = "dm.support_event.v1"

support_logger = logging.getLogger("digital_mechanic.support")

EscalationKind = Literal[
    "unresolved_question",
    "source_conflict",
    "unresolved_and_conflict",
]


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _sha256_prefix(text: str | None) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def _sanitize_short_code(raw: str | None, *, fallback_prefix: str = "id") -> str | None:
    if raw is None:
        return None
    return TelemetrySanitizer.sanitize_correlation_id(str(raw), fallback_prefix=fallback_prefix)


def _sanitize_conflict_meta(conflict: SourceConflict) -> dict[str, Any]:
    """Extract strictly metadata-only conflict coordinates without any manual claim text."""
    return {
        "conflict_kind": _sanitize_short_code(conflict.conflict_kind, fallback_prefix="kind") or "unknown",
        "topic_sha256": _sha256_prefix(conflict.topic),
        "source_a_doc": _sanitize_short_code(conflict.source_a.document_id, fallback_prefix="doc"),
        "source_a_page": int(conflict.source_a.pdf_page),
        "source_b_doc": _sanitize_short_code(conflict.source_b.document_id, fallback_prefix="doc"),
        "source_b_page": int(conflict.source_b.pdf_page),
        "requires_specialist_clarification": bool(conflict.requires_specialist_clarification),
    }


def _sanitize_gap_meta(gap: ManualEvidenceGap) -> dict[str, Any]:
    """Extract strictly metadata-only evidence-gap coordinates without recommendation prose."""
    return {
        "reason_code": _sanitize_short_code(gap.reason_code, fallback_prefix="gap") or "UNRESOLVED",
        "fault_code": _sanitize_short_code(gap.fault_code, fallback_prefix="flt"),
        "checked_documents": [
            code
            for doc_id in gap.checked_documents[:16]
            if (code := _sanitize_short_code(doc_id, fallback_prefix="doc")) is not None
        ],
    }


def build_support_escalation_event(
    *,
    correlation_id: str,
    route: str,
    chat_id: str,
    context_version: int,
    vehicle_id: str | None = None,
    session_id: str | None = None,
    engine_model: str | None = None,
    engine_group: str | None = None,
    session_state: str | None = None,
    anomaly_type: str | None = None,
    evidence_gap: ManualEvidenceGap | None = None,
    source_conflicts: Sequence[SourceConflict] = (),
    cited_pages: Sequence[tuple[str, int]] = (),
    question_text: str | None = None,
    error_codes: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a strictly sanitized unresolved-question / source-conflict support event dict."""
    has_conflict = bool(source_conflicts)
    has_gap = evidence_gap is not None or session_state == "INSUFFICIENT_EVIDENCE"

    escalation_kind: EscalationKind
    if has_conflict and has_gap:
        escalation_kind = "unresolved_and_conflict"
    elif has_conflict:
        escalation_kind = "source_conflict"
    else:
        escalation_kind = "unresolved_question"

    conflict_entries = [_sanitize_conflict_meta(conflict) for conflict in source_conflicts[:12]]
    checked_docs: list[str] = []
    seen_docs: set[str] = set()
    if evidence_gap is not None:
        for doc_id in evidence_gap.checked_documents:
            clean_doc = _sanitize_short_code(doc_id, fallback_prefix="doc")
            if clean_doc and clean_doc not in seen_docs:
                seen_docs.add(clean_doc)
                checked_docs.append(clean_doc)
    for item in conflict_entries:
        for key in ("source_a_doc", "source_b_doc"):
            doc_val = item.get(key)
            if isinstance(doc_val, str) and doc_val not in seen_docs:
                seen_docs.add(doc_val)
                checked_docs.append(doc_val)

    sanitized_pages: list[list[Any]] = []
    seen_pages: set[tuple[str, int]] = set()
    for doc_id, pdf_page in cited_pages[:24]:
        clean_doc = _sanitize_short_code(doc_id, fallback_prefix="doc")
        if clean_doc is None:
            continue
        pair = (clean_doc, int(pdf_page))
        if pair not in seen_pages:
            seen_pages.add(pair)
            sanitized_pages.append([pair[0], pair[1]])

    safe_error_codes = [
        clean_code
        for raw_code in error_codes[:10]
        if (clean_code := _sanitize_short_code(raw_code, fallback_prefix="err")) is not None
    ]

    clean_corr_id = (
        _sanitize_short_code(correlation_id, fallback_prefix="corr")
        or f"corr-{uuid.uuid4().hex[:8]}"
    )
    question_char_len = (
        len(question_text.strip())
        if isinstance(question_text, str) and question_text.strip()
        else 0
    )

    raw_event: dict[str, Any] = {
        "event": "support_escalation",
        "schema_version": SUPPORT_EVENT_SCHEMA_VERSION,
        "event_id": f"esc-{uuid.uuid4().hex[:12]}",
        "timestamp": _utc_now_iso(),
        "correlation_id": clean_corr_id,
        "escalation_kind": escalation_kind,
        "route": TelemetrySanitizer.redact_text(str(route))[:120],
        "chat_id": _sanitize_short_code(chat_id, fallback_prefix="chat"),
        "context_version": int(context_version),
        "vehicle_id": _sanitize_short_code(vehicle_id, fallback_prefix="veh"),
        "session_id": _sanitize_short_code(session_id, fallback_prefix="sess"),
        "engine_model": TelemetrySanitizer.redact_text(engine_model.strip())[:64] if engine_model else None,
        "engine_group": _sanitize_short_code(engine_group, fallback_prefix="grp"),
        "session_state": _sanitize_short_code(session_state, fallback_prefix="st"),
        "anomaly_type": _sanitize_short_code(anomaly_type, fallback_prefix="flt"),
        "question_sha256": _sha256_prefix(question_text),
        "question_char_len": question_char_len,
        "evidence_gap": _sanitize_gap_meta(evidence_gap) if evidence_gap is not None else None,
        "conflicts": conflict_entries,
        "checked_document_ids": checked_docs,
        "cited_pages": sanitized_pages,
        "error_codes": safe_error_codes,
        "requires_specialist_review": True,
    }
    return sanitize_log_payload(TelemetrySanitizer.sanitize_metadata(raw_event, max_str_len=128))


def emit_support_escalation_event(
    *,
    correlation_id: str,
    route: str,
    chat_id: str,
    context_version: int,
    vehicle_id: str | None = None,
    session_id: str | None = None,
    engine_model: str | None = None,
    engine_group: str | None = None,
    session_state: str | None = None,
    anomaly_type: str | None = None,
    evidence_gap: ManualEvidenceGap | None = None,
    source_conflicts: Sequence[SourceConflict] = (),
    cited_pages: Sequence[tuple[str, int]] = (),
    question_text: str | None = None,
    error_codes: Sequence[str] = (),
    sink: deque[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Emit a single-line JSON structured support escalation event with zero source text or secrets."""
    record = build_support_escalation_event(
        correlation_id=correlation_id,
        route=route,
        chat_id=chat_id,
        context_version=context_version,
        vehicle_id=vehicle_id,
        session_id=session_id,
        engine_model=engine_model,
        engine_group=engine_group,
        session_state=session_state,
        anomaly_type=anomaly_type,
        evidence_gap=evidence_gap,
        source_conflicts=source_conflicts,
        cited_pages=cited_pages,
        question_text=question_text,
        error_codes=error_codes,
    )
    if sink is not None:
        sink.append(record)
    try:
        support_logger.warning(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
    except Exception as exc:
        global _DROPPED_SUPPORT_EVENTS
        with _DROPPED_SUPPORT_EVENTS_LOCK:
            _DROPPED_SUPPORT_EVENTS += 1
            dropped_count = _DROPPED_SUPPORT_EVENTS
        try:
            sys.stderr.write(
                f"support_events: dropped event #{dropped_count} ({type(exc).__name__})\n"
            )
        except Exception:
            pass
    return record


_DROPPED_SUPPORT_EVENTS_LOCK = threading.Lock()
_DROPPED_SUPPORT_EVENTS = 0


def get_dropped_support_events_count() -> int:
    with _DROPPED_SUPPORT_EVENTS_LOCK:
        return _DROPPED_SUPPORT_EVENTS


def reset_dropped_support_events_count() -> None:
    global _DROPPED_SUPPORT_EVENTS
    with _DROPPED_SUPPORT_EVENTS_LOCK:
        _DROPPED_SUPPORT_EVENTS = 0


__all__ = [
    "SUPPORT_EVENT_SCHEMA_VERSION",
    "build_support_escalation_event",
    "emit_support_escalation_event",
    "get_dropped_support_events_count",
    "reset_dropped_support_events_count",
    "support_logger",
]
