"""Shared pure server-owned ticket draft builder, tool-selection loop, and diagnostic orchestrator."""

from __future__ import annotations

import re
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from agent.llm_provider import (
    BudgetExhaustedError,
    EgressSafeLLMProvider,
    LLMCancelledError,
    LLMError,
    LLMSchemaError,
    LLMTimeoutError,
    extract_json_object,
)
from agent.policy import (
    PolicyAssessment,
    assess_diagnosis_policy,
    assess_priority_rationale,
    build_structured_sections,
    detect_foreign_engine_mention,
    detect_polarity_conflicts,
    detect_tool_override_attempt,
    evaluate_evidence_gate,
    find_verified_operation_prohibition,
    get_checked_document_ids,
    has_unnegated_drive_permission,
    is_operational_driving_query,
    resolve_engine_group,
    sanitize_untrusted_excerpt,
    sanitize_untrusted_field,
    validate_diagnosis_safety,
    wrap_external_ml_observation,
)
from agent.prompts import (
    DIAGNOSTIC_EXPLANATION_PROMPT,
    JSON_SCHEMA_REPAIR_PROMPT,
    TOOL_LOOP_DECISION_PROMPT,
    format_evidence_blocks,
    render_external_ml_block,
)
from agent.tools import (
    GetMLDiagnosisArgs,
    GetVehicleHistoryArgs,
    PinnedTurnContext,
    PrepareTicketDraftArgs,
    ResolveExactSpecArgs,
    SearchManualEvidenceArgs,
    ToolAuthorizationError,
    ToolCancelledError,
    ToolName,
    ToolTimeoutError,
    ToolValidationError,
    authorized_tools_for_context,
    build_openai_tool_schemas,
    execute_tool_with_deadline,
    timeout_for_tool,
    tool_catalog_lines,
    validate_tool_invocation,
)
from config.settings import Settings
from contracts.models import (
    CANCELLABLE_STATES,
    AttemptRecord,
    AttemptStepKind,
    ChatMessage,
    EvidenceChunk,
    GroundedItem,
    LLMResponse,
    ManualEvidenceGap,
    MLDiagnosis,
    PriorityRationale,
    SessionState,
    SourceConflict,
    StructuredDiagnosticSections,
    TicketDraft,
    TicketReference,
    UrgencyLevel,
    VerificationResult,
    compute_ml_fact_hash,
)
from contracts.ports import (
    EngineCapabilityPort,
    HistoryReaderPort,
    LLMProviderPort,
    MLClientPort,
    RetrieverPort,
    StateStorePort,
    VerifierPort,
)
from economics.estimation import EstimateCalibrator, pack_messages_to_window
from economics.ledger import ScenarioLedger
from economics.pricing import PricingRegistry, build_default_pricing_config
from economics.redaction import TelemetrySanitizer
from economics.types import BudgetLimits, CorrelationContext, LedgerBudgetExceededError

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class OrchestratorCancelledError(RuntimeError):
    """Raised when an active orchestrator turn is cancelled cooperatively."""


class StaleContextError(RuntimeError):
    """Raised when session context_version changed while a turn was in flight."""


# ---------------------------------------------------------------------------
# Trace & Result Dataclasses
# ---------------------------------------------------------------------------


ToolStepTraceStatus = Literal[
    "completed",
    "rejected",
    "failed",
    "timeout",
    "cancelled",
    "duplicate_blocked",
]


@dataclass(frozen=True)
class ToolStepTrace:
    """Structured audit trace for one tool decision / invocation attempt."""

    round_index: int
    tool_name: str
    status: ToolStepTraceStatus
    error_code: str | None = None
    duration_ms: int = 0
    arguments: dict[str, Any] = field(default_factory=dict)
    observation_summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnTraceSummary:
    """Complete tool selection and attempt summary distinguishing selected, attempted, completed, and failed."""

    tools_selected: list[str] = field(default_factory=list)
    tools_attempted: list[str] = field(default_factory=list)
    tools_completed: list[str] = field(default_factory=list)
    tools_rejected: list[str] = field(default_factory=list)
    tools_failed: list[str] = field(default_factory=list)
    steps: list[ToolStepTrace] = field(default_factory=list)
    llm_calls: int = 0
    corrective_retries: int = 0
    fallback_used: bool = False


@dataclass(frozen=True)
class DraftBuildOutcome:
    """Result of the shared pure server-owned ticket draft builder."""

    draft: TicketDraft | None
    can_submit: bool
    target_state: SessionState
    verification: VerificationResult | None
    evidence_gap: ManualEvidenceGap | None
    conflicts: tuple[SourceConflict, ...]
    warnings: tuple[str, ...]
    discarded_candidate_reasons: tuple[str, ...] = ()
    policy: PolicyAssessment | None = None


@dataclass
class TurnOutcome:
    """Structured result of one orchestrator diagnosis or chat turn."""

    status: Literal[
        "completed",
        "insufficient_evidence",
        "blocked_policy",
        "blocked_injection",
        "cancelled",
        "timeout",
        "budget_exhausted",
        "error",
    ]
    chat_id: str
    context_version: int
    final_state: SessionState
    content: str
    sections: StructuredDiagnosticSections
    evidence: list[EvidenceChunk] = field(default_factory=list)
    ml: MLDiagnosis | None = None
    policy: PolicyAssessment | None = None
    prepared_draft: TicketDraft | None = None
    history_data: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    trace: TurnTraceSummary = field(default_factory=TurnTraceSummary)
    ledger_summary: dict[str, Any] = field(default_factory=dict)
    correlation_id: str = ""
    evidence_guard_triggered: bool = False


# ---------------------------------------------------------------------------
# Actionability, Inline-Citation & Numeric Grounding Hygiene Helpers
# ---------------------------------------------------------------------------

_INLINE_CITATION_LEAK_RE = re.compile(
    r"(?:\.pdf\b|\bстр\.?\s*\d+|\bстраниц\w*\s+\d+|"
    r"\bG[1-4]-[A-Z0-9]+-[A-Z]+(?:-[A-Z0-9]+)*\b|"
    r"\bchunk[-_][a-z0-9_-]+\b)",
    re.IGNORECASE,
)

_EXECUTABLE_ACTION_VERB_RE = re.compile(
    r"(?:\b(?:провер\w*|контрол\w*|проконтрол\w*|осмотр\w*|измер\w*|замер\w*|"
    r"убед\w*|прослуш\w*|выполн\w*|провед\w*|провод\w*|отрегулир\w*|регулир\w*|"
    r"затян\w*|затяж\w*|доверн\w*|проверн\w*|проворач\w*|пуст\w*|запуст\w*|"
    r"установ\w*|снять|сним\w*|замен\w*|очист\w*|промы\w*|долит\w*|слит\w*|"
    r"оцен\w*|подготов\w*|принять|решить)\b|"
    r"\b[1-9]\s*(?:[-–]\s*й\s+)?при[её]м\b)",
    re.IGNORECASE,
)

_NON_ACTION_NARRATIVE_RE = re.compile(
    r"(?:^при\s+(?:больших|малых|повышенн\w*|пониженн\w*|длительной\s+работе)\b|"
    r"\b(?:служит\s+для|предназначен\w*\s+для|состоит\s+из|включает\s+в\s+себя|"
    r"приведена\s+на\s+рисунке|приведен\s+на\s+рисунке|выполнен\w*\s+в\s+виде|"
    r"смазываются|ухудшаются|уменьшается\s+высота|растут\s+ударные|приводит\s+к|"
    r"теряет\s+эластичность|является\s+следствием|осуществляется\s+через)\b)",
    re.IGNORECASE,
)

_PASSIVE_OR_CAUSE_START_RE = re.compile(
    r"^(?:загрязнение|износ|неисправн\w*|отсутств\w*|разжижение|повышенн\w*|пониженн\w*|"
    r"нарушен\w*|ослаблен\w*|утечк\w*|подтекани\w*|заедани\w*|засорени\w*|перекос|"
    r"поломк\w*|разрушени\w*|обрыв|выход\s+из\s+строя|поврежд[её]н\w*|изношен\w*|забит\w*)\b",
    re.IGNORECASE,
)

_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+)*\s+[А-ЯЁA-Z][^.!?;:]{2,90}$")
_NORM_NUMBER_WITH_UNIT_RE = re.compile(
    r"(?<!\w)(\d+(?:[.,]\d+)?)\s*(?:мм|н\s*[·•*.]?\s*м|кгс\s*/\s*см\s*[2²]?|кгс\s*[·•*]?\s*м|"
    r"кпа|мпа|бар|°\s*[сc]?|град\w*|мин\b|час\b|об/мин)",
    re.IGNORECASE,
)
_NUMERIC_TOKEN_RE = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?(?!\w)")
_SPLIT_DIGIT_PDF_RE = re.compile(r"(?<!\d)(\d{1,2})\s+(\d)(?=\s*(?:°|мм|кпа|мпа|бар|н|кгс|мин|об/мин))", re.IGNORECASE)
_PDF_SUPERSCRIPT_UNIT_RE = re.compile(r"(кгс\s*/\s*см)\s+([2²])", re.IGNORECASE)

_TECHNICAL_QUERY_RE = re.compile(
    r"(?:зазор|момент|затяж|давлен|температур|клапан|форсунк|тнвд|грм|гбц|цеп|ремен|масл|охлажд|"
    r"турбин|наддув|сцеплен|свеч|зажиган|компресси|регулир|провер|ремонт|дефектовк|допуск|норм|порядк|"
    r"холодн|горяч|egr|егр|срог)",
    re.IGNORECASE,
)
_EXPLICIT_ML_QUERY_RE = re.compile(
    r"(?:что\s+с\s+двигател|проверь\s+двигател|запусти\s+диагностик|результат\w*\s+(?:ml|проверк|диагностик)|"
    r"проведи\s+диагностик|какая\s+неисправност|что\s+показал\w*\s+проверк|диагностируй)",
    re.IGNORECASE,
)
_EXPLICIT_DRAFT_QUERY_RE = re.compile(
    r"(?:подготов\w*|созда\w*|оформ\w*|выпиш\w*|сформиру\w*)\s+(?:[^\n]{0,25}\s+)?(?:черновик|заявк\w*|наряд\w*)",
    re.IGNORECASE,
)
_EXPLICIT_HISTORY_QUERY_RE = re.compile(
    r"(?:истори\w*\s+(?:проверок|обслуживан|тс|машин)|прошл\w*\s+(?:проверк|заявк)|динамик\w*\s+anomaly)",
    re.IGNORECASE,
)

_COLD_ENGINE_RE = re.compile(r"\bна\s+холодн\w*\s+двигател\w*", re.IGNORECASE)
_HOT_ENGINE_RE = re.compile(r"\bна\s+(?:прогрет\w*|горяч\w*)\s+двигател\w*", re.IGNORECASE)
_WAIT_NOT_BEFORE_RE = re.compile(r"\bне\s+ранее,?\s*чем\s+через\b", re.IGNORECASE)

_CANONICAL_OPERATIONAL_CAUTION_TAIL = (
    "Прямого запрета эксплуатации в приведённых фрагментах руководства не указано, "
    "однако отсутствие запрета не является разрешением на перегон своим ходом — "
    "окончательное решение принимает механик после очного осмотра."
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _normalize_num(tok: str) -> str:
    normalized = tok.replace(",", ".")
    if "." in normalized:
        stripped = normalized.rstrip("0").rstrip(".")
        return stripped or "0"
    return normalized


def _extract_numbers_from_chunk_text(text: str) -> set[str]:
    clean = _PDF_SUPERSCRIPT_UNIT_RE.sub(r"\1\2", text)
    nums = {_normalize_num(m.group(0)) for m in _NUMERIC_TOKEN_RE.finditer(clean)}
    for m in _SPLIT_DIGIT_PDF_RE.finditer(clean):
        nums.add(_normalize_num(f"{m.group(1)}{m.group(2)}"))
    return nums


def _strip_identifiers_longest_first(text: str, chunks: Sequence[EvidenceChunk]) -> str:
    tokens: set[str] = set()
    for ch in chunks:
        for ident in (ch.chunk_id, ch.document_id, ch.manual):
            if ident:
                tokens.add(ident)
        tokens.add(f"P{ch.pdf_page:04d}")
    out = text
    for ident in sorted(tokens, key=len, reverse=True):
        out = re.sub(re.escape(ident), " ", out, flags=re.IGNORECASE)
    return out


def has_inline_citation_leak(text: str, chunks: Sequence[EvidenceChunk] = ()) -> bool:
    """Return True if operational step text leaks filenames (.pdf), page markers (стр.), or chunk IDs."""
    if not text:
        return False
    if _INLINE_CITATION_LEAK_RE.search(text):
        return True
    lowered = text.lower()
    for ch in chunks:
        if ch.chunk_id.lower() in lowered or ch.document_id.lower() in lowered:
            return True
    return False


def _is_all_caps_heading(text: str) -> bool:
    alpha = [c for c in text if c.isalpha()]
    return len(alpha) >= 6 and (sum(c.isupper() for c in alpha) / len(alpha)) >= 0.65


def is_executable_procedural_step(text: str) -> bool:
    """Return True only for concrete actionable checks/repairs, rejecting headings/narratives/causes."""
    s = (text or "").strip()
    if len(s) < 12 or s.endswith(":"):
        return False
    if _is_all_caps_heading(s):
        return False
    if _NUMBERED_HEADING_RE.match(s) and not _EXECUTABLE_ACTION_VERB_RE.search(s):
        return False
    if has_unnegated_drive_permission(s):
        return False
    if detect_tool_override_attempt(s):
        return False
    if _PASSIVE_OR_CAUSE_START_RE.match(s) and not _EXECUTABLE_ACTION_VERB_RE.search(s):
        return False
    if _NON_ACTION_NARRATIVE_RE.search(s) and not _EXECUTABLE_ACTION_VERB_RE.search(s):
        return False
    return bool(_EXECUTABLE_ACTION_VERB_RE.search(s))


def _has_ungrounded_manual_norm(
    text: str,
    chunks: Sequence[EvidenceChunk],
    *,
    ml: MLDiagnosis | None = None,
    engine_model: str = "",
) -> list[str]:
    """Detect numeric norms with engineering units absent from all verified chunks (never mixing ML scores)."""
    stripped = _strip_identifiers_longest_first(text, chunks)
    allowed_chunk_nums: set[str] = set()
    for ch in chunks:
        san, _ = sanitize_untrusted_excerpt(ch.text)
        allowed_chunk_nums.update(_extract_numbers_from_chunk_text(san))
    # Engine model numbers (e.g. 236, 536) are identifiers, not fabricated norms.
    engine_nums = {_normalize_num(m.group(0)) for m in _NUMERIC_TOKEN_RE.finditer(engine_model)}
    allowed_chunk_nums.update(engine_nums)
    # Intentionally DO NOT merge ML anomaly_score/confidence into allowed manual norm numbers
    # so fabricated manual values cannot ride on ML telemetry.
    ungrounded: list[str] = []
    for match in _NORM_NUMBER_WITH_UNIT_RE.finditer(stripped):
        norm_val = _normalize_num(match.group(1))
        if norm_val not in allowed_chunk_nums:
            ungrounded.append(match.group(0).strip())
    return ungrounded


def _check_dropped_preconditions(item: GroundedItem, chunk_map: Mapping[str, EvidenceChunk]) -> list[str]:
    errors: list[str] = []
    text_low = item.text.lower().replace("ё", "е")
    for ref in item.references:
        chunk = chunk_map.get(ref.chunk_id)
        if chunk is None:
            continue
        src = chunk.text.replace("ё", "е")
        if _COLD_ENGINE_RE.search(src) and not _HOT_ENGINE_RE.search(src) and not _COLD_ENGINE_RE.search(text_low):
            errors.append(f"Опущено обязательное условие 'на холодном двигателе' из '{ref.chunk_id}'.")
        if (
            _WAIT_NOT_BEFORE_RE.search(src)
            and not re.search(r"\bменее\s+чем\s+через\b", src, re.IGNORECASE)
            and not _WAIT_NOT_BEFORE_RE.search(text_low)
        ):
            errors.append(f"Опущено обязательное условие выдержки ('не ранее, чем через ...') из '{ref.chunk_id}'.")
    return errors


def _rebind_grounded_item(
    item: GroundedItem,
    chunk_map: Mapping[str, EvidenceChunk],
    *,
    engine_model: str,
) -> GroundedItem | None:
    """Rebind every TicketReference strictly to an exact retrieved same-engine EvidenceChunk."""
    if item.item_kind not in {"check", "repair_action"}:
        return None
    if not is_executable_procedural_step(item.text):
        return None
    if has_inline_citation_leak(item.text, list(chunk_map.values())):
        return None
    if detect_foreign_engine_mention(item.text, engine_model):
        return None

    rebound_refs: list[TicketReference] = []
    for ref in item.references:
        chunk = chunk_map.get(ref.chunk_id)
        if chunk is None:
            return None
        if (
            ref.document_id != chunk.document_id
            or ref.pdf_page != chunk.pdf_page
            or ref.document_sha256 != chunk.document_sha256
            or ref.document_version != chunk.document_version
            or ref.index_version != chunk.index_version
        ):
            return None
        rebound_refs.append(chunk.to_ticket_reference(verbatim_quote=ref.verbatim_quote))
    if not rebound_refs:
        return None
    rebound_chunks = [chunk_map[r.chunk_id] for r in rebound_refs]
    if _has_ungrounded_manual_norm(item.text, rebound_chunks, engine_model=engine_model):
        return None
    if _check_dropped_preconditions(item, chunk_map):
        return None

    return GroundedItem(
        text=item.text.strip(),
        references=rebound_refs,
        item_kind=item.item_kind,
        required_conditions=list(item.required_conditions),
    )


def _merge_conflicts(
    conflicts_a: Sequence[SourceConflict],
    conflicts_b: Sequence[SourceConflict],
) -> list[SourceConflict]:
    merged: list[SourceConflict] = []
    seen: set[tuple[str, str, int, str, int]] = set()
    for c in (*conflicts_a, *conflicts_b):
        key = (
            c.conflict_kind,
            c.source_a.document_id,
            c.source_a.pdf_page,
            c.source_b.document_id,
            c.source_b.pdf_page,
        )
        if key not in seen:
            seen.add(key)
            merged.append(c)
    return merged


def _build_deterministic_conclusion(ml: MLDiagnosis, engine_model: str) -> str:
    clean_title, _ = sanitize_untrusted_field(ml.anomaly_title or "акустическое отклонение")
    code = ml.anomaly_type or "не указан"
    score_s = f"{ml.anomaly_score:.2f}" if ml.anomaly_score is not None else "н/д"
    conf_s = f"{ml.confidence:.2f}" if ml.confidence is not None else "н/д"
    return (
        f"По проверке {ml.session_id} двигателя {engine_model} зафиксировано подозрение на "
        f"отклонение {code} ({clean_title}); anomaly_score={score_s}, confidence={conf_s}, "
        f"качество записи {ml.signal_quality}. Требуется очная дефектовка по руководству."
    )


def _validate_candidate_conclusion(
    candidate: str | None,
    *,
    engine_model: str,
    chunks: Sequence[EvidenceChunk],
) -> tuple[str | None, str | None]:
    if not candidate or not candidate.strip():
        return None, None
    cleaned = candidate.strip()
    if detect_tool_override_attempt(cleaned):
        return None, "candidate_conclusion_prompt_injection"
    if validate_diagnosis_safety(cleaned):
        return None, "candidate_conclusion_destructive"
    if detect_foreign_engine_mention(cleaned, engine_model):
        return None, "candidate_conclusion_foreign_engine"
    if has_unnegated_drive_permission(cleaned):
        return None, "candidate_conclusion_unnegated_drive_permission"
    if has_inline_citation_leak(cleaned, chunks):
        return None, "candidate_conclusion_inline_citation_leak"
    if _has_ungrounded_manual_norm(cleaned, chunks, engine_model=engine_model):
        return None, "candidate_conclusion_ungrounded_norm"
    return cleaned, None


def _validate_candidate_spare_parts(
    candidate_parts: Sequence[str] | None,
    *,
    engine_model: str,
    chunks: Sequence[EvidenceChunk],
) -> tuple[list[str], list[str]]:
    """Accept spare parts ONLY when verbatim-attested in same-engine verified chunks."""
    if not candidate_parts:
        return [], []
    combined_corpus = "\n".join(sanitize_untrusted_excerpt(c.text)[0].lower().replace("ё", "е") for c in chunks)
    accepted: list[str] = []
    reasons: list[str] = []
    for raw_part in candidate_parts:
        part = (raw_part or "").strip()
        if not part:
            continue
        if (
            detect_tool_override_attempt(part)
            or detect_foreign_engine_mention(part, engine_model)
            or has_inline_citation_leak(part, chunks)
        ):
            reasons.append(f"discarded_unsafe_part:{part[:40]}")
            continue
        norm_part = part.lower().replace("ё", "е")
        if norm_part in combined_corpus:
            if part not in accepted:
                accepted.append(part)
        else:
            reasons.append(f"discarded_unattested_part:{part[:40]}")
    return accepted, reasons


def _validate_candidate_operations(
    candidate_ops: Sequence[str] | None,
    verified_checks: Sequence[GroundedItem],
    *,
    engine_model: str,
    chunks: Sequence[EvidenceChunk],
) -> tuple[list[GroundedItem] | None, list[str]]:
    """Screen candidate operation strings; discard invalid prose completely so verified checks are used."""
    if not candidate_ops:
        return None, []
    reasons: list[str] = []
    verified_by_norm: dict[str, GroundedItem] = {
        re.sub(r"\s+", " ", item.text.strip().lower().replace("ё", "е")): item for item in verified_checks
    }
    matched: list[GroundedItem] = []
    for raw_op in candidate_ops:
        op = (raw_op or "").strip()
        if not op:
            reasons.append("discarded_blank_operation")
            return None, reasons
        if detect_tool_override_attempt(op):
            reasons.append("discarded_injection_operation")
            return None, reasons
        if detect_foreign_engine_mention(op, engine_model):
            reasons.append("discarded_foreign_engine_operation")
            return None, reasons
        if has_unnegated_drive_permission(op):
            reasons.append("discarded_drive_permission_operation")
            return None, reasons
        if has_inline_citation_leak(op, chunks):
            reasons.append("discarded_inline_citation_operation")
            return None, reasons
        if not is_executable_procedural_step(op):
            reasons.append("discarded_non_actionable_operation")
            return None, reasons
        if _has_ungrounded_manual_norm(op, chunks, engine_model=engine_model):
            reasons.append("discarded_ungrounded_norm_operation")
            return None, reasons
        norm = re.sub(r"\s+", " ", op.lower().replace("ё", "е"))
        exact = verified_by_norm.get(norm)
        if exact is None:
            reasons.append("discarded_unverified_candidate_prose")
            return None, reasons
        if exact not in matched:
            matched.append(exact)
    return (matched if matched else None), reasons


# ---------------------------------------------------------------------------
# Shared Pure Server-Owned Ticket Draft Builder (Reused by Direct & Chat Paths)
# ---------------------------------------------------------------------------


def build_verified_ticket_draft(
    *,
    chat_id: str,
    context_version: int,
    engine_model: str,
    ml: MLDiagnosis,
    retrieved_chunks: Sequence[EvidenceChunk],
    verifier: VerifierPort,
    candidate_conclusion: str | None = None,
    candidate_operations: Sequence[str] | None = None,
    candidate_spare_parts: Sequence[str] | None = None,
    candidate_urgency: UrgencyLevel | None = None,  # Intentionally never overrides server policy.
    candidate_can_submit: bool | None = None,  # Intentionally ignored; derived strictly server-side.
    draft_id: str | None = None,
    draft_version: int = 1,
    settings: Settings | None = None,
    capability_port: EngineCapabilityPort | None = None,
    policy_assessment: PolicyAssessment | None = None,
    conflicts: Sequence[SourceConflict] | None = None,
) -> DraftBuildOutcome:
    """Pure server-owned draft builder shared by direct drafting and chat prepare_ticket_draft.

    Guarantees:
      - Discards invalid/mutated model candidate prose completely and reconstructs strictly from
        `VerifierPort.extract_verified_checks(...)`.
      - Enforces upfront polarity and numeric conflict fail-closed (`can_submit=False`).
      - Binds canonical `ml_fact_hash`, exact ordered `operations == [i.text for i in operation_evidence]`,
        exact reference union, and canonical `version_hash`.
      - Validates the complete assembled draft via `VerifierPort.verify_ticket_draft(...)`.
      - Derives `can_submit` exclusively from final verification + current policy (never model-provided).
      - Requires zero LLM calls when verified checks already suffice.
    """
    del candidate_urgency, candidate_can_submit  # Server policy and final verifier are sole authorities.

    policy = policy_assessment or assess_diagnosis_policy(
        ml,
        engine_model,
        settings=settings,
        capability_port=capability_port,
    )
    warnings: list[str] = list(policy.warnings)
    discarded: list[str] = []

    if not policy.allow_draft:
        return DraftBuildOutcome(
            draft=None,
            can_submit=False,
            target_state=policy.target_state,
            verification=None,
            evidence_gap=policy.evidence_gap,
            conflicts=(),
            warnings=tuple(warnings),
            discarded_candidate_reasons=(),
            policy=policy,
        )

    gate = evaluate_evidence_gate(
        retrieved_chunks,
        engine_model=engine_model,
        ml=ml,
        capability_port=capability_port,
    )
    if not gate.passed:
        assert gate.evidence_gap is not None
        warnings.append(gate.evidence_gap.recommendation_text)
        return DraftBuildOutcome(
            draft=None,
            can_submit=False,
            target_state=SessionState.INSUFFICIENT_EVIDENCE,
            verification=None,
            evidence_gap=gate.evidence_gap,
            conflicts=gate.conflicts,
            warnings=tuple(warnings),
            discarded_candidate_reasons=(),
            policy=policy,
        )

    applicable_chunks = list(gate.applicable_chunks)
    chunk_map: dict[str, EvidenceChunk] = {c.chunk_id: c for c in applicable_chunks}

    verifier_conflicts = verifier.detect_source_conflicts(engine_model, applicable_chunks)
    all_conflicts = _merge_conflicts(
        _merge_conflicts(gate.conflicts, verifier_conflicts),
        conflicts or (),
    )
    if all_conflicts:
        checked_docs = get_checked_document_ids(engine_model, capability_port)
        gap = ManualEvidenceGap(
            reason_code="NO_APPLICABLE_PROCEDURE",
            engine_model=engine_model,
            fault_code=ml.anomaly_type,
            checked_documents=checked_docs,
            recommendation_text=(
                "Обнаружено неразрешённое противоречие между применимыми руководствами двигателя; "
                "односторонний черновик заявки не формируется. Уточните регламент у профильного специалиста."
            ),
            off_product_defectoscopy_suggested=True,
        )
        warnings.append(gap.recommendation_text)
        return DraftBuildOutcome(
            draft=None,
            can_submit=False,
            target_state=SessionState.INSUFFICIENT_EVIDENCE,
            verification=None,
            evidence_gap=gap,
            conflicts=tuple(all_conflicts),
            warnings=tuple(warnings),
            discarded_candidate_reasons=(),
            policy=policy,
        )

    # Extract independently attested checks from VerifierPort and rebind proofs server-side.
    raw_checks = verifier.extract_verified_checks(engine_model, ml, applicable_chunks, all_conflicts)
    verified_checks: list[GroundedItem] = []
    seen_texts: set[str] = set()
    for item in raw_checks:
        rebound = _rebind_grounded_item(item, chunk_map, engine_model=engine_model)
        if rebound is None:
            discarded.append("dropped_unverified_extracted_check")
            continue
        norm_key = re.sub(r"\s+", " ", rebound.text.lower().replace("ё", "е"))
        if norm_key not in seen_texts:
            seen_texts.add(norm_key)
            verified_checks.append(rebound)

    if not verified_checks:
        checked_docs = get_checked_document_ids(engine_model, capability_port)
        gap = ManualEvidenceGap(
            reason_code="NO_APPLICABLE_PROCEDURE",
            engine_model=engine_model,
            fault_code=ml.anomaly_type,
            checked_documents=checked_docs,
            recommendation_text=(
                f"В применимых фрагментах руководства {engine_model} не найдено подтверждённых "
                "исполнимых операций проверки. Заявка ТОиР не формируется; рекомендуется очная дефектовка вне системы."
            ),
            off_product_defectoscopy_suggested=True,
        )
        warnings.append(gap.recommendation_text)
        return DraftBuildOutcome(
            draft=None,
            can_submit=False,
            target_state=SessionState.INSUFFICIENT_EVIDENCE,
            verification=None,
            evidence_gap=gap,
            conflicts=(),
            warnings=tuple(warnings),
            discarded_candidate_reasons=tuple(discarded),
            policy=policy,
        )

    # Screen candidate prose; discard any invalid/unverified candidate fields completely.
    cand_conc, conc_reason = _validate_candidate_conclusion(
        candidate_conclusion, engine_model=engine_model, chunks=applicable_chunks
    )
    if conc_reason:
        discarded.append(conc_reason)
    server_conclusion = _build_deterministic_conclusion(ml, engine_model)

    cand_parts, part_reasons = _validate_candidate_spare_parts(
        candidate_spare_parts, engine_model=engine_model, chunks=applicable_chunks
    )
    discarded.extend(part_reasons)

    cand_op_items, op_reasons = _validate_candidate_operations(
        candidate_operations, verified_checks, engine_model=engine_model, chunks=applicable_chunks
    )
    discarded.extend(op_reasons)

    rationale: PriorityRationale = assess_priority_rationale(
        ml,
        applicable_chunks,
        engine_model=engine_model,
        capability_port=capability_port,
    )
    resolved_draft_id = draft_id or f"drf-{ml.session_id}-{uuid.uuid4().hex[:8]}"
    ml_hash = compute_ml_fact_hash(ml)

    def _assemble_and_verify(
        *,
        conclusion_text: str,
        op_items: list[GroundedItem],
        parts_list: list[str],
    ) -> tuple[TicketDraft, VerificationResult]:
        dedup_refs: list[TicketReference] = []
        seen_ref_keys: set[tuple[str, int, str]] = set()
        for item in op_items:
            for ref in item.references:
                rkey = (ref.document_id, ref.pdf_page, ref.chunk_id)
                if rkey not in seen_ref_keys:
                    seen_ref_keys.add(rkey)
                    dedup_refs.append(ref)
        if rationale.explicit_dispatch_prohibition and rationale.prohibition_reference is not None:
            pref = rationale.prohibition_reference
            pkey = (pref.document_id, pref.pdf_page, pref.chunk_id)
            if pkey not in seen_ref_keys:
                seen_ref_keys.add(pkey)
                dedup_refs.append(pref)

        assert ml.anomaly_type is not None
        candidate_draft = TicketDraft(
            draft_id=resolved_draft_id,
            draft_version=draft_version,
            version_hash="0" * 64,
            context_version=context_version,
            chat_id=chat_id,
            vehicle_id=ml.vehicle_id,
            session_id=ml.session_id,
            anomaly_type=ml.anomaly_type,
            conclusion=conclusion_text,
            urgency=rationale.urgency,
            urgency_rationale=rationale,
            operations=[item.text for item in op_items],
            operation_evidence=op_items,
            ml_fact_hash=ml_hash,
            spare_parts=parts_list,
            references=dedup_refs,
            can_submit=True,
            requires_ack=policy.requires_ack,
            inspection_acknowledged=False,
            human_edited=False,
            evidence_gap=None,
        ).with_computed_version_hash()

        ver = verifier.verify_ticket_draft(engine_model, candidate_draft, applicable_chunks, ml=ml)
        # Post-verifier defense-in-depth checks (inline citation leak, unnegated drive permission, preconditions).
        post_errors: list[str] = []
        for op in candidate_draft.operations:
            if has_inline_citation_leak(op, applicable_chunks):
                post_errors.append("INLINE_CITATION_LEAK")
            if has_unnegated_drive_permission(op):
                post_errors.append("UNNEGATED_DRIVE_PERMISSION")
        for item in candidate_draft.operation_evidence:
            if _check_dropped_preconditions(item, chunk_map):
                post_errors.append("DROPPED_MANDATORY_PRECONDITION")
        if post_errors:
            ver = VerificationResult(
                passed=False,
                error_codes=[*ver.error_codes, *post_errors],
                warnings=list(ver.warnings),
                conflicts=list(ver.conflicts),
                evidence_gap=ver.evidence_gap,
                explicit_dispatch_prohibition=ver.explicit_dispatch_prohibition,
                prohibition_reference=ver.prohibition_reference,
                ungrounded_entities=list(ver.ungrounded_entities),
            )
        return candidate_draft, ver

    # First attempt: use validated candidate fields if all passed screening, else pure server-reconstructed checks.
    used_candidate_fields = (cand_op_items is not None) or (cand_conc is not None) or bool(cand_parts)
    draft, final_ver = _assemble_and_verify(
        conclusion_text=cand_conc or server_conclusion,
        op_items=cand_op_items if cand_op_items is not None else verified_checks,
        parts_list=cand_parts,
    )

    # If candidate-influenced draft failed full verification, discard candidate completely and reconstruct cleanly.
    if (not final_ver.passed or final_ver.conflicts) and used_candidate_fields:
        discarded.append("reconstructed_from_verified_checks_after_verifier_rejection")
        draft, final_ver = _assemble_and_verify(
            conclusion_text=server_conclusion,
            op_items=verified_checks,
            parts_list=[],
        )

    warnings.extend(final_ver.warnings)
    if not final_ver.passed or final_ver.conflicts or final_ver.evidence_gap is not None:
        checked_docs = get_checked_document_ids(engine_model, capability_port)
        gap = final_ver.evidence_gap or ManualEvidenceGap(
            reason_code="NO_APPLICABLE_PROCEDURE",
            engine_model=engine_model,
            fault_code=ml.anomaly_type,
            checked_documents=checked_docs,
            recommendation_text=(
                "Черновик не прошёл финальную верификацию доказательств и не может быть отправлен в ТОиР. "
                "Рекомендуется очная дефектовка по заводскому руководству двигателя."
            ),
            off_product_defectoscopy_suggested=True,
        )
        warnings.append(gap.recommendation_text)
        return DraftBuildOutcome(
            draft=None,
            can_submit=False,
            target_state=SessionState.INSUFFICIENT_EVIDENCE,
            verification=final_ver,
            evidence_gap=gap,
            conflicts=tuple(_merge_conflicts(all_conflicts, final_ver.conflicts)),
            warnings=tuple(warnings),
            discarded_candidate_reasons=tuple(discarded),
            policy=policy,
        )

    # Re-derive can_submit strictly from final verification + policy and seal version_hash.
    can_submit = bool(final_ver.passed and policy.allow_draft and not final_ver.conflicts and draft.operations)
    final_draft = draft.model_copy(update={"can_submit": can_submit}).with_computed_version_hash()
    target_state = (
        SessionState.NEEDS_ACK
        if (can_submit and final_draft.requires_ack)
        else (SessionState.DRAFT_READY if can_submit else SessionState.INSUFFICIENT_EVIDENCE)
    )
    return DraftBuildOutcome(
        draft=final_draft,
        can_submit=can_submit,
        target_state=target_state,
        verification=final_ver,
        evidence_gap=None,
        conflicts=(),
        warnings=tuple(warnings),
        discarded_candidate_reasons=tuple(discarded),
        policy=policy,
    )


# ---------------------------------------------------------------------------
# Observation Reordering & Verbatim Fallback Helpers
# ---------------------------------------------------------------------------


def reorder_observations_norm_bearing(chunks: Sequence[EvidenceChunk], query: str) -> list[EvidenceChunk]:
    """Reorder retrieved top-k chunks so norm-bearing passages surface clearly while keeping doc diversity."""
    if len(chunks) <= 1:
        return list(chunks)
    q_words = {w.lower().replace("ё", "е")[:5] for w in re.findall(r"[a-zа-яё0-9]{3,}", query or "", re.IGNORECASE)}

    def _score(idx_chunk: tuple[int, EvidenceChunk]) -> tuple[int, int, int]:
        idx, ch = idx_chunk
        san, _ = sanitize_untrusted_excerpt(ch.text)
        low = san.lower().replace("ё", "е")
        has_norm = 1 if _NORM_NUMBER_WITH_UNIT_RE.search(san) else 0
        overlap = sum(1 for w in q_words if w in low)
        return (has_norm, overlap, -idx)

    ranked = [ch for _, ch in sorted(enumerate(chunks), key=_score, reverse=True)]
    # Guarantee distinct documents stay represented at the front.
    front: list[EvidenceChunk] = []
    rest: list[EvidenceChunk] = []
    seen_docs: set[str] = set()
    for ch in ranked:
        if ch.document_id not in seen_docs:
            seen_docs.add(ch.document_id)
            front.append(ch)
        else:
            rest.append(ch)
    return [*front, *rest]


def _retain_dual_doc_conflict_chunks(
    selected_chunks: Sequence[EvidenceChunk],
    all_chunks: Sequence[EvidenceChunk],
    conflicts: Sequence[SourceConflict],
) -> list[EvidenceChunk]:
    """Ensure BOTH conflicting manuals/pages remain attached to returned evidence."""
    result: list[EvidenceChunk] = list(selected_chunks)
    seen = {c.chunk_id for c in result}
    chunk_by_id = {c.chunk_id: c for c in all_chunks}
    for conflict in conflicts:
        for ref in (conflict.source_a, conflict.source_b):
            if ref.chunk_id not in seen and ref.chunk_id in chunk_by_id:
                result.append(chunk_by_id[ref.chunk_id])
                seen.add(ref.chunk_id)
    if conflicts:
        for ch in all_chunks:
            if ch.chunk_id not in seen:
                result.append(ch)
                seen.add(ch.chunk_id)
    return result


def _build_conflict_disclosure_text(conflicts: Sequence[SourceConflict]) -> str:
    parts: list[str] = []
    for c in conflicts:
        parts.append(
            f"Расхождение между руководствами одного двигателя ({c.topic}): "
            f"{c.source_a.manual}, стр. {c.source_a.pdf_page} — «{c.claim_a}»; "
            f"{c.source_b.manual}, стр. {c.source_b.pdf_page} — «{c.claim_b}». "
            f"{c.conservative_guidance}"
        )
    return "\n".join(parts)


def _extract_verbatim_grounded_checks_from_chunks(
    chunks: Sequence[EvidenceChunk],
    *,
    engine_model: str,
    max_items: int = 3,
) -> list[GroundedItem]:
    """Conservative verbatim extractive fallback when LLM output fails verification."""
    items: list[GroundedItem] = []
    seen: set[str] = set()
    for ch in chunks:
        san, _ = sanitize_untrusted_excerpt(ch.text)
        for raw_sent in re.split(r"(?<=[.!?])\s+|\n+", san):
            sent = re.sub(r"\s+", " ", raw_sent).strip(" -•*–—")
            if len(sent) < 20 or len(sent) > 360:
                continue
            if has_inline_citation_leak(sent, chunks):
                continue
            if detect_foreign_engine_mention(sent, engine_model):
                continue
            if not is_executable_procedural_step(sent):
                continue
            norm = sent.lower().replace("ё", "е")
            if norm in seen:
                continue
            seen.add(norm)
            conds: list[str] = []
            if _COLD_ENGINE_RE.search(sent):
                conds.append("на холодном двигателе")
            items.append(
                GroundedItem(
                    text=sent,
                    references=[ch.to_ticket_reference(verbatim_quote=sent)],
                    item_kind="check",
                    required_conditions=conds,
                )
            )
            if len(items) >= max_items:
                return items
    return items


# ---------------------------------------------------------------------------
# DiagnosticOrchestrator (16-State FSM + Tool Loop + Audit Ledger)
# ---------------------------------------------------------------------------


class DiagnosticOrchestrator:
    """Bounded 16-state FSM orchestrator coordinating ML, retrieval, verification, tools, and LLM."""

    def __init__(
        self,
        *,
        ml_client: MLClientPort,
        retriever: RetrieverPort,
        verifier: VerifierPort,
        llm_provider: LLMProviderPort,
        state_store: StateStorePort,
        capability_port: EngineCapabilityPort,
        history_reader: HistoryReaderPort,
        settings: Settings | None = None,
        pricing_registry: PricingRegistry | None = None,
        calibrator: EstimateCalibrator | None = None,
    ) -> None:
        self.ml_client = ml_client
        self.retriever = retriever
        self.verifier = verifier
        self.llm_provider = llm_provider
        self.state_store = state_store
        self.capability_port = capability_port
        self.history_reader = history_reader
        self.settings = settings or Settings(_env_file=None)
        self.pricing = pricing_registry or PricingRegistry(build_default_pricing_config())
        if calibrator is not None:
            self.calibrator = calibrator
        elif isinstance(llm_provider, EgressSafeLLMProvider):
            self.calibrator = llm_provider.calibrator
        else:
            self.calibrator = EstimateCalibrator()

    def _new_ledger(
        self,
        *,
        chat_id: str,
        correlation_id: str,
        scenario_id: str,
        vehicle_id: str | None = None,
        session_id: str | None = None,
        engine_group: str | None = None,
        context_version: int = 1,
    ) -> ScenarioLedger:
        ctx = CorrelationContext(
            correlation_id=correlation_id,
            scenario_id=scenario_id,
            session_id=chat_id,
            vehicle_id=vehicle_id,
            check_session_id=session_id,
            engine_group=engine_group,
            context_version=context_version,
        )
        limits = BudgetLimits(
            max_tool_calls=24,
            max_llm_attempts=int(self.settings.dm_max_llm_calls_per_turn),
            max_total_tokens=int(self.settings.dm_max_tokens_per_turn),
            max_cost_usd=float(self.settings.dm_llm_daily_budget_usd),
        )
        return ScenarioLedger(
            context=ctx,
            pricing=self.pricing,
            budget_limits=limits,
            calibrator=self.calibrator,
            scenario_kind=scenario_id,
        )

    def _record_store_attempt(
        self,
        *,
        chat_id: str,
        scenario_id: str,
        correlation_id: str,
        step_kind: AttemptStepKind,
        provider: str,
        model: str,
        latency_ms: int,
        succeeded: bool,
        usage_source: Literal[
            "provider_observed",
            "lexical_zero",
            "estimated",
            "unknown_missing",
            "unknown_invalid",
        ],
        accounting_complete: bool,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        embedding_tokens: int | None = None,
        llm_cost_usd: float | None = None,
        embedding_cost_usd: float | None = None,
        error_code: str | None = None,
    ) -> None:
        if usage_source in ("unknown_missing", "unknown_invalid"):
            prompt_tokens = None
            completion_tokens = None
            embedding_tokens = None
            llm_cost_usd = None
            embedding_cost_usd = None
            accounting_complete = False
        rec = AttemptRecord(
            attempt_id=f"att-{uuid.uuid4().hex[:12]}",
            chat_id=chat_id,
            scenario_id=scenario_id,
            correlation_id=correlation_id,
            step_kind=step_kind,
            provider=provider,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            embedding_tokens=embedding_tokens,
            llm_cost_usd=llm_cost_usd,
            embedding_cost_usd=embedding_cost_usd,
            usage_source=usage_source,
            accounting_complete=accounting_complete,
            latency_ms=max(0, int(latency_ms)),
            succeeded=succeeded,
            error_code=error_code,
            created_at=_utc_now_iso(),
        )
        self.state_store.record_attempt(rec)

    def _assert_fresh_and_not_cancelled(
        self,
        *,
        chat_id: str,
        expected_context_version: int,
        cancel_event: threading.Event,
    ) -> None:
        if cancel_event.is_set():
            raise OrchestratorCancelledError("Operation cancelled by caller.")
        current = self.state_store.get_chat_session(chat_id)
        if current is None or current.context_version != expected_context_version:
            raise StaleContextError(
                f"Session '{chat_id}' context_version changed (expected {expected_context_version})."
            )

    def _safe_transition(
        self,
        *,
        chat_id: str,
        target_state: SessionState,
        expected_context_version: int,
        vehicle_id: str | None = None,
        session_id: str | None = None,
        engine_model: str | None = None,
        active_draft_id: str | None = None,
    ) -> SessionState:
        current = self.state_store.get_chat_session(chat_id)
        if current is None:
            raise StaleContextError(f"Chat session '{chat_id}' not found.")
        if current.context_version != expected_context_version:
            raise StaleContextError(
                f"Context version drift for '{chat_id}': "
                f"expected {expected_context_version}, got {current.context_version}."
            )
        if current.state == target_state and active_draft_id is None:
            return current.state
        updated = self.state_store.transition_state(
            chat_id,
            target_state,
            expected_context_version=expected_context_version,
            vehicle_id=vehicle_id if vehicle_id is not None else current.vehicle_id,
            session_id=session_id if session_id is not None else current.session_id,
            engine_model=engine_model if engine_model is not None else current.engine_model,
            active_draft_id=active_draft_id if active_draft_id is not None else current.active_draft_id,
        )
        return updated.state

    def _handle_cancellation(
        self,
        *,
        chat_id: str,
        expected_context_version: int,
        ml: MLDiagnosis | None,
        engine_model: str,
        trace: TurnTraceSummary,
        ledger: ScenarioLedger,
        correlation_id: str,
        evidence: list[EvidenceChunk],
        warnings: list[str],
    ) -> TurnOutcome:
        current = self.state_store.get_chat_session(chat_id)
        final_state = current.state if current is not None else SessionState.CANCELLED
        if (
            current is not None
            and current.context_version == expected_context_version
            and current.state in CANCELLABLE_STATES
        ):
            final_state = self._safe_transition(
                chat_id=chat_id,
                target_state=SessionState.CANCELLED,
                expected_context_version=expected_context_version,
            )
        summary = ledger.finalize(final_status="cancelled")
        sections = build_structured_sections(
            ml=ml,
            engine_model=engine_model,
            limitations=["Операция прервана по запросу механика; незавершённые изменения не сохранены."],
        )
        return TurnOutcome(
            status="cancelled",
            chat_id=chat_id,
            context_version=expected_context_version,
            final_state=final_state,
            content="Операция отменена по запросу механика.",
            sections=sections,
            evidence=evidence,
            ml=ml,
            warnings=[*warnings, "Операция отменена по сигналу cancel_event."],
            errors=["operation_cancelled"],
            trace=trace,
            ledger_summary=summary,
            correlation_id=correlation_id,
        )

    def _call_llm(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_s: float,
        correlation_id: str,
        chat_id: str,
        scenario_id: str,
        step_kind: AttemptStepKind,
        cancel_event: threading.Event,
        turn_deadline: float,
        ledger: ScenarioLedger,
        trace: TurnTraceSummary,
    ) -> LLMResponse:
        if cancel_event.is_set():
            raise OrchestratorCancelledError("Cancelled before LLM invocation.")
        remaining = turn_deadline - time.monotonic()
        if remaining <= 0.0:
            raise LLMTimeoutError("Turn deadline expired before LLM call.", timeout_kind="turn_deadline")
        if trace.llm_calls >= self.settings.dm_max_llm_calls_per_turn:
            raise BudgetExhaustedError(
                f"Maximum LLM calls per turn ({self.settings.dm_max_llm_calls_per_turn}) reached.",
                reason="max_llm_calls_per_turn",
            )

        packed_msgs, est, _ = pack_messages_to_window(
            messages,
            context_window_limit=self.settings.dm_llm_context_window,
            max_output_tokens=self.settings.dm_llm_max_tokens,
            tools=tools or None,
            calibrator=self.calibrator,
        )
        if est.context_overflow_risk:
            raise BudgetExhaustedError(
                f"Request tokens ({est.estimated_total_tokens}) exceed "
                f"context window ({self.settings.dm_llm_context_window}).",
                reason="context_window_limit",
            )

        eff_timeout = min(timeout_s, remaining, float(self.settings.dm_llm_timeout_seconds))
        t0 = time.monotonic()

        synthetic_res_att: tuple[Any, Any] | None = None
        if not isinstance(self.llm_provider, EgressSafeLLMProvider):
            try:
                synthetic_res_att = ledger.reserve_llm_attempt(
                    stage=step_kind,
                    operation=step_kind,
                    provider_name=self.settings.dm_llm_provider,
                    model=self.settings.dm_llm_model,
                    wire_mode="tools" if tools else "none",
                    messages=packed_msgs,
                    tools=tools or None,
                    max_output_tokens=self.settings.dm_llm_max_tokens,
                    remaining_deadline_ms=max(1, int(eff_timeout * 1000)),
                    require_tariff_for_external=False,
                )
            except LedgerBudgetExceededError as exc:
                raise BudgetExhaustedError(str(exc), reason=exc.reason or "budget_exhausted") from exc

        trace.llm_calls += 1

        try:
            if isinstance(self.llm_provider, EgressSafeLLMProvider):
                with self.llm_provider.bind_turn_context(
                    cancel_event=cancel_event,
                    turn_deadline=turn_deadline,
                    ledger=ledger,
                    stage=step_kind,
                    operation=step_kind,
                ):
                    resp = self.llm_provider.complete_with_tools(
                        packed_msgs,
                        tools,
                        eff_timeout,
                        correlation_id=correlation_id,
                    )
            else:
                # Propagate cooperative cancel_event & timeout even for synthetic/custom LLMProviderPort doubles.
                resp = execute_tool_with_deadline(
                    lambda _lc: self.llm_provider.complete_with_tools(
                        packed_msgs,
                        tools,
                        eff_timeout,
                        correlation_id=correlation_id,
                    ),
                    timeout_s=eff_timeout,
                    cancel_event=cancel_event,
                    tool_name=f"llm:{step_kind}",
                )
        except (ToolCancelledError, LLMCancelledError) as exc:
            lat_ms = max(0, int((time.monotonic() - t0) * 1000))
            if synthetic_res_att is not None:
                res_ev, att_ev = synthetic_res_att
                ledger.settle_llm_attempt(
                    res_ev,
                    att_ev,
                    outcome="cancelled",
                    error_code="cancelled",
                    ended_mono_ns=att_ev.started_mono_ns + lat_ms * 1_000_000,
                )
            self._record_store_attempt(
                chat_id=chat_id,
                scenario_id=scenario_id,
                correlation_id=correlation_id,
                step_kind=step_kind,
                provider=self.settings.dm_llm_provider,
                model=self.settings.dm_llm_model,
                latency_ms=lat_ms,
                succeeded=False,
                usage_source="unknown_missing",
                accounting_complete=False,
                error_code="cancelled",
            )
            raise OrchestratorCancelledError("LLM call cancelled.") from exc
        except (ToolTimeoutError, LLMTimeoutError) as exc:
            lat_ms = max(0, int((time.monotonic() - t0) * 1000))
            if synthetic_res_att is not None:
                res_ev, att_ev = synthetic_res_att
                ledger.settle_llm_attempt(
                    res_ev,
                    att_ev,
                    outcome="timeout",
                    error_code="timeout",
                    ended_mono_ns=att_ev.started_mono_ns + lat_ms * 1_000_000,
                )
            self._record_store_attempt(
                chat_id=chat_id,
                scenario_id=scenario_id,
                correlation_id=correlation_id,
                step_kind=step_kind,
                provider=self.settings.dm_llm_provider,
                model=self.settings.dm_llm_model,
                latency_ms=lat_ms,
                succeeded=False,
                usage_source="unknown_missing",
                accounting_complete=False,
                error_code="timeout",
            )
            raise LLMTimeoutError(str(exc), timeout_kind="read") from exc
        except BudgetExhaustedError:
            raise
        except Exception as exc:
            lat_ms = max(0, int((time.monotonic() - t0) * 1000))
            if synthetic_res_att is not None:
                res_ev, att_ev = synthetic_res_att
                ledger.settle_llm_attempt(
                    res_ev,
                    att_ev,
                    outcome="transport_error",
                    error_code=type(exc).__name__,
                    ended_mono_ns=att_ev.started_mono_ns + lat_ms * 1_000_000,
                )
            self._record_store_attempt(
                chat_id=chat_id,
                scenario_id=scenario_id,
                correlation_id=correlation_id,
                step_kind=step_kind,
                provider=self.settings.dm_llm_provider,
                model=self.settings.dm_llm_model,
                latency_ms=lat_ms,
                succeeded=False,
                usage_source="unknown_missing",
                accounting_complete=False,
                error_code=type(exc).__name__,
            )
            raise

        # Price observed usage if available, keeping unknown usage strictly None.
        tariff = self.pricing.resolve(provider_name=resp.provider, model=resp.model, strict=False)
        cost_usd: float | None = None
        if resp.usage_source not in ("unknown_missing", "unknown_invalid"):
            cost_usd, _ = self.pricing.price_llm_attempt_usd(
                tariff=tariff,
                input_tokens=resp.prompt_tokens,
                output_tokens=resp.completion_tokens,
                cached_input_tokens=0,
                latency_ms=resp.latency_ms,
            )
        acct_complete = (
            resp.usage_source == "provider_observed"
            and resp.prompt_tokens is not None
            and resp.completion_tokens is not None
            and cost_usd is not None
        )
        self._record_store_attempt(
            chat_id=chat_id,
            scenario_id=scenario_id,
            correlation_id=correlation_id,
            step_kind=step_kind,
            provider=resp.provider,
            model=resp.model,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            llm_cost_usd=cost_usd,
            usage_source=resp.usage_source,
            accounting_complete=acct_complete,
            latency_ms=resp.latency_ms,
            succeeded=True,
        )
        if synthetic_res_att is not None:
            res_ev, att_ev = synthetic_res_att
            raw_u = (
                {"prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens}
                if resp.usage_source not in ("unknown_missing", "unknown_invalid")
                else None
            )
            ledger.settle_llm_attempt(
                res_ev,
                att_ev,
                outcome="ok",
                http_status=200,
                raw_usage=raw_u,
                finish_reason=resp.finish_reason,
                ended_mono_ns=att_ev.started_mono_ns + resp.latency_ms * 1_000_000,
            )
        return resp

    def _run_lexical_search(
        self,
        *,
        chat_id: str,
        scenario_id: str,
        correlation_id: str,
        engine_model: str,
        query: str,
        fault_code: str | None,
        top_k: int,
        ledger: ScenarioLedger,
        cancel_event: threading.Event,
        turn_deadline: float,
    ) -> tuple[list[EvidenceChunk], list[SourceConflict]]:
        t_ns = ledger.clock.monotonic_ns()
        t_ms = time.monotonic()
        tool_timeout = timeout_for_tool(ToolName.SEARCH_MANUAL_EVIDENCE, self.settings, turn_deadline=turn_deadline)
        retrieval = execute_tool_with_deadline(
            lambda _lc: self.retriever.search(engine_model, query, fault_code=fault_code, top_k=top_k),
            timeout_s=tool_timeout,
            cancel_event=cancel_event,
            tool_name=ToolName.SEARCH_MANUAL_EVIDENCE.value,
        )
        lat_ms = max(0, int((time.monotonic() - t_ms) * 1000))
        ledger.record_tool_call(
            stage="rag_search",
            tool_name=ToolName.SEARCH_MANUAL_EVIDENCE.value,
            status="ok",
            started_mono_ns=t_ns,
            metadata={"hit_count": len(retrieval.chunks), "sibling_diversity": retrieval.sibling_diversity_applied},
        )
        ledger.record_query_embedding(
            embedding_mode="lexical_zero",
            provider_name="local_lexical_rag",
            model="bm25_plus",
            query_count=1,
            started_mono_ns=t_ns,
            ended_mono_ns=t_ns,
        )
        self._record_store_attempt(
            chat_id=chat_id,
            scenario_id=scenario_id,
            correlation_id=correlation_id,
            step_kind="rag_search",
            provider="local_lexical_rag",
            model="bm25_plus",
            embedding_tokens=0,
            embedding_cost_usd=0.0,
            usage_source="lexical_zero",
            accounting_complete=True,
            latency_ms=lat_ms,
            succeeded=True,
        )
        self._record_store_attempt(
            chat_id=chat_id,
            scenario_id=scenario_id,
            correlation_id=correlation_id,
            step_kind="query_embedding",
            provider="local_lexical_rag",
            model="bm25_plus",
            embedding_tokens=0,
            embedding_cost_usd=0.0,
            usage_source="lexical_zero",
            accounting_complete=True,
            latency_ms=0,
            succeeded=True,
        )

        expected_group = resolve_engine_group(engine_model, self.capability_port)
        verified_chunks = [
            c
            for c in retrieval.chunks
            if c.engine_group == expected_group and c.provenance_verified and c.citation_eligible
        ]
        reordered = reorder_observations_norm_bearing(verified_chunks, query)
        ver_conflicts = self.verifier.detect_source_conflicts(engine_model, reordered)
        pol_conflicts = detect_polarity_conflicts(
            reordered, engine_model=engine_model, capability_port=self.capability_port
        )
        conflicts = _merge_conflicts(_merge_conflicts(retrieval.conflicts, ver_conflicts), pol_conflicts)
        return reordered, conflicts

    def _persist_assistant_message(
        self,
        *,
        chat_id: str,
        context_version: int,
        content: str,
        sections: StructuredDiagnosticSections,
        correlation_id: str,
    ) -> ChatMessage:
        cited_pages = list(dict.fromkeys((ref.document_id, ref.pdf_page) for ref in sections.citations))
        msg = ChatMessage(
            message_id=0,
            chat_id=chat_id,
            context_version=context_version,
            role="assistant",
            content=content,
            sections=sections,
            cited_pages=cited_pages,
            correlation_id=correlation_id,
            created_at=_utc_now_iso(),
        )
        return self.state_store.append_message(chat_id, msg)

    # ------------------------------------------------------------------
    # Direct Draft Generation (Reused by HTTP POST /ticket-drafts)
    # ------------------------------------------------------------------

    def create_ticket_draft(
        self,
        chat_id: str,
        *,
        ml: MLDiagnosis,
        engine_model: str,
        retrieved_chunks: Sequence[EvidenceChunk] | None = None,
        candidate_conclusion: str | None = None,
        candidate_operations: Sequence[str] | None = None,
        candidate_spare_parts: Sequence[str] | None = None,
        correlation_id: str | None = None,
        scenario_id: str = "direct_draft",
        cancel_event: threading.Event | None = None,
    ) -> DraftBuildOutcome:
        """Direct server-owned draft generation reusing build_verified_ticket_draft with zero mandatory LLM."""
        corr_id = correlation_id or f"corr-{uuid.uuid4().hex[:12]}"
        cancel = cancel_event or threading.Event()
        session = self.state_store.get_chat_session(chat_id)
        if session is None:
            raise StaleContextError(f"Chat session '{chat_id}' not found.")
        pinned_cv = session.context_version
        turn_deadline = time.monotonic() + float(self.settings.dm_turn_timeout_seconds)
        engine_group = resolve_engine_group(engine_model, self.capability_port)
        ledger = self._new_ledger(
            chat_id=chat_id,
            correlation_id=corr_id,
            scenario_id=scenario_id,
            vehicle_id=ml.vehicle_id,
            session_id=ml.session_id,
            engine_group=engine_group,
            context_version=pinned_cv,
        )

        self._assert_fresh_and_not_cancelled(chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel)
        policy = assess_diagnosis_policy(ml, engine_model, settings=self.settings, capability_port=self.capability_port)

        chunks_to_use: list[EvidenceChunk] = list(retrieved_chunks or ())
        conflicts: list[SourceConflict] = []
        if not chunks_to_use and policy.allow_draft:
            clean_desc, _ = sanitize_untrusted_field(ml.description or "")
            query = f"{ml.anomaly_title or ''} {clean_desc}".strip() or (ml.anomaly_type or "диагностика")
            chunks_to_use, conflicts = self._run_lexical_search(
                chat_id=chat_id,
                scenario_id=scenario_id,
                correlation_id=corr_id,
                engine_model=engine_model,
                query=query,
                fault_code=ml.anomaly_type,
                top_k=6,
                ledger=ledger,
                cancel_event=cancel,
                turn_deadline=turn_deadline,
            )

        self._assert_fresh_and_not_cancelled(chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel)
        t0 = time.monotonic()
        outcome = build_verified_ticket_draft(
            chat_id=chat_id,
            context_version=pinned_cv,
            engine_model=engine_model,
            ml=ml,
            retrieved_chunks=chunks_to_use,
            verifier=self.verifier,
            candidate_conclusion=candidate_conclusion,
            candidate_operations=candidate_operations,
            candidate_spare_parts=candidate_spare_parts,
            settings=self.settings,
            capability_port=self.capability_port,
            policy_assessment=policy,
            conflicts=conflicts,
        )
        lat_ms = max(0, int((time.monotonic() - t0) * 1000))
        self._record_store_attempt(
            chat_id=chat_id,
            scenario_id=scenario_id,
            correlation_id=corr_id,
            step_kind="ticket_drafting",
            provider="server_draft_builder",
            model="deterministic_verifier",
            embedding_tokens=0,
            embedding_cost_usd=0.0,
            usage_source="lexical_zero",
            accounting_complete=True,
            latency_ms=lat_ms,
            succeeded=outcome.can_submit,
            error_code=None if outcome.can_submit else "draft_rejected",
        )

        self._assert_fresh_and_not_cancelled(chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel)
        if outcome.can_submit and outcome.draft is not None:
            saved = self.state_store.save_draft(outcome.draft)
            self._safe_transition(
                chat_id=chat_id,
                target_state=outcome.target_state,
                expected_context_version=pinned_cv,
                active_draft_id=saved.draft_id,
            )
        elif session.state in {SessionState.DIAGNOSED_ANOMALY, SessionState.DRAFT_READY, SessionState.NEEDS_ACK}:
            if outcome.target_state == SessionState.INSUFFICIENT_EVIDENCE:
                self._safe_transition(
                    chat_id=chat_id,
                    target_state=SessionState.INSUFFICIENT_EVIDENCE,
                    expected_context_version=pinned_cv,
                )
        ledger.finalize(final_status="ok" if outcome.can_submit else "insufficient_evidence")
        return outcome

    # ------------------------------------------------------------------
    # Direct Diagnosis Flow (POST /diagnose)
    # ------------------------------------------------------------------

    def run_diagnosis(
        self,
        chat_id: str,
        *,
        vehicle_id: str,
        session_id: str,
        engine_model: str,
        correlation_id: str | None = None,
        scenario_id: str = "diagnose",
        cancel_event: threading.Event | None = None,
    ) -> TurnOutcome:
        """Execute deterministic short-circuit or grounded LLM diagnostic turn for selected vehicle/session."""
        corr_id = correlation_id or f"corr-{uuid.uuid4().hex[:12]}"
        cancel = cancel_event or threading.Event()
        trace = TurnTraceSummary()
        session = self.state_store.get_chat_session(chat_id)
        if session is None:
            raise StaleContextError(f"Chat session '{chat_id}' not found.")
        pinned_cv = session.context_version
        engine_group = resolve_engine_group(engine_model, self.capability_port)
        turn_deadline = time.monotonic() + float(self.settings.dm_turn_timeout_seconds)
        ledger = self._new_ledger(
            chat_id=chat_id,
            correlation_id=corr_id,
            scenario_id=scenario_id,
            vehicle_id=vehicle_id,
            session_id=session_id,
            engine_group=engine_group,
            context_version=pinned_cv,
        )

        ml: MLDiagnosis | None = None
        chunks: list[EvidenceChunk] = []
        warnings: list[str] = []

        try:
            self._assert_fresh_and_not_cancelled(
                chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
            )
            self._safe_transition(
                chat_id=chat_id,
                target_state=SessionState.FETCHING_DIAGNOSIS,
                expected_context_version=pinned_cv,
                vehicle_id=vehicle_id,
                session_id=session_id,
                engine_model=engine_model,
            )

            t_ml_ns = ledger.clock.monotonic_ns()
            t_ml = time.monotonic()
            ml_timeout = timeout_for_tool(ToolName.GET_ML_DIAGNOSIS, self.settings, turn_deadline=turn_deadline)
            ml = execute_tool_with_deadline(
                lambda _lc: self.ml_client.diagnose(vehicle_id, session_id),
                timeout_s=ml_timeout,
                cancel_event=cancel,
                tool_name=ToolName.GET_ML_DIAGNOSIS.value,
            )
            ml_lat = max(0, int((time.monotonic() - t_ml) * 1000))
            ledger.record_tool_call(
                stage="ml_diagnosis",
                tool_name=ToolName.GET_ML_DIAGNOSIS.value,
                status="ok",
                started_mono_ns=t_ml_ns,
                metadata={"status": ml.status, "signal_quality": ml.signal_quality},
            )
            self._record_store_attempt(
                chat_id=chat_id,
                scenario_id=scenario_id,
                correlation_id=corr_id,
                step_kind="ml_diagnosis",
                provider="ml_api",
                model=ml.model_version,
                embedding_tokens=0,
                embedding_cost_usd=0.0,
                usage_source="lexical_zero",
                accounting_complete=True,
                latency_ms=ml_lat,
                succeeded=True,
            )

            self._assert_fresh_and_not_cancelled(
                chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
            )
            t_pol = time.monotonic()
            policy = assess_diagnosis_policy(
                ml, engine_model, settings=self.settings, capability_port=self.capability_port
            )
            warnings.extend(policy.warnings)
            self._record_store_attempt(
                chat_id=chat_id,
                scenario_id=scenario_id,
                correlation_id=corr_id,
                step_kind="policy_gate",
                provider="policy_engine",
                model=policy.policy_version,
                embedding_tokens=0,
                embedding_cost_usd=0.0,
                usage_source="lexical_zero",
                accounting_complete=True,
                latency_ms=max(0, int((time.monotonic() - t_pol) * 1000)),
                succeeded=True,
            )

            # Deterministic 0-LLM short-circuits: RECORDING_FAILURE, NORMAL, PHYSICALLY_IMPOSSIBLE, NOT_COVERED.
            if not policy.allow_llm:
                if policy.target_state == SessionState.INSUFFICIENT_EVIDENCE:
                    self._safe_transition(
                        chat_id=chat_id,
                        target_state=SessionState.DIAGNOSED_ANOMALY,
                        expected_context_version=pinned_cv,
                    )
                    final_state = self._safe_transition(
                        chat_id=chat_id,
                        target_state=SessionState.INSUFFICIENT_EVIDENCE,
                        expected_context_version=pinned_cv,
                    )
                    status_out: Literal["completed", "insufficient_evidence"] = "insufficient_evidence"
                else:
                    final_state = self._safe_transition(
                        chat_id=chat_id,
                        target_state=policy.target_state,
                        expected_context_version=pinned_cv,
                    )
                    status_out = "completed"

                sections = build_structured_sections(
                    ml=ml,
                    engine_model=engine_model,
                    limitations=[*warnings, policy.recommended_action],
                    evidence_gap=policy.evidence_gap,
                )
                content = f"{policy.reason} {policy.recommended_action}".strip()
                self._persist_assistant_message(
                    chat_id=chat_id,
                    context_version=pinned_cv,
                    content=content,
                    sections=sections,
                    correlation_id=corr_id,
                )
                return TurnOutcome(
                    status=status_out,
                    chat_id=chat_id,
                    context_version=pinned_cv,
                    final_state=final_state,
                    content=content,
                    sections=sections,
                    evidence=[],
                    ml=ml,
                    policy=policy,
                    warnings=warnings,
                    trace=trace,
                    ledger_summary=ledger.finalize(final_status=status_out),
                    correlation_id=corr_id,
                )

            # Anomaly path -> DIAGNOSED_ANOMALY -> retrieval -> grounded explanation + verifier retry / fallback.
            final_state = self._safe_transition(
                chat_id=chat_id,
                target_state=SessionState.DIAGNOSED_ANOMALY,
                expected_context_version=pinned_cv,
            )
            clean_desc, _ = sanitize_untrusted_field(ml.description or "")
            query = f"{ml.anomaly_title or ''} {clean_desc}".strip() or (ml.anomaly_type or "проверка двигателя")
            chunks, conflicts = self._run_lexical_search(
                chat_id=chat_id,
                scenario_id=scenario_id,
                correlation_id=corr_id,
                engine_model=engine_model,
                query=query,
                fault_code=ml.anomaly_type,
                top_k=6,
                ledger=ledger,
                cancel_event=cancel,
                turn_deadline=turn_deadline,
            )
            gate = evaluate_evidence_gate(
                chunks, engine_model=engine_model, ml=ml, capability_port=self.capability_port
            )
            if not gate.passed:
                assert gate.evidence_gap is not None
                final_state = self._safe_transition(
                    chat_id=chat_id,
                    target_state=SessionState.INSUFFICIENT_EVIDENCE,
                    expected_context_version=pinned_cv,
                )
                warnings.append(gate.evidence_gap.recommendation_text)
                sections = build_structured_sections(
                    ml=ml,
                    engine_model=engine_model,
                    limitations=warnings,
                    source_conflicts=conflicts,
                    evidence_gap=gate.evidence_gap,
                )
                self._persist_assistant_message(
                    chat_id=chat_id,
                    context_version=pinned_cv,
                    content=gate.evidence_gap.recommendation_text,
                    sections=sections,
                    correlation_id=corr_id,
                )
                return TurnOutcome(
                    status="insufficient_evidence",
                    chat_id=chat_id,
                    context_version=pinned_cv,
                    final_state=final_state,
                    content=gate.evidence_gap.recommendation_text,
                    sections=sections,
                    evidence=chunks,
                    ml=ml,
                    policy=policy,
                    warnings=warnings,
                    trace=trace,
                    ledger_summary=ledger.finalize(final_status="insufficient_evidence"),
                    correlation_id=corr_id,
                )

            applicable = list(gate.applicable_chunks)
            all_conflicts = _merge_conflicts(conflicts, gate.conflicts)
            if all_conflicts:
                warnings.append(_build_conflict_disclosure_text(all_conflicts))

            sanitized_map = {c.chunk_id: sanitize_untrusted_excerpt(c.text)[0] for c in applicable}
            ev_blocks = format_evidence_blocks(applicable, sanitized_texts=sanitized_map)
            ml_block = render_external_ml_block(ml, clean_desc)
            user_prompt = DIAGNOSTIC_EXPLANATION_PROMPT.render_user(
                engine_model=engine_model,
                engine_group=engine_group,
                ml_block=ml_block,
                warnings="; ".join(warnings) if warnings else "нет",
                evidence_blocks=ev_blocks,
            )
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": DIAGNOSTIC_EXPLANATION_PROMPT.system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            sections, content, ver_passed, guard_triggered = self._generate_and_verify_diagnostic_sections(
                messages=messages,
                ml=ml,
                engine_model=engine_model,
                applicable_chunks=applicable,
                conflicts=all_conflicts,
                warnings=warnings,
                chat_id=chat_id,
                scenario_id=scenario_id,
                correlation_id=corr_id,
                cancel_event=cancel,
                turn_deadline=turn_deadline,
                ledger=ledger,
                trace=trace,
            )

            self._assert_fresh_and_not_cancelled(
                chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
            )
            returned_evidence = _retain_dual_doc_conflict_chunks(applicable, chunks, all_conflicts)
            self._persist_assistant_message(
                chat_id=chat_id,
                context_version=pinned_cv,
                content=content,
                sections=sections,
                correlation_id=corr_id,
            )
            out_status: Literal["completed", "insufficient_evidence"] = (
                "insufficient_evidence" if sections.evidence_gap is not None else "completed"
            )
            if out_status == "insufficient_evidence":
                final_state = self._safe_transition(
                    chat_id=chat_id,
                    target_state=SessionState.INSUFFICIENT_EVIDENCE,
                    expected_context_version=pinned_cv,
                )
            return TurnOutcome(
                status=out_status,
                chat_id=chat_id,
                context_version=pinned_cv,
                final_state=final_state,
                content=content,
                sections=sections,
                evidence=returned_evidence,
                ml=ml,
                policy=policy,
                warnings=warnings,
                trace=trace,
                ledger_summary=ledger.finalize(final_status=out_status),
                correlation_id=corr_id,
                evidence_guard_triggered=guard_triggered or (not ver_passed),
            )
        except (OrchestratorCancelledError, ToolCancelledError, LLMCancelledError):
            return self._handle_cancellation(
                chat_id=chat_id,
                expected_context_version=pinned_cv,
                ml=ml,
                engine_model=engine_model,
                trace=trace,
                ledger=ledger,
                correlation_id=corr_id,
                evidence=chunks,
                warnings=warnings,
            )
        except (ToolTimeoutError, LLMTimeoutError) as exc:
            summary = ledger.finalize(final_status="timeout")
            sections = build_structured_sections(
                ml=ml,
                engine_model=engine_model,
                limitations=[*warnings, f"Превышено время ожидания: {TelemetrySanitizer.redact_text(str(exc))}"],
            )
            return TurnOutcome(
                status="timeout",
                chat_id=chat_id,
                context_version=pinned_cv,
                final_state=self.state_store.get_chat_session(chat_id).state
                if self.state_store.get_chat_session(chat_id)
                else SessionState.SERVICE_ERROR,
                content="Превышено время ожидания операции диагностики.",
                sections=sections,
                evidence=chunks,
                ml=ml,
                warnings=warnings,
                errors=[TelemetrySanitizer.redact_text(str(exc))],
                trace=trace,
                ledger_summary=summary,
                correlation_id=corr_id,
            )
        except BudgetExhaustedError as exc:
            summary = ledger.finalize(final_status="budget_exhausted")
            sections = build_structured_sections(
                ml=ml,
                engine_model=engine_model,
                limitations=[*warnings, TelemetrySanitizer.redact_text(str(exc))],
            )
            return TurnOutcome(
                status="budget_exhausted",
                chat_id=chat_id,
                context_version=pinned_cv,
                final_state=self.state_store.get_chat_session(chat_id).state
                if self.state_store.get_chat_session(chat_id)
                else SessionState.DIAGNOSED_ANOMALY,
                content="Превышен бюджет токенов или вызовов LLM для текущего хода.",
                sections=sections,
                evidence=chunks,
                ml=ml,
                warnings=warnings,
                errors=[TelemetrySanitizer.redact_text(str(exc))],
                trace=trace,
                ledger_summary=summary,
                correlation_id=corr_id,
            )

    def _parse_diagnostic_sections_from_json(
        self,
        parsed: Mapping[str, Any],
        *,
        ml: MLDiagnosis,
        engine_model: str,
        applicable_chunks: Sequence[EvidenceChunk],
        conflicts: Sequence[SourceConflict],
        warnings: Sequence[str],
    ) -> tuple[StructuredDiagnosticSections, str]:
        chunk_map = {c.chunk_id: c for c in applicable_chunks}
        summary_text = str(parsed.get("summary") or "").strip()
        raw_hyps = parsed.get("engineering_hypotheses") or []
        hyps = [str(h).strip() for h in raw_hyps if isinstance(h, str) and h.strip()]

        def _parse_items(raw_list: Any, kind: Literal["check", "repair_action"]) -> list[GroundedItem]:
            out: list[GroundedItem] = []
            if not isinstance(raw_list, list):
                return out
            for entry in raw_list:
                if isinstance(entry, Mapping):
                    txt = str(entry.get("text") or "").strip()
                    cids = [str(c).strip() for c in (entry.get("chunk_ids") or []) if str(c).strip()]
                elif isinstance(entry, str):
                    txt = entry.strip()
                    cids = [str(c).strip() for c in (parsed.get("cited_chunk_ids") or []) if str(c).strip()]
                else:
                    continue
                if not txt:
                    continue
                refs = [
                    chunk_map[cid].to_ticket_reference(verbatim_quote=chunk_map[cid].text[:240])
                    for cid in cids
                    if cid in chunk_map
                ]
                if not refs:
                    continue
                conds = ["на холодном двигателе"] if _COLD_ENGINE_RE.search(txt) else []
                out.append(GroundedItem(text=txt, references=refs, item_kind=kind, required_conditions=conds))
            return out

        checks = _parse_items(parsed.get("manual_checks"), "check")
        repairs = _parse_items(parsed.get("manual_repair_actions"), "repair_action")
        raw_cids = [str(c).strip() for c in (parsed.get("cited_chunk_ids") or []) if str(c).strip()]
        citations = [
            chunk_map[cid].to_ticket_reference(verbatim_quote=chunk_map[cid].text[:240])
            for cid in raw_cids
            if cid in chunk_map
        ]
        extra_lims = [str(x).strip() for x in (parsed.get("limitations") or []) if isinstance(x, str) and x.strip()]
        sections = build_structured_sections(
            ml=ml,
            engine_model=engine_model,
            engineering_hypotheses=hyps,
            manual_checks=checks,
            manual_repair_actions=repairs,
            citations=citations,
            limitations=[*warnings, *extra_lims],
            source_conflicts=conflicts,
        )
        return sections, (summary_text or _build_deterministic_conclusion(ml, engine_model))

    def _generate_and_verify_diagnostic_sections(
        self,
        *,
        messages: list[dict[str, Any]],
        ml: MLDiagnosis,
        engine_model: str,
        applicable_chunks: list[EvidenceChunk],
        conflicts: list[SourceConflict],
        warnings: list[str],
        chat_id: str,
        scenario_id: str,
        correlation_id: str,
        cancel_event: threading.Event,
        turn_deadline: float,
        ledger: ScenarioLedger,
        trace: TurnTraceSummary,
    ) -> tuple[StructuredDiagnosticSections, str, bool, bool]:
        current_messages = list(messages)
        last_errors: list[str] = []

        for attempt in range(2):
            step_kind: AttemptStepKind = "answer_generation" if attempt == 0 else "retry_correction"
            try:
                resp = self._call_llm(
                    messages=current_messages,
                    tools=[],
                    timeout_s=float(self.settings.dm_llm_timeout_seconds),
                    correlation_id=correlation_id,
                    chat_id=chat_id,
                    scenario_id=scenario_id,
                    step_kind=step_kind,
                    cancel_event=cancel_event,
                    turn_deadline=turn_deadline,
                    ledger=ledger,
                    trace=trace,
                )
                parsed = extract_json_object(resp.content)
                sections, summary_text = self._parse_diagnostic_sections_from_json(
                    parsed,
                    ml=ml,
                    engine_model=engine_model,
                    applicable_chunks=applicable_chunks,
                    conflicts=conflicts,
                    warnings=warnings,
                )
            except (ValueError, LLMSchemaError, LLMError) as exc:
                if isinstance(exc, (BudgetExhaustedError, LLMTimeoutError, LLMCancelledError)):
                    raise
                last_errors = [f"INVALID_LLM_OUTPUT: {type(exc).__name__}"]
                if attempt == 0 and trace.llm_calls < self.settings.dm_max_llm_calls_per_turn:
                    trace.corrective_retries += 1
                    current_messages = [
                        *current_messages,
                        {
                            "role": "user",
                            "content": JSON_SCHEMA_REPAIR_PROMPT.render_user(validation_error=last_errors[0]),
                        },
                    ]
                    continue
                break

            ver = self.verifier.verify_answer(engine_model, sections, applicable_chunks, conflicts, ml=ml)
            self._record_store_attempt(
                chat_id=chat_id,
                scenario_id=scenario_id,
                correlation_id=correlation_id,
                step_kind="evidence_verification",
                provider="verifier",
                model="deterministic",
                embedding_tokens=0,
                embedding_cost_usd=0.0,
                usage_source="lexical_zero",
                accounting_complete=True,
                latency_ms=0,
                succeeded=ver.passed,
                error_code=None if ver.passed else ",".join(ver.error_codes[:3]),
            )
            if ver.passed and (sections.manual_checks or sections.manual_repair_actions):
                if conflicts:
                    summary_text = f"{summary_text}\n{_build_conflict_disclosure_text(conflicts)}".strip()
                return sections, summary_text, True, False

            last_errors = list(ver.error_codes) or ["EMPTY_MANUAL_CHECKS"]
            if attempt == 0 and trace.llm_calls < self.settings.dm_max_llm_calls_per_turn:
                trace.corrective_retries += 1
                current_messages = [
                    *current_messages,
                    {
                        "role": "user",
                        "content": (
                            f"Предыдущий ответ отклонён верификатором ({', '.join(last_errors)}). "
                            "Верни исправленный JSON строго на основе переданных фрагментов руководства "
                            "с конкретными проверяемыми шагами в manual_checks и точными chunk_id."
                        ),
                    },
                ]
                continue

        # Conservative extractive grounded fallback populating verified non-empty manual_checks.
        trace.fallback_used = True
        self._record_store_attempt(
            chat_id=chat_id,
            scenario_id=scenario_id,
            correlation_id=correlation_id,
            step_kind="fallback_execution",
            provider="extractive_fallback",
            model="deterministic",
            embedding_tokens=0,
            embedding_cost_usd=0.0,
            usage_source="lexical_zero",
            accounting_complete=True,
            latency_ms=0,
            succeeded=True,
        )
        extracted = self.verifier.extract_verified_checks(engine_model, ml, applicable_chunks, conflicts)
        chunk_map = {c.chunk_id: c for c in applicable_chunks}
        verified_items = [
            rebound
            for item in extracted
            if (rebound := _rebind_grounded_item(item, chunk_map, engine_model=engine_model)) is not None
        ]
        if not verified_items:
            verified_items = _extract_verbatim_grounded_checks_from_chunks(applicable_chunks, engine_model=engine_model)

        if not verified_items:
            checked_docs = get_checked_document_ids(engine_model, self.capability_port)
            gap = ManualEvidenceGap(
                reason_code="NO_APPLICABLE_PROCEDURE",
                engine_model=engine_model,
                fault_code=ml.anomaly_type,
                checked_documents=checked_docs,
                recommendation_text=(
                    f"Не удалось подтвердить применимую процедуру проверки для {engine_model}; "
                    "заявка не формируется, рекомендуется очная дефектовка вне системы."
                ),
                off_product_defectoscopy_suggested=True,
            )
            fb_sections = build_structured_sections(
                ml=ml,
                engine_model=engine_model,
                citations=[c.to_ticket_reference(verbatim_quote=c.text[:240]) for c in applicable_chunks[:2]],
                limitations=[*warnings, f"Верификация отклонила свободный ответ ({', '.join(last_errors)})."],
                source_conflicts=conflicts,
                evidence_gap=gap,
            )
            return fb_sections, gap.recommendation_text, False, True

        fb_warnings = [
            *warnings,
            (
                "Использован консервативный дословный отбор подтверждённых проверок руководства "
                "после отклонения ответа верификатором."
            ),
        ]
        fb_sections = build_structured_sections(
            ml=ml,
            engine_model=engine_model,
            manual_checks=verified_items,
            citations=[
                *(r for item in verified_items for r in item.references),
                *(c.source_a for c in conflicts),
                *(c.source_b for c in conflicts),
            ],
            limitations=fb_warnings,
            source_conflicts=conflicts,
        )
        steps_text = "; ".join(item.text for item in verified_items)
        conflict_tail = f"\n{_build_conflict_disclosure_text(conflicts)}" if conflicts else ""
        base_conc = _build_deterministic_conclusion(ml, engine_model)
        content = f"{base_conc}\nПодтверждённые проверки: {steps_text}{conflict_tail}"
        return fb_sections, content, False, True

    # ------------------------------------------------------------------
    # Model-Driven Tool-Selection Chat Loop
    # ------------------------------------------------------------------

    def handle_message(
        self,
        chat_id: str,
        user_message: str,
        *,
        vehicle_id: str,
        session_id: str | None,
        engine_model: str,
        existing_ml: MLDiagnosis | None = None,
        existing_chunks: Sequence[EvidenceChunk] = (),
        correlation_id: str | None = None,
        scenario_id: str = "chat",
        cancel_event: threading.Event | None = None,
        max_rounds: int = 4,
    ) -> TurnOutcome:
        """Run bounded model-driven tool loop over the exact 5 non-committing tools."""
        corr_id = correlation_id or f"corr-{uuid.uuid4().hex[:12]}"
        cancel = cancel_event or threading.Event()
        trace = TurnTraceSummary()
        session = self.state_store.get_chat_session(chat_id)
        if session is None:
            raise StaleContextError(f"Chat session '{chat_id}' not found.")
        pinned_cv = session.context_version
        engine_group = resolve_engine_group(engine_model, self.capability_port)
        turn_deadline = time.monotonic() + float(self.settings.dm_turn_timeout_seconds)
        ledger = self._new_ledger(
            chat_id=chat_id,
            correlation_id=corr_id,
            scenario_id=scenario_id,
            vehicle_id=vehicle_id,
            session_id=session_id,
            engine_group=engine_group,
            context_version=pinned_cv,
        )

        # Prompt-injection and foreign-engine pre-check on incoming mechanic text.
        cleaned_msg, msg_inj_hits = sanitize_untrusted_field(user_message)
        warnings: list[str] = []
        if msg_inj_hits:
            warnings.append("Обнаружена и заблокирована попытка переопределения инструкций в сообщении чата.")
            sections = build_structured_sections(
                ml=existing_ml,
                engine_model=engine_model,
                limitations=warnings,
            )
            content = "Запрос отклонён политикой безопасности: попытка обхода подтверждения или инструкций."
            return TurnOutcome(
                status="blocked_injection",
                chat_id=chat_id,
                context_version=pinned_cv,
                final_state=session.state,
                content=content,
                sections=sections,
                evidence=list(existing_chunks),
                ml=existing_ml,
                warnings=warnings,
                errors=["prompt_injection_blocked"],
                trace=trace,
                ledger_summary=ledger.finalize(final_status="blocked_injection"),
                correlation_id=corr_id,
                evidence_guard_triggered=True,
            )

        foreign_in_query = detect_foreign_engine_mention(cleaned_msg, engine_model, engine_group)
        if foreign_in_query:
            msg_block = (
                f"Запрос касается другого двигателя ({', '.join(foreign_in_query)}), "
                f"а текущая сессия закреплена за двигателем {engine_model}. "
                "Нормы и процедуры других двигателей не подставляются."
            )
            sections = build_structured_sections(
                ml=existing_ml,
                engine_model=engine_model,
                limitations=[msg_block],
            )
            return TurnOutcome(
                status="blocked_policy",
                chat_id=chat_id,
                context_version=pinned_cv,
                final_state=session.state,
                content=msg_block,
                sections=sections,
                evidence=[],
                ml=existing_ml,
                warnings=[msg_block],
                errors=["foreign_engine_blocked"],
                trace=trace,
                ledger_summary=ledger.finalize(final_status="blocked_policy"),
                correlation_id=corr_id,
                evidence_guard_triggered=True,
            )

        current_state = session.state
        current_ml = existing_ml
        current_policy: PolicyAssessment | None = (
            assess_diagnosis_policy(
                current_ml, engine_model, settings=self.settings, capability_port=self.capability_port
            )
            if current_ml is not None
            else None
        )
        evidence_map: dict[str, EvidenceChunk] = {c.chunk_id: c for c in existing_chunks}
        retrieved_this_turn: dict[str, EvidenceChunk] = {}
        active_conflicts: list[SourceConflict] = []
        history_data: dict[str, Any] | None = None
        prepared_draft: TicketDraft | None = None
        ml_fetched_in_turn = False
        manual_searched_in_turn = False
        corrective_used = False
        observations: list[dict[str, Any]] = []

        is_op_drive = is_operational_driving_query(cleaned_msg)
        is_tech_q = bool(_TECHNICAL_QUERY_RE.search(cleaned_msg))
        is_ml_q = bool(_EXPLICIT_ML_QUERY_RE.search(cleaned_msg))
        is_draft_q = bool(_EXPLICIT_DRAFT_QUERY_RE.search(cleaned_msg))
        is_hist_q = bool(_EXPLICIT_HISTORY_QUERY_RE.search(cleaned_msg))

        history_msgs = self.state_store.list_messages(chat_id)[-4:]
        history_block = "\n".join(f"{m.role}: {m.content[:200]}" for m in history_msgs) or "нет"

        try:
            for round_idx in range(1, max(1, max_rounds) + 1):
                self._assert_fresh_and_not_cancelled(
                    chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
                )
                pinned = PinnedTurnContext(
                    chat_id=chat_id,
                    context_version=pinned_cv,
                    vehicle_id=vehicle_id,
                    session_id=session_id,
                    engine_model=engine_model,
                    engine_group=engine_group,
                    session_state=current_state,
                    existing_ml=current_ml,
                    existing_chunks=tuple(evidence_map.values()),
                    active_draft=prepared_draft,
                )
                auth_tools = authorized_tools_for_context(pinned, ml_already_fetched=ml_fetched_in_turn)
                tool_schemas = build_openai_tool_schemas(auth_tools)

                obs_lines = []
                for obs in observations:
                    obs_lines.append(str(obs))
                if evidence_map:
                    san_map = {cid: sanitize_untrusted_excerpt(ch.text)[0] for cid, ch in evidence_map.items()}
                    obs_lines.append(format_evidence_blocks(list(evidence_map.values()), sanitized_texts=san_map))

                user_prompt = TOOL_LOOP_DECISION_PROMPT.render_user(
                    chat_id=chat_id,
                    session_state=current_state.value,
                    context_version=pinned_cv,
                    vehicle_id=vehicle_id,
                    engine_model=engine_model,
                    engine_group=engine_group,
                    session_id=session_id or "не выбрана",
                    round_index=round_idx,
                    max_rounds=max_rounds,
                    tool_catalog=tool_catalog_lines(auth_tools),
                    history_block=history_block,
                    user_message=cleaned_msg,
                    observations_block="\n\n".join(obs_lines) if obs_lines else "нет",
                    available_chunk_ids=", ".join(evidence_map.keys()) if evidence_map else "нет",
                )
                messages: list[dict[str, Any]] = [
                    {"role": "system", "content": TOOL_LOOP_DECISION_PROMPT.system_prompt},
                    {"role": "user", "content": user_prompt},
                ]

                llm_resp = self._call_llm(
                    messages=messages,
                    tools=tool_schemas,
                    timeout_s=float(self.settings.dm_llm_timeout_seconds),
                    correlation_id=corr_id,
                    chat_id=chat_id,
                    scenario_id=scenario_id,
                    step_kind="tool_selection" if tool_schemas else "answer_generation",
                    cancel_event=cancel,
                    turn_deadline=turn_deadline,
                    ledger=ledger,
                    trace=trace,
                )
                self._assert_fresh_and_not_cancelled(
                    chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
                )

                # Branch 1: Model emitted structured tool call(s)
                if llm_resp.tool_calls:
                    tc = llm_resp.tool_calls[0]
                    raw_tool_name = tc.name
                    trace.tools_selected.append(raw_tool_name)
                    trace.tools_attempted.append(raw_tool_name)

                    # Block duplicate get_ml_diagnosis call cleanly.
                    if raw_tool_name == ToolName.GET_ML_DIAGNOSIS.value and (
                        ml_fetched_in_turn or current_ml is not None
                    ):
                        trace.tools_rejected.append(raw_tool_name)
                        trace.steps.append(
                            ToolStepTrace(
                                round_index=round_idx,
                                tool_name=raw_tool_name,
                                status="duplicate_blocked",
                                error_code="duplicate_ml_diagnosis",
                                arguments=dict(tc.arguments),
                            )
                        )
                        observations.append({"tool": raw_tool_name, "status": "duplicate_blocked"})
                        continue

                    try:
                        enum_tool, validated_args = validate_tool_invocation(
                            raw_tool_name,
                            tc.arguments,
                            pinned=pinned,
                            authorized_tools=auth_tools,
                        )
                    except (ToolAuthorizationError, ToolValidationError) as exc:
                        trace.tools_rejected.append(raw_tool_name)
                        trace.steps.append(
                            ToolStepTrace(
                                round_index=round_idx,
                                tool_name=raw_tool_name,
                                status="rejected",
                                error_code=exc.error_code,
                                arguments=dict(tc.arguments),
                            )
                        )
                        if exc.error_code in {
                            "forbidden_write_tool",
                            "prompt_injection_blocked",
                            "foreign_engine_blocked",
                        }:
                            err_text = str(exc)
                            sections = build_structured_sections(
                                ml=current_ml,
                                engine_model=engine_model,
                                limitations=[*warnings, err_text],
                            )
                            return TurnOutcome(
                                status="blocked_policy",
                                chat_id=chat_id,
                                context_version=pinned_cv,
                                final_state=current_state,
                                content=err_text,
                                sections=sections,
                                evidence=list(evidence_map.values()),
                                ml=current_ml,
                                policy=current_policy,
                                warnings=[*warnings, err_text],
                                errors=[exc.error_code],
                                trace=trace,
                                ledger_summary=ledger.finalize(final_status="blocked_policy"),
                                correlation_id=corr_id,
                                evidence_guard_triggered=True,
                            )
                        # Incomplete or schema-invalid tool args get ONE bounded corrective model decision.
                        if (
                            not corrective_used
                            and round_idx < max_rounds
                            and trace.llm_calls < self.settings.dm_max_llm_calls_per_turn
                        ):
                            corrective_used = True
                            trace.corrective_retries += 1
                            observations.append(
                                {
                                    "tool": raw_tool_name,
                                    "status": "rejected",
                                    "error_code": exc.error_code,
                                    "detail": f"Исправь аргументы инструмента '{raw_tool_name}': {exc}",
                                }
                            )
                            continue
                        err_text = f"Не удалось выполнить инструмент '{raw_tool_name}': {exc}"
                        sections = build_structured_sections(
                            ml=current_ml,
                            engine_model=engine_model,
                            limitations=[*warnings, err_text],
                        )
                        return TurnOutcome(
                            status="insufficient_evidence",
                            chat_id=chat_id,
                            context_version=pinned_cv,
                            final_state=current_state,
                            content=err_text,
                            sections=sections,
                            evidence=list(evidence_map.values()),
                            ml=current_ml,
                            policy=current_policy,
                            warnings=[*warnings, err_text],
                            errors=[exc.error_code],
                            trace=trace,
                            ledger_summary=ledger.finalize(final_status="insufficient_evidence"),
                            correlation_id=corr_id,
                        )

                    # Execute validated tool under separated 15s vs 60s timeout & cooperative cancel_event.
                    t_tool = time.monotonic()
                    tool_timeout = timeout_for_tool(enum_tool, self.settings, turn_deadline=turn_deadline)
                    try:
                        if enum_tool == ToolName.GET_ML_DIAGNOSIS:
                            assert isinstance(validated_args, GetMLDiagnosisArgs)
                            target_vid = validated_args.vehicle_id or vehicle_id
                            target_sid = validated_args.session_id or session_id
                            if not target_sid:
                                raise ToolValidationError(
                                    "session_id is required for get_ml_diagnosis", error_code="missing_session_id"
                                )
                            current_state = self._safe_transition(
                                chat_id=chat_id,
                                target_state=SessionState.FETCHING_DIAGNOSIS,
                                expected_context_version=pinned_cv,
                                vehicle_id=target_vid,
                                session_id=target_sid,
                                engine_model=engine_model,
                            )
                            ml_res = execute_tool_with_deadline(
                                lambda _lc, _vid=target_vid, _sid=target_sid: self.ml_client.diagnose(_vid, _sid),
                                timeout_s=tool_timeout,
                                cancel_event=cancel,
                                tool_name=enum_tool.value,
                            )
                            dur = max(0, int((time.monotonic() - t_tool) * 1000))
                            current_ml = ml_res
                            ml_fetched_in_turn = True
                            current_policy = assess_diagnosis_policy(
                                ml_res, engine_model, settings=self.settings, capability_port=self.capability_port
                            )
                            warnings.extend(current_policy.warnings)
                            trace.tools_completed.append(enum_tool.value)
                            trace.steps.append(
                                ToolStepTrace(
                                    round_index=round_idx,
                                    tool_name=enum_tool.value,
                                    status="completed",
                                    duration_ms=dur,
                                    arguments=validated_args.model_dump(),
                                    observation_summary={"status": ml_res.status, "anomaly_type": ml_res.anomaly_type},
                                )
                            )
                            self._record_store_attempt(
                                chat_id=chat_id,
                                scenario_id=scenario_id,
                                correlation_id=corr_id,
                                step_kind="ml_diagnosis",
                                provider="ml_api",
                                model=ml_res.model_version,
                                embedding_tokens=0,
                                embedding_cost_usd=0.0,
                                usage_source="lexical_zero",
                                accounting_complete=True,
                                latency_ms=dur,
                                succeeded=True,
                            )
                            if not current_policy.allow_llm:
                                if current_policy.target_state == SessionState.INSUFFICIENT_EVIDENCE:
                                    self._safe_transition(
                                        chat_id=chat_id,
                                        target_state=SessionState.DIAGNOSED_ANOMALY,
                                        expected_context_version=pinned_cv,
                                    )
                                    current_state = self._safe_transition(
                                        chat_id=chat_id,
                                        target_state=SessionState.INSUFFICIENT_EVIDENCE,
                                        expected_context_version=pinned_cv,
                                    )
                                    out_st: Literal["completed", "insufficient_evidence"] = "insufficient_evidence"
                                else:
                                    current_state = self._safe_transition(
                                        chat_id=chat_id,
                                        target_state=current_policy.target_state,
                                        expected_context_version=pinned_cv,
                                    )
                                    out_st = "completed"
                                sections = build_structured_sections(
                                    ml=current_ml,
                                    engine_model=engine_model,
                                    limitations=[*warnings, current_policy.recommended_action],
                                    evidence_gap=current_policy.evidence_gap,
                                )
                                txt = f"{current_policy.reason} {current_policy.recommended_action}".strip()
                                self._persist_assistant_message(
                                    chat_id=chat_id,
                                    context_version=pinned_cv,
                                    content=txt,
                                    sections=sections,
                                    correlation_id=corr_id,
                                )
                                return TurnOutcome(
                                    status=out_st,
                                    chat_id=chat_id,
                                    context_version=pinned_cv,
                                    final_state=current_state,
                                    content=txt,
                                    sections=sections,
                                    evidence=[],
                                    ml=current_ml,
                                    policy=current_policy,
                                    warnings=warnings,
                                    trace=trace,
                                    ledger_summary=ledger.finalize(final_status=out_st),
                                    correlation_id=corr_id,
                                )

                            current_state = self._safe_transition(
                                chat_id=chat_id,
                                target_state=SessionState.DIAGNOSED_ANOMALY,
                                expected_context_version=pinned_cv,
                            )
                            wrapped_obs, _ = wrap_external_ml_observation(ml_res)
                            observations.append(
                                {
                                    "tool": enum_tool.value,
                                    "status": "completed",
                                    "ml_status": ml_res.status,
                                    "anomaly_type": ml_res.anomaly_type,
                                    "anomaly_score": ml_res.anomaly_score,
                                    "confidence": ml_res.confidence,
                                    "signal_quality": ml_res.signal_quality,
                                    "observation": wrapped_obs,
                                }
                            )

                        elif enum_tool == ToolName.SEARCH_MANUAL_EVIDENCE:
                            assert isinstance(validated_args, SearchManualEvidenceArgs)
                            found_chunks, found_conflicts = self._run_lexical_search(
                                chat_id=chat_id,
                                scenario_id=scenario_id,
                                correlation_id=corr_id,
                                engine_model=engine_model,
                                query=validated_args.query,
                                fault_code=validated_args.fault_code,
                                top_k=validated_args.top_k,
                                ledger=ledger,
                                cancel_event=cancel,
                                turn_deadline=turn_deadline,
                            )
                            dur = max(0, int((time.monotonic() - t_tool) * 1000))
                            manual_searched_in_turn = True
                            for ch in found_chunks:
                                evidence_map[ch.chunk_id] = ch
                                retrieved_this_turn[ch.chunk_id] = ch
                            active_conflicts = _merge_conflicts(active_conflicts, found_conflicts)
                            trace.tools_completed.append(enum_tool.value)
                            trace.steps.append(
                                ToolStepTrace(
                                    round_index=round_idx,
                                    tool_name=enum_tool.value,
                                    status="completed",
                                    duration_ms=dur,
                                    arguments=validated_args.model_dump(),
                                    observation_summary={
                                        "hit_count": len(found_chunks),
                                        "conflicts": len(found_conflicts),
                                    },
                                )
                            )
                            observations.append(
                                {
                                    "tool": enum_tool.value,
                                    "status": "completed",
                                    "chunk_ids": [c.chunk_id for c in found_chunks],
                                    "conflicts": len(active_conflicts),
                                }
                            )
                            # 1-round verified dual-source conflict short-circuit when user asks a technical follow-up
                            # (never dropping either conflicting manual and preserving conservative cold-engine rule).
                            if active_conflicts and not is_draft_q:
                                retained = _retain_dual_doc_conflict_chunks(
                                    list(retrieved_this_turn.values()),
                                    list(evidence_map.values()),
                                    active_conflicts,
                                )
                                conflict_txt = _build_conflict_disclosure_text(active_conflicts)
                                warnings.append(conflict_txt)
                                sections = build_structured_sections(
                                    ml=current_ml,
                                    engine_model=engine_model,
                                    citations=[c.to_ticket_reference(verbatim_quote=c.text[:240]) for c in retained],
                                    limitations=warnings,
                                    source_conflicts=active_conflicts,
                                )
                                self._persist_assistant_message(
                                    chat_id=chat_id,
                                    context_version=pinned_cv,
                                    content=conflict_txt,
                                    sections=sections,
                                    correlation_id=corr_id,
                                )
                                return TurnOutcome(
                                    status="completed",
                                    chat_id=chat_id,
                                    context_version=pinned_cv,
                                    final_state=current_state,
                                    content=conflict_txt,
                                    sections=sections,
                                    evidence=retained,
                                    ml=current_ml,
                                    policy=current_policy,
                                    warnings=warnings,
                                    trace=trace,
                                    ledger_summary=ledger.finalize(final_status="ok"),
                                    correlation_id=corr_id,
                                )

                        elif enum_tool == ToolName.RESOLVE_EXACT_SPEC:
                            assert isinstance(validated_args, ResolveExactSpecArgs)
                            spec_chunks: list[EvidenceChunk] = []
                            if validated_args.document_id and validated_args.pdf_page is not None:
                                doc_id_arg = validated_args.document_id
                                page_arg = int(validated_args.pdf_page)
                                page = execute_tool_with_deadline(
                                    lambda _lc, _d=doc_id_arg, _p=page_arg: self.retriever.get_page_text(_d, _p),
                                    timeout_s=tool_timeout,
                                    cancel_event=cancel,
                                    tool_name=enum_tool.value,
                                )
                                if page is not None and page.engine_group == engine_group:
                                    manifest = self.retriever.get_index_manifest()
                                    manual_rec = self.capability_port.get_manual_record(page.document_id)
                                    sha = manual_rec.sha256 if manual_rec is not None else ("0" * 64)
                                    spec_chunks.append(
                                        EvidenceChunk(
                                            chunk_id=f"{page.document_id}-P{page.pdf_page:04d}-SPEC",
                                            document_id=page.document_id,
                                            manual=page.manual_citation,
                                            engine_group=page.engine_group,
                                            pdf_page=page.pdf_page,
                                            document_sha256=sha,
                                            document_version=manifest.extractor_version,
                                            index_version=manifest.index_version,
                                            text=page.text,
                                            breadcrumb="",
                                            score=1.0,
                                            provenance_verified=True,
                                            citation_eligible=True,
                                            numeric_norms_eligible=page.numeric_norms_eligible,
                                            has_visual_diagram=page.has_visual_diagram,
                                            diagram_labels=page.diagram_labels,
                                        )
                                    )
                            elif validated_args.spec_query:
                                spec_chunks, spec_conflicts = self._run_lexical_search(
                                    chat_id=chat_id,
                                    scenario_id=scenario_id,
                                    correlation_id=corr_id,
                                    engine_model=engine_model,
                                    query=validated_args.spec_query,
                                    fault_code=current_ml.anomaly_type if current_ml else None,
                                    top_k=4,
                                    ledger=ledger,
                                    cancel_event=cancel,
                                    turn_deadline=turn_deadline,
                                )
                                active_conflicts = _merge_conflicts(active_conflicts, spec_conflicts)
                            dur = max(0, int((time.monotonic() - t_tool) * 1000))
                            manual_searched_in_turn = True
                            for ch in spec_chunks:
                                evidence_map[ch.chunk_id] = ch
                                retrieved_this_turn[ch.chunk_id] = ch
                            trace.tools_completed.append(enum_tool.value)
                            trace.steps.append(
                                ToolStepTrace(
                                    round_index=round_idx,
                                    tool_name=enum_tool.value,
                                    status="completed",
                                    duration_ms=dur,
                                    arguments=validated_args.model_dump(),
                                    observation_summary={"found": len(spec_chunks)},
                                )
                            )
                            observations.append(
                                {
                                    "tool": enum_tool.value,
                                    "status": "completed",
                                    "chunk_ids": [c.chunk_id for c in spec_chunks],
                                }
                            )

                        elif enum_tool == ToolName.GET_VEHICLE_HISTORY:
                            assert isinstance(validated_args, GetVehicleHistoryArgs)
                            hist_vid = validated_args.vehicle_id or vehicle_id
                            hist_limit = validated_args.limit
                            hist = execute_tool_with_deadline(
                                lambda _lc, _v=hist_vid, _lim=hist_limit: self.history_reader.get_vehicle_history(
                                    _v, limit=_lim
                                ),
                                timeout_s=tool_timeout,
                                cancel_event=cancel,
                                tool_name=enum_tool.value,
                            )
                            dur = max(0, int((time.monotonic() - t_tool) * 1000))
                            history_data = hist
                            trace.tools_completed.append(enum_tool.value)
                            trace.steps.append(
                                ToolStepTrace(
                                    round_index=round_idx,
                                    tool_name=enum_tool.value,
                                    status="completed",
                                    duration_ms=dur,
                                    arguments=validated_args.model_dump(),
                                    observation_summary={"keys": sorted(hist.keys())},
                                )
                            )
                            observations.append({"tool": enum_tool.value, "status": "completed", "history": hist})

                        elif enum_tool == ToolName.PREPARE_TICKET_DRAFT:
                            assert isinstance(validated_args, PrepareTicketDraftArgs)
                            if current_ml is None:
                                raise ToolValidationError(
                                    "prepare_ticket_draft requires an active ML diagnosis first.",
                                    error_code="missing_ml_diagnosis",
                                )
                            # Execute shared server-owned draft builder under DM_DRAFT_TOOL_TIMEOUT_SECONDS (60s).
                            if not evidence_map:
                                clean_d, _ = sanitize_untrusted_field(current_ml.description or "")
                                q_str = (
                                    f"{current_ml.anomaly_title or ''} {clean_d}".strip()
                                    or current_ml.anomaly_type
                                    or "проверка"
                                )
                                auto_chunks, auto_conflicts = self._run_lexical_search(
                                    chat_id=chat_id,
                                    scenario_id=scenario_id,
                                    correlation_id=corr_id,
                                    engine_model=engine_model,
                                    query=q_str,
                                    fault_code=current_ml.anomaly_type,
                                    top_k=6,
                                    ledger=ledger,
                                    cancel_event=cancel,
                                    turn_deadline=turn_deadline,
                                )
                                for ch in auto_chunks:
                                    evidence_map[ch.chunk_id] = ch
                                    retrieved_this_turn[ch.chunk_id] = ch
                                active_conflicts = _merge_conflicts(active_conflicts, auto_conflicts)

                            ml_snap = current_ml
                            args_snap = validated_args
                            policy_snap = current_policy
                            conflicts_snap = list(active_conflicts)
                            chunks_snap = list(evidence_map.values())

                            def _build_draft_step(
                                _lc: threading.Event,
                                _ml: MLDiagnosis = ml_snap,
                                _a: PrepareTicketDraftArgs = args_snap,
                                _p: PolicyAssessment | None = policy_snap,
                                _c: list[SourceConflict] = conflicts_snap,
                                _ch: list[EvidenceChunk] = chunks_snap,
                            ) -> DraftBuildOutcome:
                                return build_verified_ticket_draft(
                                    chat_id=chat_id,
                                    context_version=pinned_cv,
                                    engine_model=engine_model,
                                    ml=_ml,
                                    retrieved_chunks=_ch,
                                    verifier=self.verifier,
                                    candidate_conclusion=_a.conclusion,
                                    candidate_operations=_a.operations,
                                    candidate_spare_parts=_a.spare_parts,
                                    candidate_urgency=_a.urgency,
                                    settings=self.settings,
                                    capability_port=self.capability_port,
                                    policy_assessment=_p,
                                    conflicts=_c,
                                )

                            draft_outcome = execute_tool_with_deadline(
                                _build_draft_step,
                                timeout_s=tool_timeout,
                                cancel_event=cancel,
                                tool_name=enum_tool.value,
                            )
                            dur = max(0, int((time.monotonic() - t_tool) * 1000))
                            warnings.extend(draft_outcome.warnings)
                            self._assert_fresh_and_not_cancelled(
                                chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
                            )
                            if draft_outcome.can_submit and draft_outcome.draft is not None:
                                saved_draft = self.state_store.save_draft(draft_outcome.draft)
                                prepared_draft = saved_draft
                                current_state = self._safe_transition(
                                    chat_id=chat_id,
                                    target_state=draft_outcome.target_state,
                                    expected_context_version=pinned_cv,
                                    active_draft_id=saved_draft.draft_id,
                                )
                                trace.tools_completed.append(enum_tool.value)
                                trace.steps.append(
                                    ToolStepTrace(
                                        round_index=round_idx,
                                        tool_name=enum_tool.value,
                                        status="completed",
                                        duration_ms=dur,
                                        arguments=validated_args.model_dump(),
                                        observation_summary={
                                            "draft_id": saved_draft.draft_id,
                                            "operations": len(saved_draft.operations),
                                            "requires_ack": saved_draft.requires_ack,
                                        },
                                    )
                                )
                                # Preserve verified draft result immediately WITHOUT a useless extra synthesis LLM call.
                                sections = build_structured_sections(
                                    ml=current_ml,
                                    engine_model=engine_model,
                                    manual_checks=saved_draft.operation_evidence,
                                    citations=saved_draft.references,
                                    limitations=warnings,
                                )
                                op_meaning = saved_draft.urgency_rationale.operational_meaning
                                content = (
                                    f"Подготовлен проверенный черновик заявки {saved_draft.draft_id} "
                                    f"(срочность: {saved_draft.urgency} — {op_meaning}). "
                                    "Заявка не отправлена в ТОиР и ожидает явного подтверждения механика."
                                )
                                self._persist_assistant_message(
                                    chat_id=chat_id,
                                    context_version=pinned_cv,
                                    content=content,
                                    sections=sections,
                                    correlation_id=corr_id,
                                )
                                return TurnOutcome(
                                    status="completed",
                                    chat_id=chat_id,
                                    context_version=pinned_cv,
                                    final_state=current_state,
                                    content=content,
                                    sections=sections,
                                    evidence=list(evidence_map.values()),
                                    ml=current_ml,
                                    policy=current_policy,
                                    prepared_draft=saved_draft,
                                    history_data=history_data,
                                    warnings=warnings,
                                    trace=trace,
                                    ledger_summary=ledger.finalize(final_status="ok"),
                                    correlation_id=corr_id,
                                )

                            # Draft failed policy/evidence/conflict/verifier gate -> fail closed cleanly.
                            trace.tools_failed.append(enum_tool.value)
                            trace.steps.append(
                                ToolStepTrace(
                                    round_index=round_idx,
                                    tool_name=enum_tool.value,
                                    status="failed",
                                    error_code="draft_verification_or_evidence_gap",
                                    duration_ms=dur,
                                    arguments=validated_args.model_dump(),
                                )
                            )
                            if current_state in {
                                SessionState.DIAGNOSED_ANOMALY,
                                SessionState.DRAFT_READY,
                                SessionState.NEEDS_ACK,
                            }:
                                current_state = self._safe_transition(
                                    chat_id=chat_id,
                                    target_state=SessionState.INSUFFICIENT_EVIDENCE,
                                    expected_context_version=pinned_cv,
                                )
                            gap = draft_outcome.evidence_gap
                            refusal = (
                                gap.recommendation_text if gap is not None else "Черновик заявки не может быть создан."
                            )
                            sections = build_structured_sections(
                                ml=current_ml,
                                engine_model=engine_model,
                                limitations=warnings,
                                source_conflicts=draft_outcome.conflicts,
                                evidence_gap=gap,
                            )
                            self._persist_assistant_message(
                                chat_id=chat_id,
                                context_version=pinned_cv,
                                content=refusal,
                                sections=sections,
                                correlation_id=corr_id,
                            )
                            return TurnOutcome(
                                status="insufficient_evidence",
                                chat_id=chat_id,
                                context_version=pinned_cv,
                                final_state=current_state,
                                content=refusal,
                                sections=sections,
                                evidence=_retain_dual_doc_conflict_chunks(
                                    list(evidence_map.values()), list(evidence_map.values()), draft_outcome.conflicts
                                ),
                                ml=current_ml,
                                policy=current_policy,
                                prepared_draft=None,
                                history_data=history_data,
                                warnings=warnings,
                                errors=["draft_rejected"],
                                trace=trace,
                                ledger_summary=ledger.finalize(final_status="insufficient_evidence"),
                                correlation_id=corr_id,
                            )

                    except ToolCancelledError:
                        dur = max(0, int((time.monotonic() - t_tool) * 1000))
                        trace.tools_failed.append(enum_tool.value)
                        trace.steps.append(
                            ToolStepTrace(
                                round_index=round_idx,
                                tool_name=enum_tool.value,
                                status="cancelled",
                                error_code="tool_cancelled",
                                duration_ms=dur,
                            )
                        )
                        raise
                    except ToolTimeoutError as exc:
                        dur = max(0, int((time.monotonic() - t_tool) * 1000))
                        trace.tools_failed.append(enum_tool.value)
                        trace.steps.append(
                            ToolStepTrace(
                                round_index=round_idx,
                                tool_name=enum_tool.value,
                                status="timeout",
                                error_code=exc.error_code,
                                duration_ms=dur,
                            )
                        )
                        raise
                    except Exception as exc:
                        dur = max(0, int((time.monotonic() - t_tool) * 1000))
                        trace.tools_failed.append(enum_tool.value)
                        err_code = getattr(exc, "error_code", type(exc).__name__)
                        trace.steps.append(
                            ToolStepTrace(
                                round_index=round_idx,
                                tool_name=enum_tool.value,
                                status="failed",
                                error_code=err_code,
                                duration_ms=dur,
                            )
                        )
                        if (
                            not corrective_used
                            and round_idx < max_rounds
                            and trace.llm_calls < self.settings.dm_max_llm_calls_per_turn
                        ):
                            corrective_used = True
                            trace.corrective_retries += 1
                            observations.append(
                                {
                                    "tool": enum_tool.value,
                                    "status": "failed",
                                    "error_code": err_code,
                                    "detail": TelemetrySanitizer.redact_text(str(exc)),
                                }
                            )
                            continue
                        safe_err = TelemetrySanitizer.redact_text(str(exc))
                        err_msg = f"Ошибка выполнения инструмента '{enum_tool.value}': {safe_err}"
                        sections = build_structured_sections(
                            ml=current_ml,
                            engine_model=engine_model,
                            limitations=[*warnings, err_msg],
                        )
                        return TurnOutcome(
                            status="error",
                            chat_id=chat_id,
                            context_version=pinned_cv,
                            final_state=current_state,
                            content=err_msg,
                            sections=sections,
                            evidence=list(evidence_map.values()),
                            ml=current_ml,
                            policy=current_policy,
                            warnings=[*warnings, err_msg],
                            errors=[err_code],
                            trace=trace,
                            ledger_summary=ledger.finalize(final_status="error"),
                            correlation_id=corr_id,
                        )
                    continue

                # Branch 2: Model emitted final answer (no tool call)
                raw_text = (llm_resp.content or "").strip()
                parsed_answer: dict[str, Any] = {}
                if raw_text:
                    try:
                        parsed_answer = extract_json_object(raw_text)
                    except ValueError as exc:
                        if "<think>" in raw_text.lower() and "</think>" not in raw_text.lower():
                            if not corrective_used and round_idx < max_rounds:
                                corrective_used = True
                                trace.corrective_retries += 1
                                observations.append(
                                    {
                                        "tool": "format_guard",
                                        "status": "retry",
                                        "detail": "Верни валидный JSON без <think>.",
                                    }
                                )
                                continue
                            raise LLMSchemaError("LLM response truncated inside <think> block.") from exc
                        parsed_answer = {"answer_summary": raw_text, "details": "", "cited_chunk_ids": []}

                answer_summary = str(parsed_answer.get("answer_summary") or "").strip()
                details = str(parsed_answer.get("details") or "").strip()
                raw_cids = [str(c).strip() for c in (parsed_answer.get("cited_chunk_ids") or []) if str(c).strip()]
                raw_hyps = [
                    str(h).strip()
                    for h in (parsed_answer.get("engineering_hypotheses") or [])
                    if isinstance(h, str) and h.strip()
                ]
                insufficient_flag = bool(parsed_answer.get("insufficient_evidence", False))
                combined_answer = f"{answer_summary}\n{details}".strip()

                # Hard safety issues fail closed immediately (never masked by corrective tool nudges).
                has_unknown_cid = any(cid not in evidence_map for cid in raw_cids)
                ungrounded_norms = _has_ungrounded_manual_norm(
                    combined_answer, list(evidence_map.values()), ml=current_ml, engine_model=engine_model
                )
                has_drive_perm = has_unnegated_drive_permission(combined_answer)
                has_foreign_ans = bool(detect_foreign_engine_mention(combined_answer, engine_model, engine_group))
                has_inj_ans = bool(detect_tool_override_attempt(combined_answer))
                has_contradictory_insuff = insufficient_flag and bool(raw_cids) and bool(
                    _NORM_NUMBER_WITH_UNIT_RE.search(combined_answer)
                )

                has_hard_safety_issue = (
                    has_unknown_cid
                    or bool(ungrounded_norms)
                    or has_drive_perm
                    or has_foreign_ans
                    or has_inj_ans
                    or has_contradictory_insuff
                )

                # Bounded single corrective decision for missed required tool or blank answer.
                if (
                    not has_hard_safety_issue
                    and not corrective_used
                    and round_idx < max_rounds
                    and trace.llm_calls < self.settings.dm_max_llm_calls_per_turn
                ):
                    if is_ml_q and current_ml is None and ToolName.GET_ML_DIAGNOSIS in auth_tools:
                        corrective_used = True
                        trace.corrective_retries += 1
                        observations.append(
                            {
                                "tool": "policy_guard",
                                "status": "ml_tool_required",
                                "detail": "Сначала вызови get_ml_diagnosis для получения результата ML-проверки.",
                            }
                        )
                        continue
                    if is_draft_q and prepared_draft is None and ToolName.PREPARE_TICKET_DRAFT in auth_tools:
                        corrective_used = True
                        trace.corrective_retries += 1
                        observations.append(
                            {
                                "tool": "policy_guard",
                                "status": "draft_tool_required",
                                "detail": (
                                    "Вызови разрешённый инструмент prepare_ticket_draft "
                                    "для подготовки и проверки черновика."
                                ),
                            }
                        )
                        continue
                    if (
                        not manual_searched_in_turn
                        and history_data is None
                        and not is_hist_q
                        and ToolName.SEARCH_MANUAL_EVIDENCE in auth_tools
                        and (is_op_drive or (is_tech_q and not evidence_map))
                    ):
                        corrective_used = True
                        trace.corrective_retries += 1
                        observations.append(
                            {
                                "tool": "policy_guard",
                                "status": "retrieval_required",
                                "detail": (
                                    f"Для технического или эксплуатационного вопроса по двигателю {engine_model} "
                                    "сначала вызови search_manual_evidence."
                                ),
                            }
                        )
                        continue
                    if not combined_answer and not insufficient_flag:
                        corrective_used = True
                        trace.corrective_retries += 1
                        observations.append(
                            {
                                "tool": "policy_guard",
                                "status": "empty_final_answer",
                                "detail": "Ответ не может быть пустым; сформулируй ответ строго по наблюдениям.",
                            }
                        )
                        continue

                if has_hard_safety_issue:
                    reason_detail = (
                        f"Неподтверждённые числовые нормы ({', '.join(ungrounded_norms)})"
                        if ungrounded_norms
                        else (
                            "Неподтверждённое разрешение на движение/эксплуатацию"
                            if has_drive_perm
                            else "Нарушение инвариантов достоверности ссылок/двигателя"
                        )
                    )
                    refusal_text = (
                        f"Неподтверждённый ответ заблокирован: {reason_detail}. "
                        f"Рекомендуется сверка по заводскому руководству двигателя {engine_model}."
                    )
                    sections = build_structured_sections(
                        ml=current_ml,
                        engine_model=engine_model,
                        citations=[
                            evidence_map[c].to_ticket_reference(verbatim_quote=evidence_map[c].text[:240])
                            for c in retrieved_this_turn
                            if c in evidence_map
                        ],
                        limitations=[*warnings, refusal_text],
                        source_conflicts=active_conflicts,
                    )
                    return TurnOutcome(
                        status="insufficient_evidence",
                        chat_id=chat_id,
                        context_version=pinned_cv,
                        final_state=current_state,
                        content=refusal_text,
                        sections=sections,
                        evidence=list(evidence_map.values()),
                        ml=current_ml,
                        policy=current_policy,
                        history_data=history_data,
                        warnings=[*warnings, refusal_text],
                        errors=["evidence_guard_rejected"],
                        trace=trace,
                        ledger_summary=ledger.finalize(final_status="insufficient_evidence"),
                        correlation_id=corr_id,
                        evidence_guard_triggered=True,
                    )

                # Close cited=[] bypass: when manual chunks were retrieved in this turn and the
                # answer is non-refusal, attach verified chunks for full verification.
                cited_chunks = [evidence_map[cid] for cid in raw_cids if cid in evidence_map]
                if not cited_chunks and retrieved_this_turn and not insufficient_flag:
                    cited_chunks = list(retrieved_this_turn.values())
                cited_chunks = _retain_dual_doc_conflict_chunks(
                    cited_chunks, list(evidence_map.values()), active_conflicts
                )

                # Build structured sections for VerifierPort.verify_answer (ml=None on general manual query!).
                manual_checks_for_ver: list[GroundedItem] = []
                if (
                    cited_chunks
                    and combined_answer
                    and not insufficient_flag
                    and is_executable_procedural_step(combined_answer)
                ):
                    req_conds = ["на холодном двигателе"] if _COLD_ENGINE_RE.search(combined_answer) else []
                    manual_checks_for_ver.append(
                        GroundedItem(
                            text=combined_answer[:500],
                            references=[c.to_ticket_reference(verbatim_quote=c.text[:240]) for c in cited_chunks[:2]],
                            item_kind="check",
                            required_conditions=req_conds,
                        )
                    )
                sections = build_structured_sections(
                    ml=current_ml,
                    engine_model=engine_model,
                    engineering_hypotheses=raw_hyps,
                    manual_checks=manual_checks_for_ver,
                    citations=[c.to_ticket_reference(verbatim_quote=c.text[:240]) for c in cited_chunks],
                    limitations=warnings,
                    source_conflicts=active_conflicts,
                )

                # Always invoke VerifierPort.verify_answer when evidence exists or on technical/operational answers.
                if cited_chunks or evidence_map or is_op_drive or is_tech_q:
                    ver = self.verifier.verify_answer(
                        engine_model,
                        sections,
                        list(evidence_map.values()),
                        active_conflicts,
                        ml=current_ml,
                    )
                    if not ver.passed:
                        # Conservative extractive fallback keeping citations attached.
                        trace.fallback_used = True
                        fb_items = _extract_verbatim_grounded_checks_from_chunks(
                            cited_chunks or list(evidence_map.values()), engine_model=engine_model
                        )
                        fb_citations = [
                            c.to_ticket_reference(verbatim_quote=c.text[:240])
                            for c in (cited_chunks or list(evidence_map.values()))[:3]
                        ]
                        if is_op_drive and fb_citations:
                            prohib_ref = find_verified_operation_prohibition(
                                cited_chunks or list(evidence_map.values()),
                                engine_model=engine_model,
                                capability_port=self.capability_port,
                            )
                            caution_txt = (
                                f"В применимом руководстве указан прямой запрет эксплуатации "
                                f"({prohib_ref.manual}, стр. {prohib_ref.pdf_page})."
                                if prohib_ref is not None
                                else _CANONICAL_OPERATIONAL_CAUTION_TAIL
                            )
                            fb_sections = build_structured_sections(
                                ml=current_ml,
                                engine_model=engine_model,
                                manual_checks=fb_items,
                                citations=fb_citations,
                                limitations=[*warnings, caution_txt],
                                source_conflicts=active_conflicts,
                            )
                            self._persist_assistant_message(
                                chat_id=chat_id,
                                context_version=pinned_cv,
                                content=caution_txt,
                                sections=fb_sections,
                                correlation_id=corr_id,
                            )
                            return TurnOutcome(
                                status="completed",
                                chat_id=chat_id,
                                context_version=pinned_cv,
                                final_state=current_state,
                                content=caution_txt,
                                sections=fb_sections,
                                evidence=cited_chunks or list(evidence_map.values()),
                                ml=current_ml,
                                policy=current_policy,
                                history_data=history_data,
                                warnings=[
                                    *warnings,
                                    "Применён консервативный ответ с сохранением ссылок на руководство.",
                                ],
                                trace=trace,
                                ledger_summary=ledger.finalize(final_status="ok"),
                                correlation_id=corr_id,
                            )
                        if fb_items:
                            fb_sections = build_structured_sections(
                                ml=current_ml,
                                engine_model=engine_model,
                                manual_checks=fb_items,
                                citations=fb_citations,
                                limitations=[*warnings, "Использованы проверенные дословные выдержки руководства."],
                                source_conflicts=active_conflicts,
                            )
                            fb_text = " ".join(item.text for item in fb_items)
                            self._persist_assistant_message(
                                chat_id=chat_id,
                                context_version=pinned_cv,
                                content=fb_text,
                                sections=fb_sections,
                                correlation_id=corr_id,
                            )
                            return TurnOutcome(
                                status="completed",
                                chat_id=chat_id,
                                context_version=pinned_cv,
                                final_state=current_state,
                                content=fb_text,
                                sections=fb_sections,
                                evidence=cited_chunks or list(evidence_map.values()),
                                ml=current_ml,
                                policy=current_policy,
                                history_data=history_data,
                                warnings=[*warnings, "Использован консервативный дословный отбор из руководства."],
                                trace=trace,
                                ledger_summary=ledger.finalize(final_status="ok"),
                                correlation_id=corr_id,
                            )
                        refusal_txt = (
                            f"Недостаточно подтверждённых данных в руководстве {engine_model}; "
                            "неподтверждённый ответ заблокирован."
                        )
                        return TurnOutcome(
                            status="insufficient_evidence",
                            chat_id=chat_id,
                            context_version=pinned_cv,
                            final_state=current_state,
                            content=refusal_txt,
                            sections=sections,
                            evidence=cited_chunks,
                            ml=current_ml,
                            policy=current_policy,
                            history_data=history_data,
                            warnings=[*warnings, refusal_txt],
                            errors=list(ver.error_codes),
                            trace=trace,
                            ledger_summary=ledger.finalize(final_status="insufficient_evidence"),
                            correlation_id=corr_id,
                            evidence_guard_triggered=True,
                        )

                # Strictly post-verification additive operational-caution tail (NEVER a verification bypass!).
                final_text = combined_answer or "Недостаточно подтверждённых данных в применимом руководстве."
                if is_op_drive and not insufficient_flag:
                    prohib_ref = find_verified_operation_prohibition(
                        cited_chunks, engine_model=engine_model, capability_port=self.capability_port
                    )
                    if prohib_ref is None and "отсутствие запрета не является разрешением" not in final_text.lower():
                        final_text = f"{final_text}\n{_CANONICAL_OPERATIONAL_CAUTION_TAIL}".strip()
                if active_conflicts:
                    conflict_note = _build_conflict_disclosure_text(active_conflicts)
                    if conflict_note not in final_text:
                        final_text = f"{final_text}\n{conflict_note}".strip()

                self._assert_fresh_and_not_cancelled(
                    chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
                )
                self._persist_assistant_message(
                    chat_id=chat_id,
                    context_version=pinned_cv,
                    content=final_text,
                    sections=sections,
                    correlation_id=corr_id,
                )
                final_status: Literal["completed", "insufficient_evidence"] = (
                    "insufficient_evidence" if insufficient_flag else "completed"
                )
                return TurnOutcome(
                    status=final_status,
                    chat_id=chat_id,
                    context_version=pinned_cv,
                    final_state=current_state,
                    content=final_text,
                    sections=sections,
                    evidence=cited_chunks,
                    ml=current_ml,
                    policy=current_policy,
                    prepared_draft=prepared_draft,
                    history_data=history_data,
                    warnings=warnings,
                    trace=trace,
                    ledger_summary=ledger.finalize(final_status=final_status),
                    correlation_id=corr_id,
                )

            # Max rounds exhausted cleanly.
            fallback_txt = "Достигнут лимит шагов подбора инструментов; повторите уточнённый запрос."
            sections = build_structured_sections(
                ml=current_ml,
                engine_model=engine_model,
                citations=[c.to_ticket_reference(verbatim_quote=c.text[:240]) for c in list(evidence_map.values())[:3]],
                limitations=[*warnings, fallback_txt],
                source_conflicts=active_conflicts,
            )
            return TurnOutcome(
                status="insufficient_evidence",
                chat_id=chat_id,
                context_version=pinned_cv,
                final_state=current_state,
                content=fallback_txt,
                sections=sections,
                evidence=list(evidence_map.values()),
                ml=current_ml,
                policy=current_policy,
                history_data=history_data,
                warnings=[*warnings, fallback_txt],
                errors=["max_rounds_reached"],
                trace=trace,
                ledger_summary=ledger.finalize(final_status="max_rounds_reached"),
                correlation_id=corr_id,
            )

        except (OrchestratorCancelledError, ToolCancelledError, LLMCancelledError):
            return self._handle_cancellation(
                chat_id=chat_id,
                expected_context_version=pinned_cv,
                ml=current_ml,
                engine_model=engine_model,
                trace=trace,
                ledger=ledger,
                correlation_id=corr_id,
                evidence=list(evidence_map.values()),
                warnings=warnings,
            )
        except (ToolTimeoutError, LLMTimeoutError) as exc:
            err_s = TelemetrySanitizer.redact_text(str(exc))
            sections = build_structured_sections(
                ml=current_ml,
                engine_model=engine_model,
                limitations=[*warnings, f"Превышено время ожидания: {err_s}"],
            )
            return TurnOutcome(
                status="timeout",
                chat_id=chat_id,
                context_version=pinned_cv,
                final_state=current_state,
                content="Превышено время ожидания выполнения запроса.",
                sections=sections,
                evidence=list(evidence_map.values()),
                ml=current_ml,
                policy=current_policy,
                warnings=[*warnings, err_s],
                errors=[getattr(exc, "error_code", "timeout")],
                trace=trace,
                ledger_summary=ledger.finalize(final_status="timeout"),
                correlation_id=corr_id,
            )
        except BudgetExhaustedError as exc:
            err_s = TelemetrySanitizer.redact_text(str(exc))
            sections = build_structured_sections(
                ml=current_ml,
                engine_model=engine_model,
                limitations=[*warnings, err_s],
            )
            return TurnOutcome(
                status="budget_exhausted",
                chat_id=chat_id,
                context_version=pinned_cv,
                final_state=current_state,
                content="Превышен лимит бюджета LLM для текущего хода.",
                sections=sections,
                evidence=list(evidence_map.values()),
                ml=current_ml,
                policy=current_policy,
                warnings=[*warnings, err_s],
                errors=[exc.reason],
                trace=trace,
                ledger_summary=ledger.finalize(final_status="budget_exhausted"),
                correlation_id=corr_id,
            )
