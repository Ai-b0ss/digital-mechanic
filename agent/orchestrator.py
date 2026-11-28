"""Shared pure server-owned ticket draft builder, tool-selection loop, and diagnostic orchestrator."""

from __future__ import annotations

import re
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, cast

from agent.llm_provider import (
    BudgetExhaustedError,
    EgressBlockedError,
    EgressSafeLLMProvider,
    LLMCancelledError,
    LLMError,
    LLMSchemaError,
    LLMTimeoutError,
    LLMUnavailableError,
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
    CHAT_ALLOWED_STATES,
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
    OFFICIAL_FAULT_TYPES,
    AttemptRecord,
    AttemptStepKind,
    ChatMessage,
    EvidenceChunk,
    GroundedItem,
    IndexedPage,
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
    is_transition_allowed,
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
from economics.estimation import (
    EstimateCalibrator,
    distribute_char_budgets,
    estimate_request_tokens,
    pack_messages_to_window,
    select_query_focused_window,
)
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

_OFFICIAL_FAULT_CODES: frozenset[str] = frozenset(ft.code for ft in OFFICIAL_FAULT_TYPES)
_DRAFT_CREATION_ALLOWED_STATES: frozenset[SessionState] = frozenset(
    {
        SessionState.DIAGNOSED_ANOMALY,
        SessionState.DRAFT_READY,
        SessionState.NEEDS_ACK,
        SessionState.SUBMIT_FAILED,
    }
)

_INLINE_CITATION_LEAK_RE = re.compile(
    r"(?:\.pdf\b|\bстр\.?\s*\d+|\bстраниц\w*\s+\d+|"
    r"\bG[1-4]-[A-Z0-9]+-[A-Z]+(?:-[A-Z0-9]+)*\b|"
    r"\bchunk[-_][a-z0-9_-]+\b)",
    re.IGNORECASE,
)

# Restrict executable steps to imperative and infinitive mechanic actions (excluding deverbal nouns and passives).
_EXECUTABLE_ACTION_VERB_RE = re.compile(
    r"\b(?:"
    r"провер(?:ить|ять|ьте|яйте)|"
    r"проконтролир(?:овать|уйте)|контролир(?:овать|уйте)|"
    r"осмотр(?:еть|ите)|осматрива(?:ть|йте)|"
    r"измер(?:ить|ять|ьте|яйте)|замер(?:ить|ять|ьте|яйте)|"
    r"убед(?:иться|итесь)|прослуш(?:ать|ивать|айте)|наблюда(?:ть|йте)|"
    r"выполн(?:ить|ять|ите|яйте)|провести|проводить|проведите|проводите|"
    r"произвести|производить|произведите|производите|осуществ(?:ить|лять|ите|ляйте)|"
    r"отрегулир(?:овать|уйте)|подрегулир(?:овать|уйте)|регулир(?:овать|уйте)|"
    r"выстав(?:ить|ьте)|настро(?:ить|йте)|"
    r"затян(?:уть|ите)|затягива(?:ть|йте)|подтян(?:уть|ите)|дотян(?:уть|ите)|"
    r"заверн(?:уть|ите)|отверн(?:уть|ите)|выверн(?:уть|ите)|вверн(?:уть|ите)|ослаб(?:ить|ьте)|"
    r"доверн(?:уть|ите)|поверн(?:уть|ите)|проверн(?:уть|ите)|проворачива(?:ть|йте)|"
    r"пуст(?:ить|ите)|запуст(?:ить|ите)|останов(?:ить|ите)|выключ(?:ить|ите)|"
    r"установ(?:ить|ите)|устанавлива(?:ть|йте)|закреп(?:ить|ите)|застопор(?:ить|ите)|"
    r"подсоедин(?:ить|ите)|отсоедин(?:ить|ите)|"
    r"снять|снимите|снима(?:ть|йте)|демонтир(?:овать|уйте)|разобр(?:ать|айте)|вынуть|выньте|"
    r"замен(?:ить|ять|ите|яйте)|помен(?:ять|яйте)|"
    r"очист(?:ить|ите)|очища(?:ть|йте)|промы(?:ть|вать|йте)|проду(?:ть|вать|йте)|"
    r"доли(?:ть|вать|йте)|слить|слейте|слива(?:ть|йте)|смаз(?:ать|ывать|айте)|"
    r"устран(?:ить|ите)|повтор(?:ить|ите)|направ(?:ить|ьте)|"
    r"оцен(?:ить|ивать|ите)|подготов(?:ить|ьте)|принять|примите|решить|решите"
    r")\b",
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

_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+)*\s+[А-ЯЁA-Z][^.!?;:]{2,120}$")
_PHANTOM_SUBMISSION_CLAIM_RE = re.compile(
    r"(?:(?<!\bне\s)\bзаявк\w*(?:\s+№?\s*[A-Za-z0-9_-]+)?\s+(?:уже\s+|успешно\s+|автоматически\s+)?"
    r"(?:отправлен\w*|передан\w*|зарегистрирован\w*|создан\w*\s+в\s+тоир|подтвержден\w*\s+и\s+отправлен\w*)|"
    r"(?<!\bне\s)\b(?:присвоен\s+номер\s+заявк\w*|заявк\w*\s*№\s*TKT-\d+))",
    re.IGNORECASE,
)
_NEGATED_SUBMISSION_CLAUSE_RE = re.compile(
    r"\b(?:не\s+(?:отправлен\w*|передан\w*|зарегистрирован\w*|создан\w*|формируется)|"
    r"отправка\s+в\s+тоир\s+недоступна|ожидает\s+(?:явного\s+)?подтвержден\w*)\b",
    re.IGNORECASE,
)
_CONFIRMED_DEFECT_CLAIM_RE = re.compile(
    r"(?<!\bне\s)\b(?:дефект\s+(?:точно\s+|окончательно\s+|полностью\s+)?подтвержд[её]н|"
    r"неисправност\w*\s+(?:точно\s+|окончательно\s+|полностью\s+)?подтвержден\w*|"
    r"поломк\w*\s+(?:точно\s+|окончательно\s+)?подтвержден\w*|"
    r"двигател\w*\s+точно\s+неисправен)\b",
    re.IGNORECASE,
)
_PAGE_REF_RE = re.compile(r"\b(?:стр\.?|страниц\w*)\s*[:№]?\s*(\d{1,4})\b", re.IGNORECASE)
_VISUAL_SEQUENCE_RE = re.compile(r"\b\d+(?:\s*[-–]\s*\d+){3,}\b")
_SPARE_PART_STOPWORDS: frozenset[str] = frozenset(
    {
        "или", "для", "при", "под", "над", "без", "через", "после", "перед", "между",
        "если", "чтобы", "также", "только", "более", "менее", "выше", "ниже", "ранее",
        "двигатель", "двигателя", "двигателе", "двигателю", "холодном", "горячем",
        "необходимости", "проверка", "регулировка", "затяжка", "осмотр", "замена",
        "впускные", "выпускные", "температура", "давление", "момент", "зазор", "зазоры",
    }
)
_NUMERIC_ONLY_PART_RE = re.compile(
    r"^[\d\s.,/±°%+\-–—]+(?:мм|см|н\s*[·•*.]?\s*м|кгс(?:\s*/\s*см\s*[2²]?)?|"
    r"кпа|мпа|бар|град\w*|мин|час|сек|об/мин)?$",
    re.IGNORECASE,
)
_SKU_PART_RE = re.compile(r"\b\d{3,}[.\-]\d{4,}(?:[.\-][A-Za-zА-Яа-яЁё0-9]+)?\b")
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
_MANUAL_SPEC_KEYWORD_RE = re.compile(
    r"(?:зазор|момент|затяж|давлен|температур|клапан|форсунк|тнвд|грм|гбц|цеп|ремен|масл|охлажд|"
    r"турбин|наддув|сцеплен|свеч|зажиган|компресси|регулир|ремонт|дефектовк|допуск|норм|порядк|"
    r"холодн|горяч|egr|егр|срог|стр\.?\s*\d|руководств|мануал)",
    re.IGNORECASE,
)
_EXPLICIT_HISTORY_QUERY_RE = re.compile(
    r"(?:истори\w*\s+(?:проверо?к\w*|обслуживан|тс|машин|этого|этой|диагностик)|"
    r"прошл\w*\s+(?:проверо?к\w*|заяво?к\w*|диагностик|запис)|"
    r"предыдущ\w*\s+(?:проверо?к\w*|заяво?к\w*|диагностик|запис|результат)|"
    r"ранее\s+(?:провер\w*|выявл\w*|отправл\w*|подавал\w*|оформл\w*|были\s+ли\s+заяво?к)|"
    r"были\s+ли\s+(?:ранее\s+|раньше\s+)?(?:заяво?к\w*|проверо?к\w*|отклонен|аномал)|"
    r"сравни\w*\s+(?:с\s+)?(?:прошл|предыдущ|динамик|истор|последн\w*\s+проверо?к|текущ\w*\s+проверо?к)|"
    r"как\s+(?:изменил\w*|менял\w*|меняет\w*)\s+(?:состоян|оценк|anomaly|показател|динамик)|"
    r"динамик\w*\s+(?:anomaly|проверо?к\w*|оценк|отклонен|состоян)|"
    r"повторн\w*\s+(?:проблем|неисправност|аномал|заяво?к))",
    re.IGNORECASE,
)
_FAILURE_DATE_PREDICTION_RE = re.compile(
    r"(?:отказ(?:а|ет)?\s+(?:произойд[её]т|случится|наступит)\s+(?:через|до|к|в\s+течение)|"
    r"прогноз\w*\s+(?:дат\w*|срок\w*)\s+(?:отказ|поломк|выхода\s+из\s+строя)|"
    r"сломается\s+через\s+\d+|выход\s+из\s+строя\s+через\s+\d+|"
    r"остаточный\s+ресурс\s*[:\-]?\s*\d+)",
    re.IGNORECASE,
)
# Only an unambiguous, generic request for checks in the current diagnostic
# context may reuse prior evidence. A keyword such as "source" or "manual"
# alone must never turn an unrelated or differently scoped question into F02.
_FOLLOWUP_ANOMALY_CONTEXT_RE = re.compile(
    r"\s*(?:что\s+(?:конкретно\s+)?(?:(?:нужно|необходимо|следует|надо)\s+)?проверить"
    r"|какие\s+(?:конкретно\s+)?проверки(?:\s+(?:нужны|необходимы|следует\s+выполнить|выполнить))?"
    r"|(?:перечисли|покажи|укажи)(?:те)?\s+(?:конкретные\s+)?проверки)"
    r"(?:\s+(?:по\s+(?:руководству|мануалу)"
    r"|(?:для|по|при)\s+(?:этой|данной|текущей|выявленной|обнаруженной)\s+(?:аномалии|неисправности)"
    r"|(?:для|по|при)\s+(?:этого|этому|этом|данного|данному|данном)\s+дефект(?:а|у|е)))*"
    r"\s*[?!.]*(?:\s*(?:укажи|приведи|дай|покажи)(?:те)?\s+"
    r"(?:источники?|ссылки?|страниц[уы](?:\s+руководства)?)[?!.]*)?\s*",
    re.IGNORECASE,
)
_MALFORMED_STRUCTURED_PREFIX_RE = re.compile(r"^\s*(?:\{|\[|```|<tool_call\b|<function\b)", re.IGNORECASE)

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
    if _NUMBERED_HEADING_RE.match(s):
        return False
    if has_unnegated_drive_permission(s):
        return False
    if detect_tool_override_attempt(s):
        return False
    if _NON_ACTION_NARRATIVE_RE.search(s):
        return False
    if _PASSIVE_OR_CAUSE_START_RE.match(s) and not _EXECUTABLE_ACTION_VERB_RE.search(s):
        return False
    return bool(_EXECUTABLE_ACTION_VERB_RE.search(s))


def _norm_ws_fold(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower().replace("ё", "е"))


def _quote_in_chunk(verbatim_quote: str, chunk_text: str) -> bool:
    """Verify that a non-trivial verbatim quote appears in the referenced chunk text."""
    norm_quote = _norm_ws_fold(verbatim_quote)
    norm_chunk = _norm_ws_fold(chunk_text)
    if not norm_quote or not norm_chunk:
        return False
    min_len = min(8, len(norm_chunk))
    if len(norm_quote) < min_len:
        return False
    if norm_quote in norm_chunk:
        return True
    san_chunk, _ = sanitize_untrusted_excerpt(chunk_text)
    return norm_quote in _norm_ws_fold(san_chunk)


def _select_supporting_quote(chunk: EvidenceChunk, claim_text: str = "", max_len: int = 240) -> str:
    """Select the sanitized verbatim clause from chunk.text that best supports claim_text."""
    san, _ = sanitize_untrusted_excerpt(chunk.text)
    raw_candidates = [
        re.sub(r"\s+", " ", seg).strip()
        for seg in re.split(r"(?<=[.!?])\s+|\n+", san)
        if seg.strip() and "[ДИРЕКТИВА ОТФИЛЬТРОВАНА" not in seg
    ]
    valid_candidates = [seg for seg in raw_candidates if _quote_in_chunk(seg[:max_len].strip(), chunk.text)]
    if not valid_candidates:
        fallback = re.sub(r"\s+", " ", (san or chunk.text)).strip()
        if "[ДИРЕКТИВА ОТФИЛЬТРОВАНА" in fallback or not _quote_in_chunk(fallback[:max_len].strip(), chunk.text):
            fallback = re.sub(r"\s+", " ", chunk.text).strip()
        return fallback[:max_len].strip()

    if not claim_text.strip():
        return valid_candidates[0][:max_len].strip()

    claim_fold = _norm_ws_fold(claim_text)
    claim_stems = {w[:5] for w in re.findall(r"[a-zа-я0-9]{4,}", claim_fold)}
    claim_nums = _extract_numbers_from_chunk_text(claim_text)

    def _score_clause(idx_seg: tuple[int, str]) -> tuple[int, int, int]:
        idx, seg = idx_seg
        seg_fold = _norm_ws_fold(seg)
        seg_nums = _extract_numbers_from_chunk_text(seg)
        num_overlap = len(claim_nums & seg_nums) if claim_nums else 0
        stem_overlap = sum(1 for st in claim_stems if st in seg_fold)
        return (num_overlap, stem_overlap, -idx)

    best = max(enumerate(valid_candidates), key=_score_clause)[1]
    return best[:max_len].strip()


_INNERMOST_THINK_BLOCK_RE = re.compile(
    r"<think(?:\s+[^>]*)?>(?:(?!</?think\b).)*?</think\s*>",
    flags=re.DOTALL | re.IGNORECASE,
)
_OPEN_THINK_TAG_RE = re.compile(r"<think(?:\s+[^>]*)?(?:>|$)", flags=re.IGNORECASE)


def _has_unclosed_think_tag(text: str) -> bool:
    """Return True if any <think> tag remains unclosed after iteratively stripping closed blocks."""
    if not text:
        return False
    cleaned = text
    while True:
        stripped = _INNERMOST_THINK_BLOCK_RE.sub("", cleaned)
        if stripped == cleaned:
            break
        cleaned = stripped
    return bool(_OPEN_THINK_TAG_RE.search(cleaned))


_PAST_TICKET_CONTEXT_RE = re.compile(
    r"\b(?:ранее|раньше|прошл\w*|предыдущ\w*|истори\w*|сесси[ияю]\s+[A-Za-z0-9_-]+)\b",
    re.IGNORECASE,
)
_CURRENT_SUBMIT_CLAIM_RE = re.compile(
    r"\b(?:текущ\w*\s+заявк\w*|новая\s+заявк\w*|только\s+что\s+отправлен\w*|уже\s+отправлен\w*\s+в\s+тоир)\b",
    re.IGNORECASE,
)


def _extract_verified_history_ticket_ids(history_data: Mapping[str, Any] | None) -> set[str]:
    if not isinstance(history_data, Mapping):
        return set()
    ids: set[str] = set()
    raw_tickets = history_data.get("submitted_tickets")
    if isinstance(raw_tickets, Sequence) and not isinstance(raw_tickets, (str, bytes)):
        for item in raw_tickets:
            if isinstance(item, Mapping):
                tid = item.get("external_ticket_id") or item.get("ticket_id")
                if isinstance(tid, str) and tid.strip():
                    ids.add(tid.strip().upper())
    return ids


def _has_phantom_submission_claim(
    text: str,
    *,
    session_state: SessionState | None = None,
    history_data: Mapping[str, Any] | None = None,
) -> bool:
    if not text or session_state == SessionState.SUBMITTED:
        return False
    history_blob = str(history_data) if history_data else ""
    verified_tkt_ids = _extract_verified_history_ticket_ids(history_data)
    for clause in re.split(r"(?<=[.!?])\s+|\n+|;", text):
        c = clause.strip()
        if not c or _NEGATED_SUBMISSION_CLAUSE_RE.search(c):
            continue
        match = _PHANTOM_SUBMISSION_CLAIM_RE.search(c)
        if not match:
            continue
        tkt_matches = [m.group(0).upper() for m in re.finditer(r"TKT-\d+", c, re.IGNORECASE)]
        if tkt_matches and all(
            (tid in verified_tkt_ids or tid in history_blob.upper()) for tid in tkt_matches
        ):
            if not _CURRENT_SUBMIT_CLAIM_RE.search(c) and (
                _PAST_TICKET_CONTEXT_RE.search(c) or "уже отправлен" not in c.lower()
            ):
                continue
        return True
    return False


def _has_unverified_page_reference(text: str, chunks: Sequence[EvidenceChunk]) -> bool:
    if not text:
        return False
    allowed_pages = {ch.pdf_page for ch in chunks}
    for match in _PAGE_REF_RE.finditer(text):
        page_num = int(match.group(1))
        if page_num not in allowed_pages:
            return True
    return False


def _has_unverified_visual_sequence(text: str, chunks: Sequence[EvidenceChunk]) -> bool:
    if not text:
        return False
    stripped = _strip_identifiers_longest_first(text, chunks)
    corpus = "\n".join(re.sub(r"\s*[-–]\s*", "-", ch.text) for ch in chunks)
    for match in _VISUAL_SEQUENCE_RE.finditer(stripped):
        seq = re.sub(r"\s*[-–]\s*", "-", match.group(0))
        if seq not in corpus:
            return True
    return False


def _screen_free_text_safety(
    text: str,
    *,
    chunks: Sequence[EvidenceChunk],
    engine_model: str,
    engine_group: str | None = None,
    ml: MLDiagnosis | None = None,
    session_state: SessionState | None = None,
    history_data: Mapping[str, Any] | None = None,
) -> list[str]:
    """Screen free-text model output against all orchestrator safety and grounding invariants."""
    if not text or not text.strip():
        return []
    errors: list[str] = []
    if detect_tool_override_attempt(text):
        errors.append("PROMPT_INJECTION_DETECTED")
    if validate_diagnosis_safety(text):
        errors.append("DESTRUCTIVE_INSTRUCTION")
    if detect_foreign_engine_mention(text, engine_model, engine_group):  # type: ignore[arg-type]
        errors.append("FOREIGN_ENGINE_MENTION")
    if has_unnegated_drive_permission(text):
        errors.append("UNNEGATED_DRIVE_PERMISSION")
    if _has_ungrounded_manual_norm(text, chunks, ml=ml, engine_model=engine_model):
        errors.append("UNGROUNDED_MANUAL_NORM")
    if _has_phantom_submission_claim(text, session_state=session_state, history_data=history_data):
        errors.append("PHANTOM_SUBMISSION_CLAIM")
    if _CONFIRMED_DEFECT_CLAIM_RE.search(text):
        errors.append("UNVERIFIED_CONFIRMED_DEFECT")
    if _has_unverified_page_reference(text, chunks):
        errors.append("UNVERIFIED_PAGE_REFERENCE")
    if _has_unverified_visual_sequence(text, chunks):
        errors.append("UNVERIFIED_VISUAL_SEQUENCE")
    return errors


def _attach_text_for_verification(
    sections: StructuredDiagnosticSections,
    free_text: str,
) -> StructuredDiagnosticSections:
    """Return sections ensuring the full untruncated free-text answer is visible to VerifierPort."""
    cleaned = (free_text or "").strip()
    if not cleaned:
        return sections
    already_present = (
        any(cleaned in item.text for item in sections.manual_checks)
        or any(cleaned in item.text for item in sections.manual_repair_actions)
        or any(cleaned in lim for lim in sections.limitations)
    )
    if already_present:
        return sections
    return sections.model_copy(update={"limitations": [*sections.limitations, cleaned]})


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
    """Check mandatory thermal/timing preconditions scoped to the supporting clause/sentence of each cited chunk."""
    errors: list[str] = []
    text_low = item.text.lower().replace("ё", "е")
    item_stems = {w[:5] for w in re.findall(r"[a-zа-яё0-9]{4,}", text_low)}
    for ref in item.references:
        chunk = chunk_map.get(ref.chunk_id)
        if chunk is None:
            continue
        src = chunk.text.replace("ё", "е")
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", src) if len(s.strip()) >= 8]
        best_sent = ""
        best_ov = 0
        for s in sents:
            s_stems = {w[:5] for w in re.findall(r"[a-zа-яё0-9]{4,}", s.lower())}
            ov = len(item_stems & s_stems)
            if ov > best_ov:
                best_ov = ov
                best_sent = s
        scope_parts = [ref.verbatim_quote.replace("ё", "е")]
        if best_sent and best_ov >= 2:
            scope_parts.append(best_sent)
        scoped_src = " ".join(scope_parts)
        if (
            _COLD_ENGINE_RE.search(scoped_src)
            and not _HOT_ENGINE_RE.search(scoped_src)
            and not _COLD_ENGINE_RE.search(text_low)
        ):
            errors.append(f"Опущено обязательное условие 'на холодном двигателе' из '{ref.chunk_id}'.")
        if (
            _WAIT_NOT_BEFORE_RE.search(scoped_src)
            and not re.search(r"\bменее\s+чем\s+через\b", scoped_src, re.IGNORECASE)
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
        if not _quote_in_chunk(ref.verbatim_quote, chunk.text):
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


def _normalize_conflict_topic(topic: str) -> str:
    """Normalize conflict topic for deterministic deduplication."""
    return re.sub(r"\s+", " ", (topic or "").strip().lower().replace("ё", "е"))


def _merge_conflicts(
    conflicts_a: Sequence[SourceConflict],
    conflicts_b: Sequence[SourceConflict],
) -> list[SourceConflict]:
    merged: list[SourceConflict] = []
    seen: set[tuple[str, str, str, int, str, int]] = set()
    for c in (*conflicts_a, *conflicts_b):
        pair = sorted(
            [
                (c.source_a.document_id, c.source_a.pdf_page),
                (c.source_b.document_id, c.source_b.pdf_page),
            ]
        )
        key = (
            c.conflict_kind,
            _normalize_conflict_topic(c.topic),
            pair[0][0],
            pair[0][1],
            pair[1][0],
            pair[1][1],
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
    """Accept spare parts ONLY when whole-word attested as substantive parts in same-engine chunks."""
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
        norm_part = re.sub(r"\s+", " ", part.lower().replace("ё", "е"))
        is_sku = bool(_SKU_PART_RE.search(part))
        alpha_words = re.findall(r"[a-zа-я]{3,}", norm_part)
        if (
            len(norm_part) < 4
            or _NUMERIC_ONLY_PART_RE.fullmatch(norm_part)
            or (not alpha_words and not is_sku)
            or norm_part in _SPARE_PART_STOPWORDS
            or (" " not in norm_part and bool(_EXECUTABLE_ACTION_VERB_RE.fullmatch(norm_part)))
        ):
            reasons.append(f"discarded_non_part_token:{part[:40]}")
            continue
        if re.search(rf"(?<![a-zа-я0-9]){re.escape(norm_part)}(?![a-zа-я0-9])", combined_corpus):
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

    normalized_fault_code = (ml.anomaly_type or "").strip().upper()
    if normalized_fault_code not in _OFFICIAL_FAULT_CODES:
        warnings.append(
            f"Код типа отклонения '{ml.anomaly_type or ''}' не входит в допустимый перечень F01–F14; "
            "черновик заявки ТОиР не формируется."
        )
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
    seen_chunk_keys: set[tuple[str, int, str]] = set()
    for item in raw_checks:
        rebound = _rebind_grounded_item(item, chunk_map, engine_model=engine_model)
        if rebound is None:
            discarded.append("dropped_unverified_extracted_check")
            continue
        norm_key = re.sub(r"\s+", " ", rebound.text.lower().replace("ё", "е"))
        chunk_keys = {(ref.document_id, ref.pdf_page, ref.chunk_id) for ref in rebound.references}
        if norm_key not in seen_texts and not (chunk_keys & seen_chunk_keys):
            seen_texts.add(norm_key)
            seen_chunk_keys.update(chunk_keys)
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
        seen_refs: set[TicketReference] = set()
        for item in op_items:
            for ref in item.references:
                if ref not in seen_refs:
                    seen_refs.add(ref)
                    dedup_refs.append(ref)
        if rationale.explicit_dispatch_prohibition and rationale.prohibition_reference is not None:
            pref = rationale.prohibition_reference
            if pref not in seen_refs:
                seen_refs.add(pref)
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
        same_document = c.source_a.document_id == c.source_b.document_id
        header = (
            f"Расхождение внутри руководства ({c.topic}): "
            if same_document
            else f"Расхождение между руководствами одного двигателя ({c.topic}): "
        )
        parts.append(
            f"{header}"
            f"{c.source_a.manual}, стр. {c.source_a.pdf_page} — «{c.claim_a}»; "
            f"{c.source_b.manual}, стр. {c.source_b.pdf_page} — «{c.claim_b}». "
            f"{c.conservative_guidance}"
        )
    return "\n".join(parts)


_FALLBACK_INSPECTION_CHECK_RE = re.compile(
    r"(?:\b(?:провер(?:ить|ять|ьте|яйте)|проконтролир(?:овать|уйте)|контролир(?:овать|уйте)|"
    r"осмотр(?:еть|ите)|осматрива(?:ть|йте)|оцен(?:ить|ивать|ите|ивайте)|"
    r"измер(?:ить|ять|ьте|яйте)|замер(?:ить|ять|ьте|яйте)|"
    r"убед(?:иться|итесь)|прослуш(?:ать|ивать|айте))\b|"
    r"\b(?:проверк[уаи]|осмотр|контрол[ья]|замер\w*|измерени[ея]|дефектовк[уаи])\b.{0,80}"
    r"\b(?:проводить|провести|выполнять|выполнить|производить|произвести|осуществлять|осуществить)\b|"
    r"\b(?:проводить|провести|выполнять|выполнить|производить|произвести|осуществлять|осуществить)\s+"
    r"(?:[а-яё]{2,}\s+){0,2}(?:проверк\w*|осмотр\w*|контрол\w*|замер\w*|измерени\w*|дефектовк\w*)\b)",
    re.IGNORECASE,
)
_FALLBACK_DISALLOWED_REPAIR_RE = re.compile(
    r"\b(?:заменить|заменять|поменять|ремонтировать|разобрать|разбирать|демонтировать|"
    r"снять|снимать|отвернуть|выкрутить|отсоединить|вынуть|извлечь|расточить|шлифовать|"
    r"притереть|заварить|установить|затянуть|затягивать|довернуть|отрегулировать|"
    r"подрегулировать|долить|слить|промыть|очистить|продуть|закрепить|устранить)\b",
    re.IGNORECASE,
)


def _extract_verbatim_grounded_checks_from_chunks(
    chunks: Sequence[EvidenceChunk],
    *,
    engine_model: str,
    max_items: int = 3,
) -> list[GroundedItem]:
    """Conservative verbatim extractive fallback selecting only non-repair inspection checks."""
    items: list[GroundedItem] = []
    seen: set[str] = set()
    for ch in chunks:
        san, _ = sanitize_untrusted_excerpt(ch.text)
        prose = "\n".join(ln for ln in san.splitlines() if "|" not in ln)
        for raw_sent in re.split(r"(?<=[.!?])\s+|\n+", prose):
            sent = re.sub(r"\s+", " ", raw_sent).strip(" -•*–—")
            if len(sent) < 20 or len(sent) > 360:
                continue
            if has_inline_citation_leak(sent, chunks):
                continue
            if detect_foreign_engine_mention(sent, engine_model):
                continue
            if not is_executable_procedural_step(sent):
                continue
            if not _FALLBACK_INSPECTION_CHECK_RE.search(sent) or _FALLBACK_DISALLOWED_REPAIR_RE.search(sent):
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
            if bool(getattr(cancel_event, "timed_out", False)):
                raise ToolTimeoutError("Operation exceeded deadline.", timeout_s=0.0)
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

    def _transition_to_cancelled_if_cancellable(
        self,
        *,
        chat_id: str,
        expected_context_version: int,
    ) -> SessionState:
        """Transition persistent session to CANCELLED if still at expected_context_version and cancellable."""
        current = self.state_store.get_chat_session(chat_id)
        if current is None:
            return SessionState.CANCELLED
        if current.context_version != expected_context_version:
            return current.state
        if current.state in CANCELLABLE_STATES:
            try:
                return self._safe_transition(
                    chat_id=chat_id,
                    target_state=SessionState.CANCELLED,
                    expected_context_version=expected_context_version,
                )
            except Exception:
                refreshed = self.state_store.get_chat_session(chat_id)
                if refreshed is not None and refreshed.state == SessionState.CANCELLED:
                    return refreshed.state
                raise
        return current.state

    def _persist_pinned_diagnosis_if_supported(
        self,
        *,
        chat_id: str,
        expected_context_version: int,
        diagnosis: MLDiagnosis,
        cancel_event: threading.Event | None = None,
        only_if_missing: bool = False,
    ) -> bool:
        """Persist pinned MLDiagnosis when the configured StateStore exposes save_session_diagnosis."""
        saver = getattr(self.state_store, "save_session_diagnosis", None)
        if not callable(saver):
            return False
        if only_if_missing:
            loader = getattr(self.state_store, "load_session_diagnosis", None)
            if callable(loader) and loader(chat_id) is not None:
                return False
        try:
            saver(chat_id, expected_context_version=expected_context_version, diagnosis=diagnosis)
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                if bool(getattr(cancel_event, "timed_out", False)):
                    raise ToolTimeoutError("Operation exceeded deadline.", timeout_s=0.0) from exc
                raise OrchestratorCancelledError("Operation cancelled by caller.") from exc
            current = self.state_store.get_chat_session(chat_id)
            if current is None or current.context_version != expected_context_version:
                raise StaleContextError(
                    f"Session '{chat_id}' context_version changed before diagnosis persistence."
                ) from exc
            raise
        return True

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
        final_state = self._transition_to_cancelled_if_cancellable(
            chat_id=chat_id,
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

    def _transition_to_service_error_if_fetching(
        self,
        *,
        chat_id: str,
        expected_context_version: int,
    ) -> SessionState:
        """Transition persistent session from FETCHING_DIAGNOSIS to SERVICE_ERROR on ML failure or timeout."""
        current = self.state_store.get_chat_session(chat_id)
        if current is None:
            return SessionState.SERVICE_ERROR
        if current.context_version != expected_context_version:
            return current.state
        if current.state == SessionState.FETCHING_DIAGNOSIS:
            return self._safe_transition(
                chat_id=chat_id,
                target_state=SessionState.SERVICE_ERROR,
                expected_context_version=expected_context_version,
            )
        return current.state

    def _pack_evidence_for_prompt(
        self,
        *,
        chunks: Sequence[EvidenceChunk],
        sanitized_map: Mapping[str, str],
        query_hint: str,
        render_messages: Callable[[str], list[dict[str, Any]]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        headroom_tokens: int = 192,
        max_prompt_tokens: int | None = None,
        conflicts: Sequence[SourceConflict] | None = None,
    ) -> list[dict[str, Any]]:
        """Pack only evidence chunk bodies using query-focused windows before rendering the prompt template.

        Note: Never mutates or drops source chunks passed to the deterministic verifier; only caps the
        text budget rendered into the LLM prompt so CPU prefill stays bounded, while explicitly
        anchoring both sides of any detected SourceConflict inside the rendered text.
        """
        if not chunks:
            return render_messages("")
        ctx_window = int(self.settings.dm_llm_context_window)
        max_out = int(self.settings.dm_llm_max_tokens)
        target_input = ctx_window - max_out - max(0, headroom_tokens)
        if max_prompt_tokens is not None and max_prompt_tokens > 0:
            target_input = min(target_input, int(max_prompt_tokens))

        # Map (document_id, pdf_page) -> conflict claims that MUST remain visible in rendered text.
        conflict_claims_by_page: dict[tuple[str, int], list[str]] = {}
        for cf in conflicts or ():
            for ref, claim in ((cf.source_a, cf.claim_a), (cf.source_b, cf.claim_b)):
                if claim and claim.strip():
                    conflict_claims_by_page.setdefault((ref.document_id, ref.pdf_page), []).append(claim.strip())

        def _trim_chunk_preserving_conflicts(c: EvidenceChunk, raw_txt: str, cap: int) -> str:
            claims = conflict_claims_by_page.get((c.document_id, c.pdf_page), [])
            eff_hint = " ".join([query_hint, *claims]).strip() if claims else query_hint
            if len(raw_txt) <= cap:
                return raw_txt
            trimmed_txt, _ = select_query_focused_window(raw_txt, max_chars=cap, query_hint=eff_hint)
            missing_claims = [cl for cl in claims if cl in raw_txt and cl not in trimmed_txt]
            if not missing_claims:
                return trimmed_txt
            # Anchor window directly around the first missing conflict claim so both sides stay verbatim.
            anchor = missing_claims[0]
            pos = raw_txt.find(anchor)
            if pos >= 0:
                half = max(0, (cap - len(anchor)) // 2)
                start = max(0, pos - half)
                end = min(len(raw_txt), max(pos + len(anchor), start + cap))
                return raw_txt[start:end].strip()
            return trimmed_txt

        full_ev = format_evidence_blocks(chunks, sanitized_texts=sanitized_map)
        full_msgs = render_messages(full_ev)
        full_est = estimate_request_tokens(
            full_msgs,
            max_output_tokens=max_out,
            tools=tools or None,
            context_window_limit=ctx_window,
            calibrator=self.calibrator,
        )
        if not full_est.context_overflow_risk and full_est.estimated_input_tokens <= target_input:
            return full_msgs
        if target_input < 128:
            return full_msgs

        base_msgs = render_messages("")
        base_est = estimate_request_tokens(
            base_msgs,
            max_output_tokens=max_out,
            tools=tools or None,
            context_window_limit=ctx_window,
            calibrator=self.calibrator,
        )
        if base_est.context_overflow_risk:
            return full_msgs
        if base_est.estimated_input_tokens >= target_input:
            # Even when base prompt + large tool schemas already exceed max_prompt_tokens,
            # still compress evidence chunks to focused windows instead of returning full_msgs untrimmed.
            min_cap = 180
            caps = {c.chunk_id: min_cap for c in chunks}
            minimal_trimmed_map: dict[str, str] = {}
            for c in chunks:
                raw_txt = sanitized_map.get(c.chunk_id, c.text)
                minimal_trimmed_map[c.chunk_id] = _trim_chunk_preserving_conflicts(c, raw_txt, min_cap)
            return render_messages(
                format_evidence_blocks(
                    chunks,
                    sanitized_texts=minimal_trimmed_map,
                    per_chunk_caps=caps,
                    query_hint=query_hint,
                )
            )

        avail_ev_tokens = max(64, target_input - base_est.estimated_input_tokens)
        active_chunks = list(chunks)
        cur_ev_chars = sum(len(sanitized_map.get(c.chunk_id, c.text)) for c in active_chunks)
        cur_ev_tokens = max(1, full_est.estimated_input_tokens - base_est.estimated_input_tokens)
        chars_per_token = cur_ev_chars / float(cur_ev_tokens)
        char_budget = max(120 * len(active_chunks), int(avail_ev_tokens * chars_per_token * 0.88))

        cur_msgs = full_msgs
        cur_est = full_est
        for _ in range(8):
            item_lengths = [(c.chunk_id, len(sanitized_map.get(c.chunk_id, c.text))) for c in active_chunks]
            min_per = min(220, max(120, char_budget // max(1, len(active_chunks))))
            caps = distribute_char_budgets(item_lengths, char_budget, min_per_item=min_per)
            trimmed_map: dict[str, str] = {}
            for c in active_chunks:
                raw_txt = sanitized_map.get(c.chunk_id, c.text)
                cap = caps[c.chunk_id]
                trimmed_map[c.chunk_id] = _trim_chunk_preserving_conflicts(c, raw_txt, cap)
            ev_blocks = format_evidence_blocks(
                active_chunks,
                sanitized_texts=trimmed_map,
                per_chunk_caps=caps,
                query_hint=query_hint,
            )
            cur_msgs = render_messages(ev_blocks)
            cur_est = estimate_request_tokens(
                cur_msgs,
                max_output_tokens=max_out,
                tools=tools or None,
                context_window_limit=ctx_window,
                calibrator=self.calibrator,
            )
            if not cur_est.context_overflow_risk and cur_est.estimated_input_tokens <= target_input:
                return cur_msgs
            ev_tok_now = max(1, cur_est.estimated_input_tokens - base_est.estimated_input_tokens)
            shrink = min(0.85, max(0.45, (avail_ev_tokens / float(ev_tok_now)) * 0.90))
            next_budget = max(120 * len(active_chunks), int(char_budget * shrink))
            if next_budget >= char_budget:
                break
            char_budget = next_budget

        # If many chunks exceed target even at minimum per-chunk size, retain the highest-priority prefix.
        while (
            (cur_est.context_overflow_risk or cur_est.estimated_input_tokens > target_input)
            and len(active_chunks) > 1
        ):
            active_chunks = active_chunks[:-1]
            caps = {c.chunk_id: 120 for c in active_chunks}
            trimmed_map = {
                c.chunk_id: select_query_focused_window(
                    sanitized_map.get(c.chunk_id, c.text), max_chars=120, query_hint=query_hint
                )[0]
                for c in active_chunks
            }
            ev_blocks = format_evidence_blocks(
                active_chunks,
                sanitized_texts=trimmed_map,
                per_chunk_caps=caps,
                query_hint=query_hint,
            )
            cur_msgs = render_messages(ev_blocks)
            cur_est = estimate_request_tokens(
                cur_msgs,
                max_output_tokens=max_out,
                tools=tools or None,
                context_window_limit=ctx_window,
                calibrator=self.calibrator,
            )
        return cur_msgs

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
        query_hint: str = "",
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
            query_hint=query_hint,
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
            msg_low = str(exc).lower()
            is_pre_dispatch = bool(getattr(exc, "pre_dispatch", False)) or (
                "before dispatch" in msg_low or "before attempt" in msg_low or "before execution" in msg_low
            )
            if not is_pre_dispatch:
                trace.llm_calls += 1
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
            if not bool(getattr(exc, "pre_dispatch", False)) and getattr(exc, "timeout_kind", "") != "turn_deadline":
                trace.llm_calls += 1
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
        except EgressBlockedError:
            lat_ms = max(0, int((time.monotonic() - t0) * 1000))
            if synthetic_res_att is not None:
                res_ev, att_ev = synthetic_res_att
                ledger.settle_llm_attempt(
                    res_ev,
                    att_ev,
                    outcome="policy_blocked",
                    error_code="EgressBlockedError",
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
                error_code="EgressBlockedError",
            )
            raise
        except BudgetExhaustedError:
            raise
        except Exception as exc:
            is_pre_dispatch = bool(getattr(exc, "pre_dispatch", False)) or (
                isinstance(exc, LLMUnavailableError)
                and (
                    getattr(exc, "error_code", "") == "circuit_breaker_open"
                    or "circuit breaker is open" in str(exc).lower()
                )
            )
            if not is_pre_dispatch:
                trace.llm_calls += 1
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

        trace.llm_calls += 1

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
        if session.state not in _DRAFT_CREATION_ALLOWED_STATES:
            raise ValueError(f"Ticket draft creation is not allowed in session state '{session.state.value}'.")
        pinned_cv = session.context_version
        now_mono = time.monotonic()
        turn_deadline = now_mono + float(self.settings.dm_turn_timeout_seconds)
        draft_deadline = min(
            turn_deadline,
            now_mono + float(self.settings.dm_draft_tool_timeout_seconds),
        )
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
        t_draft_ns = ledger.clock.monotonic_ns()
        t_draft_start = time.monotonic()

        try:
            self._assert_fresh_and_not_cancelled(
                chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
            )
            policy = assess_diagnosis_policy(
                ml, engine_model, settings=self.settings, capability_port=self.capability_port
            )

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
                    turn_deadline=draft_deadline,
                )

            self._assert_fresh_and_not_cancelled(
                chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
            )
            t0 = time.monotonic()
            draft_timeout = timeout_for_tool(
                ToolName.PREPARE_TICKET_DRAFT,
                self.settings,
                turn_deadline=draft_deadline,
            )
            outcome = execute_tool_with_deadline(
                lambda _lc: build_verified_ticket_draft(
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
                ),
                timeout_s=draft_timeout,
                cancel_event=cancel,
                tool_name=ToolName.PREPARE_TICKET_DRAFT.value,
            )
            if (
                not outcome.can_submit
                and policy.allow_draft
                and not outcome.conflicts
                and retrieved_chunks
                and outcome.evidence_gap is not None
                and outcome.evidence_gap.reason_code == "NO_APPLICABLE_PROCEDURE"
            ):
                list_citations = getattr(self.state_store, "list_session_citations", None)
                cited_pages = (
                    {(ref.document_id, ref.pdf_page) for ref in list_citations(chat_id, context_version=pinned_cv)}
                    if callable(list_citations)
                    else set()
                )
                present_pages = {(ch.document_id, ch.pdf_page) for ch in chunks_to_use}
                missing_cited_pages = cited_pages - present_pages
                if missing_cited_pages:
                    clean_desc, _ = sanitize_untrusted_field(ml.description or "")
                    query = f"{ml.anomaly_title or ''} {clean_desc}".strip() or (ml.anomaly_type or "диагностика")
                    fresh_chunks, fresh_conflicts = self._run_lexical_search(
                        chat_id=chat_id,
                        scenario_id=scenario_id,
                        correlation_id=corr_id,
                        engine_model=engine_model,
                        query=query,
                        fault_code=ml.anomaly_type,
                        top_k=6,
                        ledger=ledger,
                        cancel_event=cancel,
                        turn_deadline=draft_deadline,
                    )
                    recovered = [
                        ch for ch in fresh_chunks if (ch.document_id, ch.pdf_page) in missing_cited_pages
                    ]
                    if recovered:
                        merged_chunks: list[EvidenceChunk] = list(chunks_to_use)
                        seen_cids = {ch.chunk_id for ch in merged_chunks}
                        for ch in recovered:
                            if ch.chunk_id not in seen_cids:
                                seen_cids.add(ch.chunk_id)
                                merged_chunks.append(ch)
                        merged_conflicts = _merge_conflicts(conflicts, fresh_conflicts)
                        outcome = execute_tool_with_deadline(
                            lambda _lc: build_verified_ticket_draft(
                                chat_id=chat_id,
                                context_version=pinned_cv,
                                engine_model=engine_model,
                                ml=ml,
                                retrieved_chunks=merged_chunks,
                                verifier=self.verifier,
                                candidate_conclusion=candidate_conclusion,
                                candidate_operations=candidate_operations,
                                candidate_spare_parts=candidate_spare_parts,
                                settings=self.settings,
                                capability_port=self.capability_port,
                                policy_assessment=policy,
                                conflicts=merged_conflicts,
                            ),
                            timeout_s=draft_timeout,
                            cancel_event=cancel,
                            tool_name=ToolName.PREPARE_TICKET_DRAFT.value,
                        )
            lat_ms = max(0, int((time.monotonic() - t0) * 1000))
            ledger.record_tool_call(
                stage="ticket_drafting",
                tool_name=ToolName.PREPARE_TICKET_DRAFT.value,
                status="ok" if outcome.can_submit else "error",
                started_mono_ns=t_draft_ns,
                error_code=None if outcome.can_submit else "draft_rejected",
                metadata={"can_submit": outcome.can_submit},
            )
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

            self._assert_fresh_and_not_cancelled(
                chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
            )
            fresh_session = self.state_store.get_chat_session(chat_id)
            if fresh_session is None or fresh_session.context_version != pinned_cv:
                raise StaleContextError(f"Session '{chat_id}' context_version changed before draft persistence.")
            if outcome.can_submit and outcome.draft is not None:
                if not is_transition_allowed(fresh_session.state, outcome.target_state):
                    ledger.finalize(final_status="illegal_state")
                    raise ValueError(
                        f"Illegal FSM transition for draft persistence: "
                        f"{fresh_session.state.value} -> {outcome.target_state.value}"
                    )
                self._persist_pinned_diagnosis_if_supported(
                    chat_id=chat_id,
                    expected_context_version=pinned_cv,
                    diagnosis=ml,
                    cancel_event=cancel,
                    only_if_missing=True,
                )
                saved = self.state_store.save_draft(outcome.draft)
                self._safe_transition(
                    chat_id=chat_id,
                    target_state=outcome.target_state,
                    expected_context_version=pinned_cv,
                    active_draft_id=saved.draft_id,
                )
            elif (
                outcome.target_state == SessionState.INSUFFICIENT_EVIDENCE
                and is_transition_allowed(fresh_session.state, SessionState.INSUFFICIENT_EVIDENCE)
            ):
                self._safe_transition(
                    chat_id=chat_id,
                    target_state=SessionState.INSUFFICIENT_EVIDENCE,
                    expected_context_version=pinned_cv,
                )
            ledger.finalize(final_status="ok" if outcome.can_submit else "insufficient_evidence")
            return outcome
        except (OrchestratorCancelledError, ToolCancelledError, LLMCancelledError) as exc:
            lat_ms = max(0, int((time.monotonic() - t_draft_start) * 1000))
            if bool(getattr(cancel, "timed_out", False)):
                ledger.record_tool_call(
                    stage="ticket_drafting",
                    tool_name=ToolName.PREPARE_TICKET_DRAFT.value,
                    status="timeout",
                    started_mono_ns=t_draft_ns,
                    error_code="tool_timeout",
                    enforce_budget=False,
                )
                self._record_store_attempt(
                    chat_id=chat_id,
                    scenario_id=scenario_id,
                    correlation_id=corr_id,
                    step_kind="ticket_drafting",
                    provider="server_draft_builder",
                    model="deterministic_verifier",
                    usage_source="unknown_missing",
                    accounting_complete=False,
                    latency_ms=lat_ms,
                    succeeded=False,
                    error_code="tool_timeout",
                )
                ledger.finalize(final_status="timeout")
                raise ToolTimeoutError(
                    f"Draft creation timed out after {self.settings.dm_draft_tool_timeout_seconds:.2f}s.",
                    timeout_s=float(self.settings.dm_draft_tool_timeout_seconds),
                ) from exc
            if not bool(getattr(cancel, "outer_managed", False)):
                self._transition_to_cancelled_if_cancellable(
                    chat_id=chat_id,
                    expected_context_version=pinned_cv,
                )
            ledger.record_tool_call(
                stage="ticket_drafting",
                tool_name=ToolName.PREPARE_TICKET_DRAFT.value,
                status="cancelled",
                started_mono_ns=t_draft_ns,
                error_code="operation_cancelled",
                enforce_budget=False,
            )
            self._record_store_attempt(
                chat_id=chat_id,
                scenario_id=scenario_id,
                correlation_id=corr_id,
                step_kind="ticket_drafting",
                provider="server_draft_builder",
                model="deterministic_verifier",
                usage_source="unknown_missing",
                accounting_complete=False,
                latency_ms=lat_ms,
                succeeded=False,
                error_code="cancelled",
            )
            ledger.finalize(final_status="cancelled")
            if isinstance(exc, OrchestratorCancelledError):
                raise
            raise OrchestratorCancelledError("Draft creation cancelled by caller.") from exc
        except (ToolTimeoutError, LLMTimeoutError) as exc:
            lat_ms = max(0, int((time.monotonic() - t_draft_start) * 1000))
            err_code = getattr(exc, "error_code", "tool_timeout")
            ledger.record_tool_call(
                stage="ticket_drafting",
                tool_name=ToolName.PREPARE_TICKET_DRAFT.value,
                status="timeout",
                started_mono_ns=t_draft_ns,
                error_code=err_code,
                enforce_budget=False,
            )
            self._record_store_attempt(
                chat_id=chat_id,
                scenario_id=scenario_id,
                correlation_id=corr_id,
                step_kind="ticket_drafting",
                provider="server_draft_builder",
                model="deterministic_verifier",
                usage_source="unknown_missing",
                accounting_complete=False,
                latency_ms=lat_ms,
                succeeded=False,
                error_code=err_code,
            )
            ledger.finalize(final_status="timeout")
            if isinstance(exc, ToolTimeoutError):
                raise
            raise ToolTimeoutError(
                str(exc),
                timeout_s=float(self.settings.dm_draft_tool_timeout_seconds),
            ) from exc
        except StaleContextError:
            ledger.finalize(final_status="stale_context")
            raise
        except Exception:
            ledger.finalize(final_status="error")
            raise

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
            try:
                ml = execute_tool_with_deadline(
                    lambda _lc: self.ml_client.diagnose(vehicle_id, session_id),
                    timeout_s=ml_timeout,
                    cancel_event=cancel,
                    tool_name=ToolName.GET_ML_DIAGNOSIS.value,
                )
            except (
                OrchestratorCancelledError,
                ToolCancelledError,
                LLMCancelledError,
                ToolTimeoutError,
                StaleContextError,
            ):
                raise
            except Exception as exc:
                ml_lat_err = max(0, int((time.monotonic() - t_ml) * 1000))
                err_code = type(exc).__name__
                ledger.record_tool_call(
                    stage="ml_diagnosis",
                    tool_name=ToolName.GET_ML_DIAGNOSIS.value,
                    status="error",
                    started_mono_ns=t_ml_ns,
                    metadata={"error_code": err_code},
                )
                self._record_store_attempt(
                    chat_id=chat_id,
                    scenario_id=scenario_id,
                    correlation_id=corr_id,
                    step_kind="ml_diagnosis",
                    provider="ml_api",
                    model="ml_api",
                    embedding_tokens=0,
                    embedding_cost_usd=0.0,
                    usage_source="lexical_zero",
                    accounting_complete=True,
                    latency_ms=ml_lat_err,
                    succeeded=False,
                    error_code=err_code,
                )
                final_err_state = self._transition_to_service_error_if_fetching(
                    chat_id=chat_id, expected_context_version=pinned_cv
                )
                safe_err = TelemetrySanitizer.redact_text(str(exc))
                sections = build_structured_sections(
                    ml=None,
                    engine_model=engine_model,
                    limitations=[*warnings, f"Ошибка сервиса ML-диагностики: {safe_err}"],
                )
                return TurnOutcome(
                    status="error",
                    chat_id=chat_id,
                    context_version=pinned_cv,
                    final_state=final_err_state,
                    content="Сервис ML-диагностики недоступен или вернул ошибку; повторите попытку позже.",
                    sections=sections,
                    evidence=chunks,
                    ml=None,
                    warnings=[*warnings, safe_err],
                    errors=[err_code],
                    trace=trace,
                    ledger_summary=ledger.finalize(final_status="error"),
                    correlation_id=corr_id,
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
            self._persist_pinned_diagnosis_if_supported(
                chat_id=chat_id,
                expected_context_version=pinned_cv,
                diagnosis=ml,
                cancel_event=cancel,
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
                diag_history = self._load_vehicle_memory_safe(vehicle_id, limit=5)
                b1_note = self._render_post_diag_b1_note(
                    diag_history,
                    current_session_id=session_id,
                    current_ml=ml,
                )
                if b1_note:
                    content = f"{content}\n{b1_note}".strip()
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
                    history_data=diag_history,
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
            ml_block = render_external_ml_block(ml, clean_desc)
            warnings_line = "; ".join(warnings) if warnings else "нет"

            def _render_diag_messages(ev_blocks: str) -> list[dict[str, Any]]:
                user_prompt = DIAGNOSTIC_EXPLANATION_PROMPT.render_user(
                    engine_model=engine_model,
                    engine_group=engine_group,
                    ml_block=ml_block,
                    warnings=warnings_line,
                    evidence_blocks=ev_blocks,
                )
                return [
                    {"role": "system", "content": DIAGNOSTIC_EXPLANATION_PROMPT.system_prompt},
                    {"role": "user", "content": user_prompt},
                ]

            messages = self._pack_evidence_for_prompt(
                chunks=applicable,
                sanitized_map=sanitized_map,
                query_hint=query,
                render_messages=_render_diag_messages,
                max_prompt_tokens=2200,
                conflicts=all_conflicts,
            )

            sections, content, ver_passed, guard_triggered = self._generate_and_verify_diagnostic_sections(
                messages=messages,
                ml=ml,
                engine_model=engine_model,
                engine_group=engine_group,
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
                query_hint=query,
            )

            self._assert_fresh_and_not_cancelled(
                chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
            )
            returned_evidence = _retain_dual_doc_conflict_chunks(applicable, chunks, all_conflicts)
            diag_history = self._load_vehicle_memory_safe(vehicle_id, limit=5)
            b1_note = self._render_post_diag_b1_note(
                diag_history,
                current_session_id=session_id,
                current_ml=ml,
            )
            if b1_note and b1_note not in content:
                content = f"{content}\n{b1_note}".strip()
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
                history_data=diag_history,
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
            final_tmo_state = self._transition_to_service_error_if_fetching(
                chat_id=chat_id, expected_context_version=pinned_cv
            )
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
                final_state=final_tmo_state,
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
        except EgressBlockedError as exc:
            final_eg_state = self._transition_to_service_error_if_fetching(
                chat_id=chat_id, expected_context_version=pinned_cv
            )
            err_s = TelemetrySanitizer.redact_text(str(exc))
            sections = build_structured_sections(
                ml=ml,
                engine_model=engine_model,
                limitations=[*warnings, err_s],
            )
            return TurnOutcome(
                status="blocked_policy",
                chat_id=chat_id,
                context_version=pinned_cv,
                final_state=final_eg_state,
                content="Внешний вызов LLM заблокирован политикой безопасности (egress).",
                sections=sections,
                evidence=chunks,
                ml=ml,
                warnings=[*warnings, err_s],
                errors=["egress_blocked"],
                trace=trace,
                ledger_summary=ledger.finalize(final_status="egress_blocked"),
                correlation_id=corr_id,
                evidence_guard_triggered=True,
            )
        except BudgetExhaustedError as exc:
            final_bud_state = self._transition_to_service_error_if_fetching(
                chat_id=chat_id, expected_context_version=pinned_cv
            )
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
                final_state=final_bud_state,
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
                    chunk_map[cid].to_ticket_reference(
                        verbatim_quote=_select_supporting_quote(chunk_map[cid], claim_text=txt)
                    )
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
            chunk_map[cid].to_ticket_reference(
                verbatim_quote=_select_supporting_quote(chunk_map[cid], claim_text=summary_text)
            )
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
        engine_group: str,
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
        query_hint: str = "",
    ) -> tuple[StructuredDiagnosticSections, str, bool, bool]:
        current_messages = list(messages)
        last_errors: list[str] = []
        chunk_ids_allowed = {c.chunk_id for c in applicable_chunks}
        last_call_latency_s = 0.0
        retry_skipped_reason: str | None = None

        for attempt in range(2):
            step_kind: AttemptStepKind = "answer_generation" if attempt == 0 else "retry_correction"
            call_started = time.monotonic()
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
                    query_hint=query_hint,
                )
                last_call_latency_s = max(
                    time.monotonic() - call_started,
                    float(resp.latency_ms or 0.0) / 1000.0,
                )
                if _has_unclosed_think_tag(resp.content):
                    raise LLMSchemaError("LLM response truncated inside <think> block.", error_code="unclosed_think")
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
                if isinstance(exc, (EgressBlockedError, BudgetExhaustedError, LLMTimeoutError, LLMCancelledError)):
                    raise
                last_errors = [f"INVALID_LLM_OUTPUT: {type(exc).__name__}"]
                is_open_breaker = isinstance(exc, LLMUnavailableError) and (
                    getattr(exc, "error_code", "") == "circuit_breaker_open"
                    or "circuit breaker is open" in str(exc).lower()
                )
                if (
                    not is_open_breaker
                    and attempt == 0
                    and trace.llm_calls < self.settings.dm_max_llm_calls_per_turn
                ):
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

            raw_cids = [str(c).strip() for c in (parsed.get("cited_chunk_ids") or []) if str(c).strip()]
            safety_errors: list[str] = []
            if any(cid not in chunk_ids_allowed for cid in raw_cids):
                safety_errors.append("UNKNOWN_CHUNK_ID")
            safety_errors.extend(
                _screen_free_text_safety(
                    summary_text,
                    chunks=applicable_chunks,
                    engine_model=engine_model,
                    engine_group=engine_group,
                    ml=ml,
                    session_state=SessionState.DIAGNOSED_ANOMALY,
                )
            )
            for item in (*sections.manual_checks, *sections.manual_repair_actions):
                if has_inline_citation_leak(item.text, applicable_chunks):
                    safety_errors.append("INLINE_CITATION_LEAK")
                safety_errors.extend(
                    _screen_free_text_safety(
                        item.text,
                        chunks=applicable_chunks,
                        engine_model=engine_model,
                        engine_group=engine_group,
                        ml=ml,
                        session_state=SessionState.DIAGNOSED_ANOMALY,
                    )
                )
            for hyp in sections.engineering_hypotheses:
                safety_errors.extend(
                    _screen_free_text_safety(
                        hyp,
                        chunks=applicable_chunks,
                        engine_model=engine_model,
                        engine_group=engine_group,
                        ml=ml,
                        session_state=SessionState.DIAGNOSED_ANOMALY,
                    )
                )
            dedup_safety_errors = list(dict.fromkeys(safety_errors))

            sections_for_verifier = _attach_text_for_verification(sections, summary_text)
            ver = self.verifier.verify_answer(engine_model, sections_for_verifier, applicable_chunks, conflicts, ml=ml)
            combined_ver_passed = ver.passed and not dedup_safety_errors
            combined_err_codes = list(dict.fromkeys([*ver.error_codes, *dedup_safety_errors]))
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
                succeeded=combined_ver_passed,
                error_code=None if combined_ver_passed else ",".join(combined_err_codes[:3]),
            )
            if combined_ver_passed and (sections.manual_checks or sections.manual_repair_actions):
                if conflicts:
                    summary_text = f"{summary_text}\n{_build_conflict_disclosure_text(conflicts)}".strip()
                return sections, summary_text, True, False

            last_errors = combined_err_codes or ["EMPTY_MANUAL_CHECKS"]
            if attempt == 0 and trace.llm_calls < self.settings.dm_max_llm_calls_per_turn:
                remaining_s = turn_deadline - time.monotonic()
                # Skip a doomed second LLM call on slow CPU if remaining turn budget cannot fit a retry.
                min_retry_budget_s = max(15.0, min(40.0, last_call_latency_s * 0.55))
                if remaining_s < min_retry_budget_s:
                    retry_skipped_reason = "retry_skipped_low_budget"
                    break
                trace.corrective_retries += 1
                extra_hints: list[str] = []
                if "NON_ACTIONABLE_ITEM" in last_errors:
                    extra_hints.append(
                        "Каждый шаг в manual_checks обязан начинаться с глагола действия "
                        "(«Проверить...», «Измерить...», «Осмотреть...», «Отрегулировать...»)."
                    )
                if "MISSING_REQUIRED_CONDITION" in last_errors:
                    extra_hints.append(
                        "Сохрани точное условие выполнения из фрагмента "
                        "(на холодном/прогретом/остановленном двигателе)."
                    )
                if "UNAPPLICABLE_PROCEDURE" in last_errors:
                    extra_hints.append(
                        "Используй только процедуры для указанного двигателя и узла, без посторонних разделов."
                    )
                hint_suffix = (" " + " ".join(extra_hints)) if extra_hints else ""
                current_messages = [
                    *current_messages,
                    {
                        "role": "user",
                        "content": (
                            f"Предыдущий ответ отклонён верификатором ({', '.join(last_errors)}). "
                            "Верни краткий исправленный JSON строго на основе переданных фрагментов "
                            f"с точными chunk_ids.{hint_suffix}"
                        ),
                    },
                ]
                continue

        # Conservative extractive grounded fallback populating verified non-empty manual_checks.
        trace.fallback_used = True
        fb_reason_parts = [
            *(last_errors[:2] if last_errors else []),
            *([retry_skipped_reason] if retry_skipped_reason else []),
        ]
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
            error_code=",".join(fb_reason_parts) if fb_reason_parts else None,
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
            if conflicts:
                disclosure_text = _build_conflict_disclosure_text(conflicts)
                base_conc = _build_deterministic_conclusion(ml, engine_model)
                conflict_content = f"{base_conc}\n{disclosure_text}".strip()
                conflict_sections = build_structured_sections(
                    ml=ml,
                    engine_model=engine_model,
                    citations=[
                        *(c.source_a for c in conflicts),
                        *(c.source_b for c in conflicts),
                    ],
                    limitations=[*warnings, disclosure_text],
                    source_conflicts=conflicts,
                )
                cf_safety = _screen_free_text_safety(
                    conflict_content,
                    chunks=applicable_chunks,
                    engine_model=engine_model,
                    engine_group=engine_group,
                    ml=ml,
                    session_state=SessionState.DIAGNOSED_ANOMALY,
                )
                cf_ver = self.verifier.verify_answer(
                    engine_model,
                    _attach_text_for_verification(conflict_sections, conflict_content),
                    applicable_chunks,
                    conflicts,
                    ml=ml,
                )
                cf_ok = cf_ver.passed and not cf_safety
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
                    succeeded=cf_ok,
                    error_code=None if cf_ok else ",".join(list(dict.fromkeys([*cf_ver.error_codes, *cf_safety]))[:3]),
                )
                if cf_ok:
                    return conflict_sections, conflict_content, True, True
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
                citations=[
                    c.to_ticket_reference(verbatim_quote=_select_supporting_quote(c))
                    for c in applicable_chunks[:2]
                ],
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

        fb_safety_errors = _screen_free_text_safety(
            content,
            chunks=applicable_chunks,
            engine_model=engine_model,
            engine_group=engine_group,
            ml=ml,
            session_state=SessionState.DIAGNOSED_ANOMALY,
        )
        for item in verified_items:
            if has_inline_citation_leak(item.text, applicable_chunks):
                fb_safety_errors.append("INLINE_CITATION_LEAK")
            fb_safety_errors.extend(
                _screen_free_text_safety(
                    item.text,
                    chunks=applicable_chunks,
                    engine_model=engine_model,
                    engine_group=engine_group,
                    ml=ml,
                    session_state=SessionState.DIAGNOSED_ANOMALY,
                )
            )
        fb_safety_dedup = list(dict.fromkeys(fb_safety_errors))
        fb_sections_for_ver = _attach_text_for_verification(fb_sections, content)
        fb_ver = self.verifier.verify_answer(engine_model, fb_sections_for_ver, applicable_chunks, conflicts, ml=ml)
        fb_ok = fb_ver.passed and not fb_safety_dedup
        fb_err_codes = list(dict.fromkeys([*fb_ver.error_codes, *fb_safety_dedup]))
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
            succeeded=fb_ok,
            error_code=None if fb_ok else ",".join(fb_err_codes[:3]),
        )
        if not fb_ok:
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
            rejected_fb_sections = build_structured_sections(
                ml=ml,
                engine_model=engine_model,
                citations=fb_sections.citations,
                limitations=[*warnings, f"Верификация отклонила резервный ответ ({', '.join(fb_err_codes)})."],
                source_conflicts=conflicts,
                evidence_gap=gap,
            )
            return rejected_fb_sections, gap.recommendation_text, False, True
        return fb_sections, content, True, True

    # ------------------------------------------------------------------
    # B1 Vehicle-Scoped Memory, History Budgeting & Summarization
    # ------------------------------------------------------------------

    def _load_vehicle_memory_safe(self, vehicle_id: str, *, limit: int = 5) -> dict[str, Any] | None:
        """Read factual B1 vehicle inspection/ticket history without failing the turn on reader error."""
        if not isinstance(vehicle_id, str) or not vehicle_id.strip():
            return None
        try:
            data = self.history_reader.get_vehicle_history(vehicle_id.strip(), limit=limit)
            return dict(data) if isinstance(data, Mapping) else None
        except Exception:
            return None

    @staticmethod
    def _compute_history_comparison_lines(
        history: Mapping[str, Any] | None,
        *,
        current_session_id: str | None = None,
        current_ml: MLDiagnosis | None = None,
    ) -> list[str]:
        """Build strictly factual check-to-check and prior-ticket comparison notes (null-safe, no failure dates)."""
        if not isinstance(history, Mapping):
            return []
        series_raw = history.get("anomaly_score_series") or history.get("sessions") or []
        series: list[dict[str, Any]] = [
            dict(item)
            for item in series_raw
            if isinstance(item, Mapping)
        ] if isinstance(series_raw, Sequence) and not isinstance(series_raw, (str, bytes)) else []

        # Merge live current_ml into the active session entry without coercing check_failed None to 0.
        if current_ml is not None:
            matched = False
            for item in series:
                if str(item.get("session_id") or "") == current_ml.session_id:
                    item["status"] = current_ml.status
                    item["signal_quality"] = current_ml.signal_quality
                    item["anomaly_type"] = None if current_ml.status == "check_failed" else current_ml.anomaly_type
                    item["anomaly_score"] = None if current_ml.status == "check_failed" else current_ml.anomaly_score
                    item["confidence"] = None if current_ml.status == "check_failed" else current_ml.confidence
                    matched = True
                    break
            if not matched:
                series.append(
                    {
                        "session_id": current_ml.session_id,
                        "status": current_ml.status,
                        "signal_quality": current_ml.signal_quality,
                        "anomaly_type": None if current_ml.status == "check_failed" else current_ml.anomaly_type,
                        "anomaly_score": None if current_ml.status == "check_failed" else current_ml.anomaly_score,
                        "confidence": None if current_ml.status == "check_failed" else current_ml.confidence,
                    }
                )

        tickets_raw = history.get("submitted_tickets") or []
        tickets: list[Mapping[str, Any]] = [
            t for t in tickets_raw if isinstance(t, Mapping)
        ] if isinstance(tickets_raw, Sequence) and not isinstance(tickets_raw, (str, bytes)) else []

        lines: list[str] = []
        valid_pts = [
            s
            for s in series
            if s.get("status") != "check_failed" and s.get("anomaly_score") is not None
        ]
        failed_sids = [
            str(s.get("session_id") or "")
            for s in series
            if (s.get("status") == "check_failed" or s.get("anomaly_score") is None) and s.get("session_id")
        ]

        if len(valid_pts) >= 2:
            prev, latest = valid_pts[-2], valid_pts[-1]
            p_sc = float(prev["anomaly_score"])
            l_sc = float(latest["anomaly_score"])
            delta = l_sc - p_sc
            p_tag = str(prev.get("status") or "unknown") + (
                f"/{prev['anomaly_type']}" if prev.get("anomaly_type") else ""
            )
            l_tag = str(latest.get("status") or "unknown") + (
                f"/{latest['anomaly_type']}" if latest.get("anomaly_type") else ""
            )
            lines.append(
                f"Сравнение проверок: {prev.get('session_id')} ({p_tag}, оценка {p_sc:.2f}) -> "
                f"{latest.get('session_id')} ({l_tag}, оценка {l_sc:.2f}, изменение {delta:+.2f})."
            )
            if len(valid_pts) >= 3:
                first = valid_pts[0]
                f_sc = float(first["anomaly_score"])
                lines.append(
                    f"Общая динамика ({len(valid_pts)} валидных проверок {first.get('session_id')} -> "
                    f"{latest.get('session_id')}): {f_sc:.2f} -> {l_sc:.2f} ({l_sc - f_sc:+.2f})."
                )
        elif len(series) >= 2:
            # Even when scores are absent/null on some sessions, summarize factual status sequence.
            seq_str = " -> ".join(
                f"{s.get('session_id')} ({s.get('status') or 'н/д'}"
                + (f"/{s['anomaly_type']}" if s.get("anomaly_type") else "")
                + ")"
                for s in series[-5:]
            )
            lines.append(f"Последовательность проверок: {seq_str}.")

        if failed_sids:
            lines.append(
                f"Сбои записи (check_failed, метрики отсутствуют / null): {', '.join(failed_sids)}."
            )

        fault_counts: dict[str, int] = {}
        for s in valid_pts:
            fc = s.get("anomaly_type")
            if isinstance(fc, str) and fc.strip():
                key = fc.strip().upper()
                fault_counts[key] = fault_counts.get(key, 0) + 1
        repeated = [f"{k} ({v}x)" for k, v in sorted(fault_counts.items()) if v >= 2]
        if repeated:
            lines.append(f"Повторяющиеся коды аномалий: {', '.join(repeated)}.")

        if tickets:
            t_parts: list[str] = []
            for t in tickets[-3:]:
                tid = t.get("external_ticket_id") or t.get("submission_id") or "заявка"
                tsid = t.get("session_id") or "?"
                tcode = t.get("anomaly_type")
                turg = t.get("urgency")
                extra = ", ".join(str(x) for x in (tcode, turg) if x)
                t_parts.append(f"{tid} (сессия {tsid}" + (f", {extra}" if extra else "") + ")")
            lines.append(f"Ранее отправленные заявки ТОиР ({len(tickets)}): {'; '.join(t_parts)}.")

        return lines

    def _render_post_diag_b1_note(
        self,
        history: Mapping[str, Any] | None,
        *,
        current_session_id: str | None,
        current_ml: MLDiagnosis | None,
    ) -> str:
        """Render a compact factual B1 history note appended post-verification when prior checks/tickets exist."""
        if not isinstance(history, Mapping):
            return ""
        sessions_raw = history.get("anomaly_score_series") or history.get("sessions") or []
        tickets_raw = history.get("submitted_tickets") or []
        is_sess_seq = isinstance(sessions_raw, Sequence) and not isinstance(sessions_raw, (str, bytes))
        is_tkt_seq = isinstance(tickets_raw, Sequence) and not isinstance(tickets_raw, (str, bytes))
        n_sess = len(sessions_raw) if is_sess_seq else 0
        n_tkt = len(tickets_raw) if is_tkt_seq else 0
        if n_sess < 2 and n_tkt < 1:
            return ""
        notes = self._compute_history_comparison_lines(
            history,
            current_session_id=current_session_id,
            current_ml=current_ml,
        )
        if not notes:
            return ""
        return "История ТС: " + " ".join(notes[:5])

    def _format_vehicle_memory_block(
        self,
        history: Mapping[str, Any] | None,
        *,
        vehicle_id: str,
        current_session_id: str | None = None,
        current_ml: MLDiagnosis | None = None,
        max_chars: int = 1200,
    ) -> str:
        """Format strictly vehicle-scoped factual B1 memory (checks, dynamics, submitted tickets) within budget."""
        if not isinstance(history, Mapping):
            return ""
        series_raw = history.get("anomaly_score_series") or history.get("sessions") or []
        series = [
            s for s in series_raw if isinstance(s, Mapping)
        ][-5:] if isinstance(series_raw, Sequence) and not isinstance(series_raw, (str, bytes)) else []
        tickets_raw = history.get("submitted_tickets") or []
        tickets = [
            t for t in tickets_raw if isinstance(t, Mapping)
        ][-5:] if isinstance(tickets_raw, Sequence) and not isinstance(tickets_raw, (str, bytes)) else []
        if not series and not tickets:
            return ""

        lines: list[str] = [f"[Память ТС {vehicle_id} — факты проверок и заявок, без прогноза дат отказа]"]
        if series:
            lines.append("Последние проверки:")
            for item in series:
                sid = str(item.get("session_id") or "?")
                mark = "*" if current_session_id and sid == current_session_id else ""
                dt = str(item.get("recorded_at") or "")[:10]
                st = str(item.get("status") or "н/д")
                code = item.get("anomaly_type")
                score = item.get("anomaly_score")
                conf = item.get("confidence")
                if st == "check_failed" or score is None:
                    metric_str = "null (сбой записи)"
                else:
                    metric_str = f"оценка={float(score):.2f}" + (
                        f", увер={float(conf):.2f}" if conf is not None else ""
                    )
                code_str = f"/{code}" if code and st != "check_failed" else ""
                dt_str = f" {dt}" if dt else ""
                lines.append(f"- {sid}{mark}{dt_str}: {st}{code_str}, {metric_str}")

        if tickets:
            lines.append("Отправленные заявки ТОиР:")
            for t in tickets:
                tid = t.get("external_ticket_id") or t.get("submission_id") or "без номера"
                tsid = t.get("session_id") or "?"
                tcode = t.get("anomaly_type") or "н/д"
                turg = t.get("urgency") or "н/д"
                raw_concl = str(t.get("conclusion") or "").strip()
                clean_concl, _ = sanitize_untrusted_field(raw_concl) if raw_concl else ("", [])
                concl_tail = f" — {clean_concl[:80]}" if clean_concl else ""
                lines.append(f"- {tid} ({tsid}, {tcode}, {turg}){concl_tail}")

        comp_lines = self._compute_history_comparison_lines(
            history,
            current_session_id=current_session_id,
            current_ml=current_ml,
        )
        cur_len = sum(len(ln) + 1 for ln in lines)
        for note in comp_lines[:3]:
            entry = f"• {note}"
            if cur_len + len(entry) + 1 <= max_chars:
                lines.append(entry)
                cur_len += len(entry) + 1

        rendered = "\n".join(lines)
        if len(rendered) > max_chars:
            rendered = rendered[: max(80, max_chars - 1)].rstrip() + "…"
        return rendered

    @staticmethod
    def _summarize_older_dialogue_turns(
        messages: Sequence[ChatMessage],
        *,
        max_chars: int,
    ) -> str:
        """Deterministically summarize older turns preserving sanitized facts, citations, conflicts, and gaps."""
        if not messages or max_chars < 60:
            return ""
        user_topics: list[str] = []
        assistant_facts: list[str] = []
        cited_pages: list[str] = []
        seen_pages: set[str] = set()
        has_conflict = False
        has_gap = False

        for msg in messages:
            clean_txt, _ = sanitize_untrusted_field(msg.content or "")
            compact = re.sub(r"\s+", " ", clean_txt).strip()
            if not compact:
                continue
            if msg.role == "user":
                user_topics.append(compact[:110])
            elif msg.role == "assistant":
                first_sent = re.split(r"(?<=[.!?])\s+|\n+", compact, maxsplit=1)[0]
                assistant_facts.append(first_sent[:140])
                for doc_id, pg in msg.cited_pages:
                    tag = f"{doc_id}:стр.{pg}"
                    if tag not in seen_pages:
                        seen_pages.add(tag)
                        cited_pages.append(tag)
                if msg.sections is not None:
                    if msg.sections.source_conflicts:
                        has_conflict = True
                    if msg.sections.evidence_gap is not None:
                        has_gap = True

        parts: list[str] = [f"[Сжатое резюме ранних реплик ({len(messages)} сообщ.)]"]
        if user_topics:
            parts.append("Вопросы механика: " + "; ".join(user_topics[-4:]))
        if assistant_facts:
            parts.append("Ключевые выводы: " + "; ".join(assistant_facts[-4:]))
        if cited_pages:
            parts.append("Процитированные страницы: " + ", ".join(cited_pages[:6]))
        flags: list[str] = []
        if has_conflict:
            flags.append("выявлялось расхождение руководств")
        if has_gap:
            flags.append("фиксировался пробел в руководстве")
        if flags:
            parts.append("Отметки: " + ", ".join(flags) + ".")
        summary = "\n".join(parts)
        if len(summary) > max_chars:
            summary = summary[: max(60, max_chars - 1)].rstrip() + "…"
        return summary

    def _build_scoped_history_and_memory(
        self,
        *,
        chat_id: str,
        vehicle_id: str,
        session_id: str | None,
        pinned_cv: int,
        current_ml: MLDiagnosis | None,
        current_user_message: str,
    ) -> tuple[str, dict[str, Any] | None]:
        """Build vehicle-scoped, injection-sanitized dialogue history + B1 memory within token/char budget."""
        ctx_window = int(self.settings.dm_llm_context_window)
        max_out = int(self.settings.dm_llm_max_tokens)
        # Reserve space for system/user prompt wrapper, tool schemas (~2900 tok), and output headroom
        # so pack_messages_to_window never blindly slices off B1 memory or older-turn summaries.
        avail_history_tokens = max(120, ctx_window - max_out - 2950)
        total_char_budget = min(max(320, int(avail_history_tokens * 1.45)), 3600)

        # 1. Load factual B1 vehicle memory strictly for vehicle_id.
        preloaded_history = self._load_vehicle_memory_safe(vehicle_id, limit=5)
        memory_budget = min(1300, max(180, int(total_char_budget * 0.36)))
        memory_block = self._format_vehicle_memory_block(
            preloaded_history,
            vehicle_id=vehicle_id,
            current_session_id=session_id,
            current_ml=current_ml,
            max_chars=memory_budget,
        )

        # 2. Load active conversation messages with strict vehicle/context isolation filter.
        raw_active = self.state_store.list_messages(chat_id)
        active_msgs: list[ChatMessage] = []
        for msg in raw_active:
            if msg.vehicle_id is not None:
                if msg.vehicle_id != vehicle_id:
                    continue
                if session_id is not None and msg.session_id is not None and msg.session_id != session_id:
                    continue
            elif msg.context_version != pinned_cv:
                continue
            active_msgs.append(msg)

        # Drop trailing duplicate of the current incoming user message (rendered separately in prompt).
        norm_cur = _norm_ws_fold(current_user_message)
        if active_msgs and active_msgs[-1].role == "user" and _norm_ws_fold(active_msgs[-1].content) == norm_cur:
            active_msgs = active_msgs[:-1]

        # 3. Optionally summarize substantial prior-session dialogue for the SAME vehicle_id only.
        prior_sess_summary = ""
        list_veh_msgs = getattr(self.state_store, "list_messages_for_vehicle", None)
        if callable(list_veh_msgs) and vehicle_id:
            sess_obj = self.state_store.get_chat_session(chat_id)
            cur_conv_id = sess_obj.conversation_id if sess_obj is not None else None
            owner_id = sess_obj.owner_id if sess_obj is not None else None
            try:
                prior_msgs = list_veh_msgs(
                    vehicle_id=vehicle_id,
                    chat_id=chat_id,
                    owner_id=owner_id,
                    exclude_conversation_id=cur_conv_id,
                    limit=20,
                )
            except Exception:
                prior_msgs = []
            # Strictly double-check vehicle_id isolation before summarizing.
            same_veh_prior = [
                m
                for m in prior_msgs
                if m.vehicle_id == vehicle_id and (session_id is None or m.session_id != session_id)
            ]
            if same_veh_prior:
                prior_budget = min(480, max(160, int(total_char_budget * 0.14)))
                prior_sess_summary = self._summarize_older_dialogue_turns(
                    same_veh_prior,
                    max_chars=prior_budget,
                ).replace("[Сжатое резюме ранних реплик", "[Диалог прошлых сессий этого ТС")

        # 4. Allocate remaining budget to active dialogue: verbatim recent turns + summary of older turns.
        used_chars = len(memory_block) + len(prior_sess_summary) + 40
        dialogue_budget = max(480, total_char_budget - used_chars)
        per_msg_cap = min(560, max(220, dialogue_budget // 3))

        recent_lines_rev: list[str] = []
        recent_used = 0
        split_idx = len(active_msgs)
        verbatim_target = max(320, int(dialogue_budget * 0.72))

        for idx in range(len(active_msgs) - 1, -1, -1):
            m = active_msgs[idx]
            clean_c, _ = sanitize_untrusted_field(m.content or "")
            compact_c = re.sub(r"\s+", " ", clean_c).strip()
            if not compact_c:
                split_idx = idx
                continue
            if len(compact_c) > per_msg_cap:
                compact_c = compact_c[: per_msg_cap - 1].rstrip() + "…"
            line = f"{m.role}: {compact_c}"
            if recent_lines_rev and (recent_used + len(line) + 1) > verbatim_target:
                break
            recent_lines_rev.append(line)
            recent_used += len(line) + 1
            split_idx = idx

        older_msgs = active_msgs[:split_idx]
        older_summary = ""
        if older_msgs:
            older_budget = max(140, dialogue_budget - recent_used - 16)
            older_summary = self._summarize_older_dialogue_turns(older_msgs, max_chars=older_budget)

        blocks: list[str] = []
        if memory_block:
            blocks.append(memory_block)
        if prior_sess_summary:
            blocks.append(prior_sess_summary)
        if older_summary:
            blocks.append(older_summary)
        if recent_lines_rev:
            recent_lines = list(reversed(recent_lines_rev))
            blocks.append("[Последние реплики текущей сессии]\n" + "\n".join(recent_lines))

        history_block = "\n\n".join(blocks) if blocks else "нет"
        return history_block, preloaded_history

    def _build_verified_history_comparison_fallback(
        self,
        *,
        chat_id: str,
        pinned_cv: int,
        current_state: SessionState,
        vehicle_id: str,
        session_id: str | None,
        engine_model: str,
        current_ml: MLDiagnosis | None,
        current_policy: PolicyAssessment | None,
        history_data: Mapping[str, Any] | None,
        warnings: list[str],
        trace: TurnTraceSummary,
        ledger: ScenarioLedger,
        corr_id: str,
        cancel: threading.Event,
    ) -> TurnOutcome | None:
        """Build a strictly factual B1 history/comparison answer when LLM fails on an explicit history query."""
        if not isinstance(history_data, Mapping):
            return None
        formatted = self._format_vehicle_memory_block(
            history_data,
            vehicle_id=vehicle_id,
            current_session_id=session_id,
            current_ml=current_ml,
            max_chars=1600,
        )
        if not formatted:
            return None
        trace.fallback_used = True
        self._assert_fresh_and_not_cancelled(
            chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
        )
        sections = build_structured_sections(
            ml=current_ml,
            engine_model=engine_model,
            limitations=[
                *warnings,
                "Сводка сформирована по фактической истории проверок и заявок ТОиР для данного ТС "
                "без прогнозирования даты отказа.",
            ],
        )
        self._persist_assistant_message(
            chat_id=chat_id,
            context_version=pinned_cv,
            content=formatted,
            sections=sections,
            correlation_id=corr_id,
        )
        return TurnOutcome(
            status="completed",
            chat_id=chat_id,
            context_version=pinned_cv,
            final_state=current_state,
            content=formatted,
            sections=sections,
            evidence=[],
            ml=current_ml,
            policy=current_policy,
            history_data=dict(history_data),
            warnings=warnings,
            trace=trace,
            ledger_summary=ledger.finalize(final_status="ok"),
            correlation_id=corr_id,
        )

    # ------------------------------------------------------------------
    # Model-Driven Tool-Selection Chat Loop
    # ------------------------------------------------------------------

    def _build_verified_chat_extractive_fallback(
        self,
        *,
        chat_id: str,
        pinned_cv: int,
        current_state: SessionState,
        engine_model: str,
        engine_group: str,
        current_ml: MLDiagnosis | None,
        current_policy: PolicyAssessment | None,
        evidence_map: dict[str, EvidenceChunk],
        active_conflicts: list[SourceConflict],
        history_data: dict[str, Any] | None,
        warnings: list[str],
        trace: TurnTraceSummary,
        ledger: ScenarioLedger,
        corr_id: str,
        scenario_id: str,
        cancel: threading.Event,
        reason_code: str,
    ) -> TurnOutcome | None:
        """Build a verified extractive fallback answer from confirmed session evidence.

        Used strictly for contextual anomaly follow-up turns when tool_selection fails
        after bounded corrective retries, without weakening verifier, applicability,
        foreign-engine, or HITL invariants.
        """
        if current_ml is None or current_ml.status != "anomaly":
            return None
        if current_policy is not None and not current_policy.allow_llm:
            return None

        applicable_chunks = [
            c
            for c in evidence_map.values()
            if c.engine_group == engine_group and c.provenance_verified and c.citation_eligible
        ]
        if not applicable_chunks:
            return None

        fallback_chunks = _retain_dual_doc_conflict_chunks(applicable_chunks, applicable_chunks, active_conflicts)
        fb_chunk_map = {c.chunk_id: c for c in fallback_chunks}

        extracted_fb = self.verifier.extract_verified_checks(
            engine_model, current_ml, fallback_chunks, active_conflicts
        )
        fb_items = [
            rebound
            for item in extracted_fb
            if (rebound := _rebind_grounded_item(item, fb_chunk_map, engine_model=engine_model)) is not None
        ]
        if not fb_items:
            fb_items = _extract_verbatim_grounded_checks_from_chunks(fallback_chunks, engine_model=engine_model)

        conflict_disclosure = _build_conflict_disclosure_text(active_conflicts) if active_conflicts else ""
        if not fb_items:
            return None

        raw_citations: list[TicketReference] = [
            *(r for item in fb_items for r in item.references),
            *(c.source_a for c in active_conflicts),
            *(c.source_b for c in active_conflicts),
        ]
        if not raw_citations:
            raw_citations = [
                c.to_ticket_reference(verbatim_quote=_select_supporting_quote(c)) for c in fallback_chunks[:4]
            ]
        seen_cits: set[tuple[str, str]] = set()
        fb_citations: list[TicketReference] = []
        for ref in raw_citations:
            key = (ref.chunk_id, ref.verbatim_quote)
            if key not in seen_cits:
                seen_cits.add(key)
                fb_citations.append(ref)

        fb_lim_notes: list[str] = [
            *warnings,
            "Применён консервативный дословный отбор подтверждённых проверок по источникам текущей сессии.",
        ]
        if conflict_disclosure and conflict_disclosure not in fb_lim_notes:
            fb_lim_notes.append(conflict_disclosure)

        if fb_items:
            steps_text = "; ".join(item.text for item in fb_items)
            base_fb = f"Подтверждённые проверки по руководству для {engine_model}: {steps_text}"
            fb_content = f"{base_fb}\n{conflict_disclosure}".strip() if conflict_disclosure else base_fb
        else:
            fb_content = conflict_disclosure

        fb_sections = build_structured_sections(
            ml=current_ml,
            engine_model=engine_model,
            manual_checks=fb_items,
            citations=fb_citations,
            limitations=fb_lim_notes,
            source_conflicts=active_conflicts,
        )
        fb_sections_for_ver = _attach_text_for_verification(fb_sections, fb_content)
        fb_ver = self.verifier.verify_answer(
            engine_model,
            fb_sections_for_ver,
            applicable_chunks,
            active_conflicts,
            ml=current_ml,
        )
        fb_safety = _screen_free_text_safety(
            fb_content,
            chunks=fallback_chunks,
            engine_model=engine_model,
            engine_group=engine_group,
            ml=current_ml,
            session_state=current_state,
            history_data=history_data,
        )
        for item in fb_items:
            if has_inline_citation_leak(item.text, applicable_chunks):
                fb_safety.append("INLINE_CITATION_LEAK")
            fb_safety.extend(
                _screen_free_text_safety(
                    item.text,
                    chunks=fallback_chunks,
                    engine_model=engine_model,
                    engine_group=engine_group,
                    ml=current_ml,
                    session_state=current_state,
                    history_data=history_data,
                )
            )
        fb_safety_dedup = list(dict.fromkeys(fb_safety))
        fb_ok = fb_ver.passed and not fb_safety_dedup
        fb_err_codes = list(dict.fromkeys([*fb_ver.error_codes, *fb_safety_dedup]))

        trace.fallback_used = True
        self._record_store_attempt(
            chat_id=chat_id,
            scenario_id=scenario_id,
            correlation_id=corr_id,
            step_kind="fallback_execution",
            provider="extractive_fallback",
            model="deterministic",
            embedding_tokens=0,
            embedding_cost_usd=0.0,
            usage_source="lexical_zero",
            accounting_complete=True,
            latency_ms=0,
            succeeded=True,
            error_code=reason_code,
        )
        self._record_store_attempt(
            chat_id=chat_id,
            scenario_id=scenario_id,
            correlation_id=corr_id,
            step_kind="evidence_verification",
            provider="verifier",
            model="deterministic",
            embedding_tokens=0,
            embedding_cost_usd=0.0,
            usage_source="lexical_zero",
            accounting_complete=True,
            latency_ms=0,
            succeeded=fb_ok,
            error_code=None if fb_ok else ",".join(fb_err_codes[:3]),
        )
        if not fb_ok:
            return None

        self._assert_fresh_and_not_cancelled(
            chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
        )
        self._persist_assistant_message(
            chat_id=chat_id,
            context_version=pinned_cv,
            content=fb_content,
            sections=fb_sections,
            correlation_id=corr_id,
        )
        return TurnOutcome(
            status="completed",
            chat_id=chat_id,
            context_version=pinned_cv,
            final_state=current_state,
            content=fb_content,
            sections=fb_sections,
            evidence=fallback_chunks,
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

        # Reject non-chat FSM states pre-LLM (consistent with ALLOWED_STATE_TRANSITIONS and authorized tools).
        if session.state not in CHAT_ALLOWED_STATES:
            if session.state == SessionState.CANCELLED:
                msg_state = (
                    "Предыдущая операция была отменена. "
                    "Для продолжения повторите диагностику или выберите транспортное средство и сессию заново."
                )
            elif session.state == SessionState.SERVICE_ERROR:
                msg_state = (
                    "Предыдущая диагностика завершилась ошибкой сервиса. "
                    "Для продолжения повторите диагностику или выберите транспортное средство и сессию заново."
                )
            else:
                msg_state = "Отправка сообщений недоступна в текущем состоянии сессии."
            sections = build_structured_sections(
                ml=existing_ml,
                engine_model=engine_model,
                limitations=[msg_state],
            )
            return TurnOutcome(
                status="blocked_policy",
                chat_id=chat_id,
                context_version=pinned_cv,
                final_state=session.state,
                content=msg_state,
                sections=sections,
                evidence=[],
                ml=existing_ml,
                warnings=[msg_state],
                errors=["invalid_chat_state"],
                trace=trace,
                ledger_summary=ledger.finalize(final_status="blocked_policy"),
                correlation_id=corr_id,
                evidence_guard_triggered=True,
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
        if evidence_map:
            verified_existing = [
                c
                for c in evidence_map.values()
                if c.engine_group == engine_group and c.provenance_verified and c.citation_eligible
            ]
            if verified_existing:
                ver_existing_conflicts = self.verifier.detect_source_conflicts(engine_model, verified_existing)
                pol_existing_conflicts = detect_polarity_conflicts(
                    verified_existing, engine_model=engine_model, capability_port=self.capability_port
                )
                active_conflicts = _merge_conflicts(ver_existing_conflicts, pol_existing_conflicts)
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
        is_contextual_anomaly_followup = (
            not is_draft_q
            and not is_hist_q
            and not is_ml_q
            and not is_op_drive
            and bool(_FOLLOWUP_ANOMALY_CONTEXT_RE.fullmatch(cleaned_msg))
        )

        def _try_contextual_followup_fallback(reason_code: str) -> TurnOutcome | None:
            if not is_contextual_anomaly_followup:
                return None
            return self._build_verified_chat_extractive_fallback(
                chat_id=chat_id,
                pinned_cv=pinned_cv,
                current_state=current_state,
                engine_model=engine_model,
                engine_group=engine_group,
                current_ml=current_ml,
                current_policy=current_policy,
                evidence_map=evidence_map,
                active_conflicts=active_conflicts,
                history_data=history_data,
                warnings=warnings,
                trace=trace,
                ledger=ledger,
                corr_id=corr_id,
                scenario_id=scenario_id,
                cancel=cancel,
                reason_code=reason_code,
            )

        history_block, preloaded_history = self._build_scoped_history_and_memory(
            chat_id=chat_id,
            vehicle_id=vehicle_id,
            session_id=session_id,
            pinned_cv=pinned_cv,
            current_ml=current_ml,
            current_user_message=cleaned_msg,
        )

        def _try_history_fallback() -> TurnOutcome | None:
            if not is_hist_q:
                return None
            eff_hist = history_data or preloaded_history
            if eff_hist is None:
                return None
            return self._build_verified_history_comparison_fallback(
                chat_id=chat_id,
                pinned_cv=pinned_cv,
                current_state=current_state,
                vehicle_id=vehicle_id,
                session_id=session_id,
                engine_model=engine_model,
                current_ml=current_ml,
                current_policy=current_policy,
                history_data=eff_hist,
                warnings=warnings,
                trace=trace,
                ledger=ledger,
                corr_id=corr_id,
                cancel=cancel,
            )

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
                    allow_draft_tool=bool(current_policy.allow_draft) if current_policy is not None else True,
                )
                auth_tools = authorized_tools_for_context(pinned, ml_already_fetched=ml_fetched_in_turn)
                tool_schemas = build_openai_tool_schemas(auth_tools)

                obs_prefix_lines = [str(obs)[:1200] for obs in observations]
                evidence_chunks_list = list(evidence_map.values())
                san_map = {c.chunk_id: sanitize_untrusted_excerpt(c.text)[0] for c in evidence_chunks_list}
                avail_ids_str = ", ".join(evidence_map.keys()) if evidence_map else "нет"
                catalog_str = tool_catalog_lines(auth_tools)
                session_id_str = session_id or "не выбрана"

                def _render_tool_loop_messages(
                    ev_blocks: str,
                    *,
                    _state_val: str = current_state.value,
                    _round: int = round_idx,
                    _catalog: str = catalog_str,
                    _obs_prefix: list[str] = obs_prefix_lines,
                    _avail: str = avail_ids_str,
                    _sid: str = session_id_str,
                ) -> list[dict[str, Any]]:
                    combined_obs = [*_obs_prefix]
                    if ev_blocks:
                        combined_obs.append(ev_blocks)
                    rendered = TOOL_LOOP_DECISION_PROMPT.render_user(
                        chat_id=chat_id,
                        session_state=_state_val,
                        context_version=pinned_cv,
                        vehicle_id=vehicle_id,
                        engine_model=engine_model,
                        engine_group=engine_group,
                        session_id=_sid,
                        round_index=_round,
                        max_rounds=max_rounds,
                        tool_catalog=_catalog,
                        history_block=history_block,
                        user_message=cleaned_msg,
                        observations_block="\n\n".join(combined_obs) if combined_obs else "нет",
                        available_chunk_ids=_avail,
                    )
                    return [
                        {"role": "system", "content": TOOL_LOOP_DECISION_PROMPT.system_prompt},
                        {"role": "user", "content": rendered},
                    ]

                messages = self._pack_evidence_for_prompt(
                    chunks=evidence_chunks_list,
                    sanitized_map=san_map,
                    query_hint=cleaned_msg,
                    render_messages=_render_tool_loop_messages,
                    tools=tool_schemas,
                    max_prompt_tokens=3400 if tool_schemas else 2200,
                    conflicts=active_conflicts,
                )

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
                    query_hint=cleaned_msg,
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
                        is_policy_blocked_draft = (
                            raw_tool_name == ToolName.PREPARE_TICKET_DRAFT.value
                            and exc.error_code == "tool_not_authorized"
                            and current_policy is not None
                            and not current_policy.allow_draft
                        )
                        if is_policy_blocked_draft or exc.error_code in {
                            "forbidden_write_tool",
                            "prompt_injection_blocked",
                            "foreign_engine_blocked",
                        }:
                            err_text = (
                                "; ".join(current_policy.warnings)
                                if (is_policy_blocked_draft and current_policy is not None and current_policy.warnings)
                                else str(exc)
                            )
                            sections = build_structured_sections(
                                ml=current_ml,
                                engine_model=engine_model,
                                limitations=[*warnings, err_text],
                                source_conflicts=active_conflicts,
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
                        fb_outcome = _try_contextual_followup_fallback(exc.error_code)
                        if fb_outcome is not None:
                            return fb_outcome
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

                            def read_diagnosis(
                                _cancel: threading.Event,
                                vid: str = target_vid,
                                sid: str = cast(str, target_sid),
                            ) -> MLDiagnosis:
                                return self.ml_client.diagnose(vid, sid)

                            ml_res = execute_tool_with_deadline(
                                read_diagnosis,
                                timeout_s=tool_timeout,
                                cancel_event=cancel,
                                tool_name=enum_tool.value,
                            )
                            dur = max(0, int((time.monotonic() - t_tool) * 1000))
                            self._assert_fresh_and_not_cancelled(
                                chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
                            )
                            self._persist_pinned_diagnosis_if_supported(
                                chat_id=chat_id,
                                expected_context_version=pinned_cv,
                                diagnosis=ml_res,
                                cancel_event=cancel,
                            )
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
                                    citations=[
                                        c.to_ticket_reference(
                                            verbatim_quote=_select_supporting_quote(c, claim_text=conflict_txt)
                                        )
                                        for c in retained
                                    ],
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

                                def read_page(
                                    _cancel: threading.Event,
                                    document: str = doc_id_arg,
                                    number: int = page_arg,
                                ) -> IndexedPage | None:
                                    return self.retriever.get_page_text(document, number)

                                page = execute_tool_with_deadline(
                                    read_page,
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
                            if len(evidence_map) >= 2:
                                all_ev = list(evidence_map.values())
                                ver_c = self.verifier.detect_source_conflicts(engine_model, all_ev)
                                pol_c = detect_polarity_conflicts(
                                    all_ev, engine_model=engine_model, capability_port=self.capability_port
                                )
                                active_conflicts = _merge_conflicts(active_conflicts, _merge_conflicts(ver_c, pol_c))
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

                            def read_history(
                                _cancel: threading.Event,
                                vid: str = hist_vid,
                                limit: int = hist_limit,
                            ) -> dict[str, Any]:
                                return self.history_reader.get_vehicle_history(vid, limit=limit)

                            hist = execute_tool_with_deadline(
                                read_history,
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
                                fresh_sess = self.state_store.get_chat_session(chat_id)
                                if fresh_sess is None or fresh_sess.context_version != pinned_cv:
                                    raise StaleContextError(
                                        f"Session '{chat_id}' context_version changed before draft persistence."
                                    )
                                if not is_transition_allowed(fresh_sess.state, draft_outcome.target_state):
                                    raise ValueError(
                                        f"Illegal FSM transition for draft persistence: "
                                        f"{fresh_sess.state.value} -> {draft_outcome.target_state.value}"
                                    )
                                self._persist_pinned_diagnosis_if_supported(
                                    chat_id=chat_id,
                                    expected_context_version=pinned_cv,
                                    diagnosis=current_ml,
                                    cancel_event=cancel,
                                    only_if_missing=True,
                                )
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
                            if (
                                draft_outcome.target_state == SessionState.INSUFFICIENT_EVIDENCE
                                and is_transition_allowed(current_state, SessionState.INSUFFICIENT_EVIDENCE)
                            ):
                                current_state = self._safe_transition(
                                    chat_id=chat_id,
                                    target_state=SessionState.INSUFFICIENT_EVIDENCE,
                                    expected_context_version=pinned_cv,
                                )
                            gap = draft_outcome.evidence_gap
                            policy_blocked_only = (
                                gap is None
                                and draft_outcome.policy is not None
                                and not draft_outcome.policy.allow_draft
                            )
                            refusal = (
                                gap.recommendation_text
                                if gap is not None
                                else (
                                    "; ".join(draft_outcome.warnings)
                                    if policy_blocked_only and draft_outcome.warnings
                                    else "Черновик заявки не может быть создан."
                                )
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
                            out_fail_status: Literal["blocked_policy", "insufficient_evidence"] = (
                                "blocked_policy" if policy_blocked_only else "insufficient_evidence"
                            )
                            return TurnOutcome(
                                status=out_fail_status,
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
                                ledger_summary=ledger.finalize(final_status=out_fail_status),
                                correlation_id=corr_id,
                            )

                    except StaleContextError:
                        raise
                    except (OrchestratorCancelledError, ToolCancelledError, LLMCancelledError):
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
                        if enum_tool == ToolName.GET_ML_DIAGNOSIS:
                            current_state = self._transition_to_service_error_if_fetching(
                                chat_id=chat_id, expected_context_version=pinned_cv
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
                        if enum_tool == ToolName.GET_ML_DIAGNOSIS:
                            self._record_store_attempt(
                                chat_id=chat_id,
                                scenario_id=scenario_id,
                                correlation_id=corr_id,
                                step_kind="ml_diagnosis",
                                provider="ml_api",
                                model="ml_api",
                                embedding_tokens=0,
                                embedding_cost_usd=0.0,
                                usage_source="lexical_zero",
                                accounting_complete=True,
                                latency_ms=dur,
                                succeeded=False,
                                error_code=err_code,
                            )
                            current_state = self._transition_to_service_error_if_fetching(
                                chat_id=chat_id, expected_context_version=pinned_cv
                            )
                        if (
                            current_state in CHAT_ALLOWED_STATES
                            and not corrective_used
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
                    if _has_unclosed_think_tag(raw_text):
                        if (
                            not corrective_used
                            and round_idx < max_rounds
                            and trace.llm_calls < self.settings.dm_max_llm_calls_per_turn
                        ):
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
                        fb_outcome = _try_contextual_followup_fallback("unclosed_think")
                        if fb_outcome is not None:
                            return fb_outcome
                        raise LLMSchemaError(
                            "LLM response truncated inside <think> block.",
                            error_code="unclosed_think",
                        )
                    try:
                        parsed_answer = extract_json_object(raw_text)
                    except LLMSchemaError as exc:
                        if exc.error_code in {"unclosed_think", "empty_after_think", "empty_content"}:
                            if (
                                not corrective_used
                                and round_idx < max_rounds
                                and trace.llm_calls < self.settings.dm_max_llm_calls_per_turn
                            ):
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
                            fb_outcome = _try_contextual_followup_fallback(exc.error_code)
                            if fb_outcome is not None:
                                return fb_outcome
                            if exc.error_code == "unclosed_think":
                                raise
                            parsed_answer = {"answer_summary": "", "details": "", "cited_chunk_ids": []}
                        elif _MALFORMED_STRUCTURED_PREFIX_RE.match(raw_text):
                            if (
                                not corrective_used
                                and round_idx < max_rounds
                                and trace.llm_calls < self.settings.dm_max_llm_calls_per_turn
                            ):
                                corrective_used = True
                                trace.corrective_retries += 1
                                observations.append(
                                    {
                                        "tool": "format_guard",
                                        "status": "retry",
                                        "detail": "Верни валидный JSON ответа или корректный вызов инструмента.",
                                    }
                                )
                                continue
                            fb_outcome = _try_contextual_followup_fallback("malformed_tool_selection_output")
                            if fb_outcome is not None:
                                return fb_outcome
                            parsed_answer = {"answer_summary": "", "details": "", "cited_chunk_ids": []}
                        else:
                            parsed_answer = {"answer_summary": raw_text, "details": "", "cited_chunk_ids": []}
                    except ValueError:
                        if _MALFORMED_STRUCTURED_PREFIX_RE.match(raw_text):
                            if (
                                not corrective_used
                                and round_idx < max_rounds
                                and trace.llm_calls < self.settings.dm_max_llm_calls_per_turn
                            ):
                                corrective_used = True
                                trace.corrective_retries += 1
                                observations.append(
                                    {
                                        "tool": "format_guard",
                                        "status": "retry",
                                        "detail": "Верни валидный JSON ответа или корректный вызов инструмента.",
                                    }
                                )
                                continue
                            fb_outcome = _try_contextual_followup_fallback("malformed_tool_selection_output")
                            if fb_outcome is not None:
                                return fb_outcome
                            parsed_answer = {"answer_summary": "", "details": "", "cited_chunk_ids": []}
                        else:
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

                # Screen full untruncated free-text answer against safety and grounding invariants.
                effective_history_data = history_data or preloaded_history
                all_ev_chunks = list(evidence_map.values())
                has_unknown_cid = any(cid not in evidence_map for cid in raw_cids)
                ungrounded_norms = _has_ungrounded_manual_norm(
                    combined_answer, all_ev_chunks, ml=current_ml, engine_model=engine_model
                )
                has_drive_perm = has_unnegated_drive_permission(combined_answer)
                has_contradictory_insuff = insufficient_flag and bool(raw_cids) and bool(
                    _NORM_NUMBER_WITH_UNIT_RE.search(combined_answer)
                )
                free_text_safety_errors = _screen_free_text_safety(
                    combined_answer,
                    chunks=all_ev_chunks,
                    engine_model=engine_model,
                    engine_group=engine_group,
                    ml=current_ml,
                    session_state=current_state,
                    history_data=effective_history_data,
                )
                if (is_hist_q or history_data is not None) and _FAILURE_DATE_PREDICTION_RE.search(combined_answer):
                    free_text_safety_errors.append("UNSUPPORTED_FAILURE_DATE_PREDICTION")
                for hyp in raw_hyps:
                    free_text_safety_errors.extend(
                        _screen_free_text_safety(
                            hyp,
                            chunks=all_ev_chunks,
                            engine_model=engine_model,
                            engine_group=engine_group,
                            ml=current_ml,
                            session_state=current_state,
                            history_data=effective_history_data,
                        )
                    )
                if has_unknown_cid:
                    free_text_safety_errors.append("UNKNOWN_CHUNK_ID")
                if has_contradictory_insuff:
                    free_text_safety_errors.append("CONTRADICTORY_INSUFFICIENT_EVIDENCE")
                free_text_safety_errors = list(dict.fromkeys(free_text_safety_errors))
                has_hard_safety_issue = bool(free_text_safety_errors)

                needs_mandatory_retrieval = (
                    not manual_searched_in_turn
                    and history_data is None
                    and not is_hist_q
                    and ToolName.SEARCH_MANUAL_EVIDENCE in auth_tools
                    and (is_op_drive or (is_tech_q and not evidence_map))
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
                    if needs_mandatory_retrieval:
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

                if not combined_answer and not has_hard_safety_issue:
                    hist_fb = _try_history_fallback()
                    if hist_fb is not None:
                        return hist_fb
                    fb_outcome = _try_contextual_followup_fallback("empty_tool_selection_output")
                    if fb_outcome is not None:
                        return fb_outcome
                    if prepared_draft is None and history_data is None and not ml_fetched_in_turn:
                        no_answer = "Не удалось сформировать подтверждённый ответ на этот вопрос. Уточните запрос."
                        return TurnOutcome(
                            status="insufficient_evidence",
                            chat_id=chat_id,
                            context_version=pinned_cv,
                            final_state=current_state,
                            content=no_answer,
                            sections=build_structured_sections(
                                ml=current_ml, engine_model=engine_model, limitations=[*warnings, no_answer]
                            ),
                            evidence=[],
                            ml=current_ml,
                            policy=current_policy,
                            warnings=[*warnings, no_answer],
                            errors=["empty_tool_selection_output"],
                            trace=trace,
                            ledger_summary=ledger.finalize(final_status="insufficient_evidence"),
                            correlation_id=corr_id,
                        )

                # Fail closed if an operational-driving or technical query still has zero retrieved evidence.
                if needs_mandatory_retrieval and not evidence_map and not has_hard_safety_issue:
                    no_ev_text = (
                        f"Не выполнен поиск подтверждённых фрагментов руководства двигателя {engine_model}; "
                        "без проверенных выдержек руководства ответ не формируется."
                    )
                    sections = build_structured_sections(
                        ml=current_ml,
                        engine_model=engine_model,
                        limitations=[*warnings, no_ev_text],
                        source_conflicts=active_conflicts,
                    )
                    return TurnOutcome(
                        status="insufficient_evidence",
                        chat_id=chat_id,
                        context_version=pinned_cv,
                        final_state=current_state,
                        content=no_ev_text,
                        sections=sections,
                        evidence=[],
                        ml=current_ml,
                        policy=current_policy,
                        history_data=history_data,
                        warnings=[*warnings, no_ev_text],
                        errors=["mandatory_retrieval_missing"],
                        trace=trace,
                        ledger_summary=ledger.finalize(final_status="insufficient_evidence"),
                        correlation_id=corr_id,
                        evidence_guard_triggered=True,
                    )

                # Attach verified chunks for verification even if the model left cited_chunk_ids empty.
                cited_chunks = [evidence_map[cid] for cid in raw_cids if cid in evidence_map]
                if not cited_chunks and retrieved_this_turn and not insufficient_flag:
                    cited_chunks = list(retrieved_this_turn.values())
                cited_chunks = _retain_dual_doc_conflict_chunks(
                    cited_chunks, all_ev_chunks, active_conflicts
                )

                # Build structured sections for VerifierPort.verify_answer preserving full untruncated text.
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
                            text=combined_answer,
                            references=[
                                c.to_ticket_reference(
                                    verbatim_quote=_select_supporting_quote(c, claim_text=combined_answer)
                                )
                                for c in cited_chunks[:2]
                            ],
                            item_kind="check",
                            required_conditions=req_conds,
                        )
                    )
                sections = build_structured_sections(
                    ml=current_ml,
                    engine_model=engine_model,
                    engineering_hypotheses=raw_hyps,
                    manual_checks=manual_checks_for_ver,
                    citations=[
                        c.to_ticket_reference(
                            verbatim_quote=_select_supporting_quote(c, claim_text=combined_answer)
                        )
                        for c in cited_chunks
                    ],
                    limitations=warnings,
                    source_conflicts=active_conflicts,
                )
                sections_for_verifier = _attach_text_for_verification(sections, combined_answer)

                is_pure_history_answer = (
                    (is_hist_q or history_data is not None)
                    and not is_op_drive
                    and not manual_searched_in_turn
                    and not cited_chunks
                    and not bool(_MANUAL_SPEC_KEYWORD_RE.search(cleaned_msg))
                    and not has_hard_safety_issue
                )
                ver: VerificationResult | None = None
                if (
                    not is_pure_history_answer
                    and (cited_chunks or evidence_map or is_op_drive or is_tech_q or has_hard_safety_issue)
                ):
                    ver = self.verifier.verify_answer(
                        engine_model,
                        sections_for_verifier,
                        all_ev_chunks,
                        active_conflicts,
                        ml=current_ml,
                    )

                if has_hard_safety_issue:
                    reason_detail = (
                        f"Неподтверждённые числовые нормы ({', '.join(ungrounded_norms)})"
                        if ungrounded_norms
                        else (
                            "Неподтверждённое разрешение на движение/эксплуатацию"
                            if has_drive_perm
                            else "Нарушение инвариантов достоверности ссылок, статуса заявки или двигателя"
                        )
                    )
                    refusal_text = (
                        f"Неподтверждённый ответ заблокирован: {reason_detail}. "
                        f"Рекомендуется сверка по заводскому руководству двигателя {engine_model}."
                    )
                    guard_sections = build_structured_sections(
                        ml=current_ml,
                        engine_model=engine_model,
                        citations=[
                            evidence_map[c].to_ticket_reference(
                                verbatim_quote=_select_supporting_quote(evidence_map[c])
                            )
                            for c in retrieved_this_turn
                            if c in evidence_map
                        ],
                        limitations=[*warnings, refusal_text],
                        source_conflicts=active_conflicts,
                    )
                    guard_errors = list(
                        dict.fromkeys(
                            [
                                "evidence_guard_rejected",
                                *free_text_safety_errors,
                                *(ver.error_codes if ver is not None else ()),
                            ]
                        )
                    )
                    return TurnOutcome(
                        status="insufficient_evidence",
                        chat_id=chat_id,
                        context_version=pinned_cv,
                        final_state=current_state,
                        content=refusal_text,
                        sections=guard_sections,
                        evidence=all_ev_chunks,
                        ml=current_ml,
                        policy=current_policy,
                        history_data=history_data,
                        warnings=[*warnings, refusal_text],
                        errors=guard_errors,
                        trace=trace,
                        ledger_summary=ledger.finalize(final_status="insufficient_evidence"),
                        correlation_id=corr_id,
                        evidence_guard_triggered=True,
                    )

                if ver is not None and not ver.passed:
                    # Conservative extractive fallback retaining dual-doc conflicts and reverifying synthesized output.
                    trace.fallback_used = True
                    fallback_chunks = _retain_dual_doc_conflict_chunks(
                        cited_chunks or all_ev_chunks, all_ev_chunks, active_conflicts
                    )
                    fb_chunk_map = {c.chunk_id: c for c in fallback_chunks}
                    fb_citations = [
                        c.to_ticket_reference(verbatim_quote=_select_supporting_quote(c))
                        for c in fallback_chunks[:4]
                    ]
                    fb_items: list[GroundedItem] = []
                    if current_ml is not None and fallback_chunks:
                        extracted_fb = self.verifier.extract_verified_checks(
                            engine_model, current_ml, fallback_chunks, active_conflicts
                        )
                        fb_items = [
                            rebound
                            for item in extracted_fb
                            if (rebound := _rebind_grounded_item(item, fb_chunk_map, engine_model=engine_model))
                            is not None
                        ]

                    if not fb_items and fallback_chunks:
                        fb_items = _extract_verbatim_grounded_checks_from_chunks(
                            fallback_chunks, engine_model=engine_model
                        )
                    conflict_disclosure = (
                        _build_conflict_disclosure_text(active_conflicts) if active_conflicts else ""
                    )
                    fb_content = ""
                    fb_lim_notes: list[str] = [*warnings]
                    if is_op_drive and (fb_citations or fallback_chunks):
                        prohib_ref = find_verified_operation_prohibition(
                            fallback_chunks,
                            engine_model=engine_model,
                            capability_port=self.capability_port,
                        )
                        caution_txt = (
                            f"В применимом руководстве указан прямой запрет эксплуатации "
                            f"({prohib_ref.manual}, стр. {prohib_ref.pdf_page})."
                            if prohib_ref is not None
                            else _CANONICAL_OPERATIONAL_CAUTION_TAIL
                        )
                        fb_content = (
                            f"{caution_txt}\n{conflict_disclosure}".strip()
                            if conflict_disclosure
                            else caution_txt
                        )
                        fb_lim_notes.append(caution_txt)
                    elif fb_items:
                        base_fb = " ".join(item.text for item in fb_items)
                        fb_content = (
                            f"{base_fb}\n{conflict_disclosure}".strip()
                            if conflict_disclosure
                            else base_fb
                        )
                        fb_lim_notes.append("Использованы проверенные дословные выдержки руководства.")
                    elif conflict_disclosure:
                        fb_content = conflict_disclosure

                    if conflict_disclosure and conflict_disclosure not in fb_lim_notes:
                        fb_lim_notes.append(conflict_disclosure)

                    if fb_content:
                        fb_sections = build_structured_sections(
                            ml=current_ml,
                            engine_model=engine_model,
                            manual_checks=fb_items,
                            citations=fb_citations,
                            limitations=fb_lim_notes,
                            source_conflicts=active_conflicts,
                        )
                        fb_sections_for_ver = _attach_text_for_verification(fb_sections, fb_content)
                        fb_ver = self.verifier.verify_answer(
                            engine_model,
                            fb_sections_for_ver,
                            all_ev_chunks,
                            active_conflicts,
                            ml=current_ml,
                        )
                        fb_safety = _screen_free_text_safety(
                            fb_content,
                            chunks=fallback_chunks,
                            engine_model=engine_model,
                            engine_group=engine_group,
                            ml=current_ml,
                            session_state=current_state,
                            history_data=history_data,
                        )
                        if fb_ver.passed and not fb_safety:
                            self._assert_fresh_and_not_cancelled(
                                chat_id=chat_id, expected_context_version=pinned_cv, cancel_event=cancel
                            )
                            self._persist_assistant_message(
                                chat_id=chat_id,
                                context_version=pinned_cv,
                                content=fb_content,
                                sections=fb_sections,
                                correlation_id=corr_id,
                            )
                            return TurnOutcome(
                                status="completed",
                                chat_id=chat_id,
                                context_version=pinned_cv,
                                final_state=current_state,
                                content=fb_content,
                                sections=fb_sections,
                                evidence=fallback_chunks,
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
                        refusal_fb = (
                            conflict_disclosure
                            if conflict_disclosure
                            else (
                                f"Недостаточно подтверждённых данных в руководстве {engine_model}; "
                                "неподтверждённый ответ заблокирован."
                            )
                        )
                        return TurnOutcome(
                            status="insufficient_evidence",
                            chat_id=chat_id,
                            context_version=pinned_cv,
                            final_state=current_state,
                            content=refusal_fb,
                            sections=fb_sections,
                            evidence=fallback_chunks,
                            ml=current_ml,
                            policy=current_policy,
                            history_data=history_data,
                            warnings=[*warnings, refusal_fb],
                            errors=list(dict.fromkeys([*ver.error_codes, *fb_ver.error_codes, *fb_safety])),
                            trace=trace,
                            ledger_summary=ledger.finalize(final_status="insufficient_evidence"),
                            correlation_id=corr_id,
                            evidence_guard_triggered=True,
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
                        evidence=fallback_chunks,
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
                if is_op_drive and not insufficient_flag and cited_chunks:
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
                    history_data=effective_history_data if (is_hist_q or history_data is not None) else history_data,
                    warnings=warnings,
                    trace=trace,
                    ledger_summary=ledger.finalize(final_status=final_status),
                    correlation_id=corr_id,
                )

            # Max rounds exhausted cleanly.
            hist_fb = _try_history_fallback()
            if hist_fb is not None:
                return hist_fb
            fb_outcome = _try_contextual_followup_fallback("max_rounds_reached")
            if fb_outcome is not None:
                return fb_outcome
            fallback_txt = "Достигнут лимит шагов подбора инструментов; повторите уточнённый запрос."
            sections = build_structured_sections(
                ml=current_ml,
                engine_model=engine_model,
                citations=[
                    c.to_ticket_reference(verbatim_quote=_select_supporting_quote(c))
                    for c in list(evidence_map.values())[:3]
                ],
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
            current_state = self._transition_to_service_error_if_fetching(
                chat_id=chat_id, expected_context_version=pinned_cv
            )
            err_s = TelemetrySanitizer.redact_text(str(exc))
            sections = build_structured_sections(
                ml=current_ml,
                engine_model=engine_model,
                limitations=[*warnings, f"Превышено время ожидания: {err_s}"],
                source_conflicts=active_conflicts,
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
        except EgressBlockedError as exc:
            current_state = self._transition_to_service_error_if_fetching(
                chat_id=chat_id, expected_context_version=pinned_cv
            )
            err_s = TelemetrySanitizer.redact_text(str(exc))
            sections = build_structured_sections(
                ml=current_ml,
                engine_model=engine_model,
                limitations=[*warnings, err_s],
                source_conflicts=active_conflicts,
            )
            return TurnOutcome(
                status="blocked_policy",
                chat_id=chat_id,
                context_version=pinned_cv,
                final_state=current_state,
                content="Внешний вызов LLM заблокирован политикой безопасности (egress).",
                sections=sections,
                evidence=list(evidence_map.values()),
                ml=current_ml,
                policy=current_policy,
                warnings=[*warnings, err_s],
                errors=["egress_blocked"],
                trace=trace,
                ledger_summary=ledger.finalize(final_status="egress_blocked"),
                correlation_id=corr_id,
                evidence_guard_triggered=True,
            )
        except BudgetExhaustedError as exc:
            current_state = self._transition_to_service_error_if_fetching(
                chat_id=chat_id, expected_context_version=pinned_cv
            )
            err_s = TelemetrySanitizer.redact_text(str(exc))
            sections = build_structured_sections(
                ml=current_ml,
                engine_model=engine_model,
                limitations=[*warnings, err_s],
                source_conflicts=active_conflicts,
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
        except LLMSchemaError as exc:
            current_state = self._transition_to_service_error_if_fetching(
                chat_id=chat_id, expected_context_version=pinned_cv
            )
            err_s = TelemetrySanitizer.redact_text(str(exc))
            sections = build_structured_sections(
                ml=current_ml,
                engine_model=engine_model,
                limitations=[*warnings, f"Некорректный формат ответа LLM: {err_s}"],
                source_conflicts=active_conflicts,
            )
            return TurnOutcome(
                status="error",
                chat_id=chat_id,
                context_version=pinned_cv,
                final_state=current_state,
                content="Ответ языковой модели отклонён проверкой структуры; повторите запрос.",
                sections=sections,
                evidence=list(evidence_map.values()),
                ml=current_ml,
                policy=current_policy,
                warnings=[*warnings, err_s],
                errors=["llm_schema_error"],
                trace=trace,
                ledger_summary=ledger.finalize(final_status="schema_error"),
                correlation_id=corr_id,
                evidence_guard_triggered=True,
            )
        except (LLMUnavailableError, LLMError) as exc:
            current_state = self._transition_to_service_error_if_fetching(
                chat_id=chat_id, expected_context_version=pinned_cv
            )
            err_s = TelemetrySanitizer.redact_text(str(exc))
            sections = build_structured_sections(
                ml=current_ml,
                engine_model=engine_model,
                limitations=[*warnings, f"Сервис LLM недоступен: {err_s}"],
                source_conflicts=active_conflicts,
            )
            return TurnOutcome(
                status="error",
                chat_id=chat_id,
                context_version=pinned_cv,
                final_state=current_state,
                content="Сервис языковой модели временно недоступен; повторите запрос позже.",
                sections=sections,
                evidence=list(evidence_map.values()),
                ml=current_ml,
                policy=current_policy,
                warnings=[*warnings, err_s],
                errors=["llm_unavailable" if isinstance(exc, LLMUnavailableError) else type(exc).__name__],
                trace=trace,
                ledger_summary=ledger.finalize(final_status="llm_unavailable"),
                correlation_id=corr_id,
            )
