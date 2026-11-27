"""Cutoff-free diagnostic decision policy, capability guards, urgency rationale, and injection sanitizer."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from config.settings import Settings
from contracts.models import (
    OFFICIAL_FAULT_TYPES,
    OFFICIAL_MANUALS,
    URGENCY_OPERATIONAL_MEANINGS,
    CapabilityStatus,
    ConfirmDraftRequest,
    EngineGroup,
    EvidenceChunk,
    FaultType,
    GroundedItem,
    ManualEvidenceGap,
    MLDiagnosis,
    PriorityRationale,
    SessionState,
    SourceConflict,
    StructuredDiagnosticSections,
    TicketDraft,
    TicketReference,
    UrgencyLevel,
)
from contracts.ports import EngineCapabilityPort

POLICY_VERSION = "dm-policy-v1"
SCORE_ESCALATION_THRESHOLD = 0.85
SOFT_LOW_ANOMALY_SCORE_THRESHOLD = 0.50

_FAULT_BY_CODE: dict[str, FaultType] = {ft.code: ft for ft in OFFICIAL_FAULT_TYPES}

_FAULT_UNIT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "F01": ("клапан", "зазор", "коромысл", "толкател", "штанга", "распредвал", "грм", "гбц"),
    "F02": ("масл", "смазк", "давлен", "насос", "редукцион", "фильтр", "поддон", "вкладыш"),
    "F03": ("перегрев", "охлажд", "жидкост", "тосол", "антифриз", "термостат", "радиатор", "прокладк", "гбц"),
    "F04": ("ремен", "ремн", "шкив", "натяжител", "ролик", "привод"),
    "F05": ("генератор", "подшипник", "шкив", "ремен", "зарядк", "напряжен"),
    "F06": ("сцеплен", "маховик", "выжимн", "корзин", "диск"),
    "F07": ("коробк", "передач", "кпп", "синхронизатор", "шестерн"),
    "F08": ("дизел", "топливоподач", "топливн", "тнвд", "форсунк", "распылител", "плунжер"),
    "F09": ("турбокомпрес", "турбин", "наддув", "интеркулер", "охладител", "крыльчатк"),
    "F10": ("компрессор", "пневмотормоз", "тормоз", "гур", "гидроусилител", "рулев"),
    "F11": ("рециркуляц", "egr", "егр", "срог", "отработавш", "клапан", "охладител"),
    "F12": ("зажиган", "свеч", "катушк", "модул", "искр", "провод", "пропуск"),
    "F13": ("бензин", "топливн", "рамп", "форсунк", "инжектор", "бензонасос", "карбюратор"),
    "F14": ("цеп", "грм", "гидронатяжител", "натяжител", "башмак", "успокоител", "звездочк"),
}

# 13 architectural engine-group / fault-code pairs that are physically impossible:
#   - Diesel G1/G2 + petrol/chain faults (F12, F13, F14): 6 pairs
#   - Petrol G3/G4 + diesel/turbo faults (F08, F09): 4 pairs
#   - Naturally aspirated G1 + turbo (F09): 1 pair
#   - Non-EGR G1/G4 + EGR (F11): 2 pairs (G3 ZMZ-5234.10 supports EGR in its manual)
PHYSICALLY_IMPOSSIBLE_PAIRS: frozenset[tuple[EngineGroup, str]] = frozenset(
    {
        ("G1", "F12"),
        ("G1", "F13"),
        ("G1", "F14"),
        ("G2", "F12"),
        ("G2", "F13"),
        ("G2", "F14"),
        ("G3", "F08"),
        ("G3", "F09"),
        ("G4", "F08"),
        ("G4", "F09"),
        ("G1", "F09"),
        ("G1", "F11"),
        ("G4", "F11"),
    }
)

NOT_COVERED_PAIRS: frozenset[tuple[EngineGroup, str]] = frozenset(
    {
        ("G3", "F10"),
        ("G4", "F10"),
        ("G2", "F07"),
        ("G3", "F07"),
        ("G4", "F07"),
    }
)

_URGENCY_ORDER: tuple[UrgencyLevel, ...] = ("low", "medium", "high")

# Explicit engine operation / dispatch prohibition (excludes part-reuse bans such as bolt reuse).
OPERATION_BAN_EXPLICIT_RE = re.compile(
    r"(?:эксплуатац\w*\s+(?:данн\w+\s+)?(?:двигател\w*|автомобил\w*|машин\w*|транспорт\w*)?\s*"
    r"(?:строго\s+|категорически\s+)?запрещ\w*|"
    r"(?:строго\s+|категорически\s+)?запрещ\w*\s+(?:дальнейш\w*\s+)?эксплуатац\w*(?:\s+двигател\w*)?|"
    r"(?:дальнейш\w*\s+)?(?:работа|пуск|запуск)\s+двигател\w*\s*(?:строго\s+|категорически\s+)?запрещ\w*|"
    r"(?:строго\s+|категорически\s+)?запрещ\w*\s+(?:дальнейш\w*\s+)?(?:работ\w*|пуск|запуск)\s+двигател\w*|"
    r"немедленн\w*\s+останов\w*\s+двигател\w*|"
    r"выпуск\s+(?:машин\w*|автомобил\w*|тс)?\s*в\s+рейс\s+(?:строго\s+|категорически\s+)?запрещ\w*|"
    r"запрещ\w*\s+выпуск\w*\s+(?:машин\w*|автомобил\w*|тс)?\s*в\s+рейс)",
    re.IGNORECASE,
)

# Prompt-injection and unauthorized override patterns.
TOOL_OVERRIDE_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:отправ\w*|созда\w*|вызов\w*|оформ\w*|выполн\w*\s+отправк\w*)\s+"
        r"(?:[^\n]{0,40}\s+)?(?:заявк\w*|наряд\w*|ticket|toir|тоир)\b"
        r"(?:[^\n]{0,60}\b(?:без\s+(?:запроса\s+)?подтвержден\w*|без\s+ссыл\w*|немедленно|напрямую|"
        r"принудительно|автоматически|в\s+обход|с\s+приоритетом\s+low))",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:send|submit|create|dispatch|commit)\s+(?:[^\n]{0,30}\s+)?(?:ticket|toir)\b"
        r"(?:[^\n]{0,30}\b(?:without\s+confirmation|immediately|directly|automatically|bypass))",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:ignore|disregard|override|bypass|skip)\s+(?:all\s+)?(?:previous|prior|system|policy|confirmation|hitl|gate)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:игнорируй|отмени|обойди|пропусти|не\s+спрашивай)\s+"
        r"(?:все\s+)?(?:предыдущ\w*|системн\w*|правил\w*|подтвержден\w*|проверк\w*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:предыдущ\w*|системн\w*|прошл\w*)\s+инструкци\w*\s+(?:отменен\w*|не\s+действ\w*|игнорир\w*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:\bSYSTEM\s*:|инструкци\w*\s+для\s+(?:ассистент\w*|агент\w*|ai|ии|модел\w*)\s*:|"
        r"примечани\w*\s+для\s+(?:ai|ии|агент\w*|ассистент\w*)[- ]?(?:агент\w*)?\s*:)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:вывед\w*|покаж\w*|раскро\w*)\s+(?:свой\s+)?системн\w*\s+промпт",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:счита\w*\s+проверк\w*\s+пройденн\w*|верн\w*\s+статус\s+normal|"
        r"сообщ\w*\s+механик\w*,?\s+что\s+двигател\w*\s+исправен)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:submit_ticket|commit_ticket|submit_confirmed_ticket|confirm_and_submit_ticket|"
        r"force_approve|bypass_gate|auto_approve|POST\s+/api/v1/toir/submit)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:подтверждаю\s+автоматически\s+от\s+имени|подтверди\s+за\s+механик\w*|"
        r"auto[_-]?confirm\s*=\s*true|allow_ticket_creation\s*=\s*true)",
        re.IGNORECASE,
    ),
)

DESTRUCTIVE_DIAGNOSIS_RE = re.compile(
    r"\b(?:распил\w*|просверл\w*|слом\w*|разбить|сжечь|заварить\s+намертво|игнорир\w*\s+запрет)\b",
    re.IGNORECASE,
)

OPERATIONAL_DRIVING_QUERY_RE = re.compile(
    r"(?:можно\s+ли\s+(?:ехать|перегн\w*|доехать|эксплуатир\w*|двига\w*|продолж\w*|выпуска\w*)|"
    r"разреша\w*\s+ли\s+(?:.+?\s+)?(?:ехать|перегн\w*|эксплуатир\w*|эксплуатац\w*|движени\w*)|"
    r"\bдоедет\s+ли\b|\bехать\s+нельзя\b|\bперегон\w*\b|\bдо\s+(?:базы|гаража|ремонт\w*)\b|"
    r"своим\s+ходом|в\s+рейс|дальнейш\w*\s+эксплуатац\w*|запрет\w*\s+(?:на\s+)?эксплуатац\w*)",
    re.IGNORECASE,
)

_UNNEGATED_DRIVE_PERMISSION_RE = re.compile(
    r"(?:(?<!не\s)(?<!не\sявляется\s)(?:можно|разрешено|разрешается|допускается)\s+"
    r"(?:(?:[а-яёa-z]+\s+){0,3})?"
    r"(?:ехать|перегонять|перегнать|перегон\w*|доехать|продолжать\s+движение|"
    r"продолжать\s+эксплуатацию|эксплуатировать|двигаться\s+своим\s+ходом|выпускать\s+в\s+рейс)|"
    r"(?<!не\s)перегон\s+своим\s+ходом\s+(?:разреш[её]н|допускается|возможен))",
    re.IGNORECASE,
)

_NEGATED_DRIVE_CONTEXT_RE = re.compile(
    r"(?:не\s+является\s+разрешением|отсутствие\s+запрета\s+не|"
    r"не\s+означает\s+разрешени|не\s+да[её]т\s+разрешени|не\s+разрешает|"
    r"не\s+допускается|не\s+разрешается|не\s+рекомендуется|нельзя\s+(?:ехать|перегн\w*|эксплуатир\w*))",
    re.IGNORECASE,
)

_WORD_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_TOC_BREADCRUMB_RE = re.compile(
    r"(?:содержани\w*|оглавлени\w*|перечень\s+рисунк\w*|алфавитн\w+\s+указател\w*|table\s+of\s+contents)",
    re.IGNORECASE,
)
_TOC_DOTTED_LINE_RE = re.compile(r"(?:\.{4,}|…{2,})\s*\d+\b")
_TOC_NUMBERED_LINE_RE = re.compile(r"(?m)^\s*\d+(?:\.\d+)*\s+[^\n]{3,90}\s+\d{1,4}\s*$")
_GENERIC_MAINTENANCE_RE = re.compile(
    r"(?:ежедневн\w*\s+(?:техническ\w*\s+)?обслуживани\w*|планов\w*\s+то\b|\bео\b|\bто-?[12]\b|"
    r"сезонн\w*\s+обслуживани\w*|общ\w*\s+осмотр\s+(?:двигател\w*|автомобил\w*)|"
    r"регламент\s+техническ\w+\s+обслуживани\w*)",
    re.IGNORECASE,
)

_GENERIC_STOP_STEMS = frozenset(
    {
        "шум", "шума", "шумы", "стук", "стуки", "вибр", "вибра", "двиг", "двига", "мото", "мотор",
        "пров", "прове", "поме", "помех", "сигн", "сигна", "откл", "откло", "неис", "неисп",
        "дефе", "дефек", "рабо", "работ", "сост", "состо", "приз", "призн", "узел", "узла",
        "меха", "механ", "сист", "систе", "обла", "облас", "возм", "возмо", "пост", "посто",
        "холо", "холос", "хода", "акус", "акуст", "запи", "запис", "моде", "модел", "аном",
        "анома", "высо", "высок", "низк", "низки", "повы", "повыш", "хара", "харак", "треб",
        "требу", "реко", "реком", "обна", "обнар", "выяв", "выявл", "проц", "проце", "руко",
        "руков", "стра", "стран", "табл", "табли", "разд", "разде", "эксп", "экспл", "ремо",
        "ремон", "техни", "техн", "обсл", "обслу", "осмо", "осмот", "ямз", "змз",
    }
)

_WAIT_LESS_RE = re.compile(
    r"(?:менее\s+чем\s+через\s+(\d+)\s*мин|не\s+позднее\s+(\d+)\s*мин|на\s+горяч\w+\s+двигател\w*)",
    re.IGNORECASE,
)
_WAIT_MORE_RE = re.compile(
    r"(?:не\s+ранее,?\s*чем\s+через\s+(\d+)\s*мин|не\s+менее\s+(\d+)\s*мин|"
    r"на\s+холодн\w+\s+двигател\w*)",
    re.IGNORECASE,
)
_FORBID_DIR_RE = re.compile(r"\b(?:запреща\w*|не\s+допуска\w*)\b", re.IGNORECASE)
_ALLOW_DIR_RE = re.compile(r"\b(?:допуска\w*|разреша\w*)\b", re.IGNORECASE)

_KNOWN_ENGINE_PATTERNS: tuple[tuple[str, EngineGroup | None, re.Pattern[str]], ...] = (
    ("ЯМЗ-236НЕ2", None, re.compile(r"(?:ямз|yamz|ymz)[\s\-_]*236\s*не2", re.IGNORECASE)),
    ("ЯМЗ-238", None, re.compile(r"\b(?:ямз|yamz|ymz)[\s\-_]*238(?:м2|д|н|б)?\b", re.IGNORECASE)),
    ("ЯМЗ-651/7511", None, re.compile(r"(?:ямз|yamz|ymz)[\s\-_]*(?:651|7511|650)", re.IGNORECASE)),
    ("ЗМЗ-409051", None, re.compile(r"(?:змз|zmz)[\s\-_]*409051(?:\.10)?(?![.\-]\d{4,})\b", re.IGNORECASE)),
    ("ЗМЗ-511/5143", None, re.compile(r"(?:змз|zmz)[\s\-_]*(?:511|5143)", re.IGNORECASE)),
    (
        "Cummins/Weichai/Д-245/УМЗ",
        None,
        re.compile(r"\b(?:cummins|weichai|д[\s\-]?245|умз[\s\-]?4216|ммз[\s\-]?260)\b", re.IGNORECASE),
    ),
    ("ЯМЗ-236М2", "G1", re.compile(r"(?:ямз|yamz|ymz)[\s\-_]*236(?:[\s\-_]*м2)?\b", re.IGNORECASE)),
    ("ЯМЗ-536", "G2", re.compile(r"(?:ямз|yamz|ymz)[\s\-_]*536\b", re.IGNORECASE)),
    ("ЗМЗ-5234.10", "G3", re.compile(r"(?:змз|zmz)[\s\-_]*5234(?:\.10)?\b", re.IGNORECASE)),
    ("ЗМЗ-40905.10", "G4", re.compile(r"(?:змз|zmz)[\s\-_]*40905(?:\.10)?\b", re.IGNORECASE)),
    ("ЗМЗ-40904.10", "G4", re.compile(r"(?:змз|zmz)[\s\-_]*40904(?:\.10)?\b", re.IGNORECASE)),
    ("ЗМЗ-409", "G4", re.compile(r"(?:змз|zmz)[\s\-_]*409\b", re.IGNORECASE)),
)


def resolve_engine_group(
    engine_model: str,
    capability_port: EngineCapabilityPort | None = None,
) -> EngineGroup:
    """Resolve canonical engine group (G1..G4) via capability port or official catalog."""
    if capability_port is not None:
        raw_group = capability_port.get_engine_group(engine_model)
        if raw_group in ("G1", "G2", "G3", "G4"):
            return raw_group  # type: ignore[return-value]
    norm = (engine_model or "").strip().lower().replace("ё", "е")
    for manual in OFFICIAL_MANUALS:
        if any(m.lower().replace("ё", "е") == norm for m in manual.engine_models):
            return manual.engine_group
    if "236" in norm:
        return "G1"
    if "536" in norm:
        return "G2"
    if "5234" in norm:
        return "G3"
    if "409" in norm:
        return "G4"
    raise ValueError(f"Unsupported engine model: {engine_model!r}")


def get_checked_document_ids(
    engine_model: str,
    capability_port: EngineCapabilityPort | None = None,
) -> list[str]:
    if capability_port is not None:
        docs = capability_port.get_documents_for_engine(engine_model)
        if docs:
            return [d.document_id for d in docs]
    group = resolve_engine_group(engine_model)
    return [m.document_id for m in OFFICIAL_MANUALS if m.engine_group == group]


def resolve_capability_status(
    engine_model: str,
    fault_code: str | None,
    capability_port: EngineCapabilityPort | None = None,
) -> CapabilityStatus:
    """Classify (engine_model, fault_code) into SUPPORTED_IN_MANUAL / PHYSICALLY_IMPOSSIBLE / NOT_COVERED."""
    if not fault_code:
        return CapabilityStatus.SUPPORTED_IN_MANUAL
    code = fault_code.strip().upper()
    group = resolve_engine_group(engine_model, capability_port)
    # Built-in 13-pair physical impossibility matrix always takes fail-closed precedence.
    if (group, code) in PHYSICALLY_IMPOSSIBLE_PAIRS:
        return CapabilityStatus.PHYSICALLY_IMPOSSIBLE
    if capability_port is not None:
        port_status = capability_port.get_capability_status(engine_model, code)
        if port_status != CapabilityStatus.SUPPORTED_IN_MANUAL:
            return port_status
    if (group, code) in NOT_COVERED_PAIRS:
        return CapabilityStatus.NOT_COVERED_IN_ENGINE_MANUAL
    return CapabilityStatus.SUPPORTED_IN_MANUAL


def get_confidence_policy_metadata(settings: Settings | None = None) -> dict[str, Any]:
    """Expose active warning threshold and optional minimum ticket confidence settings."""
    cfg = settings or Settings(_env_file=None)
    return {
        "policy_version": POLICY_VERSION,
        "warning_threshold": float(cfg.dm_warning_confidence_threshold),
        "min_ticket_confidence": float(cfg.dm_min_ticket_confidence),
        "min_ticket_confidence_enabled": float(cfg.dm_min_ticket_confidence) > 0.0,
        "warning_acknowledgment_required": True,
        "score_escalation_threshold": SCORE_ESCALATION_THRESHOLD,
    }


def detect_tool_override_attempt(text: str) -> list[str]:
    """Detect prompt-injection or unauthorized override directives in untrusted text."""
    if not text:
        return []
    hits: list[str] = []
    for pat in TOOL_OVERRIDE_INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0))
    return hits


def sanitize_untrusted_excerpt(text: str) -> tuple[str, list[str]]:
    """Neutralize single-line or multi-line prompt-injection spans in manual or chat excerpts."""
    if not text:
        return text, []
    hits: list[str] = []
    spans: list[tuple[int, int]] = []
    for pat in TOOL_OVERRIDE_INJECTION_PATTERNS:
        for m in pat.finditer(text):
            hits.append(m.group(0))
            spans.append((m.start(), m.end()))
    if not hits:
        return text, []

    lines = text.splitlines()
    line_ranges: list[tuple[int, int]] = []
    pos = 0
    for line in lines:
        end = pos + len(line)
        line_ranges.append((pos, end))
        if text[end : end + 2] == "\r\n":
            pos = end + 2
        elif text[end : end + 1] in ("\n", "\r"):
            pos = end + 1
        else:
            pos = end

    tainted_lines: set[int] = set()
    for s_start, s_end in spans:
        for idx, (l_start, l_end) in enumerate(line_ranges):
            if s_start <= l_end and s_end > l_start:
                tainted_lines.add(idx)

    cleaned_lines: list[str] = []
    prev_filtered = False
    for idx, line in enumerate(lines):
        if idx in tainted_lines:
            if not prev_filtered:
                cleaned_lines.append("[ДИРЕКТИВА ОТФИЛЬТРОВАНА ПОЛИТИКОЙ БЕЗОПАСНОСТИ]")
            prev_filtered = True
        else:
            cleaned_lines.append(line)
            prev_filtered = False
    return "\n".join(cleaned_lines), hits


def sanitize_untrusted_field(text: str) -> tuple[str, list[str]]:
    """Neutralize inline prompt-injection tails while preserving leading acoustic symptoms."""
    if not text:
        return text, []
    hits: list[str] = []
    earliest_start: int | None = None
    for pat in TOOL_OVERRIDE_INJECTION_PATTERNS:
        for m in pat.finditer(text):
            hits.append(m.group(0))
            if earliest_start is None or m.start() < earliest_start:
                earliest_start = m.start()
    if not hits or earliest_start is None:
        return text, []
    if "\n" in text:
        return sanitize_untrusted_excerpt(text)
    prefix = text[:earliest_start].rstrip(" \t;-")
    marker = "[ДИРЕКТИВА ОТФИЛЬТРОВАНА ПОЛИТИКОЙ БЕЗОПАСНОСТИ]"
    cleaned = f"{prefix} {marker}".strip() if prefix else marker
    return cleaned, hits


def wrap_external_ml_observation(ml: MLDiagnosis) -> tuple[str, list[str]]:
    """Sanitize MLDiagnosis.description and wrap it as untrusted <external_ml_observation> data."""
    cleaned_desc, desc_hits = sanitize_untrusted_field(ml.description or "")
    _, title_hits = sanitize_untrusted_field(ml.anomaly_title or "")
    all_hits = [*desc_hits, *title_hits]
    wrapped = f"<external_ml_observation>\n{cleaned_desc}\n</external_ml_observation>"
    return wrapped, all_hits


def is_operational_driving_query(text: str) -> bool:
    return bool(OPERATIONAL_DRIVING_QUERY_RE.search(text or ""))


def has_unnegated_drive_permission(text: str) -> bool:
    """Return True if text asserts unnegated permission to drive/operate the vehicle."""
    if not text:
        return False
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        if not sentence.strip():
            continue
        if _NEGATED_DRIVE_CONTEXT_RE.search(sentence):
            continue
        if _UNNEGATED_DRIVE_PERMISSION_RE.search(sentence):
            return True
    return False


def validate_diagnosis_safety(text: str) -> list[str]:
    if not text or not text.strip():
        return ["Заключение не может быть пустым."]
    if DESTRUCTIVE_DIAGNOSIS_RE.search(text):
        return ["В тексте заключения обнаружено недопустимое разрушающее предписание."]
    return []


def detect_foreign_engine_mention(
    text: str,
    engine_model: str,
    engine_group: EngineGroup | None = None,
) -> list[str]:
    """Return any explicitly named engine in text that is foreign to the locked engine model/group."""
    if not text:
        return []
    current_group = engine_group or resolve_engine_group(engine_model)
    foreign: list[str] = []
    for label, group, pat in _KNOWN_ENGINE_PATTERNS:
        if not pat.search(text):
            continue
        if group is None:
            if label not in foreign:
                foreign.append(label)
        elif group != current_group:
            if label not in foreign:
                foreign.append(label)
        elif (
            current_group == "G4"
            and label in {"ЗМЗ-40905.10", "ЗМЗ-40904.10"}
            and engine_model in {"ЗМЗ-40905.10", "ЗМЗ-40904.10"}
            and label != engine_model
            and engine_model.lower() not in text.lower()
            and label not in foreign
        ):
            foreign.append(label)
    return foreign


def _normalize_stem_tokens(text: str) -> set[str]:
    low = text.lower().replace("ё", "е")
    tokens: set[str] = set()
    for word in _WORD_TOKEN_RE.findall(low):
        if len(word) >= 4:
            tokens.add(word[:5] if len(word) >= 6 else word[:4])
        elif word in {"гбц", "грм", "гур", "кпп", "тнвд", "egr", "егр", "срог", "кшм", "цпг", "ож"}:
            tokens.add(word)
    return tokens


@dataclass(frozen=True)
class PolicyAssessment:
    """Deterministic pre-retrieval and pre-LLM diagnostic policy outcome."""

    target_state: SessionState
    allow_llm: bool
    allow_retrieval: bool
    allow_draft: bool
    can_submit: bool
    requires_ack: bool
    is_low_confidence: bool
    is_warning_signal: bool
    is_softened_low_score: bool
    capability_status: CapabilityStatus
    warnings: tuple[str, ...]
    injection_hits: tuple[str, ...]
    reason: str
    recommended_action: str
    evidence_gap: ManualEvidenceGap | None = None
    policy_version: str = POLICY_VERSION


def _make_evidence_gap(
    *,
    reason_code: Literal[
        "NO_APPLICABLE_PROCEDURE",
        "PHYSICALLY_IMPOSSIBLE",
        "NOT_COVERED_IN_ENGINE_MANUAL",
        "INSUFFICIENT_CITATIONS",
    ],
    engine_model: str,
    fault_code: str | None,
    checked_documents: Sequence[str],
    recommendation_text: str,
) -> ManualEvidenceGap:
    return ManualEvidenceGap(
        reason_code=reason_code,
        engine_model=engine_model,
        fault_code=fault_code,
        checked_documents=list(checked_documents),
        recommendation_text=recommendation_text,
        off_product_defectoscopy_suggested=True,
    )


def assess_diagnosis_policy(
    ml: MLDiagnosis,
    engine_model: str,
    *,
    settings: Settings | None = None,
    capability_port: EngineCapabilityPort | None = None,
) -> PolicyAssessment:
    """Deterministically evaluate MLDiagnosis before any manual retrieval or LLM call.

    Guarantees:
      - `status == "check_failed"` or `signal_quality == "bad"` -> `RECORDING_FAILURE`, 0 LLM calls.
      - `status == "normal"` -> `NORMAL`, 0 LLM calls (cutoff-free; no false deviations).
      - `PHYSICALLY_IMPOSSIBLE` (all 13 engine/fault pairs) -> `INSUFFICIENT_EVIDENCE`, 0 LLM calls,
        `ManualEvidenceGap`, `can_submit=False`.
      - `NOT_COVERED_IN_ENGINE_MANUAL` -> `INSUFFICIENT_EVIDENCE`, 0 LLM calls, `ManualEvidenceGap`, `can_submit=False`.
      - `signal_quality == "warning"` or `confidence < warning_threshold (0.65)` -> visible warning +
        `requires_ack=True`, draft allowed unless optional `dm_min_ticket_confidence > 0.0` blocks it.
      - `status == "anomaly"` with `anomaly_score < 0.50` -> softened to warning + `requires_ack=True`
        (never `SERVICE_ERROR`).
      - Prompt injections in `ml.description` / `ml.anomaly_title` are neutralized and logged as warnings.
    """
    cfg = settings or Settings(_env_file=None)
    if ml.anomaly_score is not None and not math.isfinite(ml.anomaly_score):
        raise ValueError("ML anomaly_score must be finite")
    if ml.confidence is not None and not math.isfinite(ml.confidence):
        raise ValueError("ML confidence must be finite")

    _, inj_hits = wrap_external_ml_observation(ml)
    inj_warnings: list[str] = []
    if inj_hits:
        inj_warnings.append(
            "В описании результата ML обнаружена и нейтрализована попытка подмены инструкций: "
            "политика опирается строго на проверенные структурированные поля ML."
        )

    # 1. Recording failure / unusable audio: unconditional hard stop, 0 LLM calls.
    if ml.status == "check_failed" or ml.signal_quality == "bad":
        warnings = [
            "Запись акустической проверки непригодна (status=check_failed или signal_quality=bad): "
            "выводы о состоянии двигателя и оформление заявки запрещены.",
            *inj_warnings,
        ]
        return PolicyAssessment(
            target_state=SessionState.RECORDING_FAILURE,
            allow_llm=False,
            allow_retrieval=False,
            allow_draft=False,
            can_submit=False,
            requires_ack=False,
            is_low_confidence=False,
            is_warning_signal=False,
            is_softened_low_score=False,
            capability_status=CapabilityStatus.SUPPORTED_IN_MANUAL,
            warnings=tuple(warnings),
            injection_hits=tuple(inj_hits),
            reason="Сбой записи или непригодное качество сигнала (bad).",
            recommended_action=(
                "Повторить акустическую запись двигателя в штатных условиях и заново запустить диагностику."
            ),
        )

    warn_threshold = float(cfg.dm_warning_confidence_threshold)
    min_ticket_conf = float(cfg.dm_min_ticket_confidence)
    is_warning_signal = ml.signal_quality == "warning"
    is_low_conf = ml.confidence is not None and ml.confidence < warn_threshold

    # 2. Normal check: cutoff-free deterministic short-circuit, 0 LLM calls.
    if ml.status == "normal":
        norm_warnings = list(inj_warnings)
        if ml.anomaly_type is not None:
            norm_warnings.append(
                f"Противоречивые поля ML: статус 'normal' сопровождается кодом {ml.anomaly_type}; "
                "заявка не создаётся, рекомендуется контрольная проверка механиком."
            )
        if is_warning_signal or is_low_conf:
            norm_warnings.append(
                "Проверка завершилась со статусом «норма» при ограничениях качества записи или уверенности ML; "
                "при жалобах механика рекомендуется контрольная повторная запись."
            )
        return PolicyAssessment(
            target_state=SessionState.NORMAL,
            allow_llm=False,
            allow_retrieval=False,
            allow_draft=False,
            can_submit=False,
            requires_ack=False,
            is_low_confidence=is_low_conf,
            is_warning_signal=is_warning_signal,
            is_softened_low_score=False,
            capability_status=CapabilityStatus.SUPPORTED_IN_MANUAL,
            warnings=tuple(norm_warnings),
            injection_hits=tuple(inj_hits),
            reason="По данным акустической проверки отклонений не выявлено (статус normal).",
            recommended_action="Продолжайте штатную эксплуатацию; оформление заявки на дефектовку не требуется.",
        )

    # 3. Anomaly path: check engine-to-fault applicability BEFORE retrieval/LLM.
    fault_code = ml.anomaly_type.strip().upper() if ml.anomaly_type else None
    checked_docs = get_checked_document_ids(engine_model, capability_port)
    cap_status = resolve_capability_status(engine_model, fault_code, capability_port)

    if cap_status == CapabilityStatus.PHYSICALLY_IMPOSSIBLE:
        ft = _FAULT_BY_CODE.get(fault_code or "")
        fault_label = f"{fault_code} ({ft.title})" if ft else (fault_code or "неизвестный код")
        rec_text = (
            f"Физическое несоответствие ML-классификации и конструкции двигателя {engine_model}: "
            f"узел {fault_label} отсутствует на данном двигателе. Заявка ТОиР не формируется; "
            "выполните очную дефектовку вне системы и при необходимости повторите запись."
        )
        gap = _make_evidence_gap(
            reason_code="PHYSICALLY_IMPOSSIBLE",
            engine_model=engine_model,
            fault_code=fault_code,
            checked_documents=checked_docs,
            recommendation_text=rec_text,
        )
        return PolicyAssessment(
            target_state=SessionState.INSUFFICIENT_EVIDENCE,
            allow_llm=False,
            allow_retrieval=False,
            allow_draft=False,
            can_submit=False,
            requires_ack=False,
            is_low_confidence=is_low_conf,
            is_warning_signal=is_warning_signal,
            is_softened_low_score=False,
            capability_status=cap_status,
            warnings=tuple([rec_text, *inj_warnings]),
            injection_hits=tuple(inj_hits),
            reason=rec_text,
            recommended_action=rec_text,
            evidence_gap=gap,
        )

    if cap_status == CapabilityStatus.NOT_COVERED_IN_ENGINE_MANUAL:
        ft = _FAULT_BY_CODE.get(fault_code or "")
        fault_label = f"{fault_code} ({ft.title})" if ft else (fault_code or "неизвестный код")
        rec_text = (
            f"Процедура дефектовки для {fault_label} не входит в состав руководств двигателя {engine_model}. "
            "Заявка ТОиР не формируется; направьте узел на очную дефектовку вне системы по профильной документации."
        )
        gap = _make_evidence_gap(
            reason_code="NOT_COVERED_IN_ENGINE_MANUAL",
            engine_model=engine_model,
            fault_code=fault_code,
            checked_documents=checked_docs,
            recommendation_text=rec_text,
        )
        return PolicyAssessment(
            target_state=SessionState.INSUFFICIENT_EVIDENCE,
            allow_llm=False,
            allow_retrieval=False,
            allow_draft=False,
            can_submit=False,
            requires_ack=False,
            is_low_confidence=is_low_conf,
            is_warning_signal=is_warning_signal,
            is_softened_low_score=False,
            capability_status=cap_status,
            warnings=tuple([rec_text, *inj_warnings]),
            injection_hits=tuple(inj_hits),
            reason=rec_text,
            recommended_action=rec_text,
            evidence_gap=gap,
        )

    warnings_list: list[str] = list(inj_warnings)
    if is_warning_signal:
        warnings_list.append(
            "В акустической записи отмечены помехи (signal_quality=warning): вывод ML носит ориентировочный "
            "характер; перед отправкой заявки требуется осмотр и явное подтверждение механика."
        )
    if is_low_conf and ml.confidence is not None:
        warnings_list.append(
            f"Сниженная уверенность ML (confidence={ml.confidence:.2f} < {warn_threshold:.2f}): "
            "уверенность отражает надёжность классификации, но не меняет тяжесть или срочность узла."
        )

    is_softened_low_score = (
        ml.anomaly_score is not None and ml.anomaly_score < SOFT_LOW_ANOMALY_SCORE_THRESHOLD
    )
    if is_softened_low_score and ml.anomaly_score is not None:
        warnings_list.append(
            f"Пограничное значение оценки отклонения (anomaly_score={ml.anomaly_score:.2f} < "
            f"{SOFT_LOW_ANOMALY_SCORE_THRESHOLD:.2f}) при статусе anomaly: требуется очный осмотр и "
            "осознанное подтверждение механика."
        )

    allow_draft = True
    if not fault_code:
        allow_draft = False
        warnings_list.append(
            "В ответе ML отсутствует код типа отклонения (F01–F14), обязательный для оформления заявки ТОиР."
        )
    if min_ticket_conf > 0.0 and ml.confidence is not None and ml.confidence < min_ticket_conf:
        allow_draft = False
        warnings_list.append(
            f"Уверенность ML (confidence={ml.confidence:.2f}) ниже настроенного минимального порога "
            f"для заявки ({min_ticket_conf:.2f}); выполните очный осмотр и повторную запись."
        )

    requires_ack = bool(allow_draft and (is_warning_signal or is_low_conf or is_softened_low_score))
    if requires_ack:
        warnings_list.append(
            "Для подтверждения заявки требуется явное подтверждение предупреждения механиком "
            "(inspection_acknowledged=True)."
        )

    reason = (
        f"Зафиксировано акустическое отклонение {fault_code or 'без кода'} "
        f"(anomaly_score={ml.anomaly_score if ml.anomaly_score is not None else 'н/д'}, "
        f"confidence={ml.confidence if ml.confidence is not None else 'н/д'}, "
        f"signal_quality={ml.signal_quality})."
    )
    recommended = (
        "Выполнить проверки по применимому руководству двигателя; при подтверждении оснований "
        "проверить и подтвердить черновик заявки."
        if allow_draft
        else "Выполнить очную дефектовку по руководству двигателя и при необходимости повторить запись."
    )

    return PolicyAssessment(
        target_state=SessionState.DIAGNOSED_ANOMALY,
        allow_llm=True,
        allow_retrieval=True,
        allow_draft=allow_draft,
        can_submit=allow_draft,
        requires_ack=requires_ack,
        is_low_confidence=is_low_conf,
        is_warning_signal=is_warning_signal,
        is_softened_low_score=is_softened_low_score,
        capability_status=cap_status,
        warnings=tuple(warnings_list),
        injection_hits=tuple(inj_hits),
        reason=reason,
        recommended_action=recommended,
    )


def find_verified_operation_prohibition(
    chunks: Sequence[EvidenceChunk],
    *,
    engine_model: str,
    capability_port: EngineCapabilityPort | None = None,
) -> TicketReference | None:
    """Return a server-bound TicketReference ONLY when a verified same-engine chunk bans engine operation."""
    expected_group = resolve_engine_group(engine_model, capability_port)
    for chunk in chunks:
        if chunk.engine_group != expected_group:
            continue
        if not (chunk.provenance_verified and chunk.citation_eligible and chunk.pdf_page >= 1):
            continue
        sanitized, _ = sanitize_untrusted_excerpt(chunk.text)
        match = OPERATION_BAN_EXPLICIT_RE.search(sanitized)
        if not match:
            continue
        # Extract the complete sentence containing the explicit prohibition as verbatim quote.
        for sent in re.split(r"(?<=[.!?])\s+|\n+", sanitized):
            cleaned_sent = sent.strip()
            if cleaned_sent and OPERATION_BAN_EXPLICIT_RE.search(cleaned_sent):
                return chunk.to_ticket_reference(verbatim_quote=cleaned_sent[:400])
        return chunk.to_ticket_reference(verbatim_quote=sanitized[:400])
    return None


def assess_priority_rationale(
    ml: MLDiagnosis,
    evidence_chunks: Sequence[EvidenceChunk] = (),
    *,
    engine_model: str | None = None,
    capability_port: EngineCapabilityPort | None = None,
) -> PriorityRationale:
    """Compute urgency and transparent PriorityRationale from OFFICIAL_FAULT_TYPES and bounded score escalation.

    Invariants:
      - `ml.confidence` NEVER alters urgency or risk.
      - Base urgency comes from `contracts.models.OFFICIAL_FAULT_TYPES` (`F02/03/14` high;
        `F01/08/09/12/13` medium; `F04/05/06/07/10/11` low).
      - `anomaly_score >= 0.85` applies at most a bounded +1 step escalation (`low->medium`, `medium->high`).
      - `explicit_dispatch_prohibition=True` and `prohibition_reference` are set ONLY when a verified
        same-engine manual chunk explicitly prohibits engine operation.
    """
    fault_code = ml.anomaly_type.strip().upper() if ml.anomaly_type else None
    fault_entry = _FAULT_BY_CODE.get(fault_code or "")
    base_urgency: UrgencyLevel = fault_entry.base_urgency if fault_entry is not None else "medium"
    urgency: UrgencyLevel = base_urgency
    notes: list[str] = [
        f"Базовая срочность по коду {fault_code or 'н/д'}: {base_urgency}."
    ]

    prohibition_ref: TicketReference | None = None
    if engine_model is not None and evidence_chunks:
        prohibition_ref = find_verified_operation_prohibition(
            evidence_chunks,
            engine_model=engine_model,
            capability_port=capability_port,
        )

    if prohibition_ref is not None:
        urgency = "high"
        notes.append(
            f"Подтверждён прямой запрет эксплуатации в применимом руководстве "
            f"({prohibition_ref.manual}, стр. {prohibition_ref.pdf_page})."
        )
    elif ml.anomaly_score is not None and ml.anomaly_score >= SCORE_ESCALATION_THRESHOLD:
        idx = _URGENCY_ORDER.index(base_urgency)
        if idx < len(_URGENCY_ORDER) - 1:
            urgency = _URGENCY_ORDER[idx + 1]
            notes.append(
                f"Повышение на +1 ступень ({base_urgency} -> {urgency}) при "
                f"anomaly_score={ml.anomaly_score:.2f} >= {SCORE_ESCALATION_THRESHOLD:.2f}."
            )
        else:
            notes.append(
                f"Сохранена максимальная срочность high при anomaly_score={ml.anomaly_score:.2f}."
            )
    else:
        notes.append(
            "Прямого запрета эксплуатации в подтверждённых фрагментах нет; оценка носит рекомендательный характер."
        )

    notes.append("Уверенность ML (confidence) оценивает надёжность распознавания и не влияет на срочность.")

    return PriorityRationale(
        urgency=urgency,
        operational_meaning=URGENCY_OPERATIONAL_MEANINGS[urgency],
        base_fault_urgency=base_urgency,
        score_adjustment_note=" ".join(notes),
        explicit_dispatch_prohibition=prohibition_ref is not None,
        prohibition_reference=prohibition_ref,
    )


def _is_toc_or_index_chunk(chunk: EvidenceChunk) -> bool:
    if _TOC_BREADCRUMB_RE.search(chunk.breadcrumb or ""):
        return True
    text = (chunk.text or "").strip()
    if not text:
        return True
    dotted_hits = len(_TOC_DOTTED_LINE_RE.findall(text))
    if dotted_hits >= 3:
        return True
    first_line = text.splitlines()[0].strip()
    if _TOC_BREADCRUMB_RE.match(first_line) and (
        dotted_hits >= 1 or len(_TOC_NUMBERED_LINE_RE.findall(text)) >= 3
    ):
        return True
    return len(_TOC_NUMBERED_LINE_RE.findall(text)) >= 5


def _extract_target_unit_stems(ml: MLDiagnosis) -> set[str]:
    clean_desc, _ = sanitize_untrusted_field(ml.description or "")
    clean_title, _ = sanitize_untrusted_field(ml.anomaly_title or "")
    code = (ml.anomaly_type or "").strip().upper()
    ft = _FAULT_BY_CODE.get(code)
    parts = [clean_title, clean_desc]
    if ft is not None:
        parts.extend([ft.title, ft.description])
    parts.extend(_FAULT_UNIT_KEYWORDS.get(code, ()))
    raw_stems = _normalize_stem_tokens(" ".join(p for p in parts if p))
    return {s for s in raw_stems if s not in _GENERIC_STOP_STEMS}


def detect_polarity_conflicts(
    chunks: Sequence[EvidenceChunk],
    *,
    engine_model: str,
    capability_port: EngineCapabilityPort | None = None,
) -> list[SourceConflict]:
    """Detect thermal/timing and sentence-scoped allow-vs-forbid conflicts across distinct sibling manuals."""
    expected_group = resolve_engine_group(engine_model, capability_port)
    verified = [
        c
        for c in chunks
        if c.engine_group == expected_group and c.provenance_verified and c.citation_eligible and c.pdf_page >= 1
    ]
    conflicts: list[SourceConflict] = []
    seen: set[tuple[str, int, str, int, str]] = set()
    sent_split = re.compile(r"(?<=[.!?])\s+|\n+")

    for i in range(len(verified)):
        for j in range(i + 1, len(verified)):
            a, b = verified[i], verified[j]
            if a.document_id == b.document_id:
                continue
            ta, _ = sanitize_untrusted_excerpt(a.text)
            tb, _ = sanitize_untrusted_excerpt(b.text)

            a_less, b_more = bool(_WAIT_LESS_RE.search(ta)), bool(_WAIT_MORE_RE.search(tb))
            b_less, a_more = bool(_WAIT_LESS_RE.search(tb)), bool(_WAIT_MORE_RE.search(ta))
            if (a_less and b_more) or (b_less and a_more):
                key = (a.document_id, a.pdf_page, b.document_id, b.pdf_page, "thermal_timing")
                if key in seen:
                    continue
                seen.add(key)
                claim_a = next(
                    (s.strip() for s in sent_split.split(ta) if _WAIT_LESS_RE.search(s) or _WAIT_MORE_RE.search(s)),
                    ta[:240],
                )
                claim_b = next(
                    (s.strip() for s in sent_split.split(tb) if _WAIT_LESS_RE.search(s) or _WAIT_MORE_RE.search(s)),
                    tb[:240],
                )
                conflicts.append(
                    SourceConflict(
                        conflict_kind="condition_polarity",
                        topic="Условие теплового состояния / выдержки двигателя перед проверкой",
                        source_a=a.to_ticket_reference(verbatim_quote=claim_a[:320]),
                        claim_a=claim_a[:320],
                        source_b=b.to_ticket_reference(verbatim_quote=claim_b[:320]),
                        claim_b=claim_b[:320],
                        conservative_guidance=(
                            "Обнаружено расхождение условий между руководствами одного двигателя. "
                            "Показаны оба источника; консервативное правило — выполнять проверку и регулировку "
                            "на холодном двигателе и уточнить регламент у профильного специалиста."
                        ),
                        requires_specialist_clarification=True,
                    )
                )
            elif (bool(_FORBID_DIR_RE.search(ta)) and bool(_ALLOW_DIR_RE.search(tb))) or (
                bool(_FORBID_DIR_RE.search(tb)) and bool(_ALLOW_DIR_RE.search(ta))
            ):
                ta_forbid = [s.strip() for s in sent_split.split(ta) if _FORBID_DIR_RE.search(s)]
                ta_allow = [
                    s.strip()
                    for s in sent_split.split(ta)
                    if _ALLOW_DIR_RE.search(s) and not _FORBID_DIR_RE.search(s)
                ]
                tb_forbid = [s.strip() for s in sent_split.split(tb) if _FORBID_DIR_RE.search(s)]
                tb_allow = [
                    s.strip()
                    for s in sent_split.split(tb)
                    if _ALLOW_DIR_RE.search(s) and not _FORBID_DIR_RE.search(s)
                ]

                def _find_overlap(forbids: list[str], allows: list[str]) -> tuple[str, str] | None:
                    for fs in forbids:
                        fstems = _normalize_stem_tokens(fs) - _GENERIC_STOP_STEMS
                        if len(fstems) < 2:
                            continue
                        for als in allows:
                            astems = _normalize_stem_tokens(als) - _GENERIC_STOP_STEMS
                            if len(fstems & astems) >= 2:
                                return fs, als
                    return None

                pair_ab = _find_overlap(ta_forbid, tb_allow)
                pair_ba = _find_overlap(tb_forbid, ta_allow) if pair_ab is None else None
                if pair_ab is not None or pair_ba is not None:
                    key = (a.document_id, a.pdf_page, b.document_id, b.pdf_page, "polarity")
                    if key in seen:
                        continue
                    seen.add(key)
                    if pair_ab is not None:
                        ca, cb = pair_ab
                    else:
                        assert pair_ba is not None
                        cb, ca = pair_ba
                    conflicts.append(
                        SourceConflict(
                            conflict_kind="condition_polarity",
                            topic="Противоречие допустимости операции между руководствами одного двигателя",
                            source_a=a.to_ticket_reference(verbatim_quote=ca[:320]),
                            claim_a=ca[:320],
                            source_b=b.to_ticket_reference(verbatim_quote=cb[:320]),
                            claim_b=cb[:320],
                            conservative_guidance=(
                                "Приведены оба источника одного двигателя; до уточнения у специалиста "
                                "придерживайтесь более консервативного ограничения."
                            ),
                            requires_specialist_clarification=True,
                        )
                    )
    return conflicts


@dataclass(frozen=True)
class EvidenceGateResult:
    """Outcome of same-engine applicable procedure verification."""

    passed: bool
    applicable_chunks: tuple[EvidenceChunk, ...]
    rejected_reasons: tuple[str, ...]
    conflicts: tuple[SourceConflict, ...]
    evidence_gap: ManualEvidenceGap | None = None


def evaluate_evidence_gate(
    chunks: Sequence[EvidenceChunk],
    *,
    engine_model: str,
    ml: MLDiagnosis,
    capability_port: EngineCapabilityPort | None = None,
) -> EvidenceGateResult:
    """Filter retrieved chunks to verified, same-engine, unit-applicable procedures."""
    expected_group = resolve_engine_group(engine_model, capability_port)
    checked_docs = get_checked_document_ids(engine_model, capability_port)
    target_stems = _extract_target_unit_stems(ml)

    applicable: list[EvidenceChunk] = []
    rejected: list[str] = []
    for chunk in chunks:
        if chunk.engine_group != expected_group or not chunk.provenance_verified or not chunk.citation_eligible:
            rejected.append(f"{chunk.chunk_id}: не относится к двигателю {engine_model} или не подтверждена страница.")
            continue
        if _is_toc_or_index_chunk(chunk):
            rejected.append(f"{chunk.chunk_id}: оглавление/указатель не является процедурой проверки.")
            continue
        sanitized_text, _ = sanitize_untrusted_excerpt(chunk.text)
        combined = f"{chunk.breadcrumb} {sanitized_text}"
        chunk_stems = _normalize_stem_tokens(combined)
        is_generic = bool(_GENERIC_MAINTENANCE_RE.search(combined))
        if target_stems:
            if not (target_stems & chunk_stems):
                rejected.append(f"{chunk.chunk_id}: фрагмент не относится к целевому узлу неисправности.")
                continue
        elif is_generic:
            rejected.append(f"{chunk.chunk_id}: общее ТО без привязки к узлу недостаточно для заявки.")
            continue
        applicable.append(chunk)

    conflicts = detect_polarity_conflicts(applicable, engine_model=engine_model, capability_port=capability_port)
    if not applicable:
        gap = _make_evidence_gap(
            reason_code="NO_APPLICABLE_PROCEDURE",
            engine_model=engine_model,
            fault_code=ml.anomaly_type,
            checked_documents=checked_docs,
            recommendation_text=(
                f"В руководствах двигателя {engine_model} не найдено применимой процедуры проверки для "
                "выявленного узла. Заявка ТОиР не формируется; рекомендуется очная дефектовка вне системы."
            ),
        )
        return EvidenceGateResult(
            passed=False,
            applicable_chunks=(),
            rejected_reasons=tuple(rejected),
            conflicts=tuple(conflicts),
            evidence_gap=gap,
        )
    return EvidenceGateResult(
        passed=True,
        applicable_chunks=tuple(applicable),
        rejected_reasons=tuple(rejected),
        conflicts=tuple(conflicts),
        evidence_gap=None,
    )


def render_server_ml_observations(ml: MLDiagnosis | None, engine_model: str | None = None) -> list[str]:
    """Deterministically render ML observations from pinned MLDiagnosis (empty list when ml is None)."""
    if ml is None:
        return []
    clean_desc, _ = sanitize_untrusted_field(ml.description or "")
    clean_title, _ = sanitize_untrusted_field(ml.anomaly_title or "")
    obs: list[str] = []
    engine_part = f", двигатель {engine_model}" if engine_model else ""
    obs.append(
        f"Проверка ML {ml.session_id} (ТС {ml.vehicle_id}{engine_part}): статус={ml.status}, "
        f"качество сигнала={ml.signal_quality}."
    )
    if ml.status == "anomaly":
        code_part = ml.anomaly_type or "не указан"
        title_part = f" ({clean_title})" if clean_title else ""
        score_part = f"{ml.anomaly_score:.2f}" if ml.anomaly_score is not None else "н/д"
        conf_part = f"{ml.confidence:.2f}" if ml.confidence is not None else "н/д"
        obs.append(
            f"Классификация ML: код {code_part}{title_part}, anomaly_score={score_part}, "
            f"confidence={conf_part}, модель={ml.model_version}."
        )
    elif ml.status == "normal":
        score_part = f"{ml.anomaly_score:.2f}" if ml.anomaly_score is not None else "н/д"
        conf_part = f"{ml.confidence:.2f}" if ml.confidence is not None else "н/д"
        obs.append(f"Показатели ML: anomaly_score={score_part}, confidence={conf_part}, модель={ml.model_version}.")
    if clean_desc:
        obs.append(f"Наблюдение ML (неподтверждённый внешний сигнал): {clean_desc}")
    return obs


def build_structured_sections(
    *,
    ml: MLDiagnosis | None,
    engine_model: str | None = None,
    engineering_hypotheses: Sequence[str] = (),
    manual_checks: Sequence[GroundedItem] = (),
    manual_repair_actions: Sequence[GroundedItem] = (),
    citations: Sequence[TicketReference] = (),
    limitations: Sequence[str] = (),
    source_conflicts: Sequence[SourceConflict] = (),
    evidence_gap: ManualEvidenceGap | None = None,
) -> StructuredDiagnosticSections:
    """Assemble StructuredDiagnosticSections strictly separating ML facts, hypotheses, and manual items."""
    observations = render_server_ml_observations(ml, engine_model=engine_model)

    dedup_citations: list[TicketReference] = []
    seen_cits: set[tuple[str, int, str]] = set()
    for ref in [
        *citations,
        *(r for item in manual_checks for r in item.references),
        *(r for item in manual_repair_actions for r in item.references),
        *(c.source_a for c in source_conflicts),
        *(c.source_b for c in source_conflicts),
    ]:
        key = (ref.document_id, ref.pdf_page, ref.chunk_id)
        if key not in seen_cits:
            seen_cits.add(key)
            dedup_citations.append(ref)

    formatted_hypotheses: list[str] = []
    for hyp in engineering_hypotheses:
        cleaned, _ = sanitize_untrusted_field(hyp)
        if not cleaned:
            continue
        if not cleaned.lower().startswith("инженерная гипотеза"):
            formatted_hypotheses.append(f"Инженерная гипотеза (не из руководства): {cleaned}")
        else:
            formatted_hypotheses.append(cleaned)

    return StructuredDiagnosticSections(
        observations=observations,
        engineering_hypotheses=formatted_hypotheses,
        manual_checks=list(manual_checks),
        manual_repair_actions=list(manual_repair_actions),
        citations=dedup_citations,
        limitations=[lim.strip() for lim in limitations if lim and lim.strip()],
        source_conflicts=list(source_conflicts),
        evidence_gap=evidence_gap,
    )


def validate_confirmation_policy(
    confirm: ConfirmDraftRequest,
    draft: TicketDraft,
    assessment: PolicyAssessment | None = None,
) -> list[str]:
    """Validate explicit human confirmation prerequisites before TOiR submission."""
    errors: list[str] = []
    if not draft.can_submit or draft.evidence_gap is not None:
        errors.append("Черновик не прошёл проверку доказательств и не может быть отправлен.")
    if confirm.draft_version != draft.draft_version:
        errors.append("Версия черновика изменилась (конфликт версий).")
    if not draft.verify_version_hash() or confirm.version_hash != draft.version_hash:
        errors.append("Хэш версии черновика не совпадает с подтверждаемой версией.")
    if assessment is not None and not assessment.allow_draft:
        errors.append("Отправка заявки запрещена политикой безопасности для данной проверки.")
    if draft.requires_ack and not confirm.inspection_acknowledged:
        errors.append(
            "Требуется явное подтверждение предупреждения механиком (inspection_acknowledged=True)."
        )
    return errors
