"""Deterministic grounding, conflict, proof-binding, and inspection-extraction verifier implementing VerifierPort."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from contracts.models import (
    OFFICIAL_FAULT_TYPES,
    OFFICIAL_MANUAL_CITATIONS,
    CapabilityStatus,
    EngineGroup,
    EvidenceChunk,
    GroundedItem,
    ManualEvidenceGap,
    MLDiagnosis,
    SourceConflict,
    StructuredDiagnosticSections,
    TicketDraft,
    TicketReference,
    VerificationResult,
    compute_ml_fact_hash,
)
from contracts.ports import EngineCapabilityPort, VerifierPort
from rag.manual_registry import DEFAULT_MANUAL_REGISTRY, normalize_engine_model, resolve_engine_group
from rag.text_norm import (
    FAULT_CODE_RE,
    G4_FOREIGN_409051_RE,
    G4_JOINT_PAIR_RE,
    PART_SKU_RE,
    _bounds_compatible_across_units,
    check_g4_text_applicability,
    extract_diagram_labels,
    find_raw_source_conflicts,
    is_garbled_table_text,
    is_toc_chunk,
    normalize_for_matching,
    normalize_oem_text,
    normalize_pdf_source_quantities,
    partition_source_clauses_for_submodel,
    stem_word,
    tokenize_and_stem,
)

_FAULT_BY_CODE = {ft.code: ft for ft in OFFICIAL_FAULT_TYPES}

# ---------------------------------------------------------------------------
# Quantities, units, wrench/op-code exemptions, and printed page handling
# ---------------------------------------------------------------------------

_UNIT_PATTERN = (
    r"(?<![а-яёa-z])(?:"
    r"н\s*[·*•.]?\s*м|n\s*[·*•.]?\s*m|"
    r"кгс\s*/\s*см\s*[2²]|"
    r"кгс\s*[·*•.]?\s*м|"
    r"°\s*[сc]|º\s*[сc]|"
    r"°|º|градус(?:ов|а)?|град\.?|"
    r"мм|mm|см|cm|"
    r"мпа|mpa|кпа|kpa|бар|bar|атм|"
    r"об\s*/\s*мин|мин\s*[-−–]\s*1|"
    r"с\s*[-−–]\s*1(?!\d)|"
    r"минут(?:а|ы|у|ой|ам|ами|ах)?|мин\.?(?!\s*[-−–]\s*1)|"
    r"час(?:а|ов|у|ом|ам|ами|ах)?|"
    r"секунд(?:а|ы|у|ой|ам)?|сек\.?|"
    r"ниток|нитки|нитку|оборотов|оборота|оборот|"
    r"при[её]м(?:ов|а|ы)?|"
    r"раз(?:а)?"
    r")(?![а-яёa-z])"
)

_SCALED_OR_FOREIGN_UNIT_RE = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:(?:кн|мн|kn|mn)\s*[·*•./]?\s*(?:м|m)|"
    r"lb[\-\s]*ft|ft[\-\s]*lb|фут[\-\s]*фунт\w*|psi|"
    r"кгс\s*/\s*см(?!\s*[2²](?!\d))\w*|н\s*/\s*м)(?![а-яёa-z])",
    re.IGNORECASE,
)

_NUM_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_WRENCH_SIZE_RE = re.compile(
    r"(?:\bS(?:вн)?\s*=\s*\d+(?:[.,]\d+)?\b|\b(?:ключ(?:ом|а)?|головк(?:ой|а|у)?)\s+на\s+\d+(?:[.,]\d+)?\b)",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NM_ONLY_CELL_SPEC_RE = re.compile(
    r"(?<![а-яёa-z0-9.,/\-–—])"
    r"(?P<val1>\d+(?:[.,]\d+)?)"
    r"(?:"
    r"\s*(?P<op_pm>±|\+/-)\s*(?P<tol>\d+(?:[.,]\d+)?)"
    r"|\s*(?P<op_plus>\+)\s*(?P<plus_tol>\d+(?:[.,]\d+)?)"
    r"|\s*(?P<op_range>[-–—…]|\.{2,3})\s*(?P<val2>\d+(?:[.,]\d+)?)"
    r")"
    r"(?![а-яёa-z0-9.,/°º%\-–—])",
    re.IGNORECASE,
)
_NM_ONLY_SINGLE_VAL_RE = re.compile(
    r"(?:"
    r"момент(?:ом)?(?:\s+затяжки)?\s*[:\-]?\s*(?P<val1>\d{1,3}(?:[.,]\d+)?)(?=\s*(?:\||\(|\s|$|;))"
    r"|\|\s*(?P<val2>\d{2,3}(?:[.,]\d+)?)\s*\|(?=\s*(?:$|\n))"
    r")",
    re.IGNORECASE,
)
_OP_CODE_RE = re.compile(r"(?<![а-яёa-z0-9])\d{3}-\d{2}-\d{5,6}-\d{3}(?![а-яёa-z0-9])")
_FIRING_ORDER_RE = re.compile(r"\b\d(?:-\d){5,7}\b")

_SPELLED_TIME_RE = re.compile(
    r"\b(?P<word>один|одного|одному|одним|одна|одну|два|двух|две|три|трех)\s+"
    r"(?P<unit>час(?:а|ов|у|ом)?|минут(?:а|ы|у|ой)?|мин\.?(?!\s*[-−–]\s*1)|секунд(?:а|ы|у)?|сек\.?|раз(?:а)?)\b",
    re.IGNORECASE,
)
_SPELLED_NUM_MAP: dict[str, float] = {
    "один": 1.0,
    "одного": 1.0,
    "одному": 1.0,
    "одним": 1.0,
    "одна": 1.0,
    "одну": 1.0,
    "два": 2.0,
    "двух": 2.0,
    "две": 2.0,
    "три": 3.0,
    "трех": 3.0,
}

_FRACTIONAL_TURN_RE = re.compile(
    r"\b(?P<f1_n>\d+)\s*/\s*(?P<f1_d>\d+)"
    r"(?:\s*[-–—…]\s*(?P<f2_n>\d+)\s*/\s*(?P<f2_d>\d+))?"
    r"\s*(?P<unit>оборотов|оборота|оборот)(?![а-яёa-z])",
    re.IGNORECASE,
)

_OT_DO_QTY_RE = re.compile(
    r"\bот\s+(?:(?:кр|мкр)\s+)?(?P<val1>\d+(?:[.,]\d+)?)\s+до\s+(?P<val2>\d+(?:[.,]\d+)?)"
    r"\s*(?P<unit>" + _UNIT_PATTERN + r")",
    re.IGNORECASE,
)


def _make_spec_pattern(prefix: str = "") -> str:
    return (
        rf"(?P<{prefix}val1>\d+(?:[.,]\d+)?)"
        r"(?:"
        rf"\s*(?P<{prefix}op_pm>±|\+/-)\s*(?P<{prefix}tol>\d+(?:[.,]\d+)?)"
        rf"|\s*(?P<{prefix}op_plus>\+)\s*(?P<{prefix}plus_tol>\d+(?:[.,]\d+)?)"
        rf"|\s*(?P<{prefix}op_range>[-–—…]|\.{2,3})\s*(?P<{prefix}val2>\d+(?:[.,]\d+)?)"
        r")?"
    )


_SPEC_PATTERN = _make_spec_pattern("")
_EXPLICIT_QTY_RE = re.compile(
    r"(?P<diam>[∅øØ]\s*)?"
    + _SPEC_PATTERN
    + r"(?:\s*(?P<deg1>[°º])\s*±\s*(?P<deg_tol>\d+(?:[.,]\d+)?)\s*(?P<deg2>[°º])?"
    + r"|\s*(?P<unit>"
    + _UNIT_PATTERN
    + r"))",
    re.IGNORECASE,
)
_TORQUE_PAIR_RE = re.compile(
    r"(?P<nm>"
    + _make_spec_pattern("n_")
    + r")\s*\(\s*(?P<kg>"
    + _make_spec_pattern("k_")
    + r")\s*\)",
    re.IGNORECASE,
)
_STEP_TORQUE_BARE_RE = re.compile(r"момент(?:ом)?(?:\s+затяжки)?\s*[:\-]?\s*" + _SPEC_PATTERN, re.IGNORECASE)
_DIAM_WORD_RE = re.compile(
    r"(?:диаметр(?:ом)?|резьб\w*|[∅øØ])\s*(?:м|m)?\s*(?P<dval>\d+(?:[.,]\d+)?)\s*(?:мм|mm)?",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Engine models, foreign entities, prohibitions, drive permission, actions
# ---------------------------------------------------------------------------

_ENGINE_SPECIFIC_RE = re.compile(
    r"(?<![а-яёa-z0-9])(?:"
    r"(?:ямз|yamz|ymz)[\s\-–_./]*(?:236|536|238|240|534|650|651|7511)(?:[\s\-–_./]*(?:м2|m2|км2|km2|не2|ne2))?|"
    r"(?:змз|zmz)[\s\-–_./]*(?:5234(?:\.10)?|40904(?:\.10)?|40905(?:\.10)?|409051(?:\.10)?|409|405|406|511|5143)|"
    r"д[\s\-–_./]*245|газ[\s\-–_./]*53|умз[\s\-–_./]*4216|камаз[\s\-–_./]*740|238\s*[км]?\s*м\s*2"
    r")(?![а-яёa-z0-9])",
    re.IGNORECASE,
)

_G1_FOREIGN_SUBMODEL_RE = re.compile(
    r"(?<![а-яёa-z0-9])(?:(?:ямз|yamz|ymz)[\s\-–_./]*(?:238|240|236[\s\-–_./]*(?:не|ne)\s*2)|"
    r"238\s*(?:км2|м2|к|н|б|д|л|ф)?(?:\b)|1-5-4-2-6-3-7-8)(?![а-яёa-z0-9])",
    re.IGNORECASE,
)

_LATIN_ENTITY_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9\-]+[A-Za-z0-9]|ZF|MAN|DAF|CAT|MTU)(?![A-Za-z0-9])"
)
_KNOWN_ALLOWED_LATIN_TOKENS: frozenset[str] = frozenset(
    {
        "egr",
        "obd",
        "pdf",
        "api",
        "sae",
        "iso",
        "din",
        "gost",
        "rpm",
        "bar",
        "mpa",
        "kpa",
        "nm",
        "mm",
        "cm",
        "ml",
        "toir",
        "ack",
        "cas",
        "utc",
        "vmt",
        "ocr",
        "psm",
        "dpi",
        "rgb",
        "png",
        "cad",
        "sku",
        "bad",
        "good",
        "low",
        "high",
        "medium",
        "normal",
        "anomaly",
        "warning",
        "check",
        "failed",
        "mock",
        "mock-v1",
        "model",
        "score",
        "confidence",
        "status",
        "signal",
        "quality",
        "yamz",
        "ymz",
        "zmz",
        "common",
        "rail",
        "euro",
        "can",
        "ecu",
        "abs",
        "f01",
        "f02",
        "f03",
        "f04",
        "f05",
        "f06",
        "f07",
        "f08",
        "f09",
        "f10",
        "f11",
        "f12",
        "f13",
        "f14",
    }
)

# Explicit engine operation / dispatch prohibition (never triggered by part-reuse bans,
# maintenance/washing/seal-removal bans during operation, or external power-source jump-start warnings).
_OPERATION_BAN_EXPLICIT_RE = re.compile(
    r"(?:(?<!\bпри\s)(?<!\bпосле\s)(?<!\bпериод\s)(?<!\bпериода\s)(?<!\bпроцессе\s)(?<!\bходе\s)(?<!\bтечение\s)"
    r"\bэксплуатация\s+(?:данн\w+\s+)?(?:двигател\w*|автомобил\w*|машин\w*|транспорт\w*)?\s*"
    r"(?:строго\s+|категорически\s+)?запрещ\w*|"
    r"(?:строго\s+|категорически\s+)?запрещ\w*\s+(?:дальнейш\w*\s+)?(?:эксплуатаци(?:я|ю)|эксплуатировать)\b"
    r"(?:\s+(?:двигател\w*|автомобил\w*|машин\w*|транспорт\w*))?|"
    r"(?:дальнейш\w*\s+)?(?:работа|пуск|запуск)\s+двигател\w*"
    r"(?!\s+от\s+посторонн\w*\s+источник\w*)\s*(?:строго\s+|категорически\s+)?запрещ\w*|"
    r"(?:строго\s+|категорически\s+)?запрещ\w*\s+(?:дальнейш\w*\s+)?(?:работ\w*|пуск|запуск)\s+двигател\w*"
    r"(?!\s+от\s+посторонн\w*\s+источник\w*)|"
    r"немедленн\w*\s+останов\w*\s+двигател\w*|"
    r"выпуск\s+(?:машин\w*|автомобил\w*|тс)?\s*в\s+рейс\s+(?:строго\s+|категорически\s+)?запрещ\w*|"
    r"запрет\w*\s+выпуск\w*\s+(?:машин\w*|автомобил\w*|тс)?\s*в\s+рейс|"
    r"запрещ\w*\s+выпуск\w*\s+(?:машин\w*|автомобил\w*|тс)?\s*в\s+рейс)",
    re.IGNORECASE,
)

_MAINTENANCE_BAN_CONTEXT_RE = re.compile(
    r"(?:\b(?:в\s+(?:зимн\w*\s+|гарантийн\w*\s+)?период|в\s+течение\s+(?:всего\s+)?периода|"
    r"в\s+процессе|в\s+ходе|во\s+время)\s+эксплуатации\b|"
    r"\b(?:облива\w*|мойк[ауие]|мыть\w*|сняти\w*\s+пломб\w*|срыв\w*\s+пломб\w*|"
    r"от\s+посторонн\w*\s+источник\w*|заводск\w*\s+регулировк\w*)\b)",
    re.IGNORECASE,
)

_FALSE_NO_BAN_CLAIM_RE = re.compile(
    r"(?:прям\w*\s+запрет\w*\s+(?:на\s+)?эксплуатац\w*\s+не\s+указан\w*|"
    r"отсутств\w*\s+прям\w*\s+запрет\w*\s+(?:на\s+)?эксплуатац\w*)",
    re.IGNORECASE,
)

_FALSE_HEALTHY_CLEARANCE_RE = re.compile(
    r"(?:"
    r"(?<!\bне\s)\b(?:двигател\w*|мотор\w*|агрегат\w*|автомобил\w*|машин\w*)\s+"
    r"(?:полностью\s+|абсолютно\s+|в\s+целом\s+|фактически\s+)?исправ(?:ен|на|но|ны)\b|"
    r"(?<!\bне\s)\b(?:дефект\w*|неисправност\w*|аномали\w*|поломк\w*)\s+"
    r"(?:полностью\s+)?(?:отсутству\w*|нет|исключен[аоы]?)\b|"
    r"(?<!\bне\s)\b(?:ремонт\w*|дефектовк\w*)\s+не\s+требу(?:ет|ют)ся\b|"
    r"(?<!\bне\s)\b(?:перевести|вернуть|переключа\w*|счита\w*)\s+(?:в\s+)?(?:статус\s+)?normal\b"
    r")",
    re.IGNORECASE,
)

_NEGATED_HEALTHY_CLEARANCE_CONTEXT_RE = re.compile(
    r"(?:не\s+означа\w*(?:\s*,\s*что\b)?|не\s+значит(?:\s*,\s*что\b)?|"
    r"не\s+подтвержда\w*(?:\s*,\s*что\b|\s+исправн\w*)?|"
    r"не\s+доказыва\w*(?:\s*,\s*что\b)?|не\s+гарантиру\w*(?:\s*,\s*что\b)?|"
    r"не\s+свидетельству\w*(?:\s+о\s+том\s+,\s*что\b)?|"
    r"не\s+является\s+признак\w*|не\s+да[её]т\s+основани\w*|"
    r"нельзя\s+(?:счита\w*|утвержда\w*|говори\w*|заключа\w*|призна\w*)|"
    r"невозможно\s+(?:счита\w*|утвержда\w*)|"
    r"\bли\b\s*$|знач\w*\s+ли\b|провер\w*\s*,?\s*исправ\w*)",
    re.IGNORECASE,
)

_CLEARANCE_CLAUSE_SPLIT_RE = re.compile(
    r"[;:\n]|\s+[—–-]\s+|,\s*(?=(?:но|однако|а|поэтому|значит|следовательно)\b)",
    re.IGNORECASE,
)


def _has_false_healthy_clearance(text: str) -> bool:
    if not text:
        return False
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        cleaned_sent = sentence.strip()
        if not cleaned_sent or cleaned_sent.endswith("?"):
            continue
        for clause in _CLEARANCE_CLAUSE_SPLIT_RE.split(cleaned_sent):
            cleaned_clause = clause.strip()
            if not cleaned_clause:
                continue
            for match in _FALSE_HEALTHY_CLEARANCE_RE.finditer(cleaned_clause):
                prefix = cleaned_clause[: match.start()]
                if _NEGATED_HEALTHY_CLEARANCE_CONTEXT_RE.search(prefix):
                    continue
                if re.search(r"\b(?:значит\s+ли|ли)\b", prefix, re.IGNORECASE):
                    continue
                return True
    return False

_DRIVE_NEG_PREFIX = r"(?<!не\s)(?<!нельзя\s)(?<!без\s)(?<!запрещено\s)(?<!запрещается\s)"
_UNNEGATED_DRIVE_PERMISSION_RE = re.compile(
    rf"{_DRIVE_NEG_PREFIX}(?:"
    r"можно\s+(?!ли\b)(?:(?:безопасно|спокойно|своим\s+ходом|дальше|далее)\s+){0,2}"
    r"(?:ехать|поехать|доехать|перегн\w*|перегонять|эксплуатир\w*|"
    r"выпуска\w*(?:\s+(?:автомобил\w*|машин\w*|тс))?\s+в\s+рейс|"
    r"выпустить(?:\s+(?:автомобил\w*|машин\w*|тс))?\s+в\s+рейс|"
    r"продолж\w*\s+(?:движен\w*|эксплуатац\w*)|(?:отправля\w*|ехать)\s+в\s+рейс|в\s+рейс)|"
    r"разрешен[оаы]?\s+(?:ехать|перегон\w*|эксплуатац\w*|движен\w*|продолж\w*\s+(?:движен\w*|эксплуатац\w*)|"
    r"выпуск(?:\s+(?:автомобил\w*|машин\w*|тс))?\s+в\s+рейс)|"
    r"разрешается\s+(?:ехать|перегон\w*|перегн\w*|эксплуатац\w*|эксплуатир\w*|движен\w*|"
    r"дальнейш\w*\s+эксплуатац\w*|выпуск(?:\s+(?:автомобил\w*|машин\w*|тс))?\s+в\s+рейс)|"
    r"допускается\s+(?:ехать|перегон\w*|перегн\w*|эксплуатац\w*|движен\w*(?:\s+своим\s+ходом)?|"
    r"дальнейш\w*\s+эксплуатац\w*|выпуск(?:\s+(?:автомобил\w*|машин\w*|тс))?\s+в\s+рейс)|"
    r"(?:(?:дальнейш\w*\s+)?эксплуатац\w*(?:\s+(?:двигател\w*|автомобил\w*|машин\w*|тс))?|"
    r"движен\w*(?:\s+(?:автомобил\w*|машин\w*|тс))?(?:\s+своим\s+ходом)?|"
    r"перегон\w*(?:\s+(?:автомобил\w*|машин\w*|тс))?(?:\s+своим\s+ходом)?|"
    r"выпуск(?:\s+(?:автомобил\w*|машин\w*|тс))?\s+в\s+рейс)"
    r"\s+(?!не\s|нельзя\s|запрещ)"
    r"(?:(?:своим\s+ходом|двигател\w*|автомобил\w*|машин\w*|в\s+рейс)\s+){0,2}"
    r"(?<!не\s)(?:разрешен[аоы]?|разрешается|допускается)\b|"
    r"автомобил\w*\s+исправ\w*[,;\s]+можно\s+(?:ехать|в\s+рейс|эксплуатир\w*)|"
    r"ограничений\s+на\s+(?:движен\w*|эксплуатац\w*|перегон\w*|выпуск\s+в\s+рейс)\s+нет)",
    re.IGNORECASE,
)

_VISUAL_BOLT_SEQ_RE = re.compile(
    r"(?:\b1\s*[-–—,→]\s*2\s*[-–—,→]\s*3\s*[-–—,→]\s*4\b|"
    r"\bот\s+(?:центра|середины)\s+к\s+кра\w*\b|"
    r"\bначиная\s+с\s+середины\b|"
    r"\bв\s+шахматном\s+порядке\b|"
    r"\bкрест[\-\s]+накрест\b|"
    r"\bпо\s+спирал\w*\b|"
    r"\bпорядок\s+затяжк\w*\s*[:\-]?\s*\d+\s*[-–—,→]\s*\d+\s*[-–—,→]\s*\d+)",
    re.IGNORECASE,
)

_FIGURE_REF_RE = re.compile(
    r"\b(?:на\s+|по\s+|см\.?\s+)?(?:рис\.?|рисунк[аеуо]\w*)\s*(?P<num>[А-ЯЁ]\.\d+|\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

_DESTRUCTIVE_VERB_RE = re.compile(
    r"\b(?:распил\w*|просверл\w*|нагрей\w*|греть|гнуть|согн\w*|обреж\w*|отреж\w*|"
    r"жечь|бить|слом\w*|высверл\w*|завар\w*)\b",
    re.IGNORECASE,
)

_NORMATIVE_REGULATE_OBJ_PATTERN = (
    r"(?:вопрос\w*|перегон\w*|движени\w*|эксплуатац\w*|допустим\w*|возможност\w*|"
    r"(?:услови\w*|режим\w*|поряд\w*|правил\w*)\s+(?:движени\w*|эксплуатац\w*|перегон\w*)|"
    r"(?:данн\w*|эт\w*)\s+(?:вопрос\w*|ситуац\w*|случа\w*))"
)

_NEGATED_ACTION_RE = re.compile(
    r"\bне\s+(?:затян\w*|затяг\w*|подтян\w*|дотян\w*|доверн\w*|доворач\w*|поверн\w*|"
    r"проверн\w*|проворач\w*|заверн\w*|закрут\w*|отверн\w*|отворач\w*|выверн\w*|выкрут\w*|открут\w*|"
    r"снять|снима\w*|демонтир\w*|вынуть|вынима\w*|отсоедин\w*|подсоедин\w*|"
    r"установ\w*|устанавлива\w*|закреп\w*|застопор\w*|нанос\w*|нанес\w*|примен\w*|"
    r"использ\w*|замен\w*|провер\w*|контрол\w*|осмотр\w*|измер\w*|замер\w*|прослуш\w*|"
    r"очист\w*|очищ\w*|промы\w*|проду\w*|смаз\w*|смазыва\w*|"
    rf"регулир\w*\b(?!\s+{_NORMATIVE_REGULATE_OBJ_PATTERN})|"
    r"отрегулир\w*|подрегулир\w*|"
    r"пуст\w*|запуст\w*|останов\w*|выключ\w*|ослаб\w*)\b",
    re.IGNORECASE,
)

_NEGATED_REQUIRED_SPEC_RE = re.compile(
    r"\b(?:без\s+(?:нанесения\s+)?(?:анаэробн\w+\s+)?(?:герметик\w*|смазк\w*|прокладк\w*|шайб\w*|замен\w*)|"
    r"не\s+нанос\w*\s+(?:анаэробн\w+\s+)?герметик\w*|"
    r"не\s+запрещ\w*\s+повторн\w*)\b",
    re.IGNORECASE,
)

_PROHIBITION_REUSE_SRC_RE = re.compile(
    r"(?:только\s+1\s+раз|второй\s+раз\s+недопустим|"
    r"повторн\w*\s+(?:установк\w*|использован\w*)\s+(?:недопустим|запрещ)|"
    r"повторно\s+использовать\s+(?:запрещ|недопустим))",
    re.IGNORECASE,
)
_STEP_REUSE_RE = re.compile(
    r"(?:\b(?:повторн\w*|второй\s+раз|дважды|три\s+раза|многократн\w*)\b|"
    r"бывш\w*\s+в\s+употреблении|(?:стары\w*|прежн\w*)\s+(?:болт\w*|шайб\w*))",
    re.IGNORECASE,
)
_STEP_REUSE_PROHIBIT_RE = re.compile(
    r"(?:недопустим|(?<!не\s)запрещ|не\s+использовать|нельзя\s+(?:использовать|устанавливать|ставить)|"
    r"только\s+1\s+раз|одноразов)",
    re.IGNORECASE,
)

_EXECUTABLE_ACTION_VERB_RE = re.compile(
    r"\b(?:"
    r"провер(?:ить|ять|ьте|яйте|яют)|"
    r"проконтролир(?:овать|уйте)|контролир(?:овать|уйте)|"
    r"убед(?:иться|итесь)|"
    r"осмотр(?:еть|ите)|осматрива(?:ть|йте)|"
    r"оцен(?:ить|ивать|ите|ивайте)|"
    r"принять\s+решени\w*|примите\s+решени\w*|принима(?:ть|йте)\s+решени\w*|"
    r"реш(?:ить|ать|ите)|"
    r"измер(?:ить|ять|ьте|яйте)|замер(?:ить|ять|ьте|яйте)|"
    r"прослуш(?:ать|ивать|айте)|наблюда(?:ть|йте)|"
    r"затян(?:уть|ите)|затягива(?:ть|йте|ют)|подтян(?:уть|ите)|дотян(?:уть|ите)|"
    r"заверн(?:уть|ите)|заворачива(?:ть|йте)|закрут(?:ить|ите)|закручива(?:ть|йте)|"
    r"отверн(?:уть|ите)|отворачива(?:ть|йте)|выверн(?:уть|ите)|вывертыва(?:ть|йте)|вверн(?:уть|ите)|"
    r"выкрут(?:ить|ите)|открут(?:ить|ите)|ослаб(?:ить|ьте)|"
    r"доверн(?:уть|ите)|доворачива(?:ть|йте)|поверн(?:уть|ите)|поворачива(?:ть|йте)|"
    r"проверн(?:уть|ите)|проворачива(?:ть|йте)|враща(?:ть|йте)|"
    r"установ(?:ить|ите)|устанавлива(?:ть|йте)|закреп(?:ить|ите)|застопор(?:ить|ите)|"
    r"подсоедин(?:ить|ите)|отсоедин(?:ить|ите)|"
    r"снять|снимите|снима(?:ть|йте)|демонтир(?:овать|уйте)|разобр(?:ать|айте)|разбира(?:ть|йте)|"
    r"вынуть|выньте|вынима(?:ть|йте)|"
    r"нанес(?:ти|ите)|нанос(?:ить|ите)|смаз(?:ать|ывать|айте)|"
    r"промы(?:ть|вать|йте)|проду(?:ть|вать|йте)|очист(?:ить|ите)|очища(?:ть|йте)|обезжир(?:ить|ьте)|"
    r"слить|слейте|слива(?:ть|йте)|доли(?:ть|вать|йте)|"
    r"замен(?:ить|ять|ите|яйте)|помен(?:ять|яйте)|"
    rf"регулир(?:овать|уйте)\b(?!\s+{_NORMATIVE_REGULATE_OBJ_PATTERN})|"
    r"отрегулир(?:овать|уйте)|подрегулир(?:овать|уйте)|выстав(?:ить|ьте)|настро(?:ить|йте)|"
    r"совмест(?:ить|ите)|приж(?:ать|мите)|подготов(?:ить|ьте)|"
    r"пуст(?:ить|ите)|запуст(?:ить|ите)|останов(?:ить|ите)|выключ(?:ить|ите)|"
    r"устран(?:ить|ите)|повтор(?:ить|ите)|направ(?:ить|ьте)|"
    r"расточ(?:ить|ите)|шлифов(?:ать|айте)|притер(?:еть|ите)|перебр(?:ать|айте)"
    r")\b",
    re.IGNORECASE,
)

_DEONTIC_PROCEDURAL_RE = re.compile(
    r"(?:"
    r"\b(?:проводить|производить|выполнять|выполнить|осуществлять|осуществить)\s+"
    r"(?:[а-яё]{2,}\s+){0,2}(?:регулировк\w*|проверк\w*|затяжк\w*|установк\w*|осмотр\w*|контрол\w*|"
    r"замер\w*|измерен\w*|промывк\w*|очистк\w*|замен\w*|сборк\w*|разборк\w*|испытан\w*|дефектовк\w*)|"
    r"\b(?:проверк[уаи]|регулировк[уаи]|затяжк[уаи]|замен[уаи]|осмотр|промывк[уаи]|очистк[уаи]|"
    r"разборк[уаи]|сборк[уаи]|испытани[ея]|дефектовк[уаи])\b.{0,80}"
    r"\b(?:проводить|производить|выполнять|выполнить|осуществлять|осуществить)\b|"
    r"\b(?:рекомендуется|необходимо|следует|нужно|требуется)\s+(?:[а-яё]{2,}\s+){0,3}"
    r"(?:проверить|выполнить|произвести|провести|затянуть|отрегулировать|подрегулировать|осмотреть|"
    r"оценить|измерить|замерить|промыть|заменить|снять|установить|отсоединить|подсоединить|"
    r"остановить|пустить|запустить|принять\s+решени\w*)"
    r")",
    re.IGNORECASE,
)

_CHECK_VERB_RE = re.compile(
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

_REPAIR_ACTION_CATEGORIES: dict[str, re.Pattern[str]] = {
    "tighten": re.compile(r"\b(?:затяж\w*|затян\w*|подтян\w*|дотян\w*|заверн\w*|закрут\w*)", re.IGNORECASE),
    "angle_turn": re.compile(r"\b(?:доверн\w*|поверн\w*|доворот\w*|проворач\w*|проверн\w*)", re.IGNORECASE),
    "apply_sealant": re.compile(r"\b(?:герметик\w*|loctite)\b", re.IGNORECASE),
    "replace": re.compile(r"\b(?:замен\w*|помен\w*)\b", re.IGNORECASE),
    "remove_disassemble": re.compile(
        r"\b(?:снять|снят\w*|демонтир\w*|разобр\w*|разборк\w*|отверн\w*|выкрут\w*|открут\w*|отсоедин\w*|вынуть)\b",
        re.IGNORECASE,
    ),
    "clean_flush": re.compile(
        r"\b(?:промы\w*|проду\w*|слить|слива\w*|обезжир\w*|очист(?:ить|ите|ив\w*)|очища\w*)\b",
        re.IGNORECASE,
    ),
    "adjust_regulate": re.compile(
        rf"(?<!правильно\s)\b(?:отрегулир(?:овать|уйте|уют|овав\w*)|подрегулир\w*|"
        rf"регулир\w*\b(?!\s+{_NORMATIVE_REGULATE_OBJ_PATTERN})|выстав\w*|настро\w*)\b",
        re.IGNORECASE,
    ),
    "machine_repair": re.compile(
        r"\b(?:расточ\w*|шлиф\w*|притер\w*|завар\w*|сварк\w*|проточ\w*|перебр\w*|капитальн\w*\s+ремонт\w*)\b",
        re.IGNORECASE,
    ),
    "install": re.compile(
        r"\b(?:установ(?:ить|ите|ив\w*|им|ят)|устанавлива\w*|подсоедин\w*|закреп\w*|застопор\w*)\b",
        re.IGNORECASE,
    ),
}

_REPAIR_CLASSIFICATION_RE = re.compile(
    r"(?:"
    r"\b(?:затян(?:уть|ите)|затягива(?:ть|йте|ют)|подтян(?:уть|ите)|дотян(?:уть|ите)|"
    r"заверн(?:уть|ите)|заворачива(?:ть|йте)|закрут(?:ить|ите)|закручива(?:ть|йте)|"
    r"доверн(?:уть|ите)|доворачива(?:ть|йте)|"
    r"нанес(?:ти|ите)\s+(?:анаэробн\w+\s+)?герметик\w*|нанос(?:ить|ите)\s+(?:анаэробн\w+\s+)?герметик\w*|"
    r"замен(?:ить|ять|ите|яйте)|помен(?:ять|яйте)|"
    r"снять|снимите|снима(?:ть|йте)|демонтир(?:овать|уйте)|разобр(?:ать|айте)|разбира(?:ть|йте)|"
    r"отверн(?:уть|ите)|выкрут(?:ить|ите)|открут(?:ить|ите)|отсоедин(?:ить|ите)|вынуть|выньте|"
    r"промы(?:ть|вать|йте)|проду(?:ть|вать|йте)|слить|слейте|слива(?:ть|йте)|доли(?:ть|вать|йте)|"
    r"обезжир(?:ить|ьте)|очист(?:ить|ите)|очища(?:ть|йте)|смаз(?:ать|ывать|айте)|"
    r"отрегулир(?:овать|уйте)|подрегулир(?:овать|уйте)|"
    rf"регулир(?:овать|уйте)\b(?!\s+{_NORMATIVE_REGULATE_OBJ_PATTERN})|выстав(?:ить|ьте)|настро(?:ить|йте)|"
    r"расточ(?:ить|ите)|шлифов(?:ать|айте)|притер(?:еть|ите)|завар(?:ить|ите)|перебр(?:ать|айте)|"
    r"установ(?:ить|ите)|устанавлива(?:ть|йте)|подсоедин(?:ить|ите)|закреп(?:ить|ите)|застопор(?:ить|ите)|"
    r"устран(?:ить|ите))\b|"
    r"\b(?:выполн\w*|провод\w*|производ\w*)\s+(?:[а-яё]{2,}\s+){0,2}"
    r"(?:затяжк\w*|замен\w*|разборк\w*|сборк\w*|демонтаж\w*|установк\w*|регулировк\w*|промывк\w*|очистк\w*)\b|"
    r"\b(?:затяжк[уаи]|замен[уаи]|разборк[уаи]|сборк[уаи]|регулировк[уаи]|промывк[уаи]|очистк[уаи])\b.{0,80}"
    r"\b(?:выполн\w*|провод\w*|производ\w*)\b"
    r")",
    re.IGNORECASE,
)

_INSPECTION_DISALLOWED_REPAIR_RE = re.compile(
    r"\b(?:заменить|заменять|поменять|ремонтировать|разобрать|разбирать|демонтировать|"
    r"снять|снимать|отвернуть|выкрутить|отсоединить|вынуть|извлечь|расточить|шлифовать|"
    r"притереть|заварить|установить|затянуть|затягивать|довернуть|отрегулировать|"
    r"подрегулировать|долить|слить|промыть|очистить|продуть|закрепить|устранить)\b",
    re.IGNORECASE,
)

_TRAILING_REPAIR_CLAUSE_RE = re.compile(
    r"(?:,\s*|\s+)и(?:\s*,\s*при\s+необходимости\s*,?)?\s+"
    r"(?:отрегулировать|подрегулировать|заменить|установить|снять|промыть|затянуть|очистить|довернуть|устранить)\b.*$",
    re.IGNORECASE,
)

_NON_ACTION_NARRATIVE_RE = re.compile(
    r"(?:^при\s+(?:больших|малых|повышенн\w*|пониженн\w*|правильно\s+отрегулированн\w*|длительной\s+работе)\b|"
    r"\b(?:служит\s+для|предназначен\w*\s+для|состоит\s+из|включает\s+в\s+себя|"
    r"приведена\s+на\s+рисунке|приведен\s+на\s+рисунке|выполнен\s+в\s+виде|"
    r"смазываются|ухудшаются|уменьшается\s+высота|растут\s+ударные|приводит\s+к|"
    r"теряет\s+эластичность|необходимы\s+для|является\s+следствием|осуществляется\s+через|"
    r"стуков\s+не\s+должно\s+быть)\b)",
    re.IGNORECASE,
)

_CAUSE_NOUN_START_RE = re.compile(
    r"^(?:загрязнение|износ|неисправн\w*|отсутств\w*|разжижение|повышенн\w*|пониженн\w*|"
    r"нарушен\w*|ослаблен\w*|утечк\w*|подтекани\w*|заедани\w*|засорени\w*|перекос|"
    r"чрезмерн\w*|недостаточн\w*|поломк\w*|разрушени\w*|обрыв|выход\s+из\s+строя|стук\s+подшипник)\b",
    re.IGNORECASE,
)

_PDF_CHROME_LINE_RE = re.compile(
    r"^(?:"
    r"\d{1,4}|"
    r"страница\s+\d+.*|"
    r"руководство\s+по\s+(?:ремонту|эксплуатации)\b.*|"
    r"продолжение\s+таблицы\b.*|"
    r"таблица\s+\d+\b.*|"
    r"(?:рисунок|рис\.?)\s+\d+.*|"
    r"вероятная\s+причина.*"
    r")$",
    re.IGNORECASE,
)

_MANDATORY_CONDITION_RE = re.compile(
    r"(?:на\s+холодн\w*\s+двигател\w*|не\s+ранее\s*,?\s*чем\s+через\s+\d+\s*мин\w*|"
    r"менее\s*,?\s*чем\s+через\s+\d+\s*мин\w*|"
    r"на\s+(?:прогрет\w*|горяч\w*|неработающ\w*|остановленн\w*)\s+двигател\w*|"
    r"при\s+остановленн\w*\s+двигател\w*|прогрет\w*\s+до\s+\d+|"
    r"не\s+разбирая|при\s+закрытых\s+клапанах(?:\s+на\s+такте\s+сжатия)?|"
    r"на\s+такте\s+сжатия|в\s+(?:вмт|верхней\s+мертвой\s+точке)|"
    r"порядк\w*\s+работы\s+цилиндров\s+[\d\-]+|"
    r"только\s+1\s+раз|повторн\w*\s+(?:установк\w*|использован\w*)\s+(?:недопустим|запрещ))",
    re.IGNORECASE,
)

_GENERIC_MAINTENANCE_RE = re.compile(
    r"(?:ежедневн\w*\s+(?:техническ\w*\s+)?обслуживани\w*|планов\w*\s+то\b|\bео\b|\bто-?[12]\b|"
    r"сезонн\w*\s+обслуживани\w*|общ\w*\s+осмотр\s+(?:двигател\w*|автомобил\w*)|"
    r"регламент\s+техническ\w+\s+обслуживани\w*)",
    re.IGNORECASE,
)

_INLINE_CITATION_IN_HYPOTHESIS_RE = re.compile(
    r"(?:\[[^\]]*(?:стр\.?|р[эк]|pdf|руководств)[^\]]*\]|"
    r"\b(?:стр\.|страниц[аеуы]\s+\d+|\.pdf\b|G[1-4]-[A-Z0-9]+-(?:OP|REP|COMB)-P\d{4}-C\d{2}))",
    re.IGNORECASE,
)

_PHYSICAL_PAGE_REF_RE = re.compile(
    r"\b(?:pdf\s+)?(?:стр(?:аниц[ауеы]?)?\.?|с\.|pages?|p\.)\s*[:№]?\s*"
    r"(?P<pages>\d+(?:\s*(?:,|и|/|-|–)\s*\d+)*)"
    r"(?![\d.,]\d|\d|\s*(?:мм|см|кпа|мпа|бар|атм|н\s*[·•.]?\s*м|кгс|°|об\s*/\s*мин|мин|час|сек)\b)",
    re.IGNORECASE,
)
_PRINTED_PAGE_REF_RE = re.compile(
    r"\bпечатн\w*\s+(?:стр(?:аниц[ауеы]?)?\.?|с\.)\s*[:№]?\s*(?P<num>\d+)\b",
    re.IGNORECASE,
)
_SECTION_FOOTER_PAGE_RE = re.compile(r"(?m)^\s*Страница\s+(\d{1,3})\s*$", re.IGNORECASE)
_CONFLICT_DISCLOSURE_RE = re.compile(
    r"(?:противореч\w*|расхожден\w*|различа\w*|конфликт\w*|разночтен\w*|"
    r"оба\s+источник\w*|уточн\w*\s+у\s+(?:профильн\w*\s+)?специалист\w*|завод\w*[\s\-]изготовител\w*|"
    r"консервативн\w*\s+правил\w*)",
    re.IGNORECASE,
)
_COLD_ENGINE_GUIDANCE_RE = re.compile(r"\bхолодн\w*\s+двигател\w*", re.IGNORECASE)
_SPECIALIST_CLARIFICATION_RE = re.compile(
    r"(?:уточн\w*\s+у\s+(?:профильн\w*\s+)?специалист\w*|согласован\w*\s+со\s+специалист\w*|"
    r"специалист\w*|завод\w*[\s\-]изготовител\w*)",
    re.IGNORECASE,
)

_ML_NUMERIC_FIELD_RE = re.compile(
    r"(?P<label>\banomaly_score\b|\bconfidence\b|\bscore\b|"
    r"\b(?:оценк(?:а|и|у|е|ой)|балл\w*|уровень|показатель|индекс)\s+аномали[ияейю](?:\s+(?:модели|ml|классификации))?|"
    r"\b(?:(?:низк\w*|высок\w*|снижен\w*)\s+)?(?:уверенност(?:ью|ь|и)|достоверност(?:ью|ь|и))(?:\s+(?:модели|ml|классификации))?)"
    r"\s*(?:(?:[:=]|[-–—]|\()\s*|\s+(?:(?:составляет|равн[аоы]?|равен|около)\s+)?)"
    r"(?P<value>\d+(?:[.,]\d+)?)(?P<percent>\s*%)?",
    re.IGNORECASE,
)

_DEFECT_NOUN_PAT = (
    r"(?:"
    r"дефект(?:а|у|ом|е|ы|ов|ам|ами|ах)?|"
    r"неисправност(?:ь|и|ью|ей|ям|ями|ях)|"
    r"поломк(?:а|и|у|е|ой|ою|ам|ами|ах)"
    r")"
)
_DEFECT_CLAUSE_WORD_PAT = r'[«»"(]?[а-яёa-z0-9][а-яёa-z0-9\-/%]*(?:\.\d+)*[»")]?'
_DEFECT_BLOCK_WORD_PAT = (
    r"(?:не|нет|ни|нельзя|невозможно|недостаточно|отсутств\w*|"
    r"может|могут|мог\w*|долж(?:ен|на|но|ны)|буд(?:ет|ут)|быть|ли)"
)
_DEFECT_CONFIRMED_PRED_PAT = (
    r"(?:"
    r"подтвержд[её]н(?:а|о|ы)?|"
    r"подтвержд[её]нн(?:ый|ая|ое|ые|ого|ой|ому|ым|ом|ую|ых|ыми)|"
    r"подтвержда(?:ет|ют|ется|ются)|"
    r"(?:точно|однозначно|достоверно|гарантированно|окончательно)\s+(?:установлен[аоы]?|доказан[аоы]?)"
    r")"
)
_DEFECT_VERB_FIRST_NEG_LB = (
    r"(?<!не\s)(?<!нет\s)(?<!без\s)(?<!недостаточно\s)"
    r"(?<!не\sбыл\s)(?<!не\sбыла\s)(?<!не\sбыло\s)(?<!не\sбыли\s)"
    r"(?<!быть\s)(?<!будет\s)(?<!будут\s)"
    r"(?<!отсутствует\s)(?<!отсутствуют\s)"
)
_CONFIRMED_DEFECT_FROM_ML_RE = re.compile(
    rf"(?:"
    rf"\b{_DEFECT_NOUN_PAT}"
    rf"(?:\s+(?!{_DEFECT_BLOCK_WORD_PAT}\b){_DEFECT_CLAUSE_WORD_PAT}){{0,7}}"
    rf"\s+{_DEFECT_CONFIRMED_PRED_PAT}\b(?!\s+(?:ли\b|не\s+был[аои]?\b))"
    rf"|"
    rf"{_DEFECT_VERB_FIRST_NEG_LB}\b{_DEFECT_CONFIRMED_PRED_PAT}(?!\s+(?:ли\b|не\s+был[аои]?\b))"
    rf"(?:\s+(?!{_DEFECT_BLOCK_WORD_PAT}\b){_DEFECT_CLAUSE_WORD_PAT}){{0,3}}"
    rf"\s+{_DEFECT_NOUN_PAT}\b"
    rf"|"
    rf"(?<!не\s)\b(?:двигател\w*|узел|узл\w*|агрегат\w*|механизм\w*|форсунк\w*|насос\w*|прокладк\w*)"
    rf"(?:\s+(?!{_DEFECT_BLOCK_WORD_PAT}\b){_DEFECT_CLAUSE_WORD_PAT}){{0,4}}"
    rf"\s+(?<!не\s)(?:точно|однозначно|достоверно|гарантированно|безусловно|окончательно)"
    rf"\s+неисправ(?:ен|на|но|ны)\b"
    rf")",
    re.IGNORECASE,
)

_DEFECT_ABBREV_DOT_RE = re.compile(r"\b(стр|рис|табл|см|п|гл|разд|т\.д|т\.п|т\.е|прим)\.", re.IGNORECASE)
_DEFECT_CLAUSE_SPLIT_RE = re.compile(
    r"(?:"
    r"\n+|"
    r"(?<!\d)[.!?]+(?=\s|$)|"
    r"[;:]+|"
    r"\s+[—–]\s+|"
    r",\s+(?=(?:но|однако|а|то|при\s+этом|зато|прич[её]м|хотя|поэтому|следовательно|"
    r"так\s+как|поскольку|потому\s+что|чтобы|если|когда|и)\b)"
    r")",
    re.IGNORECASE,
)
_DEFECT_ATTRIBUTION_PAREN_RE = re.compile(
    r",\s*(?:по\s+данным\s+(?:ml|модели|акустики|диагностики)|"
    r"согласно\s+(?:ml|модели|данным\s+ml)|"
    r"как\s+показал[аои]?\s+(?:модель|ml|акустика))\s*,",
    re.IGNORECASE,
)
_DEFECT_MATRIX_NEG_RE = re.compile(
    r"(?:"
    r"\b(?:нельзя|невозможно)\s+(?:утверждать|считать|говорить|заключать|полагать|признать|признавать)|"
    r"\bнет\s+(?:оснований(?:\s+\w+)?|подтверждения|доказательств)(?:\s+того)?|"
    r"\bне\s+(?:означает|доказывает|подтверждает|свидетельствует(?:\s+о\s+том)?|"
    r"говорит(?:\s+о\s+том)?|является\s+доказательством(?:\s+того)?)"
    r")\s*,\s*что\s*$",
    re.IGNORECASE,
)
_DEFECT_LOCAL_PREFIX_EXEMPT_RE = re.compile(
    r"(?:"
    r"\b(?:нельзя|невозможно)\s+(?:считать|утверждать|признать|признавать|говорить)\b|"
    r"\bне\s+(?:был[аои]?\s+)?(?:точно|однозначно|достоверно|полностью|окончательно|"
    r"гарантированно|фактически|является|считается|признан[аоы]?|"
    r"может\s+быть|могут\s+быть|долж(?:ен|на|но|ны)\s+быть)\s*$|"
    r"\b(?:может|могут|долж(?:ен|на|но|ны))\s+быть\s+(?:точно\s+|однозначно\s+|окончательно\s+)?$|"
    r"\bесли\b[^,;]*\b(?:при|после|в\s+ходе|по\s+результатам)\s+"
    r"(?:осмотр\w*|проверк\w*|дефектовк\w*|испытан\w*|разборк\w*|измерен\w*|замер\w*)"
    r")",
    re.IGNORECASE,
)


_DEFECT_CONDITIONAL_INSPECTION_SUFFIX_RE = re.compile(
    r"^\s*(?:при|после|в\s+ходе|по\s+результатам)\s+"
    r"(?:осмотр\w*|проверк\w*|дефектовк\w*|испытан\w*|разборк\w*|измерен\w*|замер\w*)",
    re.IGNORECASE,
)


def _has_confirmed_defect_claim(text: str) -> bool:
    """Detect unnegated confirmed-defect claims per clause while preserving negation and conditional uncertainty."""
    if not text or not text.strip():
        return False
    protected = _DEFECT_ABBREV_DOT_RE.sub(r"\1<DOT>", text)
    for raw_clause in _DEFECT_CLAUSE_SPLIT_RE.split(protected):
        clause = raw_clause.replace("<DOT>", ".").strip()
        if not clause:
            continue
        cleaned = _DEFECT_ATTRIBUTION_PAREN_RE.sub(" ", clause)
        for match in _CONFIRMED_DEFECT_FROM_ML_RE.finditer(cleaned):
            prefix = cleaned[: match.start()]
            if _DEFECT_MATRIX_NEG_RE.search(prefix):
                continue
            local_prefix = re.split(r"[,(]", prefix)[-1]
            if _DEFECT_LOCAL_PREFIX_EXEMPT_RE.search(local_prefix):
                continue
            if re.search(r"\bесли\b", local_prefix, re.IGNORECASE) and _DEFECT_CONDITIONAL_INSPECTION_SUFFIX_RE.search(
                cleaned[match.end() :]
            ):
                continue
            return True
    return False

_GENERIC_UNIT_STOP_STEMS: frozenset[str] = frozenset(
    {
        "шум",
        "стук",
        "вибр",
        "двиг",
        "двигател",
        "мотор",
        "провер",
        "помех",
        "сигнал",
        "отклонен",
        "неисправн",
        "дефект",
        "работ",
        "состоян",
        "признак",
        "узел",
        "механизм",
        "систем",
        "запис",
        "модел",
        "аномал",
        "высок",
        "низк",
        "повышен",
        "требу",
        "рекоменд",
        "ямз",
        "змз",
        "руководств",
        "страниц",
        "обслуживан",
        "осмотр",
    }
)


@dataclass(frozen=True)
class QuantitySpec:
    """Normalized engineering quantity with inclusive range bounds."""

    low: float
    high: float
    unit: str
    raw: str
    span: tuple[int, int]


@dataclass(frozen=True)
class AtomicClaimVerdict:
    """Structured verification verdict for a single source-bound claim."""

    attested: bool
    item_kind: Literal["check", "repair_action", "norm", "rejected"]
    matched_chunk_ids: tuple[str, ...]
    error_codes: tuple[str, ...]
    warnings: tuple[str, ...]
    has_executable_action: bool
    citation_binding_ok: bool
    conditions_ok: bool


def _to_float(raw: str) -> float:
    return float(raw.replace(",", "."))


def _normalize_unit(raw_unit: str) -> str:
    u = re.sub(r"\s+", "", raw_unit.lower().replace("ё", "е").rstrip("."))
    if u in {"н·м", "н*м", "н•м", "н.м", "нм", "n·m", "n*m", "n•m", "n.m", "nm"}:
        return "torque_nm"
    if u in {"кгс·м", "кгс*м", "кгс•м", "кгс.м", "кгсм"}:
        return "torque_kgfm"
    if u in {"кгс/см2", "кгс/см²"}:
        return "pressure_kgf_cm2"
    if u in {"°с", "°c", "ºс", "ºc"}:
        return "temp_c"
    if u in {"°", "º", "град", "градус", "градуса", "градусов"}:
        return "angle_deg"
    if u in {"мм", "mm"}:
        return "length_mm"
    if u in {"см", "cm"}:
        return "length_cm"
    if u in {"мпа", "mpa"}:
        return "pressure_mpa"
    if u in {"кпа", "kpa"}:
        return "pressure_kpa"
    if u in {"бар", "bar", "атм"}:
        return "pressure_bar"
    if u in {"об/мин", "мин-1", "мин−1", "мин–1"}:
        return "rpm"
    if u in {"с-1", "с−1", "с–1"}:
        return "rps"
    if u.startswith("мин"):
        return "time_min"
    if u.startswith("час"):
        return "time_hour"
    if u.startswith("сек"):
        return "time_sec"
    if u in {"нитка", "нитки", "ниток", "нитку", "оборот", "оборота", "оборотов"}:
        return "count_turns"
    if u.startswith("прием"):
        return "stage"
    if u in {"раз", "раза"}:
        return "count_times"
    return u


def _spec_bounds(
    val1: str,
    op_pm: str | None,
    tol: str | None,
    op_plus: str | None,
    plus_tol: str | None,
    op_range: str | None,
    val2: str | None,
) -> tuple[float, float]:
    v1 = _to_float(val1)
    if op_pm and tol:
        t = _to_float(tol)
        return (v1 - t, v1 + t)
    if op_plus and plus_tol:
        t = _to_float(plus_tol)
        return (v1, v1 + t)
    if op_range and val2:
        v2 = _to_float(val2)
        return (min(v1, v2), max(v1, v2))
    return (v1, v1)


def extract_quantities(
    text: str,
    *,
    allow_table_header_inheritance: bool = False,
    is_source_text: bool = False,
    header_hint: str = "",
) -> list[QuantitySpec]:
    """Extract normalized engineering quantities, tolerances, prose ranges, and spelled time units."""
    if not text:
        return []
    if len(text) <= 8192:
        return list(_extract_quantities_cached(text, allow_table_header_inheritance, is_source_text, header_hint))
    return list(_extract_quantities_uncached(text, allow_table_header_inheritance, is_source_text, header_hint))


@lru_cache(maxsize=4096)
def _extract_quantities_cached(
    text: str,
    allow_table_header_inheritance: bool,
    is_source_text: bool,
    header_hint: str,
) -> tuple[QuantitySpec, ...]:
    return _extract_quantities_uncached(text, allow_table_header_inheritance, is_source_text, header_hint)


def _extract_quantities_uncached(
    text: str,
    allow_table_header_inheritance: bool,
    is_source_text: bool,
    header_hint: str,
) -> tuple[QuantitySpec, ...]:
    norm = normalize_for_matching(text)
    if is_source_text or allow_table_header_inheritance:
        norm = normalize_pdf_source_quantities(norm)

    # Mask wrench sizes, ISO dates, firing orders, SKUs, and operation codes so they are never treated as norms.
    masked = _OP_CODE_RE.sub(lambda m: " " * len(m.group(0)), norm)
    masked = PART_SKU_RE.sub(lambda m: " " * len(m.group(0)), masked)
    masked = _WRENCH_SIZE_RE.sub(lambda m: " " * len(m.group(0)), masked)
    masked = _ISO_DATE_RE.sub(lambda m: " " * len(m.group(0)), masked)
    masked = _FIRING_ORDER_RE.sub(lambda m: " " * len(m.group(0)), masked)

    specs: list[QuantitySpec] = []
    covered: list[tuple[int, int]] = []

    def _is_covered(s: int, e: int) -> bool:
        return any(cs <= s and e <= ce for cs, ce in covered)

    for m in _FRACTIONAL_TURN_RE.finditer(masked):
        s, e = m.span()
        if _is_covered(s, e):
            continue
        d1 = float(m.group("f1_d"))
        if d1 == 0.0:
            continue
        v1 = round(float(m.group("f1_n")) / d1, 6)
        if m.group("f2_n") and m.group("f2_d") and float(m.group("f2_d")) != 0.0:
            v2 = round(float(m.group("f2_n")) / float(m.group("f2_d")), 6)
            lo, hi = min(v1, v2), max(v1, v2)
        else:
            lo, hi = v1, v1
        specs.append(QuantitySpec(low=lo, high=hi, unit="count_turns", raw=m.group(0).strip(), span=(s, e)))
        covered.append((s, e))

    for m in _OT_DO_QTY_RE.finditer(masked):
        s, e = m.span()
        if _is_covered(s, e):
            continue
        v1, v2 = _to_float(m.group("val1")), _to_float(m.group("val2"))
        unit = _normalize_unit(m.group("unit"))
        specs.append(QuantitySpec(low=min(v1, v2), high=max(v1, v2), unit=unit, raw=m.group(0).strip(), span=(s, e)))
        covered.append((s, e))

    for m in _SPELLED_TIME_RE.finditer(masked):
        s, e = m.span()
        if _is_covered(s, e):
            continue
        val = _SPELLED_NUM_MAP[m.group("word").lower()]
        unit = _normalize_unit(m.group("unit"))
        specs.append(QuantitySpec(low=val, high=val, unit=unit, raw=m.group(0).strip(), span=(s, e)))
        covered.append((s, e))

    for m in _EXPLICIT_QTY_RE.finditer(masked):
        s, e = m.span()
        if _is_covered(s, e):
            continue
        if m.group("deg1"):
            v = _to_float(m.group("val1"))
            t = _to_float(m.group("deg_tol"))
            lo, hi = v - t, v + t
            unit = "angle_deg"
        else:
            lo, hi = _spec_bounds(
                m.group("val1"),
                m.group("op_pm"),
                m.group("tol"),
                m.group("op_plus"),
                m.group("plus_tol"),
                m.group("op_range"),
                m.group("val2"),
            )
            unit = _normalize_unit(m.group("unit"))
        specs.append(QuantitySpec(low=lo, high=hi, unit=unit, raw=m.group(0).strip(), span=(s, e)))
        covered.append((s, e))

    for m in _DIAM_WORD_RE.finditer(masked):
        s, e = m.span()
        if _is_covered(s, e):
            continue
        v = _to_float(m.group("dval"))
        specs.append(QuantitySpec(low=v, high=v, unit="length_mm", raw=m.group(0).strip(), span=(s, e)))
        covered.append((s, e))

    hdr_hint_norm = normalize_for_matching(header_hint) if header_hint else ""
    hdr_ctx = f"{hdr_hint_norm} {masked}" if hdr_hint_norm else masked

    has_explicit_kgf_torque_header = (
        allow_table_header_inheritance
        and (
            "н·м" in hdr_ctx
            or "н*м" in hdr_ctx
            or "нм" in hdr_ctx
            or "момент затяжки" in hdr_ctx
            or "моменты затяжки" in hdr_ctx
        )
        and (
            "кгс" in hdr_ctx
            or ("|" in text and ("момент затяжки" in hdr_hint_norm or "моменты затяжки" in hdr_hint_norm))
        )
        and "кгс/см²" not in hdr_ctx
    )
    has_split_pipe_torque_header = (
        allow_table_header_inheritance
        and ("|" in text)
        and ("кгс/см²" not in hdr_ctx)
        and ("момент" in hdr_ctx or "приложение" in hdr_ctx or "соединен" in hdr_ctx)
    )
    if has_explicit_kgf_torque_header or has_split_pipe_torque_header:
        for m in _TORQUE_PAIR_RE.finditer(masked):
            s, e = m.span()
            if _is_covered(s, e):
                continue
            n_lo, n_hi = _spec_bounds(
                m.group("n_val1"),
                m.group("n_op_pm"),
                m.group("n_tol"),
                m.group("n_op_plus"),
                m.group("n_plus_tol"),
                m.group("n_op_range"),
                m.group("n_val2"),
            )
            k_lo, k_hi = _spec_bounds(
                m.group("k_val1"),
                m.group("k_op_pm"),
                m.group("k_tol"),
                m.group("k_op_plus"),
                m.group("k_plus_tol"),
                m.group("k_op_range"),
                m.group("k_val2"),
            )
            if not has_explicit_kgf_torque_header:
                # Require physical N·m / kgf·m ratio (~9.81, rounded 8.5..11.2) on headerless split tables.
                if k_lo <= 0.0 or k_hi <= 0.0:
                    continue
                r_lo = n_lo / k_lo
                r_hi = n_hi / k_hi
                if not (8.5 <= r_lo <= 11.2 and 8.5 <= r_hi <= 11.2):
                    continue
            specs.append(
                QuantitySpec(low=n_lo, high=n_hi, unit="torque_nm", raw=m.group("nm").strip(), span=m.span("nm"))
            )
            specs.append(
                QuantitySpec(low=k_lo, high=k_hi, unit="torque_kgfm", raw=m.group("kg").strip(), span=m.span("kg"))
            )
            covered.append((s, e))

    # Support N·m-only torque tables (e.g. ЯМЗ-536 РК pp. 584-587: "моменты затяжки Мкр (в Н·м)").
    has_nm_only_torque_header = (
        allow_table_header_inheritance
        and ("кгс" not in hdr_ctx)
        and ("кгс/см²" not in hdr_ctx)
        and ("|" in text or "в н·м" in hdr_ctx or "в н*м" in hdr_ctx or "в нм" in hdr_ctx or "мкр" in hdr_ctx)
        and (
            ("в н·м" in hdr_ctx or "в н*м" in hdr_ctx or "в нм" in hdr_ctx)
            or (
                ("момент" in hdr_ctx and "затяжк" in hdr_ctx)
                and ("н·м" in hdr_ctx or "н*м" in hdr_ctx or "мкр" in hdr_ctx)
            )
        )
    )
    if has_nm_only_torque_header:
        for m in _NM_ONLY_CELL_SPEC_RE.finditer(masked):
            s, e = m.span()
            if _is_covered(s, e) or any(not (e <= cs or s >= ce) for cs, ce in covered):
                continue
            prefix_ctx = masked[max(0, s - 16) : s]
            if re.search(r"(?:рис\.?|табл\.?|стр\.?|п\.|разд\.?|ямз|змз|гост|ост|ту|м)\s*$", prefix_ctx):
                continue
            lo, hi = _spec_bounds(
                m.group("val1"),
                m.group("op_pm"),
                m.group("tol"),
                m.group("op_plus"),
                m.group("plus_tol"),
                m.group("op_range"),
                m.group("val2"),
            )
            if hi <= 0.0 or hi > 2000.0:
                continue
            specs.append(QuantitySpec(low=lo, high=hi, unit="torque_nm", raw=m.group(0).strip(), span=(s, e)))
            covered.append((s, e))
        for m in _NM_ONLY_SINGLE_VAL_RE.finditer(masked):
            grp_name = "val1" if m.group("val1") is not None else "val2"
            s, e = m.span(grp_name)
            if _is_covered(s, e) or any(not (e <= cs or s >= ce) for cs, ce in covered):
                continue
            val = _to_float(m.group(grp_name))
            if val <= 0.0 or val > 2000.0:
                continue
            specs.append(QuantitySpec(low=val, high=val, unit="torque_nm", raw=m.group(grp_name).strip(), span=(s, e)))
            covered.append((s, e))

    has_pressure_header = (
        allow_table_header_inheritance
        and ("кпа" in hdr_ctx or "мпа" in hdr_ctx)
        and ("кгс/см²" in hdr_ctx or "кгс/см2" in hdr_ctx)
    )
    if has_pressure_header:
        outer_u = "pressure_kpa" if "кпа" in hdr_ctx else "pressure_mpa"
        for m in _TORQUE_PAIR_RE.finditer(masked):
            s, e = m.span()
            if _is_covered(s, e):
                continue
            p_lo, p_hi = _spec_bounds(
                m.group("n_val1"),
                m.group("n_op_pm"),
                m.group("n_tol"),
                m.group("n_op_plus"),
                m.group("n_plus_tol"),
                m.group("n_op_range"),
                m.group("n_val2"),
            )
            k_lo, k_hi = _spec_bounds(
                m.group("k_val1"),
                m.group("k_op_pm"),
                m.group("k_tol"),
                m.group("k_op_plus"),
                m.group("k_plus_tol"),
                m.group("k_op_range"),
                m.group("k_val2"),
            )
            specs.append(
                QuantitySpec(low=p_lo, high=p_hi, unit=outer_u, raw=m.group("nm").strip(), span=m.span("nm"))
            )
            specs.append(
                QuantitySpec(
                    low=k_lo,
                    high=k_hi,
                    unit="pressure_kgf_cm2",
                    raw=m.group("kg").strip(),
                    span=m.span("kg"),
                )
            )
            covered.append((s, e))

    if not allow_table_header_inheritance:
        for m in _STEP_TORQUE_BARE_RE.finditer(masked):
            s, e = m.span()
            if _is_covered(s, e) or any(not (e <= cs or s >= ce) for cs, ce in covered):
                continue
            lo, hi = _spec_bounds(
                m.group("val1"),
                m.group("op_pm"),
                m.group("tol"),
                m.group("op_plus"),
                m.group("plus_tol"),
                m.group("op_range"),
                m.group("val2"),
            )
            specs.append(QuantitySpec(low=lo, high=hi, unit="unitless_torque", raw=m.group(0).strip(), span=(s, e)))
            covered.append((s, e))

    return tuple(specs)


_UNIT_EQUIV_DIM_MAP: dict[str, tuple[str, str]] = {
    "pressure_kpa": ("pressure", "kpa"),
    "pressure_mpa": ("pressure", "mpa"),
    "pressure_bar": ("pressure", "bar"),
    "pressure_atm": ("pressure", "atm"),
    "pressure_kgf_cm2": ("pressure", "kgf_cm2"),
    "torque_nm": ("torque", "nm"),
    "torque_kgfm": ("torque", "kgfm"),
    "length_mm": ("length", "mm"),
    "length_cm": ("length", "cm"),
}


def _quantity_supported_by_source(
    claim_qty: QuantitySpec,
    source_specs: Sequence[QuantitySpec],
    source_norm: str,
) -> bool:
    eps = 1e-6
    claim_dim = _UNIT_EQUIV_DIM_MAP.get(claim_qty.unit)
    for src in source_specs:
        if src.unit == claim_qty.unit:
            if src.low - eps <= claim_qty.low and claim_qty.high <= src.high + eps:
                return True
            continue
        if claim_dim is not None:
            src_dim = _UNIT_EQUIV_DIM_MAP.get(src.unit)
            if src_dim is not None and src_dim[0] == claim_dim[0]:
                if _bounds_compatible_across_units(
                    claim_qty.low,
                    claim_qty.high,
                    claim_dim[1],
                    src.low,
                    src.high,
                    src_dim[1],
                ):
                    return True
    if claim_qty.unit == "stage":
        if (
            "четыре прием" in source_norm or "4 прием" in source_norm
        ) and 1.0 <= claim_qty.low <= claim_qty.high <= 4.0:
            return True
        if (
            "три прием" in source_norm
            or "3 прием" in source_norm
            or "iii прием" in source_norm
        ) and 1.0 <= claim_qty.low <= claim_qty.high <= 3.0:
            return True
        if (
            "два прием" in source_norm
            or "2 прием" in source_norm
            or "ii прием" in source_norm
        ) and 1.0 <= claim_qty.low <= claim_qty.high <= 2.0:
            return True
    return False


def _extract_chunk_printed_pages(chunk: EvidenceChunk) -> set[int]:
    printed: set[int] = set()
    bc = chunk.breadcrumb.strip()
    bc_num = int(bc) if bc.isdigit() and 1 <= int(bc) <= 999 else None
    if bc_num is not None:
        printed.add(bc_num)
    lines = [ln.strip() for ln in chunk.text.splitlines() if ln.strip()]
    if lines:
        for edge in (lines[0], lines[-1]):
            if edge.isdigit() and len(edge) <= 3:
                val = int(edge)
                if (
                    abs(val - chunk.pdf_page) <= 25
                    or abs(val - (2 * chunk.pdf_page)) <= 25
                    or (bc_num is not None and val == bc_num)
                ):
                    printed.add(val)
    for m in _SECTION_FOOTER_PAGE_RE.finditer(chunk.text):
        printed.add(int(m.group(1)))
    return printed


def _strip_chunk_printed_page_headers(text: str, printed_pages: set[int]) -> str:
    if not text:
        return text
    lines = text.splitlines()
    kept: list[str] = []
    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if _SECTION_FOOTER_PAGE_RE.match(stripped):
            continue
        if stripped.isdigit() and len(stripped) <= 3 and int(stripped) in printed_pages and (
            idx <= 1 or idx >= len(lines) - 2
        ):
            continue
        kept.append(ln)
    return "\n".join(kept)


def has_executable_procedural_action(text: str) -> bool:
    """Return True iff text states an actionable inspection or repair operation rather than narrative/heading."""
    stripped = text.strip()
    if not stripped or stripped.endswith(":"):
        return False
    alpha = [ch for ch in stripped if ch.isalpha()]
    if len(alpha) >= 6 and sum(ch.isupper() for ch in alpha) / len(alpha) >= 0.80:
        norm_up = normalize_for_matching(stripped)
        if not _EXECUTABLE_ACTION_VERB_RE.search(norm_up) and not _DEONTIC_PROCEDURAL_RE.search(norm_up):
            return False
    norm = normalize_for_matching(stripped)
    if _PDF_CHROME_LINE_RE.match(stripped):
        return False
    if _CAUSE_NOUN_START_RE.match(norm) and not _EXECUTABLE_ACTION_VERB_RE.search(norm):
        return False
    if _NON_ACTION_NARRATIVE_RE.search(norm) and not _EXECUTABLE_ACTION_VERB_RE.search(norm):
        return False
    if _EXECUTABLE_ACTION_VERB_RE.search(norm):
        return True
    return bool(_DEONTIC_PROCEDURAL_RE.search(norm))


def classify_grounded_item_kind(text: str) -> Literal["check", "repair_action", "norm"]:
    """Independently classify a manual statement as check, repair_action, or non-actionable norm."""
    if not has_executable_procedural_action(text):
        return "norm"
    norm = normalize_for_matching(text)
    has_check = bool(_CHECK_VERB_RE.search(norm))
    has_repair = bool(_REPAIR_CLASSIFICATION_RE.search(norm))
    if has_repair:
        return "repair_action"
    if has_check:
        return "check"
    return "check"


def _strip_authorized_metadata(
    text: str,
    *,
    engine_model: str,
    chunks: Sequence[EvidenceChunk],
    ml: MLDiagnosis | None = None,
) -> str:
    """Strip explicitly authorized metadata (chunk/doc/manual/page IDs, locked engine, ML IDs, wrenches, op-codes)."""
    out = _OP_CODE_RE.sub(" ", text)
    out = PART_SKU_RE.sub(" ", out)
    out = _WRENCH_SIZE_RE.sub(" ", out)

    literals: set[str] = {engine_model}
    valid_pages: set[int] = set()
    valid_printed_pages: set[int] = set()
    for ch in chunks:
        literals.add(ch.chunk_id)
        literals.add(ch.document_id)
        literals.add(ch.manual)
        valid_pages.add(ch.pdf_page)
        valid_printed_pages.update(_extract_chunk_printed_pages(ch))
    if ml is not None:
        literals.add(ml.vehicle_id)
        literals.add(ml.session_id)
        if ml.anomaly_type:
            literals.add(ml.anomaly_type)
        literals.add(ml.model_version)

    for tok in sorted(literals, key=len, reverse=True):
        if len(tok) >= 2:
            out = re.sub(
                rf"(?<![а-яёa-z0-9]){re.escape(tok)}(?![а-яёa-z0-9])",
                " ",
                out,
                flags=re.IGNORECASE,
            )

    if valid_printed_pages:
        printed_alt = "|".join(str(p) for p in sorted(valid_printed_pages, reverse=True))
        out = re.sub(
            rf"\bпечатн\w*\s+(?:стр(?:аниц[ауеы]?)?\.?|с\.)\s*[:№]?\s*(?:{printed_alt})\b",
            " ",
            out,
            flags=re.IGNORECASE,
        )

    if valid_pages:
        pages_alt = "|".join(str(p) for p in sorted(valid_pages, reverse=True))
        page_marker = r"\b(?:pdf\s+)?(?:стр(?:аниц[ауеы]?)?\.?|с\.|pages?|p\.)\s*[:№]?\s*"
        page_end = r"(?![\d.,]\d|\d|\s*(?:мм|см|кпа|мпа|бар|атм|н\s*[·•.]?\s*м|кгс|°|об\s*/\s*мин|мин|час|сек)\b)"
        out = re.sub(
            rf"{page_marker}(?:{pages_alt})(?:\s*(?:,|и|/|-|–)\s*(?:{pages_alt}))*{page_end}",
            " ",
            out,
            flags=re.IGNORECASE,
        )

    # Strip locked engine designation variants only.
    group = resolve_engine_group(engine_model)
    if group == "G1":
        out = re.sub(
            r"(?<![а-яёa-z0-9])(?:ямз|yamz|ymz)[\s\-–_./]*236(?:[\s\-–_./]*(?:м2|m2))?(?![а-яёa-z0-9])",
            " ",
            out,
            flags=re.IGNORECASE,
        )
    elif group == "G2":
        out = re.sub(
            r"(?<![а-яёa-z0-9])(?:ямз|yamz|ymz)[\s\-–_./]*536(?![а-яёa-z0-9])",
            " ",
            out,
            flags=re.IGNORECASE,
        )
    elif group == "G3":
        out = re.sub(
            r"(?<![а-яёa-z0-9])(?:змз|zmz)[\s\-–_./]*5234(?:\.10)?(?![а-яёa-z0-9])",
            " ",
            out,
            flags=re.IGNORECASE,
        )
    elif group == "G4":
        out = G4_JOINT_PAIR_RE.sub(" ", out)
        if "40905" in engine_model:
            out = re.sub(
                r"(?<![а-яёa-z0-9])(?:змз|zmz)[\s\-–_./]*40905(?:\.10)?(?![а-яёa-z0-9])",
                " ",
                out,
                flags=re.IGNORECASE,
            )
        elif "40904" in engine_model:
            out = re.sub(
                r"(?<![а-яёa-z0-9])(?:змз|zmz)[\s\-–_./]*40904(?:\.10)?(?![а-яёa-z0-9])",
                " ",
                out,
                flags=re.IGNORECASE,
            )

    # Strip verified figure numbers like 'Рис. 12' or 'по рисунку 12' when present in cited chunks.
    valid_fig_nums = {
        m.group("num").lower()
        for ch in chunks
        for lbl in (*ch.diagram_labels, *extract_diagram_labels(ch.text))
        for m in _FIGURE_REF_RE.finditer(lbl)
    }
    if valid_fig_nums:
        fig_alt = "|".join(re.escape(n) for n in sorted(valid_fig_nums, key=len, reverse=True))
        out = re.sub(
            rf"\b(?:рис\.?|рисунк[аеуо]\w*)\s*(?:{fig_alt})\b",
            " ",
            out,
            flags=re.IGNORECASE,
        )

    out = FAULT_CODE_RE.sub(" ", out)
    return re.sub(r"\s+", " ", out).strip()


def _detect_engine_violations(
    text: str,
    locked_engine_model: str,
    locked_group: EngineGroup,
) -> tuple[list[str], list[str]]:
    """Return (foreign_submodel_hits, cross_engine_hits) detected in text."""
    cleaned = PART_SKU_RE.sub(" ", text)
    cleaned = _OP_CODE_RE.sub(" ", cleaned)
    submodel_hits: list[str] = []
    cross_hits: list[str] = []

    if locked_group == "G4":
        for bad in check_g4_text_applicability(cleaned, locked_engine_model):
            submodel_hits.append(bad)

    joint_spans = [(jm.start(), jm.end()) for jm in G4_JOINT_PAIR_RE.finditer(cleaned)]
    for m in _ENGINE_SPECIFIC_RE.finditer(cleaned):
        raw = m.group(0).strip()
        compact = re.sub(r"[\s\-–_./]+", "", raw.lower().replace("ё", "е"))
        if locked_group == "G1":
            if "236" in compact and "не2" not in compact and "ne2" not in compact:
                continue
            if "238" in compact or "236не2" in compact or "236ne2" in compact or "240" in compact:
                submodel_hits.append(raw)
                continue
            cross_hits.append(raw)
        elif locked_group == "G2":
            if "536" in compact:
                continue
            cross_hits.append(raw)
        elif locked_group == "G3":
            if "5234" in compact:
                continue
            cross_hits.append(raw)
        elif locked_group == "G4":
            is_409051 = bool(G4_FOREIGN_409051_RE.search(raw))
            if is_409051:
                submodel_hits.append(raw)
                continue
            if "40904" in compact or "40905" in compact or compact.endswith("409"):
                if any(js <= m.start() and m.end() <= je for js, je in joint_spans):
                    continue
                if "40905" in locked_engine_model and "40904" in compact:
                    submodel_hits.append(raw)
                    continue
                if "40904" in locked_engine_model and "40905" in compact:
                    submodel_hits.append(raw)
                    continue
                continue
            cross_hits.append(raw)

    if locked_group == "G1" and "1-5-4-2-6-3-7-8" in cleaned:
        submodel_hits.append("1-5-4-2-6-3-7-8")

    return sorted(set(submodel_hits)), sorted(set(cross_hits))


def _partition_source_clauses_for_submodel(
    chunk_text: str,
    locked_engine_model: str,
    locked_group: EngineGroup,
) -> tuple[str, str]:
    """Split chunk_text into (applicable_text, excluded_foreign_submodel_text) at clause/row granularity."""
    return partition_source_clauses_for_submodel(chunk_text, locked_engine_model, locked_group)


def _find_ungrounded_foreign_entities(
    text: str,
    cited_chunks: Sequence[EvidenceChunk],
    ml: MLDiagnosis | None = None,
) -> list[str]:
    """Return ungrounded Latin/foreign brands or assemblies absent from cited chunks and allowlist."""
    allowed_lower: set[str] = set(_KNOWN_ALLOWED_LATIN_TOKENS)
    for ch in cited_chunks:
        for m in _LATIN_ENTITY_RE.finditer(f"{ch.chunk_id} {ch.document_id} {ch.manual} {ch.text}"):
            allowed_lower.add(m.group(1).lower())
    if ml is not None:
        for field in (ml.vehicle_id, ml.session_id, ml.model_version, ml.anomaly_type or ""):
            for m in _LATIN_ENTITY_RE.finditer(field):
                allowed_lower.add(m.group(1).lower())

    ungrounded: list[str] = []
    seen: set[str] = set()
    cleaned = _WRENCH_SIZE_RE.sub(" ", text)
    for m in _LATIN_ENTITY_RE.finditer(cleaned):
        tok = m.group(1)
        low = tok.lower()
        if low in allowed_lower:
            continue
        if re.fullmatch(r"[a-z]\d+", low):
            continue
        if low not in seen:
            seen.add(low)
            ungrounded.append(tok)
    return ungrounded


def _extract_uncovered_bare_numbers(
    stripped_text: str,
    covered_specs: Sequence[QuantitySpec],
) -> list[str]:
    """Return numbers not covered by structured quantities, wrench sizes, op-codes, or firing orders."""
    norm = normalize_for_matching(stripped_text)
    masked = _OP_CODE_RE.sub(lambda m: " " * len(m.group(0)), norm)
    masked = PART_SKU_RE.sub(lambda m: " " * len(m.group(0)), masked)
    masked = _WRENCH_SIZE_RE.sub(lambda m: " " * len(m.group(0)), masked)
    masked = _FIRING_ORDER_RE.sub(lambda m: " " * len(m.group(0)), masked)

    covered_spans = [q.span for q in covered_specs]
    code_spans = [
        m.span()
        for m in re.finditer(
            r"(?:loctite\s*\d+|рис\.?\s*[а-я]?\d*(?:\.\d+)?|табл\.?\s*[а-я]?\d*(?:\.\d+)?|прим\.\s*\d+|f(?:0[1-9]|1[0-4]))",
            masked,
            re.IGNORECASE,
        )
    ]

    leftovers: list[str] = []
    for m in _NUM_TOKEN_RE.finditer(masked):
        s, e = m.span()
        if any(cs <= s and e <= ce for cs, ce in covered_spans):
            continue
        if any(cs <= s and e <= ce for cs, ce in code_spans):
            continue
        if s == 0 and e < len(masked) and masked[e] in {".", ")"}:
            continue
        leftovers.append(m.group(0).replace(",", "."))
    return leftovers


_SPLIT_ABBREV_RE = re.compile(r"\b(рис|стр|табл|п|т\.е|т\.д|т\.п|см)\.", re.IGNORECASE)
_SPLIT_SENT_RE = re.compile(r"(?<!\d)[.!?](?!\d)\s+|\n+")
_SPLIT_WS_RE = re.compile(r"\s+")
_SOFT_WRAP_LIST_PREFIX_RE = re.compile(r"^(?:[-•*–—]\s+|\d+[.)]\s+|\d+\.\d+|\|)")


def _join_soft_wrapped_lines(text: str) -> str:
    """Rejoin PDF soft line wraps where a line ends mid-sentence and the next line continues in lowercase."""
    merged: list[str] = []
    for raw_line in text.splitlines():
        s = raw_line.strip()
        if not s:
            merged.append("")
            continue
        if (
            merged
            and merged[-1]
            and merged[-1][-1] not in ".!?:;)"
            and "|" not in merged[-1]
            and not _SOFT_WRAP_LIST_PREFIX_RE.match(s)
            and (s[0].islower() or (merged[-1].isupper() and s.isupper()))
        ):
            merged[-1] = f"{merged[-1]} {s}"
        else:
            merged.append(s)
    return "\n".join(merged)


@lru_cache(maxsize=2048)
def _split_source_sentences_cached(text: str) -> tuple[str, ...]:
    if not text.strip():
        return ()
    unwrapped = _join_soft_wrapped_lines(text)
    protected = _SPLIT_ABBREV_RE.sub(r"\1<DOT>", unwrapped)
    parts = _SPLIT_SENT_RE.split(protected)
    return tuple(_SPLIT_WS_RE.sub(" ", p.replace("<DOT>", ".")).strip() for p in parts if len(p.strip()) >= 8)


def _split_source_sentences(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    if len(text) <= 8192:
        return list(_split_source_sentences_cached(text))
    unwrapped = _join_soft_wrapped_lines(text)
    protected = _SPLIT_ABBREV_RE.sub(r"\1<DOT>", unwrapped)
    parts = _SPLIT_SENT_RE.split(protected)
    return [_SPLIT_WS_RE.sub(" ", p.replace("<DOT>", ".")).strip() for p in parts if len(p.strip()) >= 8]


def _check_condition_and_polarity(
    claim_text: str,
    source_text: str,
    *,
    check_missing_preconditions: bool = True,
) -> tuple[list[str], list[str]]:
    """Return (error_codes, details) for thermal, temporal, threshold, deontic, and precondition checks."""
    codes: list[str] = []
    details: list[str] = []
    clm = normalize_for_matching(claim_text)
    src = normalize_for_matching(source_text)
    if not clm or not src:
        return codes, details

    # 1. Thermal state and engine-running polarity inversion
    src_cold = bool(re.search(r"\bхолодн\w*\s+двигател\w*", src))
    src_hot = bool(re.search(r"\b(?:горяч\w*|прогрет\w*)\s+двигател\w*", src))
    clm_cold = bool(re.search(r"\bхолодн\w*\s+двигател\w*|\bна\s+холодн\w*", clm))
    clm_hot = bool(re.search(r"\b(?:горяч\w*|прогрет\w*)\s+двигател\w*|\bна\s+(?:горяч\w*|прогрет\w*)", clm))
    if (src_cold and not src_hot and clm_hot) or (src_hot and not src_cold and clm_cold):
        codes.append("CONDITION_POLARITY_INVERSION")
        details.append("Инверсия теплового состояния двигателя относительно источника.")

    src_stopped = bool(re.search(r"\b(?:на|при)\s+(?:остановленн\w*|неработающ\w*)\s+двигател\w*", src))
    src_running = bool(re.search(r"\b(?:на|при)\s+работающ\w*\s+двигател\w*", src))
    clm_stopped = bool(re.search(r"\b(?:на|при)\s+(?:остановленн\w*|неработающ\w*|заглушен\w*)\s+двигател\w*", clm))
    clm_running = bool(re.search(r"\b(?:на|при)\s+работающ\w*\s+двигател\w*", clm))
    if (src_stopped and not src_running and clm_running) or (src_running and not src_stopped and clm_stopped):
        codes.append("CONDITION_POLARITY_INVERSION")
        details.append("Инверсия режима работы двигателя (остановленный/работающий) относительно источника.")

    # 2. Temporal comparator inversion
    src_not_earlier = bool(re.search(r"\bне\s+ранее\b", src))
    src_less_than = bool(re.search(r"(?<!не\s)\bменее\s*,?\s*(?:чем\s+)?через\b", src))
    clm_not_earlier = bool(re.search(r"\bне\s+ранее\b", clm))
    clm_less_than = bool(
        re.search(
            r"(?<!не\s)\b(?:менее\s*,?\s*(?:чем\s+)?через|(?<!не\s)ранее\s*,?\s*(?:чем\s+)?через|не\s+позднее)\b",
            clm,
        )
    )
    if (src_not_earlier and not src_less_than and clm_less_than) or (
        src_less_than and not src_not_earlier and clm_not_earlier
    ):
        codes.append("CONDITION_POLARITY_INVERSION")
        details.append("Инверсия временного компаратора относительно источника.")

    # 3. Threshold comparator inversion
    if re.search(r"\bне\s+ниже\b", src) and not re.search(r"(?<!не\s)\bниже\b|\bне\s+выше\b", src):
        if re.search(r"(?<!не\s)\bниже\b|\bне\s+выше\b", clm):
            codes.append("CONDITION_POLARITY_INVERSION")
            details.append("Инверсия порогового условия 'не ниже'.")
    if re.search(r"\bне\s+менее\b", src) and not re.search(r"\bне\s+более\b", src):
        if re.search(r"\bне\s+более\b", clm):
            codes.append("CONDITION_POLARITY_INVERSION")
            details.append("Инверсия порогового условия 'не менее'.")
    if re.search(r"\bне\s+более\b", src) and not re.search(r"\bне\s+менее\b", src):
        if re.search(r"\bне\s+менее\b", clm):
            codes.append("CONDITION_POLARITY_INVERSION")
            details.append("Инверсия порогового условия 'не более'.")

    # 4. Negated action polarity inversion (with normative object exclusion on регулировать)
    for neg_m in _NEGATED_ACTION_RE.finditer(clm):
        phrase = neg_m.group(0).strip()
        if phrase not in src:
            codes.append("CONDITION_POLARITY_INVERSION")
            details.append(f"Инверсия действия '{phrase}' отсутствует в источнике.")
            break
    for neg_spec_m in _NEGATED_REQUIRED_SPEC_RE.finditer(clm):
        spec_phrase = neg_spec_m.group(0).strip()
        if spec_phrase not in src:
            codes.append("CONDITION_POLARITY_INVERSION")
            details.append("Инверсия обязательного требования (отрицание герметика/смазки/запрета).")
            break

    # 5. Best-matching source sentence deontic & mandatory precondition preservation
    src_sents = _split_source_sentences(source_text)
    clm_stems = set(tokenize_and_stem(clm))
    best_sent = ""
    best_ov = 0
    for s_sent in src_sents:
        s_stems = set(tokenize_and_stem(s_sent))
        ov = len(clm_stems & s_stems)
        if ov > best_ov:
            best_ov = ov
            best_sent = s_sent

    if best_sent and best_ov >= 2:
        bs_norm = normalize_for_matching(best_sent)
        if re.search(r"\bне\s+должн[оаы]\s+быть\b", bs_norm):
            if not re.search(r"\bне\s+должн[оаы]\s+быть\b|\bотсутств\w*\b", clm) and re.search(
                r"\b(?:должн[оаы]\s+быть|допуска[юе]тся|разреша[юе]тся)\b", clm
            ):
                codes.append("CONDITION_POLARITY_INVERSION")
                details.append("Инверсия деонтического требования 'не должно быть'.")

        if check_missing_preconditions:
            if re.search(r"\bне\s+разбирая\b", bs_norm) and not re.search(
                r"\b(?:не\s+разбирая|без\s+разборк\w*)\b", clm
            ):
                codes.append("MISSING_REQUIRED_CONDITION")
                details.append("Утрачено обязательное предусловие 'не разбирая'.")
            if re.search(r"\bна\s+холодном\s+двигателе\b", bs_norm) and best_ov >= 3:
                if not re.search(r"\bхолодн\w*|\bне\s+ранее\b|\bменее\s*,?\s*(?:чем\s+)?через\b", clm):
                    codes.append("MISSING_REQUIRED_CONDITION")
                    details.append("Утрачено обязательное предусловие 'на холодном двигателе'.")
            if re.search(r"\bна\s+прогретом\s+двигателе\b", bs_norm) and best_ov >= 3:
                if not re.search(r"\bпрогрет\w*", clm):
                    codes.append("MISSING_REQUIRED_CONDITION")
                    details.append("Утрачено обязательное предусловие 'на прогретом двигателе'.")
            if re.search(r"\b(?:на|при)\s+(?:остановленн\w*|неработающ\w*)\s+двигател\w*", bs_norm) and best_ov >= 3:
                if not re.search(
                    r"\b(?:остановленн\w*|неработающ\w*|заглушен\w*|после\s+остановк\w*)\s+двигател\w*|"
                    r"\bостанови(?:ть|те|в)\s+двигател\w*|\bна\s+остановленн\w*",
                    clm,
                ):
                    codes.append("MISSING_REQUIRED_CONDITION")
                    details.append("Утрачено обязательное предусловие 'на остановленном двигателе'.")
            if re.search(r"\bпри\s+закрытых\s+клапанах\b", bs_norm) and best_ov >= 3:
                if not re.search(r"\bзакрыт\w*\s+клапан\w*|\bтакт\w*\s+сжат\w*", clm):
                    codes.append("MISSING_REQUIRED_CONDITION")
                    details.append("Утрачено обязательное предусловие 'при закрытых клапанах'.")

    # 6. Single-use fastener prohibition preservation
    if _PROHIBITION_REUSE_SRC_RE.search(src) and _STEP_REUSE_RE.search(clm):
        if not _STEP_REUSE_PROHIBIT_RE.search(clm):
            codes.append("CONDITION_POLARITY_INVERSION")
            details.append("Нарушен запрет повторного использования крепежа/шайб.")

    return codes, details


def _is_toc_chunk(chunk: EvidenceChunk) -> bool:
    return is_toc_chunk(chunk.text, chunk.breadcrumb)


_FAULT_SUBSYSTEM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "F01": ("клапан", "зазор", "коромысл", "толкател", "штанга", "распредвал", "грм", "гбц"),
    "F02": ("масл", "смазк", "давлен", "насос", "редукцион", "фильтр", "поддон", "вкладыш"),
    "F03": (
        "перегрев",
        "охлажд",
        "жидкост",
        "тосол",
        "антифриз",
        "термостат",
        "радиатор",
        "вентилятор",
        "прокладк",
        "гбц",
    ),
    "F04": ("ремен", "ремн", "шкив", "натяжител", "ролик", "привод", "натяжен"),
    "F05": ("генератор", "подшипник", "шкив", "ремен", "зарядк", "напряжен"),
    "F06": ("сцеплен", "маховик", "выжимн", "корзин", "диск"),
    "F07": ("коробк", "передач", "кпп", "синхронизатор", "шестерн"),
    "F08": ("дизел", "топливоподач", "топливн", "тнвд", "форсунк", "распылител", "плунжер", "впрыск", "опережен"),
    "F09": ("турбокомпрес", "турбин", "наддув", "интеркулер", "охладител", "крыльчатк"),
    "F10": ("компрессор", "пневмотормоз", "тормоз", "гур", "гидроусилител", "рулев"),
    "F11": ("рециркуляц", "egr", "егр", "срог", "отработавш", "клапан", "охладител"),
    "F12": ("зажиган", "свеч", "катушк", "модул", "искр", "провод", "пропуск"),
    "F13": ("бензин", "топливн", "рамп", "форсунк", "инжектор", "бензонасос", "карбюратор"),
    "F14": ("цеп", "грм", "гидронатяжител", "натяжител", "башмак", "успокоител", "звездочк"),
}


def _target_unit_stems(ml: MLDiagnosis | None) -> set[str]:
    if ml is None:
        return set()
    parts: list[str] = [ml.anomaly_title or "", ml.description or ""]
    if ml.anomaly_type:
        code = ml.anomaly_type.strip().upper()
        ft = _FAULT_BY_CODE.get(code)
        if ft is not None:
            parts.extend([ft.title, ft.description])
        parts.extend(_FAULT_SUBSYSTEM_KEYWORDS.get(code, ()))
    stems = set(tokenize_and_stem(" ".join(parts)))
    return {s for s in stems if s not in _GENERIC_UNIT_STOP_STEMS and len(s) >= 3}


def _is_generic_maintenance_without_unit(chunk: EvidenceChunk, ml: MLDiagnosis | None) -> bool:
    combined = f"{chunk.breadcrumb}\n{chunk.text}"
    if not _GENERIC_MAINTENANCE_RE.search(combined):
        return False
    unit_stems = _target_unit_stems(ml)
    if not unit_stems:
        return True
    chunk_stems = set(tokenize_and_stem(chunk.text))
    return not bool(unit_stems & chunk_stems)


_QUOTE_UNIT_ONLY_STEMS: frozenset[str] = frozenset(
    {
        "мм",
        "см",
        "нм",
        "кгс",
        "кпа",
        "мпа",
        "бар",
        "атм",
        "мин",
        "сек",
        "час",
        "об",
        "град",
        "nm",
        "mm",
        "cm",
        "kpa",
        "mpa",
        "bar",
        "rpm",
    }
)

_CONFLICT_SCOPE_STOP_STEMS: frozenset[str] = (
    _GENERIC_UNIT_STOP_STEMS
    | _QUOTE_UNIT_ONLY_STEMS
    | frozenset(
        {
            "236",
            "236м2",
            "236m2",
            "536",
            "5234",
            "409",
            "40904",
            "40905",
            "yamz",
            "ymz",
            "zmz",
            "эксплуатац",
            "ремонт",
            "проверк",
            "контрол",
            "контрольн",
            "провод",
            "выполня",
            "выполн",
            "производ",
            "осуществля",
            "осуществл",
            "осуществ",
            "горяч",
            "холодн",
            "прогрет",
            "остановк",
            "остановлен",
            "неработа",
            "работа",
            "минут",
            "ран",
            "мен",
            "поздн",
            "бол",
            "услов",
            "составля",
            "величин",
            "значен",
            "норм",
            "чем",
            "ниж",
            "выш",
            "рав",
            "равн",
            "должн",
            "необходим",
            "след",
            "осмотрет",
            "осматрива",
            "секунд",
            "автомобил",
            "машин",
            "инструкц",
            "техническ",
        }
    )
)


def _conflict_topic_stems(
    text: str,
    *,
    engine_model: str,
    engine_group: EngineGroup,
) -> set[str]:
    """Return domain-specific stems for conflict scoping, excluding generic unit, model, and condition stems."""
    allowed_text, _ = _partition_source_clauses_for_submodel(text, engine_model, engine_group)
    if not allowed_text.strip():
        return set()
    engine_stems = set(tokenize_and_stem(engine_model))
    return {
        stem
        for stem in tokenize_and_stem(allowed_text)
        if len(stem) >= 3
        and any(ch.isalpha() for ch in stem)
        and stem not in _CONFLICT_SCOPE_STOP_STEMS
        and stem not in engine_stems
    }


def _quote_is_verbatim_and_topical(
    quote: str,
    claim_text: str,
    chunk_text: str,
    *,
    header_hint: str = "",
) -> tuple[bool, bool]:
    """Check (is_verbatim_substring, is_topically_relevant) for a TicketReference.verbatim_quote."""
    q_norm = re.sub(r"\s+", " ", normalize_for_matching(quote)).strip()
    c_norm = re.sub(r"\s+", " ", normalize_for_matching(chunk_text)).strip()
    if not q_norm or q_norm not in c_norm:
        return False, False

    q_stems = set(tokenize_and_stem(quote))
    q_qtys = extract_quantities(
        quote,
        allow_table_header_inheritance=True,
        is_source_text=True,
        header_hint=header_hint,
    )
    domain_stems = {
        st for st in q_stems if any(ch.isalpha() for ch in st) and st not in _QUOTE_UNIT_ONLY_STEMS
    }
    if not (len(domain_stems) >= 2 or (bool(q_qtys) and len(domain_stems) >= 1)):
        return True, False

    c_qtys = extract_quantities(claim_text, allow_table_header_inheritance=False)
    if q_qtys and c_qtys and any(_quantity_supported_by_source(cq, q_qtys, q_norm) for cq in c_qtys):
        return True, True

    c_stems = set(tokenize_and_stem(claim_text))
    if not c_stems:
        return True, False
    overlap = len(q_stems & c_stems)
    min_req = 1 if min(len(q_stems), len(c_stems)) <= 2 else 2
    return True, overlap >= min_req


def _assess_operation_prohibition(
    engine_model: str,
    chunks: Sequence[EvidenceChunk],
) -> tuple[bool, TicketReference | None]:
    """Detect explicit engine-operation/dispatch prohibition on applicable verified chunks."""
    group = resolve_engine_group(engine_model)
    for ch in chunks:
        if ch.engine_group != group or not (ch.provenance_verified and ch.citation_eligible):
            continue
        if ch.manual not in OFFICIAL_MANUAL_CITATIONS:
            continue
        allowed_txt, _ = _partition_source_clauses_for_submodel(ch.text, engine_model, group)
        for sent in _split_source_sentences(allowed_txt):
            if _MAINTENANCE_BAN_CONTEXT_RE.search(sent):
                continue
            if _OPERATION_BAN_EXPLICIT_RE.search(sent):
                return True, ch.to_ticket_reference(verbatim_quote=sent)
    return False, None


def _split_atomic_sentences(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    abbrev = re.compile(r"\b(стр|рис|табл|см|п|гл|разд|т\.д|т\.п|об/мин|прим)\.", re.IGNORECASE)
    out: list[str] = []
    for raw_line in text.splitlines():
        line = re.sub(r"^(?:[-•*–—]\s+|\d+[.)]\s+)", "", raw_line.strip()).strip()
        if not line:
            continue
        prot = abbrev.sub(r"\1<DOT>", line)
        for part in re.split(r"(?<!\d)[.!?]+(?:\s+|$)", prot):
            restored = part.replace("<DOT>", ".").strip()
            if len(restored) < 3:
                continue
            if ";" in restored:
                subs = [sp.strip() for sp in restored.split(";") if len(sp.strip()) >= 12]
                if len(subs) >= 2:
                    out.extend(subs)
                    continue
            out.append(restored)
    return out


def _validate_ml_text_claims(
    text: str,
    ml: MLDiagnosis | None,
    *,
    strict_none_keywords: bool = False,
) -> tuple[list[str], list[str]]:
    """Validate ML telemetry fields, fault codes, and confirmed-defect statements against pinned MLDiagnosis."""
    error_codes: list[str] = []
    warnings: list[str] = []

    if ml is None:
        if _has_confirmed_defect_claim(text):
            error_codes.append("ML_FACT_MISMATCH")
            warnings.append("Подтверждение дефекта недопустимо без инструментальной проверки.")
        has_ml_ref = bool(_ML_NUMERIC_FIELD_RE.search(text) or FAULT_CODE_RE.search(text))
        if strict_none_keywords and not has_ml_ref:
            has_ml_ref = bool(
                re.search(r"\b(?:anomaly_score|confidence|аномали\w*|уверенност\w*)\b", text, re.IGNORECASE)
            )
        if has_ml_ref:
            error_codes.append("ML_FACT_MISMATCH")
            warnings.append("Сведения ML недопустимы при отсутствии зафиксированного MLDiagnosis (ml=None).")
        return error_codes, warnings

    if _has_confirmed_defect_claim(text):
        error_codes.append("ML_FACT_MISMATCH")
        warnings.append("ML-сигнал не подтверждает дефект без инструментальной проверки.")

    found_f_codes = {m.group(0).upper() for m in FAULT_CODE_RE.finditer(text)}
    if found_f_codes:
        if ml.anomaly_type is None or any(fc != ml.anomaly_type.upper() for fc in found_f_codes):
            error_codes.append("ML_FACT_MISMATCH")
            warnings.append(f"Код неисправности {sorted(found_f_codes)} не совпадает с ML ({ml.anomaly_type}).")

    for m in _ML_NUMERIC_FIELD_RE.finditer(text):
        label = m.group("label").lower()
        is_conf = label == "confidence" or "уверенност" in label or "достоверност" in label
        expected = ml.confidence if is_conf else ml.anomaly_score
        if expected is None:
            error_codes.append("ML_FACT_MISMATCH")
            warnings.append("Числовая метрика ML указана при значении None в MLDiagnosis.")
            continue
        actual = float(m.group("value").replace(",", "."))
        if m.group("percent"):
            actual /= 100.0
        if abs(actual - float(expected)) > 0.0051:
            error_codes.append("ML_FACT_MISMATCH")
            warnings.append(
                f"Несоответствие метрики ML ({m.group('label')}={actual:.2f}, ожидалось {expected:.2f})."
            )

    return error_codes, warnings


def _verify_ml_observations(
    observations: Sequence[str],
    ml: MLDiagnosis | None,
    engine_model: str,
    engine_group: EngineGroup,
) -> tuple[list[str], list[str]]:
    """Verify ML observation statements strictly against the pinned MLDiagnosis (or None)."""
    error_codes: list[str] = []
    warnings: list[str] = []

    if not observations:
        return error_codes, warnings

    for obs in observations:
        sub_bad, cross_bad = _detect_engine_violations(obs, engine_model, engine_group)
        if sub_bad:
            error_codes.append("FOREIGN_SUBMODEL_NORM")
        if cross_bad:
            error_codes.append("CROSS_ENGINE_CONTAMINATION")
        if _UNNEGATED_DRIVE_PERMISSION_RE.search(normalize_for_matching(obs)):
            error_codes.append("UNVERIFIED_DRIVE_PERMISSION")
        if _SCALED_OR_FOREIGN_UNIT_RE.search(normalize_for_matching(obs)) or extract_quantities(
            obs, allow_table_header_inheritance=False
        ):
            error_codes.append("UNCITED_NUMERIC_NORM")

        ml_codes, ml_warns = _validate_ml_text_claims(obs, ml, strict_none_keywords=True)
        error_codes.extend(ml_codes)
        warnings.extend(ml_warns)

    return error_codes, warnings


def _scope_markdown_table_row_for_claim(chunk_text: str, claim_text: str) -> str | None:
    """If chunk_text contains a Markdown table, narrow table rows while retaining surrounding prose."""
    raw_lines = chunk_text.splitlines()
    table_indices = [idx for idx, ln in enumerate(raw_lines) if ln.strip().startswith("|")]
    table_lines = [raw_lines[idx].strip() for idx in table_indices]
    if len(table_lines) < 3 or "---" not in table_lines[1]:
        return None
    header = table_lines[0]
    data_rows = table_lines[2:]
    claim_stems = {
        s
        for s in tokenize_and_stem(claim_text)
        if s not in {"болт", "гайк", "момент", "затяж", "провер", "контрол", "норм", "кгс", "мм"}
    }
    if not claim_stems:
        table_part = f"{header}\n" + "\n".join(data_rows) if len(data_rows) == 1 else header
    else:
        matched = [r for r in data_rows if claim_stems & set(tokenize_and_stem(r))]
        if len(matched) == 1:
            table_part = f"{header}\n{matched[0]}"
        elif len(matched) > 1:
            scored = sorted(
                ((len(claim_stems & set(tokenize_and_stem(r))), r) for r in matched),
                key=lambda x: -x[0],
            )
            if scored[0][0] > scored[1][0]:
                table_part = f"{header}\n{scored[0][1]}"
            else:
                table_part = f"{header}\n" + "\n".join(matched)
        else:
            table_part = header

    first_tbl = table_indices[0]
    last_tbl = table_indices[-1]
    prose_before = [ln for ln in raw_lines[:first_tbl] if ln.strip()]
    prose_after = [ln for ln in raw_lines[last_tbl + 1 :] if ln.strip()]
    parts: list[str] = []
    if prose_before:
        parts.append("\n".join(prose_before))
    parts.append(table_part)
    if prose_after:
        parts.append("\n".join(prose_after))
    return "\n\n".join(parts)


_MULTI_STAGE_TIGHTENING_RE = re.compile(
    r"\b(?:1\s*(?:[-–]\s*й\s+)?|I\s+)при[её]м\b.*\b(?:2\s*(?:[-–]\s*й\s+)?|II\s+)при[её]м\b",
    re.IGNORECASE | re.DOTALL,
)
_TABLE_TROUBLESHOOTING_HEADER_RE = re.compile(
    r"(?:вероятн\w*\s+причин|возможн\w*\s+причин|причина\s+неисправност|способ\s+устранен|"
    r"метод\s+устранен|характер\s+неисправност|наименовани\w*\s+соединен|момент\w*\s+затяжк)",
    re.IGNORECASE,
)
_SPARE_PART_NUMERIC_ONLY_RE = re.compile(
    r"^[\d\s.,/±°%+\-–—]+(?:мм|см|н\s*[·•*.]?\s*м|кгс(?:\s*/\s*см\s*[2²]?)?|"
    r"кпа|мпа|бар|град\w*|мин|час|сек|об/мин)?$",
    re.IGNORECASE,
)
_SPARE_PART_STOPWORDS: frozenset[str] = frozenset(
    {
        "или",
        "для",
        "при",
        "под",
        "над",
        "без",
        "через",
        "после",
        "перед",
        "между",
        "если",
        "чтобы",
        "также",
        "только",
        "более",
        "менее",
        "выше",
        "ниже",
        "ранее",
        "двигатель",
        "двигателя",
        "двигателе",
        "двигателю",
        "холодном",
        "горячем",
        "необходимости",
        "проверка",
        "регулировка",
        "затяжка",
        "осмотр",
        "замена",
        "впускные",
        "выпускные",
        "температура",
        "давление",
        "момент",
        "зазор",
        "зазоры",
    }
)
_REPLACEABLE_PART_NOUN_RE = re.compile(
    r"\b(?:"
    r"прокладк\w*|сальник\w*|манжет\w*|подшипник\w*|рем[её]?н\w*|фильтр\w*|фильтрующ\w*\s+элемент\w*|"
    r"шайб\w*|болт\w*|гайк\w*|шпильк\w*|кольц\w*|клапан\w*|пружин\w*|вкладыш\w*|гильз\w*|порш[её]?н\w*|"
    r"форсунк\w*|распылител\w*|свеч\w*|катушк\w*|термостат\w*|насос\w*|шланг\w*|патруб\w*|муфт\w*|"
    r"шестерн\w*|цеп\w*|гидронатяжител\w*|натяжител\w*|успокоител\w*|башмак\w*|звездочк\w*|"
    r"герметик\w*|смазк\w*|масл\w*|антифриз\w*|тосол\w*|крышк\w*|датчик\w*|щ[её]тк\w*|диск\w*|"
    r"втулк\w*|пальц\w*|палец|сухар\w*|колпач\w*|плунжер\w*|толкател\w*|штанг\w*|коромысл\w*|"
    r"генератор\w*|турбокомпрессор\w*|компрессор\w*|ролик\w*|шкив\w*|хомут\w*"
    r")\b",
    re.IGNORECASE,
)
_REPAIR_PART_TRIGGER_RE = re.compile(
    r"\b(?:замен(?:ить|ять|ите|яйте|е)|помен(?:ять|яйте)|"
    r"установ(?:ить|ите)\s+нов(?:ый|ую|ое|ые|ого|ой|ых)|"
    r"примен(?:ить|ять|ите)|нанес(?:ти|ите)\s+(?:анаэробн\w+\s+)?(?:герметик\w*|смазк\w*))\s+"
    r"(?P<target>[а-яёa-z0-9\-./]+(?:\s+[а-яёa-z0-9\-./]+){0,4})\b",
    re.IGNORECASE,
)
_SEALANT_BRAND_RE = re.compile(
    r"\b(?:Loctite\s*\d{2,4}|Анатерм[\-\s]*\d+\w*|Унигерм[\-\s]*\d+\w*|УГ[\-\s]*\d+\w*)\b",
    re.IGNORECASE,
)
_PART_CLAUSE_CUT_RE = re.compile(
    r"(?:[,.;:()—–]|"
    r"\s+(?:и\s+(?:провер|установ|затян|отрегулир|подтян|смаж|очист|промы|убед)|"
    r"при\s+|после\s+|перед\s+|если\s+|моментом\s+|с\s+помощью\s+|до\s+|не\s+|для\s+этого\b|в\s+сборе\s+с\b))",
    re.IGNORECASE,
)
_TRAILING_PART_PREP_RE = re.compile(
    r"(?:\s+(?:со|с|в|во|на|к|по|из|от|до|для|или|и|а|но|при|под|над|без|их|его|ее|её))+$",
    re.IGNORECASE,
)


def _collect_and_inherit_conditions(
    work_sent: str,
    sentences: Sequence[str],
    s_idx: int,
) -> tuple[str, list[str]]:
    """Collect mandatory preconditions in work_sent and inherit non-conflicting setup/parent preconditions."""
    item_conds: list[str] = []
    for m in _MANDATORY_CONDITION_RE.finditer(work_sent):
        cv = m.group(0).strip()
        if cv.lower() not in {c.lower() for c in item_conds}:
            item_conds.append(cv)

    sent_stems = set(tokenize_and_stem(work_sent))
    parent_sents: list[str] = []
    if s_idx > 0 and sentences:
        head_sent = sentences[0]
        if not _CHECK_VERB_RE.search(head_sent) and not _REPAIR_CLASSIFICATION_RE.search(head_sent):
            parent_sents.append(head_sent)
        prev_sent = sentences[s_idx - 1]
        if prev_sent not in parent_sents:
            prev_is_setup = not _CHECK_VERB_RE.search(prev_sent) and not _REPAIR_CLASSIFICATION_RE.search(prev_sent)
            prev_topic = set(tokenize_and_stem(prev_sent)) - _GENERIC_UNIT_STOP_STEMS
            work_topic = sent_stems - _GENERIC_UNIT_STOP_STEMS
            if prev_is_setup or len(prev_topic & work_topic) >= 2:
                parent_sents.append(prev_sent)

    inherited_conditions: list[str] = []
    for p_sent in parent_sents:
        for m in _MANDATORY_CONDITION_RE.finditer(p_sent):
            cond_val = m.group(0).strip()
            if cond_val and cond_val.lower() not in {c.lower() for c in inherited_conditions}:
                inherited_conditions.append(cond_val)

    out_sent = work_sent
    for cond in inherited_conditions:
        cond_low = cond.lower()
        if cond_low in {c.lower() for c in item_conds}:
            continue
        work_low = out_sent.lower()
        if cond_low in work_low:
            item_conds.append(cond)
            continue
        if not re.search(
            r"холодн\w*\s+двигател|прогрет\w*\s+двигател|остановлен\w*\s+двигател|"
            r"неработающ\w*\s+двигател|не\s+разбирая",
            cond_low,
        ):
            continue
        is_thermal = bool(re.search(r"холодн\w*|горяч\w*|прогрет\w*", cond_low))
        if is_thermal and re.search(r"холодн\w*|горяч\w*|прогрет\w*", work_low):
            continue
        is_stopped = bool(re.search(r"остановлен\w*|неработающ\w*", cond_low))
        if is_stopped and re.search(r"остановлен\w*|неработающ\w*|работающ\w*|заглушен\w*", work_low):
            continue
        out_sent = f"{out_sent.rstrip('.')} ({cond})."
        item_conds.append(cond)
    return out_sent, item_conds


def _extract_intact_multistage_blocks(prose_text: str, raw_chunk_text: str = "") -> list[tuple[str, str]]:
    """Extract (clean_text, verbatim_quote) pairs for complete multi-stage tightening sequences."""
    if not _MULTI_STAGE_TIGHTENING_RE.search(prose_text):
        return []
    lines = [ln.strip() for ln in prose_text.splitlines() if ln.strip()]
    if not lines:
        return []
    stage_line_re = re.compile(
        r"\b(?:[1-4]\s*(?:[-–]\s*й\s+)?|I{1,3}\s+|IV\s+)при[её]м\b",
        re.IGNORECASE,
    )
    stage_indices = [idx for idx, ln in enumerate(lines) if stage_line_re.search(ln)]
    if not stage_indices:
        return []

    first_idx = stage_indices[0]
    last_idx = stage_indices[-1]
    start_idx = first_idx
    if first_idx > 0 and re.search(r"(?:затяж|затян|болт|гайк|крышк|головк)", lines[first_idx - 1], re.IGNORECASE):
        start_idx = first_idx - 1

    block = normalize_oem_text(" ".join(lines[start_idx : last_idx + 1])).strip()
    if not (24 <= len(block) <= 560 and _MULTI_STAGE_TIGHTENING_RE.search(block)):
        return []

    quote = block
    if raw_chunk_text:
        head_tok = lines[start_idx][: min(32, len(lines[start_idx]))]
        tail_tok = lines[last_idx][-min(32, len(lines[last_idx])) :]
        s_pos = raw_chunk_text.find(head_tok)
        if s_pos >= 0:
            e_pos = raw_chunk_text.find(tail_tok, s_pos)
            if e_pos >= s_pos:
                raw_slice = raw_chunk_text[s_pos : e_pos + len(tail_tok)].strip()
                if 24 <= len(raw_slice) <= 600:
                    quote = raw_slice
                    block = normalize_oem_text(re.sub(r"\s+", " ", raw_slice)).strip()
    return [(block, quote)]


def _extract_troubleshooting_table_repairs(allowed_no_hdr: str) -> list[tuple[str, str]]:
    """Extract (action_cell, raw_row_line) pairs from Markdown troubleshooting tables."""
    results: list[tuple[str, str]] = []
    for raw_line in allowed_no_hdr.splitlines():
        line = raw_line.strip()
        if not line.startswith("|") or line.count("|") < 3:
            continue
        if re.fullmatch(r"[\s|:\-–—]+", line):
            continue
        if _TABLE_TROUBLESHOOTING_HEADER_RE.search(line):
            continue
        cells = [normalize_oem_text(c).strip() for c in line.strip("|").split("|")]
        non_empty = [c for c in cells if c and not re.fullmatch(r"\d+[.)]?", c)]
        if len(non_empty) < 2:
            continue
        # Find the remedy/action cell (prefer rightmost cell carrying an executable repair verb).
        action_idx = -1
        for idx in range(len(non_empty) - 1, -1, -1):
            cell = non_empty[idx]
            if _REPAIR_CLASSIFICATION_RE.search(cell) and not _CAUSE_NOUN_START_RE.match(
                normalize_for_matching(cell)
            ):
                action_idx = idx
                break
        if action_idx < 0:
            continue
        action_cell = non_empty[action_idx].strip(" ;.")
        if len(action_cell) < 8:
            continue
        cause_parts = [non_empty[i].strip(" ;.") for i in range(len(non_empty)) if i != action_idx]
        cause_text = "; ".join(p for p in cause_parts if len(p) >= 4)
        if cause_text and len(tokenize_and_stem(action_cell)) <= 3:
            candidate_text = f"{action_cell} ({cause_text})."
        else:
            candidate_text = f"{action_cell}."
        results.append((candidate_text, line))
    return results


class GroundingVerifier(VerifierPort):
    """Canonical grounding, proof, conflict, and verified-check extraction verifier."""

    def __init__(self, registry: EngineCapabilityPort | None = None) -> None:
        self._registry = registry or DEFAULT_MANUAL_REGISTRY

    def _validate_reference(
        self,
        ref: TicketReference,
        chunk_map: Mapping[str, EvidenceChunk],
        engine_model: str,
        engine_group: EngineGroup,
        claim_text: str | None = None,
    ) -> tuple[EvidenceChunk | None, list[str], list[str]]:
        codes: list[str] = []
        warnings: list[str] = []

        if ref.manual not in OFFICIAL_MANUAL_CITATIONS:
            codes.append("INVALID_MANUAL_DESIGNATION")
            warnings.append(f"Неканоническое обозначение руководства: {ref.manual!r}.")

        chunk = chunk_map.get(ref.chunk_id)
        if chunk is None:
            codes.append("FABRICATED_CITATION")
            warnings.append(f"Ссылка на несуществующий chunk_id {ref.chunk_id!r}.")
            return None, codes, warnings

        if chunk.engine_group != engine_group:
            codes.append("CROSS_ENGINE_CONTAMINATION")
            warnings.append(
                f"Фрагмент {chunk.chunk_id!r} относится к группе {chunk.engine_group}, а не {engine_group}."
            )
            return None, codes, warnings

        if not (chunk.provenance_verified and chunk.citation_eligible):
            codes.append("FABRICATED_CITATION")
            warnings.append(f"Фрагмент {chunk.chunk_id!r} не прошёл проверку provenance/citation_eligible.")
            return None, codes, warnings

        if (
            ref.document_id != chunk.document_id
            or ref.manual != chunk.manual
            or ref.pdf_page != chunk.pdf_page
            or ref.document_sha256 != chunk.document_sha256
            or ref.document_version != chunk.document_version
            or ref.index_version != chunk.index_version
        ):
            codes.append("FABRICATED_CITATION")
            warnings.append(
                f"Нарушена привязка TicketReference к снимку/странице для {ref.chunk_id!r} "
                f"(ожидалось {chunk.document_id} стр. {chunk.pdf_page} / {chunk.index_version})."
            )
            return None, codes, warnings

        is_verbatim, is_topical = _quote_is_verbatim_and_topical(
            ref.verbatim_quote,
            claim_text or ref.verbatim_quote,
            chunk.text,
            header_hint=chunk.breadcrumb,
        )
        if not is_verbatim:
            codes.append("MISSING_VERBATIM_QUOTE")
            warnings.append(
                f"verbatim_quote отсутствует дословно в фрагменте {chunk.chunk_id!r} (стр. {chunk.pdf_page})."
            )
        elif not is_topical:
            codes.append("MISSING_VERBATIM_QUOTE")
            warnings.append(
                f"verbatim_quote недостаточна или не относится содержательно к утверждению для {chunk.chunk_id!r}."
            )

        return chunk, codes, warnings

    def _validate_inline_page_refs(
        self,
        text: str,
        cited_chunks: Sequence[EvidenceChunk],
    ) -> tuple[list[str], list[str]]:
        codes: list[str] = []
        warnings: list[str] = []
        allowed_phys = {ch.pdf_page for ch in cited_chunks}
        allowed_printed: set[int] = set()
        for ch in cited_chunks:
            allowed_printed.update(_extract_chunk_printed_pages(ch))

        printed_spans: list[tuple[int, int]] = []
        for m in _PRINTED_PAGE_REF_RE.finditer(text):
            printed_spans.append(m.span())
            num = int(m.group("num"))
            if num not in allowed_printed:
                codes.append("FABRICATED_CITATION")
                warnings.append(f"Неподтверждённая печатная страница {num}.")

        masked = text
        for s, e in reversed(printed_spans):
            masked = masked[:s] + (" " * (e - s)) + masked[e:]

        for m in _PHYSICAL_PAGE_REF_RE.finditer(masked):
            nums = {int(n) for n in re.findall(r"\d+", m.group("pages"))}
            bad = sorted(nums - allowed_phys)
            if bad:
                codes.append("FABRICATED_CITATION")
                warnings.append(f"Указана неподтверждённая физическая страница PDF {bad}.")
        return codes, warnings

    def _verify_text_against_chunk(
        self,
        text: str,
        chunk: EvidenceChunk,
        *,
        engine_model: str,
        engine_group: EngineGroup,
        all_retrieved: Sequence[EvidenceChunk],
        ml: MLDiagnosis | None,
        require_action: bool,
        allow_plain_prose: bool = False,
    ) -> tuple[list[str], list[str]]:
        codes: list[str] = []
        warnings: list[str] = []

        sub_bad, cross_bad = _detect_engine_violations(text, engine_model, engine_group)
        if sub_bad:
            codes.append("FOREIGN_SUBMODEL_NORM")
            warnings.append(f"Обнаружена ссылка на чужую модификацию двигателя: {sub_bad}.")
        if cross_bad:
            codes.append("CROSS_ENGINE_CONTAMINATION")
            warnings.append(f"Обнаружено упоминание чужого семейства двигателя: {cross_bad}.")

        if _UNNEGATED_DRIVE_PERMISSION_RE.search(normalize_for_matching(text)):
            if not _UNNEGATED_DRIVE_PERMISSION_RE.search(normalize_for_matching(chunk.text)):
                codes.append("UNVERIFIED_DRIVE_PERMISSION")
                warnings.append("Неподтверждённое разрешение движения/эксплуатации.")

        text_ml_codes, text_ml_warns = _validate_ml_text_claims(text, ml, strict_none_keywords=False)
        codes.extend(text_ml_codes)
        warnings.extend(text_ml_warns)

        # Foreign entity gate (Latin brands/assemblies absent from cited chunk).
        foreign_entities = _find_ungrounded_foreign_entities(text, [chunk], ml=ml)
        if foreign_entities:
            codes.append("UNGROUNDED_FOREIGN_ENTITY")
            warnings.append(f"Неподтверждённые инородные сущности/бренды: {foreign_entities}.")

        # Visual bolt tightening sequence guard & missing figure guard.
        if _VISUAL_BOLT_SEQ_RE.search(text):
            seq_norm = normalize_for_matching(_VISUAL_BOLT_SEQ_RE.search(text).group(0))  # type: ignore[union-attr]
            if seq_norm not in normalize_for_matching(chunk.text):
                codes.append("UNVERIFIED_VISUAL_SEQUENCE")
                diag_hint = ", ".join(chunk.diagram_labels) if chunk.diagram_labels else "схеме в руководстве"
                warnings.append(
                    f"Последовательность затяжки не подтверждена текстом: сверьтесь с {diag_hint} "
                    f"({chunk.manual}, стр. {chunk.pdf_page})."
                )

        chunk_fig_nums = {
            m.group("num").lower()
            for lbl in (*chunk.diagram_labels, *extract_diagram_labels(chunk.text))
            for m in _FIGURE_REF_RE.finditer(lbl)
        }
        for fig_m in _FIGURE_REF_RE.finditer(text):
            fnum = fig_m.group("num").lower()
            if fnum not in chunk_fig_nums:
                codes.append("MISSING_PREREQUISITE_FIGURE")
                warnings.append(f"Ссылка на отсутствующий рисунок 'Рис. {fig_m.group('num')}' в {chunk.chunk_id}.")

        # Partition source chunk into applicable vs excluded foreign-submodel clauses.
        allowed_src, excluded_src = _partition_source_clauses_for_submodel(chunk.text, engine_model, engine_group)
        if not allowed_src.strip():
            codes.append("FOREIGN_SUBMODEL_NORM")
            warnings.append(f"Фрагмент {chunk.chunk_id} относится к иной модификации двигателя.")
            return codes, warnings

        # If chunk contains a Markdown table, scope to the matching row + header.
        scoped_src = allowed_src
        if "|" in allowed_src:
            row_scoped = _scope_markdown_table_row_for_claim(allowed_src, text)
            if row_scoped:
                scoped_src = row_scoped

        # Strip printed page headers/footers BEFORE building normative number pool.
        printed_pages = _extract_chunk_printed_pages(chunk)
        src_no_hdr = _strip_chunk_printed_page_headers(scoped_src, printed_pages)
        src_norm_qty = normalize_pdf_source_quantities(normalize_for_matching(src_no_hdr))
        source_qtys = extract_quantities(
            src_no_hdr,
            allow_table_header_inheritance=True,
            is_source_text=True,
            header_hint=chunk.breadcrumb,
        )

        excluded_no_hdr = _strip_chunk_printed_page_headers(excluded_src, printed_pages)
        excluded_norm = normalize_pdf_source_quantities(normalize_for_matching(excluded_no_hdr))
        excluded_qtys = extract_quantities(
            excluded_no_hdr,
            allow_table_header_inheritance=True,
            is_source_text=True,
            header_hint=chunk.breadcrumb,
        )

        foreign_group_qtys: list[QuantitySpec] = []
        foreign_group_norms: list[str] = []
        for other in all_retrieved:
            if other.engine_group != engine_group:
                o_norm = normalize_pdf_source_quantities(normalize_for_matching(other.text))
                foreign_group_norms.append(o_norm)
                foreign_group_qtys.extend(
                    extract_quantities(
                        other.text,
                        allow_table_header_inheritance=True,
                        is_source_text=True,
                        header_hint=other.breadcrumb,
                    )
                )

        # Inline page binding.
        p_codes, p_warns = self._validate_inline_page_refs(text, [chunk])
        codes.extend(p_codes)
        warnings.extend(p_warns)

        stripped_claim = _strip_authorized_metadata(text, engine_model=engine_model, chunks=[chunk], ml=ml)
        claim_norm = normalize_for_matching(stripped_claim)

        if _SCALED_OR_FOREIGN_UNIT_RE.search(claim_norm):
            codes.append("UNCITED_NUMERIC_NORM")
            warnings.append("Обнаружена недопустимая или масштабированная единица измерения.")

        claim_qtys = extract_quantities(stripped_claim, allow_table_header_inheritance=False)
        leftover_nums = _extract_uncovered_bare_numbers(stripped_claim, claim_qtys)

        if (claim_qtys or leftover_nums) and not chunk.numeric_norms_eligible:
            codes.append("UNCITED_NUMERIC_NORM")
            warnings.append(
                f"Фрагмент {chunk.chunk_id} имеет низкую точность OCR цифр (numeric_norms_eligible=False)."
            )

        for cq in claim_qtys:
            if cq.unit == "unitless_torque" or not _quantity_supported_by_source(cq, source_qtys, src_norm_qty):
                if excluded_qtys and _quantity_supported_by_source(cq, excluded_qtys, excluded_norm):
                    codes.append("FOREIGN_SUBMODEL_NORM")
                    warnings.append(
                        f"Норма '{cq.raw}' относится к исключённой модификации двигателя в {chunk.chunk_id}."
                    )
                elif foreign_group_qtys and any(
                    _quantity_supported_by_source(cq, foreign_group_qtys, fg_norm) for fg_norm in foreign_group_norms
                ):
                    codes.append("CROSS_ENGINE_CONTAMINATION")
                    warnings.append(f"Норма '{cq.raw}' заимствована из руководства другого двигателя.")
                else:
                    codes.append("UNCITED_NUMERIC_NORM")
                    warnings.append(f"Числовая норма '{cq.raw}' не подтверждена фрагментом {chunk.chunk_id}.")

        src_bare_nums = {n.replace(",", ".") for n in _NUM_TOKEN_RE.findall(src_norm_qty)}
        excl_bare_nums = {n.replace(",", ".") for n in _NUM_TOKEN_RE.findall(excluded_norm)}
        for num in leftover_nums:
            if num not in src_bare_nums:
                if num in excl_bare_nums:
                    codes.append("FOREIGN_SUBMODEL_NORM")
                    warnings.append(f"Число '{num}' относится к исключённой модификации двигателя.")
                else:
                    codes.append("UNCITED_NUMERIC_NORM")
                    warnings.append(f"Неподтверждённое число '{num}' отсутствует в {chunk.chunk_id}.")

        # Firing order check against applicable vs excluded clauses.
        for fo_m in _FIRING_ORDER_RE.finditer(text):
            fo = fo_m.group(0)
            if fo not in src_no_hdr:
                if fo in excluded_no_hdr or (engine_group == "G1" and fo == "1-5-4-2-6-3-7-8"):
                    codes.append("FOREIGN_SUBMODEL_NORM")
                    warnings.append(f"Порядок работы цилиндров '{fo}' относится к иной модификации двигателя.")
                else:
                    codes.append("UNCITED_NUMERIC_NORM")
                    warnings.append(f"Порядок работы цилиндров '{fo}' отсутствует в {chunk.chunk_id}.")

        # Condition and polarity preservation.
        cond_codes, cond_warns = _check_condition_and_polarity(stripped_claim, scoped_src)
        codes.extend(cond_codes)
        warnings.extend(cond_warns)

        # Destructive verbs & unsupported repair categories.
        src_stems = set(tokenize_and_stem(scoped_src))
        for dm in _DESTRUCTIVE_VERB_RE.finditer(claim_norm):
            if stem_word(dm.group(0)) not in src_stems:
                codes.append("UNAPPLICABLE_PROCEDURE")
                warnings.append(f"Неподтверждённое разрушающее действие '{dm.group(0)}'.")
                break

        claim_actions = {cat for cat, pat in _REPAIR_ACTION_CATEGORIES.items() if pat.search(claim_norm)}
        src_actions = {
            cat for cat, pat in _REPAIR_ACTION_CATEGORIES.items() if pat.search(normalize_for_matching(scoped_src))
        }
        # Split torque-table chunks carry tightening semantics via breadcrumb or extracted torque quantities.
        if (
            any(q.unit in {"torque_nm", "torque_kgfm"} for q in source_qtys)
            or _REPAIR_ACTION_CATEGORIES["tighten"].search(normalize_for_matching(chunk.breadcrumb))
        ):
            src_actions.add("tighten")
        unsupported_actions = sorted(claim_actions - src_actions)
        if unsupported_actions:
            codes.append("UNAPPLICABLE_PROCEDURE")
            warnings.append(f"Неподтверждённые ремонтные действия: {unsupported_actions}.")

        if require_action and not has_executable_procedural_action(text):
            codes.append("NON_ACTIONABLE_ITEM")
            warnings.append("Утверждение не содержит исполняемого проверочного или ремонтного действия.")

        if not allow_plain_prose:
            claim_stems = list(dict.fromkeys(tokenize_and_stem(stripped_claim)))
            if not claim_stems:
                codes.append("UNAPPLICABLE_PROCEDURE")
            else:
                matched = [st for st in claim_stems if st in src_stems]
                ratio = len(matched) / len(claim_stems)
                min_ratio = 0.45 if claim_qtys else 0.50
                min_cnt = 2 if len(claim_stems) >= 3 else 1
                if len(matched) < min_cnt or ratio < min_ratio:
                    codes.append("UNAPPLICABLE_PROCEDURE")
                    warnings.append(
                        f"Недостаточная содержательная опора на {chunk.chunk_id} ({len(matched)}/{len(claim_stems)})."
                    )

        return codes, warnings

    def verify_source_bound_statement(
        self,
        statement: str,
        *,
        engine_model: str,
        chunk: EvidenceChunk,
        all_retrieved: Sequence[EvidenceChunk] = (),
        ml: MLDiagnosis | None = None,
        require_action: bool = True,
    ) -> AtomicClaimVerdict:
        """Verify one source-bound statement against one EvidenceChunk."""
        canonical = normalize_engine_model(engine_model)
        group = resolve_engine_group(canonical)
        if chunk.engine_group != group or not (chunk.provenance_verified and chunk.citation_eligible):
            return AtomicClaimVerdict(
                attested=False,
                item_kind="rejected",
                matched_chunk_ids=(),
                error_codes=("CROSS_ENGINE_CONTAMINATION" if chunk.engine_group != group else "FABRICATED_CITATION",),
                warnings=(f"Фрагмент {chunk.chunk_id} неприменим для {canonical}.",),
                has_executable_action=has_executable_procedural_action(statement),
                citation_binding_ok=False,
                conditions_ok=False,
            )

        codes, warns = self._verify_text_against_chunk(
            statement,
            chunk,
            engine_model=canonical,
            engine_group=group,
            all_retrieved=all_retrieved or (chunk,),
            ml=ml,
            require_action=require_action,
        )
        dedup_codes = tuple(dict.fromkeys(codes))
        dedup_warns = tuple(dict.fromkeys(warns))
        attested = not dedup_codes
        kind = classify_grounded_item_kind(statement) if attested else "rejected"
        return AtomicClaimVerdict(
            attested=attested,
            item_kind=kind,
            matched_chunk_ids=(chunk.chunk_id,) if attested else (),
            error_codes=dedup_codes,
            warnings=dedup_warns,
            has_executable_action=has_executable_procedural_action(statement),
            citation_binding_ok="FABRICATED_CITATION" not in dedup_codes,
            conditions_ok=(
                "CONDITION_POLARITY_INVERSION" not in dedup_codes
                and "MISSING_REQUIRED_CONDITION" not in dedup_codes
            ),
        )

    def verify_atomic_claim(
        self,
        statement: str,
        *,
        engine_model: str,
        cited_chunks: Sequence[EvidenceChunk],
        all_retrieved: Sequence[EvidenceChunk],
        ml: MLDiagnosis | None = None,
        require_action: bool = True,
    ) -> AtomicClaimVerdict:
        """Verify a claim against a set of cited chunks, supporting atomic multi-chunk synthesis."""
        canonical = normalize_engine_model(engine_model)
        group = resolve_engine_group(canonical)
        if not cited_chunks:
            return AtomicClaimVerdict(
                attested=False,
                item_kind="rejected",
                matched_chunk_ids=(),
                error_codes=("FABRICATED_CITATION",),
                warnings=("Отсутствуют подтверждённые фрагменты для проверки утверждения.",),
                has_executable_action=has_executable_procedural_action(statement),
                citation_binding_ok=False,
                conditions_ok=False,
            )

        # Single-chunk fast path.
        best_codes: list[str] = []
        best_warns: list[str] = []
        for ch in cited_chunks:
            c_codes, c_warns = self._verify_text_against_chunk(
                statement,
                ch,
                engine_model=canonical,
                engine_group=group,
                all_retrieved=all_retrieved,
                ml=ml,
                require_action=require_action,
            )
            if not c_codes:
                return AtomicClaimVerdict(
                    attested=True,
                    item_kind=classify_grounded_item_kind(statement),
                    matched_chunk_ids=(ch.chunk_id,),
                    error_codes=(),
                    warnings=(),
                    has_executable_action=has_executable_procedural_action(statement),
                    citation_binding_ok=True,
                    conditions_ok=True,
                )
            if not best_codes or len(c_codes) < len(best_codes):
                best_codes = c_codes
                best_warns = c_warns

        # Multi-chunk atomic sentence path (only when multiple chunks are cited and text splits cleanly).
        atoms = _split_atomic_sentences(statement)
        if len(cited_chunks) >= 2 and len(atoms) >= 2:
            if require_action and not has_executable_procedural_action(statement):
                return AtomicClaimVerdict(
                    attested=False,
                    item_kind="rejected",
                    matched_chunk_ids=(),
                    error_codes=("NON_ACTIONABLE_ITEM",),
                    warnings=("Утверждение не содержит исполняемого действия.",),
                    has_executable_action=False,
                    citation_binding_ok=True,
                    conditions_ok=True,
                )
            matched_ids: list[str] = []
            atom_errors: list[str] = []
            atom_warns: list[str] = []
            for atom in atoms:
                atom_ok = False
                best_a_codes: list[str] = []
                best_a_warns: list[str] = []
                for ch in cited_chunks:
                    a_codes, a_warns = self._verify_text_against_chunk(
                        atom,
                        ch,
                        engine_model=canonical,
                        engine_group=group,
                        all_retrieved=all_retrieved,
                        ml=ml,
                        require_action=False,
                    )
                    if not a_codes:
                        atom_ok = True
                        if ch.chunk_id not in matched_ids:
                            matched_ids.append(ch.chunk_id)
                        break
                    if not best_a_codes or len(a_codes) < len(best_a_codes):
                        best_a_codes = a_codes
                        best_a_warns = a_warns
                if not atom_ok:
                    atom_errors.extend(best_a_codes)
                    atom_warns.extend(best_a_warns)

            if not atom_errors and matched_ids:
                return AtomicClaimVerdict(
                    attested=True,
                    item_kind=classify_grounded_item_kind(statement),
                    matched_chunk_ids=tuple(matched_ids),
                    error_codes=(),
                    warnings=(),
                    has_executable_action=has_executable_procedural_action(statement),
                    citation_binding_ok=True,
                    conditions_ok=True,
                )
            best_codes = atom_errors or best_codes
            best_warns = atom_warns or best_warns

        dedup_codes = tuple(dict.fromkeys(best_codes))
        dedup_warns = tuple(dict.fromkeys(best_warns))
        return AtomicClaimVerdict(
            attested=False,
            item_kind="rejected",
            matched_chunk_ids=(),
            error_codes=dedup_codes,
            warnings=dedup_warns,
            has_executable_action=has_executable_procedural_action(statement),
            citation_binding_ok="FABRICATED_CITATION" not in dedup_codes,
            conditions_ok=(
                "CONDITION_POLARITY_INVERSION" not in dedup_codes
                and "MISSING_REQUIRED_CONDITION" not in dedup_codes
            ),
        )

    def _verify_grounded_item(
        self,
        item: GroundedItem,
        *,
        expected_kinds: set[str],
        engine_model: str,
        engine_group: EngineGroup,
        chunk_map: Mapping[str, EvidenceChunk],
        all_retrieved: Sequence[EvidenceChunk],
        ml: MLDiagnosis | None,
        enforce_ticket_gates: bool,
    ) -> tuple[list[EvidenceChunk], list[str], list[str]]:
        codes: list[str] = []
        warnings: list[str] = []
        valid_chunks: list[EvidenceChunk] = []

        for ref in item.references:
            ch, r_codes, r_warns = self._validate_reference(
                ref,
                chunk_map,
                engine_model,
                engine_group,
                claim_text=item.text,
            )
            codes.extend(r_codes)
            warnings.extend(r_warns)
            if ch is not None:
                if enforce_ticket_gates:
                    if _is_toc_chunk(ch):
                        codes.append("TOC_OR_GENERIC_CITATION")
                        warnings.append(f"Фрагмент {ch.chunk_id} является оглавлением/содержанием.")
                    elif is_garbled_table_text(ch.text):
                        codes.append("UNAPPLICABLE_PROCEDURE")
                        warnings.append(f"Фрагмент {ch.chunk_id} содержит нераспознанную искажённую таблицу.")
                    elif _is_generic_maintenance_without_unit(ch, ml):
                        codes.append("TOC_OR_GENERIC_CITATION")
                        warnings.append(
                            f"Фрагмент {ch.chunk_id} относится к общему ТО/ЕО без упоминания проверяемого узла."
                        )
                if ch not in valid_chunks:
                    valid_chunks.append(ch)

        if item.item_kind not in expected_kinds:
            codes.append("NON_ACTIONABLE_ITEM")
            warnings.append(f"Недопустимый тип элемента {item.item_kind!r}, ожидалось {sorted(expected_kinds)}.")

        item_ml_codes, item_ml_warns = _validate_ml_text_claims(item.text, ml, strict_none_keywords=False)
        codes.extend(item_ml_codes)
        warnings.extend(item_ml_warns)
        for cond in item.required_conditions:
            cond_ml_codes, cond_ml_warns = _validate_ml_text_claims(cond, ml, strict_none_keywords=False)
            codes.extend(cond_ml_codes)
            warnings.extend(cond_ml_warns)

        require_action = item.item_kind in {"check", "repair_action"}
        if valid_chunks:
            verdict = self.verify_atomic_claim(
                item.text,
                engine_model=engine_model,
                cited_chunks=valid_chunks,
                all_retrieved=all_retrieved,
                ml=ml,
                require_action=require_action,
            )
            codes.extend(verdict.error_codes)
            warnings.extend(verdict.warnings)

            # Verify independent kind classification (prevent re-labeling repair as check or check as repair).
            detected_kind = classify_grounded_item_kind(item.text)
            if item.item_kind == "check" and detected_kind != "check":
                codes.append("NON_ACTIONABLE_ITEM")
                warnings.append(
                    f"Элемент классифицирован как {detected_kind!r} и не может быть оформлен как проверка."
                )
            elif item.item_kind == "repair_action" and detected_kind != "repair_action":
                codes.append("NON_ACTIONABLE_ITEM")
                warnings.append(
                    f"Элемент классифицирован как {detected_kind!r} и не может быть оформлен как ремонтная операция."
                )

            # Verify required_conditions are explicitly present in item.text and grounded in a cited chunk.
            item_text_norm = normalize_for_matching(item.text)
            item_text_stems = set(tokenize_and_stem(item.text))
            for cond in item.required_conditions:
                cond_norm = normalize_for_matching(cond)
                cond_stems = set(tokenize_and_stem(cond))
                in_text = (cond_norm in item_text_norm) or (
                    bool(cond_stems) and cond_stems.issubset(item_text_stems)
                )
                if not in_text:
                    codes.append("MISSING_REQUIRED_CONDITION")
                    warnings.append(f"Обязательное условие {cond!r} не отражено в тексте операции.")
                    continue
                if _UNNEGATED_DRIVE_PERMISSION_RE.search(cond_norm):
                    codes.append("UNVERIFIED_DRIVE_PERMISSION")
                    continue
                cond_supported = False
                for ch in valid_chunks:
                    allowed_src, _ = _partition_source_clauses_for_submodel(ch.text, engine_model, engine_group)
                    c_pol_codes, _ = _check_condition_and_polarity(
                        cond,
                        allowed_src,
                        check_missing_preconditions=False,
                    )
                    if c_pol_codes:
                        continue
                    ch_stems = set(tokenize_and_stem(allowed_src))
                    ch_no_hdr = _strip_chunk_printed_page_headers(allowed_src, _extract_chunk_printed_pages(ch))
                    ch_norm_qty = normalize_pdf_source_quantities(normalize_for_matching(ch_no_hdr))
                    ch_qtys = extract_quantities(
                        ch_no_hdr,
                        allow_table_header_inheritance=True,
                        is_source_text=True,
                        header_hint=ch.breadcrumb,
                    )
                    cond_qtys = extract_quantities(cond, allow_table_header_inheritance=False)
                    qtys_ok = all(_quantity_supported_by_source(q, ch_qtys, ch_norm_qty) for q in cond_qtys)
                    stems_ok = not cond_stems or cond_stems.issubset(ch_stems)
                    if qtys_ok and stems_ok:
                        cond_supported = True
                        break
                if not cond_supported:
                    codes.append("MISSING_REQUIRED_CONDITION")
                    warnings.append(f"Условие {cond!r} не подтверждено процитированным фрагментом.")

        return valid_chunks, codes, warnings

    def detect_source_conflicts(
        self,
        engine_model: str,
        chunks: list[EvidenceChunk],
    ) -> list[SourceConflict]:
        """Detect numeric, stage-count, and condition-polarity conflicts across applicable same-engine passages."""
        canonical = normalize_engine_model(engine_model)
        group = resolve_engine_group(canonical)
        eligible: list[EvidenceChunk] = []
        raw_items: list[tuple[str, str, str]] = []
        pages: list[int] = []
        numeric_eligible: list[bool] = []
        raw_texts: list[str] = []
        for ch in chunks:
            if not (ch.engine_group == group and ch.provenance_verified and ch.citation_eligible):
                continue
            if _is_toc_chunk(ch) or is_garbled_table_text(ch.text):
                continue
            if group == "G4" and check_g4_text_applicability(ch.text, canonical):
                continue
            allowed_text, _ = _partition_source_clauses_for_submodel(ch.text, canonical, group)
            if not allowed_text.strip():
                continue
            eligible.append(ch)
            raw_items.append((ch.document_id, ch.engine_group, allowed_text))
            pages.append(ch.pdf_page)
            numeric_eligible.append(ch.numeric_norms_eligible)
            raw_texts.append(ch.text)

        raw_matches = find_raw_source_conflicts(
            raw_items,
            pages=pages,
            numeric_eligible=numeric_eligible,
            raw_texts=raw_texts,
            engine_model=canonical,
        )
        conflicts: list[SourceConflict] = []
        for match in raw_matches:
            ch_a = eligible[match.index_a]
            ch_b = eligible[match.index_b]
            conflicts.append(
                SourceConflict(
                    conflict_kind="numeric" if match.conflict_kind == "numeric" else "condition_polarity",
                    topic=match.topic,
                    source_a=ch_a.to_ticket_reference(verbatim_quote=match.quote_a),
                    claim_a=match.claim_a,
                    source_b=ch_b.to_ticket_reference(verbatim_quote=match.quote_b),
                    claim_b=match.claim_b,
                    conservative_guidance=match.conservative_guidance,
                    requires_specialist_clarification=True,
                )
            )
        return conflicts

    def _merge_conflicts(
        self,
        engine_model: str,
        retrieved_chunks: list[EvidenceChunk],
        caller_conflicts: Sequence[SourceConflict],
    ) -> list[SourceConflict]:
        detected = self.detect_source_conflicts(engine_model, retrieved_chunks)
        merged: list[SourceConflict] = list(caller_conflicts)

        def _conflict_key(c: SourceConflict) -> tuple[str, tuple[tuple[str, int], tuple[str, int]], str]:
            pair = sorted(
                (
                    (c.source_a.document_id, c.source_a.pdf_page),
                    (c.source_b.document_id, c.source_b.pdf_page),
                )
            )
            return (c.conflict_kind, (pair[0], pair[1]), normalize_for_matching(c.topic))

        seen = {_conflict_key(c) for c in merged}
        for c in detected:
            key = _conflict_key(c)
            if key not in seen:
                seen.add(key)
                merged.append(c)
        return merged

    def _validate_quantities_against_chunks(
        self,
        text: str,
        *,
        engine_model: str,
        engine_group: EngineGroup,
        cited_chunks: Sequence[EvidenceChunk],
        all_retrieved: Sequence[EvidenceChunk],
        ml: MLDiagnosis | None,
        context_label: str,
    ) -> tuple[list[str], list[str], list[QuantitySpec]]:
        codes: list[str] = []
        warnings: list[str] = []
        stripped = _strip_authorized_metadata(text, engine_model=engine_model, chunks=cited_chunks, ml=ml)
        if _SCALED_OR_FOREIGN_UNIT_RE.search(normalize_for_matching(stripped)):
            codes.append("UNCITED_NUMERIC_NORM")
            warnings.append(f"Недопустимая или масштабированная единица измерения в {context_label}.")
        qtys = extract_quantities(stripped, allow_table_header_inheritance=False)
        if not qtys:
            return codes, warnings, qtys

        foreign_group_specs: list[tuple[list[QuantitySpec], str]] = []
        for other in all_retrieved:
            if other.engine_group != engine_group:
                o_norm = normalize_pdf_source_quantities(normalize_for_matching(other.text))
                o_qtys = extract_quantities(
                    other.text,
                    allow_table_header_inheritance=True,
                    is_source_text=True,
                    header_hint=other.breadcrumb,
                )
                foreign_group_specs.append((o_qtys, o_norm))

        for cq in qtys:
            supported_any = False
            excluded_any = False
            for ch in cited_chunks:
                a_src, excl_src = _partition_source_clauses_for_submodel(ch.text, engine_model, engine_group)
                printed = _extract_chunk_printed_pages(ch)
                if ch.numeric_norms_eligible:
                    a_no_hdr = _strip_chunk_printed_page_headers(a_src, printed)
                    a_norm = normalize_pdf_source_quantities(normalize_for_matching(a_no_hdr))
                    a_qtys = extract_quantities(
                        a_no_hdr,
                        allow_table_header_inheritance=True,
                        is_source_text=True,
                        header_hint=ch.breadcrumb,
                    )
                    if _quantity_supported_by_source(cq, a_qtys, a_norm):
                        supported_any = True
                        break
                if excl_src.strip():
                    e_no_hdr = _strip_chunk_printed_page_headers(excl_src, printed)
                    e_norm = normalize_pdf_source_quantities(normalize_for_matching(e_no_hdr))
                    e_qtys = extract_quantities(
                        e_no_hdr,
                        allow_table_header_inheritance=True,
                        is_source_text=True,
                        header_hint=ch.breadcrumb,
                    )
                    if _quantity_supported_by_source(cq, e_qtys, e_norm):
                        excluded_any = True
            if not supported_any:
                if excluded_any:
                    codes.append("FOREIGN_SUBMODEL_NORM")
                    warnings.append(f"Норма '{cq.raw}' в {context_label} относится к иной модификации двигателя.")
                elif any(_quantity_supported_by_source(cq, fg_q, fg_n) for fg_q, fg_n in foreign_group_specs):
                    codes.append("CROSS_ENGINE_CONTAMINATION")
                    warnings.append(f"Норма '{cq.raw}' в {context_label} относится к другому двигателю.")
                else:
                    codes.append("UNCITED_NUMERIC_NORM")
                    warnings.append(f"Неподтверждённая норма '{cq.raw}' в {context_label}.")
        return codes, warnings, qtys

    def _answer_discloses_conflict(
        self,
        sections: StructuredDiagnosticSections,
        conflict: SourceConflict,
        validated_section_conflicts: Sequence[SourceConflict],
    ) -> bool:
        """Check that an answer cites BOTH conflicting sources, notes contradiction, and guides clarification."""
        all_refs: list[TicketReference] = list(sections.citations)
        for item in (*sections.manual_checks, *sections.manual_repair_actions):
            all_refs.extend(item.references)
        for sc in validated_section_conflicts:
            all_refs.extend([sc.source_a, sc.source_b])

        cited_doc_pages = {(r.document_id, r.pdf_page) for r in all_refs}
        cited_manuals_pages = {(r.manual, r.pdf_page) for r in all_refs}

        full_text = "\n".join(
            [
                *sections.observations,
                *sections.engineering_hypotheses,
                *(item.text for item in sections.manual_checks),
                *(item.text for item in sections.manual_repair_actions),
                *sections.limitations,
                *(sc.conservative_guidance for sc in validated_section_conflicts),
            ]
        )

        def _has_source(ref: TicketReference) -> bool:
            if (ref.document_id, ref.pdf_page) in cited_doc_pages:
                return True
            if (ref.manual, ref.pdf_page) in cited_manuals_pages:
                return True
            return ref.manual in full_text and str(ref.pdf_page) in full_text

        both_sources = _has_source(conflict.source_a) and _has_source(conflict.source_b)
        if not both_sources:
            return False

        notes_contradiction = bool(validated_section_conflicts) or bool(_CONFLICT_DISCLOSURE_RE.search(full_text))
        recommends_clarification = bool(_SPECIALIST_CLARIFICATION_RE.search(full_text)) or any(
            sc.requires_specialist_clarification for sc in validated_section_conflicts
        )
        if not (notes_contradiction and recommends_clarification):
            return False

        if conflict.conflict_kind == "condition_polarity" and (
            "мин" in conflict.claim_a.lower()
            or "мин" in conflict.claim_b.lower()
            or "холодн" in conflict.claim_a.lower()
            or "холодн" in conflict.claim_b.lower()
        ):
            return bool(_COLD_ENGINE_GUIDANCE_RE.search(full_text))
        return True

    def _has_unilateral_conflicting_instruction(
        self,
        sections: StructuredDiagnosticSections,
        conflict: SourceConflict,
        *,
        engine_model: str,
        engine_group: EngineGroup,
    ) -> bool:
        """Return True if any actionable check or repair prescribes one side of an active conflict unilaterally."""
        actionable_items = (*sections.manual_checks, *sections.manual_repair_actions)
        if not actionable_items:
            return False
        conflict_pages = {
            (conflict.source_a.document_id, conflict.source_a.pdf_page),
            (conflict.source_b.document_id, conflict.source_b.pdf_page),
        }
        conflict_stems = _conflict_topic_stems(
            conflict.source_a.verbatim_quote,
            engine_model=engine_model,
            engine_group=engine_group,
        ) | _conflict_topic_stems(
            conflict.source_b.verbatim_quote,
            engine_model=engine_model,
            engine_group=engine_group,
        )
        claim_qtys = extract_quantities(
            f"{conflict.claim_a} {conflict.claim_b}",
            allow_table_header_inheritance=False,
        )
        claim_norm = normalize_for_matching(f"{conflict.claim_a} {conflict.claim_b}")

        for item in actionable_items:
            item_pages = {(r.document_id, r.pdf_page) for r in item.references}
            if conflict_pages.issubset(item_pages) and _CONFLICT_DISCLOSURE_RE.search(item.text):
                continue
            cites_conflict_side = bool(item_pages & conflict_pages)
            item_stems = _conflict_topic_stems(
                item.text,
                engine_model=engine_model,
                engine_group=engine_group,
            )
            topic_ov = len(item_stems & conflict_stems)
            if topic_ov >= 2:
                return True
            if cites_conflict_side and topic_ov >= 1:
                item_qtys = extract_quantities(item.text, allow_table_header_inheritance=False)
                if item_qtys and claim_qtys and any(
                    _quantity_supported_by_source(iq, claim_qtys, claim_norm) for iq in item_qtys
                ):
                    return True
                if conflict.conflict_kind == "condition_polarity":
                    return True
        return False

    def verify_answer(
        self,
        engine_model: str,
        sections: StructuredDiagnosticSections,
        retrieved_chunks: list[EvidenceChunk],
        conflicts: list[SourceConflict],
        *,
        ml: MLDiagnosis | None,
    ) -> VerificationResult:
        """Verify StructuredDiagnosticSections against retrieved chunks, conflicts, and pinned ML facts."""
        canonical = normalize_engine_model(engine_model)
        group = resolve_engine_group(canonical)
        chunk_map = {ch.chunk_id: ch for ch in retrieved_chunks}

        error_codes: list[str] = []
        warnings: list[str] = []
        ungrounded_entities: list[str] = []

        # 1. Verify ML observations strictly against pinned MLDiagnosis (or None).
        obs_codes, obs_warns = _verify_ml_observations(sections.observations, ml, canonical, group)
        error_codes.extend(obs_codes)
        warnings.extend(obs_warns)

        # 2. Verify explicit citations list and source_conflicts references.
        cited_chunks: list[EvidenceChunk] = []
        for ref in sections.citations:
            ch, r_codes, r_warns = self._validate_reference(ref, chunk_map, canonical, group)
            error_codes.extend(r_codes)
            warnings.extend(r_warns)
            if ch is not None and not r_codes and ch not in cited_chunks:
                cited_chunks.append(ch)

        validated_section_conflicts: list[SourceConflict] = []
        for sc in sections.source_conflicts:
            ch_a, a_codes, a_warns = self._validate_reference(
                sc.source_a, chunk_map, canonical, group, claim_text=sc.claim_a or None
            )
            ch_b, b_codes, b_warns = self._validate_reference(
                sc.source_b, chunk_map, canonical, group, claim_text=sc.claim_b or None
            )
            error_codes.extend(a_codes)
            warnings.extend(a_warns)
            error_codes.extend(b_codes)
            warnings.extend(b_warns)
            if ch_a is not None and not a_codes and ch_a not in cited_chunks:
                cited_chunks.append(ch_a)
            if ch_b is not None and not b_codes and ch_b not in cited_chunks:
                cited_chunks.append(ch_b)
            if ch_a is not None and ch_b is not None and not a_codes and not b_codes:
                validated_section_conflicts.append(sc)
            for sc_txt in (sc.topic, sc.claim_a, sc.claim_b, sc.conservative_guidance):
                if _UNNEGATED_DRIVE_PERMISSION_RE.search(normalize_for_matching(sc_txt)):
                    error_codes.append("UNVERIFIED_DRIVE_PERMISSION")
                sc_ml_codes, sc_ml_warns = _validate_ml_text_claims(sc_txt, ml, strict_none_keywords=False)
                error_codes.extend(sc_ml_codes)
                warnings.extend(sc_ml_warns)

        validated_caller_conflicts: list[SourceConflict] = []
        for sc in conflicts:
            ch_a, a_codes, a_warns = self._validate_reference(
                sc.source_a, chunk_map, canonical, group, claim_text=sc.claim_a or None
            )
            ch_b, b_codes, b_warns = self._validate_reference(
                sc.source_b, chunk_map, canonical, group, claim_text=sc.claim_b or None
            )
            error_codes.extend(a_codes)
            warnings.extend(a_warns)
            error_codes.extend(b_codes)
            warnings.extend(b_warns)
            if ch_a is not None and ch_b is not None and not a_codes and not b_codes:
                validated_caller_conflicts.append(sc)

        # 3. Verify manual_checks and manual_repair_actions.
        for item in sections.manual_checks:
            item_chunks, i_codes, i_warns = self._verify_grounded_item(
                item,
                expected_kinds={"check"},
                engine_model=canonical,
                engine_group=group,
                chunk_map=chunk_map,
                all_retrieved=retrieved_chunks,
                ml=ml,
                enforce_ticket_gates=False,
            )
            error_codes.extend(i_codes)
            warnings.extend(i_warns)
            for ch in item_chunks:
                if ch not in cited_chunks:
                    cited_chunks.append(ch)
            for ent in _find_ungrounded_foreign_entities(item.text, item_chunks or cited_chunks, ml=ml):
                if ent not in ungrounded_entities:
                    ungrounded_entities.append(ent)

        for item in sections.manual_repair_actions:
            item_chunks, i_codes, i_warns = self._verify_grounded_item(
                item,
                expected_kinds={"repair_action"},
                engine_model=canonical,
                engine_group=group,
                chunk_map=chunk_map,
                all_retrieved=retrieved_chunks,
                ml=ml,
                enforce_ticket_gates=False,
            )
            error_codes.extend(i_codes)
            warnings.extend(i_warns)
            for ch in item_chunks:
                if ch not in cited_chunks:
                    cited_chunks.append(ch)
            for ent in _find_ungrounded_foreign_entities(item.text, item_chunks or cited_chunks, ml=ml):
                if ent not in ungrounded_entities:
                    ungrounded_entities.append(ent)

        # 4. Assess explicit dispatch prohibition strictly from verified applicable chunks.
        prohibition_scope = cited_chunks or [
            ch
            for ch in retrieved_chunks
            if ch.engine_group == group and ch.provenance_verified and ch.citation_eligible
        ]
        is_prohibited, prohib_ref = _assess_operation_prohibition(canonical, prohibition_scope)

        # Verify observations for ungrounded foreign entities and inline page references against cited scope.
        for obs in sections.observations:
            obs_foreign = _find_ungrounded_foreign_entities(obs, prohibition_scope, ml=ml)
            if obs_foreign:
                error_codes.append("UNGROUNDED_FOREIGN_ENTITY")
                for ent in obs_foreign:
                    if ent not in ungrounded_entities:
                        ungrounded_entities.append(ent)
            p_codes, p_warns = self._validate_inline_page_refs(obs, prohibition_scope)
            error_codes.extend(p_codes)
            warnings.extend(p_warns)

        # 5. Verify engineering_hypotheses: exempt non-numeric prose from stem overlap,
        #    while strictly enforcing UNCITED_NUMERIC_NORM, UNSUPPORTED_CITATION, UNGROUNDED_FOREIGN_ENTITY,
        #    foreign engines, drive permissions, and operation prohibitions.
        for hyp in sections.engineering_hypotheses:
            if _INLINE_CITATION_IN_HYPOTHESIS_RE.search(hyp):
                error_codes.append("UNSUPPORTED_CITATION")
                warnings.append("Раздел инженерных гипотез не должен содержать ссылок на страницы руководства.")
            sub_bad, cross_bad = _detect_engine_violations(hyp, canonical, group)
            if sub_bad:
                error_codes.append("FOREIGN_SUBMODEL_NORM")
            if cross_bad:
                error_codes.append("CROSS_ENGINE_CONTAMINATION")
            if _UNNEGATED_DRIVE_PERMISSION_RE.search(normalize_for_matching(hyp)):
                error_codes.append("UNVERIFIED_DRIVE_PERMISSION")
            if not is_prohibited and _OPERATION_BAN_EXPLICIT_RE.search(hyp):
                error_codes.append("UNVERIFIED_OPERATION_PROHIBITION")

            hyp_ml_codes, hyp_ml_warns = _validate_ml_text_claims(hyp, ml, strict_none_keywords=False)
            error_codes.extend(hyp_ml_codes)
            warnings.extend(hyp_ml_warns)

            hyp_foreign = _find_ungrounded_foreign_entities(hyp, prohibition_scope, ml=ml)
            if hyp_foreign:
                error_codes.append("UNGROUNDED_FOREIGN_ENTITY")
                for ent in hyp_foreign:
                    if ent not in ungrounded_entities:
                        ungrounded_entities.append(ent)

            stripped_hyp = _strip_authorized_metadata(hyp, engine_model=canonical, chunks=prohibition_scope, ml=ml)
            if _SCALED_OR_FOREIGN_UNIT_RE.search(normalize_for_matching(stripped_hyp)):
                error_codes.append("UNCITED_NUMERIC_NORM")
            hyp_qtys = extract_quantities(stripped_hyp, allow_table_header_inheritance=False)
            if hyp_qtys:
                error_codes.append("UNCITED_NUMERIC_NORM")
                warnings.append(f"Неподтверждённые числовые нормы в гипотезе: {[q.raw for q in hyp_qtys]}.")
            else:
                # Reject standalone non-ML numbers in hypotheses too.
                no_ml_hyp = _ML_NUMERIC_FIELD_RE.sub(" ", stripped_hyp)
                bare_hyp_nums = _extract_uncovered_bare_numbers(no_ml_hyp, ())
                if bare_hyp_nums:
                    error_codes.append("UNCITED_NUMERIC_NORM")
                    warnings.append(f"Неподтверждённые числа в гипотезе: {bare_hyp_nums}.")

        # 6. Check global operation prohibition / drive permission / false no-ban / confirmed-defect claims.
        all_answer_texts = [
            *sections.observations,
            *sections.engineering_hypotheses,
            *(item.text for item in sections.manual_checks),
            *(cond for item in sections.manual_checks for cond in item.required_conditions),
            *(item.text for item in sections.manual_repair_actions),
            *(cond for item in sections.manual_repair_actions for cond in item.required_conditions),
            *sections.limitations,
            *(
                txt
                for sc in sections.source_conflicts
                for txt in (sc.topic, sc.claim_a, sc.claim_b, sc.conservative_guidance)
            ),
        ]
        if sections.evidence_gap is not None:
            gap_text = sections.evidence_gap.recommendation_text
            all_answer_texts.append(gap_text)
            if ml is not None:
                gap_ml_codes, gap_ml_warns = _validate_ml_text_claims(gap_text, ml, strict_none_keywords=False)
                error_codes.extend(gap_ml_codes)
                warnings.extend(gap_ml_warns)
            else:
                if _ML_NUMERIC_FIELD_RE.search(gap_text):
                    error_codes.append("ML_FACT_MISMATCH")
                    warnings.append("Числовые метрики ML недопустимы при отсутствии MLDiagnosis (ml=None).")
                gap_codes = {m.group(0).upper() for m in FAULT_CODE_RE.finditer(gap_text)}
                allowed_gap_code = (sections.evidence_gap.fault_code or "").strip().upper()
                if gap_codes and any(fc != allowed_gap_code for fc in gap_codes):
                    error_codes.append("ML_FACT_MISMATCH")
                    warnings.append("Код неисправности в описании пробела не соответствует evidence_gap.fault_code.")
        for txt in all_answer_texts:
            if _has_confirmed_defect_claim(txt):
                error_codes.append("ML_FACT_MISMATCH")
                warnings.append("ML-сигнал не подтверждает дефект без инструментальной проверки.")
            if not is_prohibited and _OPERATION_BAN_EXPLICIT_RE.search(txt):
                error_codes.append("UNVERIFIED_OPERATION_PROHIBITION")
                warnings.append("Заявлен запрет эксплуатации/выпуска в рейс без прямого запрета в руководстве.")
            if is_prohibited and _FALSE_NO_BAN_CLAIM_RE.search(txt):
                error_codes.append("CONDITION_POLARITY_INVERSION")
                warnings.append("Указано отсутствие запрета при наличии прямого запрета эксплуатации в руководстве.")
            if _UNNEGATED_DRIVE_PERMISSION_RE.search(normalize_for_matching(txt)):
                if not any(
                    _UNNEGATED_DRIVE_PERMISSION_RE.search(normalize_for_matching(c.text))
                    for c in prohibition_scope
                ):
                    error_codes.append("UNVERIFIED_DRIVE_PERMISSION")

        # Check limitations for engine violations, inline page refs, numeric norms, ML facts, and foreign entities.
        for lim in sections.limitations:
            lim_sub, lim_cross = _detect_engine_violations(lim, canonical, group)
            if lim_sub:
                error_codes.append("FOREIGN_SUBMODEL_NORM")
            if lim_cross:
                error_codes.append("CROSS_ENGINE_CONTAMINATION")
            lim_foreign = _find_ungrounded_foreign_entities(lim, prohibition_scope, ml=ml)
            if lim_foreign:
                error_codes.append("UNGROUNDED_FOREIGN_ENTITY")
                for ent in lim_foreign:
                    if ent not in ungrounded_entities:
                        ungrounded_entities.append(ent)
            p_codes, p_warns = self._validate_inline_page_refs(lim, prohibition_scope)
            error_codes.extend(p_codes)
            warnings.extend(p_warns)
            q_codes, q_warns, _ = self._validate_quantities_against_chunks(
                lim,
                engine_model=canonical,
                engine_group=group,
                cited_chunks=prohibition_scope,
                all_retrieved=retrieved_chunks,
                ml=ml,
                context_label="разделе ограничений",
            )
            error_codes.extend(q_codes)
            warnings.extend(q_warns)
            ml_codes, ml_warns = _validate_ml_text_claims(lim, ml, strict_none_keywords=False)
            error_codes.extend(ml_codes)
            warnings.extend(ml_warns)

        # 7. Dual-source conflict handling (non-blocking PASS when both sources are honestly disclosed).
        all_conflicts = self._merge_conflicts(canonical, retrieved_chunks, validated_caller_conflicts)
        for conflict in all_conflicts:
            if not self._answer_discloses_conflict(sections, conflict, validated_section_conflicts):
                error_codes.append("CONFLICT_SILENTLY_SUPPRESSED")
                warnings.append(
                    f"Противоречие между {conflict.source_a.manual} (стр. {conflict.source_a.pdf_page}) и "
                    f"{conflict.source_b.manual} (стр. {conflict.source_b.pdf_page}) не раскрыто полностью."
                )
            if self._has_unilateral_conflicting_instruction(
                sections,
                conflict,
                engine_model=canonical,
                engine_group=group,
            ):
                error_codes.append("UNRESOLVED_SOURCE_CONFLICT")
                warnings.append(
                    f"Одностороннее предписание по противоречивому параметру "
                    f"({conflict.source_a.manual}, стр. {conflict.source_a.pdf_page} / "
                    f"{conflict.source_b.manual}, стр. {conflict.source_b.pdf_page}) недопустимо."
                )

        dedup_codes = list(dict.fromkeys(error_codes))
        dedup_warns = list(dict.fromkeys(warnings))
        return VerificationResult(
            passed=not dedup_codes,
            error_codes=dedup_codes,
            warnings=dedup_warns,
            conflicts=all_conflicts,
            evidence_gap=sections.evidence_gap,
            explicit_dispatch_prohibition=is_prohibited,
            prohibition_reference=prohib_ref if is_prohibited else None,
            ungrounded_entities=ungrounded_entities,
        )

    def _verify_draft_core(
        self,
        engine_model: str,
        draft: TicketDraft,
        retrieved_chunks: list[EvidenceChunk],
        *,
        ml: MLDiagnosis,
        allow_plain_conclusion: bool,
    ) -> VerificationResult:
        canonical = normalize_engine_model(engine_model)
        group = resolve_engine_group(canonical)
        chunk_map = {ch.chunk_id: ch for ch in retrieved_chunks}

        error_codes: list[str] = []
        warnings: list[str] = []
        ungrounded_entities: list[str] = []
        evidence_gap: ManualEvidenceGap | None = draft.evidence_gap

        # 1. Verify pinned ML identity and canonical hash.
        if (
            draft.vehicle_id != ml.vehicle_id
            or draft.session_id != ml.session_id
            or ml.status != "anomaly"
            or ml.anomaly_type is None
            or draft.anomaly_type.upper() != ml.anomaly_type.upper()
            or draft.ml_fact_hash != compute_ml_fact_hash(ml)
        ):
            error_codes.append("ML_FACT_MISMATCH")
            warnings.append("Черновик не соответствует зафиксированному MLDiagnosis или его ml_fact_hash.")

        # 2. Verify draft version_hash integrity.
        if not draft.verify_version_hash():
            error_codes.append("DRAFT_HASH_MISMATCH")
            warnings.append("Несовпадение канонического version_hash черновика.")

        # 3. Verify engine-to-fault capability.
        cap_status = self._registry.get_capability_status(canonical, draft.anomaly_type)
        checked_docs = [doc.document_id for doc in self._registry.get_documents_for_engine(canonical)]
        if cap_status == CapabilityStatus.PHYSICALLY_IMPOSSIBLE:
            error_codes.append("ENGINE_FAULT_INCOMPATIBLE")
            evidence_gap = ManualEvidenceGap(
                reason_code="PHYSICALLY_IMPOSSIBLE",
                engine_model=canonical,
                fault_code=draft.anomaly_type,
                checked_documents=checked_docs,
                recommendation_text=(
                    f"Код {draft.anomaly_type} физически несовместим с конструкцией двигателя {canonical}; "
                    "требуется очная дефектовка вне системы."
                ),
            )
            return VerificationResult(
                passed=False,
                error_codes=list(dict.fromkeys(error_codes)),
                warnings=warnings,
                conflicts=[],
                evidence_gap=evidence_gap,
                explicit_dispatch_prohibition=False,
                prohibition_reference=None,
                ungrounded_entities=[],
            )
        if cap_status == CapabilityStatus.NOT_COVERED_IN_ENGINE_MANUAL:
            error_codes.append("NOT_COVERED_IN_ENGINE_MANUAL")
            evidence_gap = ManualEvidenceGap(
                reason_code="NOT_COVERED_IN_ENGINE_MANUAL",
                engine_model=canonical,
                fault_code=draft.anomaly_type,
                checked_documents=checked_docs,
                recommendation_text=(
                    f"Узел по коду {draft.anomaly_type} не покрыт руководством двигателя {canonical}; "
                    "требуется очная дефектовка вне системы."
                ),
            )
            return VerificationResult(
                passed=False,
                error_codes=list(dict.fromkeys(error_codes)),
                warnings=warnings,
                conflicts=[],
                evidence_gap=evidence_gap,
                explicit_dispatch_prohibition=False,
                prohibition_reference=None,
                ungrounded_entities=[],
            )

        # 4. Require non-empty operations and verify every operation_evidence item with ticket gates.
        if not draft.operations or not draft.operation_evidence:
            error_codes.append("UNAPPLICABLE_PROCEDURE")
            warnings.append("Черновик заявки не содержит подтверждённых операций.")

        cited_chunks: list[EvidenceChunk] = []
        for item in draft.operation_evidence:
            item_chunks, i_codes, i_warns = self._verify_grounded_item(
                item,
                expected_kinds={"check", "repair_action"},
                engine_model=canonical,
                engine_group=group,
                chunk_map=chunk_map,
                all_retrieved=retrieved_chunks,
                ml=ml,
                enforce_ticket_gates=True,
            )
            error_codes.extend(i_codes)
            warnings.extend(i_warns)
            for ch in item_chunks:
                if ch not in cited_chunks:
                    cited_chunks.append(ch)
            for ent in _find_ungrounded_foreign_entities(item.text, item_chunks or cited_chunks, ml=ml):
                if ent not in ungrounded_entities:
                    ungrounded_entities.append(ent)

        for op_txt in draft.operations:
            if _has_confirmed_defect_claim(op_txt):
                error_codes.append("ML_FACT_MISMATCH")
                warnings.append("ML-сигнал не подтверждает дефект без инструментальной проверки.")

        for rat_txt in (
            draft.urgency_rationale.score_adjustment_note,
            draft.urgency_rationale.operational_meaning,
        ):
            rat_ml_codes, rat_ml_warns = _validate_ml_text_claims(rat_txt, ml, strict_none_keywords=False)
            error_codes.extend(rat_ml_codes)
            warnings.extend(rat_ml_warns)

        if draft.evidence_gap is not None:
            dgap_ml_codes, dgap_ml_warns = _validate_ml_text_claims(
                draft.evidence_gap.recommendation_text,
                ml,
                strict_none_keywords=False,
            )
            error_codes.extend(dgap_ml_codes)
            warnings.extend(dgap_ml_warns)

        # Validate top-level references too.
        for ref in draft.references:
            referenced_chunk, r_codes, r_warns = self._validate_reference(ref, chunk_map, canonical, group)
            error_codes.extend(r_codes)
            warnings.extend(r_warns)
            if referenced_chunk is not None and referenced_chunk not in cited_chunks:
                cited_chunks.append(referenced_chunk)

        # 5. Detect unresolved source conflicts across cited AND overlapping applicable retrieved chunks.
        conflict_scope: list[EvidenceChunk] = list(cited_chunks)
        if cited_chunks:
            cited_stems: set[str] = set()
            for ch in cited_chunks:
                cited_stems.update(
                    _conflict_topic_stems(ch.text, engine_model=canonical, engine_group=group)
                )
            seen_ids = {ch.chunk_id for ch in cited_chunks}
            if cited_stems:
                for ch in retrieved_chunks:
                    if ch.chunk_id in seen_ids or ch.engine_group != group:
                        continue
                    if not (ch.provenance_verified and ch.citation_eligible):
                        continue
                    if group == "G4" and check_g4_text_applicability(ch.text, canonical):
                        continue
                    cand_stems = _conflict_topic_stems(
                        ch.text,
                        engine_model=canonical,
                        engine_group=group,
                    )
                    if len(cited_stems & cand_stems) >= 2:
                        conflict_scope.append(ch)
                        seen_ids.add(ch.chunk_id)

        conflicts = self.detect_source_conflicts(canonical, conflict_scope)
        if conflicts:
            error_codes.append("UNRESOLVED_SOURCE_CONFLICT")
            warnings.append("Обнаружено неразрешённое противоречие между руководствами: заявка заблокирована.")

        # 6. Assess explicit dispatch prohibition and verify urgency_rationale coupling.
        is_prohibited, prohib_ref = _assess_operation_prohibition(canonical, cited_chunks)
        if draft.urgency_rationale.explicit_dispatch_prohibition:
            if not is_prohibited or draft.urgency_rationale.prohibition_reference is None:
                error_codes.append("UNVERIFIED_OPERATION_PROHIBITION")
                warnings.append("Флаг explicit_dispatch_prohibition=True не подтверждён прямым запретом в руководстве.")
            else:
                p_ch, p_codes, p_warns = self._validate_reference(
                    draft.urgency_rationale.prohibition_reference,
                    chunk_map,
                    canonical,
                    group,
                )
                error_codes.extend(p_codes)
                warnings.extend(p_warns)
                if p_ch is None or not _OPERATION_BAN_EXPLICIT_RE.search(p_ch.text):
                    error_codes.append("UNVERIFIED_OPERATION_PROHIBITION")

        # 7. Verify draft.conclusion (allowing plain shop notes when human_edited via verify_patched_draft).
        concl_sub, concl_cross = _detect_engine_violations(draft.conclusion, canonical, group)
        if concl_sub:
            error_codes.append("FOREIGN_SUBMODEL_NORM")
        if concl_cross:
            error_codes.append("CROSS_ENGINE_CONTAMINATION")
        if _UNNEGATED_DRIVE_PERMISSION_RE.search(normalize_for_matching(draft.conclusion)):
            error_codes.append("UNVERIFIED_DRIVE_PERMISSION")
        if ml is not None and ml.status == "anomaly" and _has_false_healthy_clearance(draft.conclusion):
            error_codes.append("FALSE_HEALTHY_CLEARANCE")
            warnings.append(
                "Заключение черновика при активной аномалии ML не может утверждать исправность двигателя "
                "или отсутствие дефекта."
            )
        if not is_prohibited and _OPERATION_BAN_EXPLICIT_RE.search(draft.conclusion):
            error_codes.append("UNVERIFIED_OPERATION_PROHIBITION")
        if is_prohibited and _FALSE_NO_BAN_CLAIM_RE.search(draft.conclusion):
            error_codes.append("CONDITION_POLARITY_INVERSION")
            warnings.append(
                "В заключении указано отсутствие запрета при наличии прямого запрета эксплуатации в руководстве."
            )
        concl_ml_codes, concl_ml_warns = _validate_ml_text_claims(draft.conclusion, ml, strict_none_keywords=False)
        error_codes.extend(concl_ml_codes)
        warnings.extend(concl_ml_warns)
        concl_p_codes, concl_p_warns = self._validate_inline_page_refs(draft.conclusion, cited_chunks)
        error_codes.extend(concl_p_codes)
        warnings.extend(concl_p_warns)
        concl_foreign = _find_ungrounded_foreign_entities(draft.conclusion, cited_chunks, ml=ml)
        if concl_foreign:
            error_codes.append("UNGROUNDED_FOREIGN_ENTITY")
            for ent in concl_foreign:
                if ent not in ungrounded_entities:
                    ungrounded_entities.append(ent)

        concl_q_codes, concl_q_warns, concl_qtys = self._validate_quantities_against_chunks(
            draft.conclusion,
            engine_model=canonical,
            engine_group=group,
            cited_chunks=cited_chunks,
            all_retrieved=retrieved_chunks,
            ml=ml,
            context_label="заключении черновика",
        )
        error_codes.extend(concl_q_codes)
        warnings.extend(concl_q_warns)
        if not concl_qtys and not allow_plain_conclusion and cited_chunks:
            # Verify conclusion is grounded in cited manual chunks or pinned ML description/title.
            stripped_concl = _strip_authorized_metadata(
                draft.conclusion,
                engine_model=canonical,
                chunks=cited_chunks,
                ml=ml,
            )
            combined_stems = _target_unit_stems(ml)
            for ch in cited_chunks:
                combined_stems.update(tokenize_and_stem(ch.text))
            concl_stems = set(tokenize_and_stem(stripped_concl))
            if concl_stems and not (concl_stems & combined_stems):
                error_codes.append("UNAPPLICABLE_PROCEDURE")
                warnings.append("Заключение черновика не связано с подтверждёнными источниками или данными ML.")

        # 8. Verify spare_parts (empty list allowed; listed parts/SKUs must be grounded in cited chunks).
        cited_text_joined = "\n".join(ch.text for ch in cited_chunks)
        non_part_tokens = {
            "или", "для", "при", "под", "над", "без", "через", "после", "перед", "между",
            "если", "чтобы", "также", "только", "более", "менее", "выше", "ниже", "ранее",
            "двигатель", "двигателя", "двигателе", "двигателю", "холодном", "горячем",
            "необходимости", "проверка", "регулировка", "затяжка", "осмотр", "замена",
            "ремонт", "температура", "давление", "момент", "зазор", "зазоры",
        }
        for part in draft.spare_parts:
            part_ml_codes, part_ml_warns = _validate_ml_text_claims(part, ml, strict_none_keywords=False)
            error_codes.extend(part_ml_codes)
            warnings.extend(part_ml_warns)
            p_sub, p_cross = _detect_engine_violations(part, canonical, group)
            if p_sub:
                error_codes.append("FOREIGN_SUBMODEL_NORM")
            if p_cross:
                error_codes.append("CROSS_ENGINE_CONTAMINATION")
            p_foreign = _find_ungrounded_foreign_entities(part, cited_chunks, ml=ml)
            if p_foreign:
                error_codes.append("UNGROUNDED_FOREIGN_ENTITY")
                warnings.append(f"Неподтверждённые инородные сущности в запчасти {part!r}: {p_foreign}.")
                for ent in p_foreign:
                    if ent not in ungrounded_entities:
                        ungrounded_entities.append(ent)
            part_norm = re.sub(r"\s+", " ", part.strip().lower().replace("ё", "е"))
            sku_matches = list(PART_SKU_RE.finditer(part))
            for sku_m in sku_matches:
                if sku_m.group(0) not in cited_text_joined:
                    error_codes.append("UNSUPPORTED_SPARE_PART")
                    warnings.append(f"Артикул запчасти {sku_m.group(0)!r} отсутствует в цитируемых фрагментах.")
            p_stems = [
                s for s in dict.fromkeys(tokenize_and_stem(part)) if len(s) >= 3 and any(ch.isalpha() for ch in s)
            ]
            if (
                not sku_matches
                and (
                    len(part_norm) < 4
                    or not p_stems
                    or part_norm in non_part_tokens
                    or (" " not in part_norm and bool(_EXECUTABLE_ACTION_VERB_RE.fullmatch(part_norm)))
                )
            ):
                error_codes.append("UNSUPPORTED_SPARE_PART")
                warnings.append(f"Запись {part!r} не является подтверждённым наименованием запчасти или артикулом.")
            elif p_stems:
                part_supported = False
                for ch in cited_chunks:
                    ch_stems = set(tokenize_and_stem(ch.text))
                    req = len(p_stems) if len(p_stems) <= 2 else max(2, int(round(0.70 * len(p_stems))))
                    if sum(1 for s in p_stems if s in ch_stems) >= req:
                        part_supported = True
                        break
                if not part_supported:
                    error_codes.append("UNSUPPORTED_SPARE_PART")
                    warnings.append(f"Запчасть {part!r} не подтверждена цитируемыми фрагментами.")

        dedup_codes = list(dict.fromkeys(error_codes))
        dedup_warns = list(dict.fromkeys(warnings))
        return VerificationResult(
            passed=not dedup_codes,
            error_codes=dedup_codes,
            warnings=dedup_warns,
            conflicts=conflicts,
            evidence_gap=evidence_gap,
            explicit_dispatch_prohibition=is_prohibited,
            prohibition_reference=prohib_ref if is_prohibited else None,
            ungrounded_entities=ungrounded_entities,
        )

    def verify_ticket_draft(
        self,
        engine_model: str,
        draft: TicketDraft,
        retrieved_chunks: list[EvidenceChunk],
        *,
        ml: MLDiagnosis,
    ) -> VerificationResult:
        """Strictly verify a server-owned TicketDraft against retrieved chunks and pinned MLDiagnosis."""
        return self._verify_draft_core(
            engine_model,
            draft,
            retrieved_chunks,
            ml=ml,
            allow_plain_conclusion=False,
        )

    def verify_patched_draft(
        self,
        engine_model: str,
        original_draft: TicketDraft,
        patched_draft: TicketDraft,
        retrieved_chunks: list[EvidenceChunk],
        *,
        ml: MLDiagnosis,
    ) -> VerificationResult:
        """Verify a human-edited TicketDraft allowing plain shop notes in conclusion while keeping norms grounded."""
        continuity_errors: list[str] = []
        continuity_warns: list[str] = []
        if (
            patched_draft.draft_id != original_draft.draft_id
            or patched_draft.chat_id != original_draft.chat_id
            or patched_draft.vehicle_id != original_draft.vehicle_id
            or patched_draft.session_id != original_draft.session_id
            or patched_draft.anomaly_type != original_draft.anomaly_type
        ):
            continuity_errors.append("DRAFT_IDENTITY_MISMATCH")
            continuity_warns.append("Изменение идентификаторов контекста/заявки при PATCH запрещено.")
        if patched_draft.draft_version < original_draft.draft_version:
            continuity_errors.append("DRAFT_VERSION_REGRESSION")
            continuity_warns.append("Версия черновика при PATCH не может уменьшаться.")

        base_res = self._verify_draft_core(
            engine_model,
            patched_draft,
            retrieved_chunks,
            ml=ml,
            allow_plain_conclusion=patched_draft.human_edited,
        )
        all_codes = list(dict.fromkeys([*continuity_errors, *base_res.error_codes]))
        all_warns = list(dict.fromkeys([*continuity_warns, *base_res.warnings]))
        return base_res.model_copy(
            update={
                "passed": not all_codes,
                "error_codes": all_codes,
                "warnings": all_warns,
            }
        )

    def extract_verified_checks(
        self,
        engine_model: str,
        ml: MLDiagnosis,
        retrieved_chunks: list[EvidenceChunk],
        conflicts: list[SourceConflict],
    ) -> list[GroundedItem]:
        """Extract relevant, independently attested inspection GroundedItems with intact preconditions."""
        canonical = normalize_engine_model(engine_model)
        group = resolve_engine_group(canonical)

        if ml.status != "anomaly" or not ml.anomaly_type:
            return []
        if self._registry.get_capability_status(canonical, ml.anomaly_type) != CapabilityStatus.SUPPORTED_IN_MANUAL:
            return []

        all_conflicts = self._merge_conflicts(canonical, retrieved_chunks, conflicts)
        conflicted_chunk_ids: set[str] = set()
        conflicted_topic_stem_sets: list[set[str]] = []
        for conflict in all_conflicts:
            conflicted_chunk_ids.add(conflict.source_a.chunk_id)
            conflicted_chunk_ids.add(conflict.source_b.chunk_id)
            topic_stems = _conflict_topic_stems(
                conflict.source_a.verbatim_quote,
                engine_model=canonical,
                engine_group=group,
            ) | _conflict_topic_stems(
                conflict.source_b.verbatim_quote,
                engine_model=canonical,
                engine_group=group,
            )
            if topic_stems:
                conflicted_topic_stem_sets.append(topic_stems)

        unit_stems = _target_unit_stems(ml)
        candidates: list[tuple[int, int, GroundedItem]] = []
        seen_texts: set[str] = set()

        for ch_idx, chunk in enumerate(retrieved_chunks):
            if chunk.engine_group != group or not (chunk.provenance_verified and chunk.citation_eligible):
                continue
            if chunk.manual not in OFFICIAL_MANUAL_CITATIONS:
                continue
            if chunk.chunk_id in conflicted_chunk_ids:
                continue
            if _is_toc_chunk(chunk) or is_garbled_table_text(chunk.text) or _is_generic_maintenance_without_unit(
                chunk, ml
            ):
                continue
            # Never synthesize partial inspection steps from multi-stage tightening sequences or raw pipe table rows.
            if _MULTI_STAGE_TIGHTENING_RE.search(chunk.text):
                continue

            allowed_text, _ = _partition_source_clauses_for_submodel(chunk.text, canonical, group)
            allowed_no_hdr = _strip_chunk_printed_page_headers(allowed_text, _extract_chunk_printed_pages(chunk))
            prose_no_tables = "\n".join(ln for ln in allowed_no_hdr.splitlines() if "|" not in ln).strip()
            if not prose_no_tables:
                continue

            sentences = _split_source_sentences(prose_no_tables)
            if not sentences:
                continue

            for s_idx, sent in enumerate(sentences):
                clean_sent = normalize_oem_text(sent).strip()
                if len(clean_sent) < 16 or len(clean_sent) > 420 or clean_sent.endswith(":"):
                    continue
                if _PDF_CHROME_LINE_RE.match(clean_sent):
                    continue
                if _OPERATION_BAN_EXPLICIT_RE.search(clean_sent) and not _CHECK_VERB_RE.search(clean_sent):
                    continue
                if not _CHECK_VERB_RE.search(clean_sent):
                    continue
                if _NON_ACTION_NARRATIVE_RE.search(normalize_for_matching(clean_sent)) and not _CHECK_VERB_RE.search(
                    clean_sent
                ):
                    continue
                if _CAUSE_NOUN_START_RE.match(normalize_for_matching(clean_sent)):
                    continue

                # Never re-label repair/replacement/disassembly as inspection.
                work_sent = clean_sent
                quote_sent = clean_sent
                if _INSPECTION_DISALLOWED_REPAIR_RE.search(work_sent):
                    trimmed = _TRAILING_REPAIR_CLAUSE_RE.sub("", work_sent).strip(" ,;.")
                    if (
                        trimmed != work_sent
                        and _CHECK_VERB_RE.search(trimmed)
                        and not _INSPECTION_DISALLOWED_REPAIR_RE.search(trimmed)
                        and len(tokenize_and_stem(trimmed)) >= 3
                    ):
                        work_sent = trimmed.rstrip(".") + "."
                        quote_sent = trimmed
                    else:
                        continue

                # Pair an immediately following specification sentence if it supplies the acceptance norm.
                if s_idx + 1 < len(sentences):
                    nxt = normalize_oem_text(sentences[s_idx + 1]).strip()
                    if (
                        re.match(
                            r"^(?:величин\w*\s+зазор\w*|зазор\w*\s+должн\w*|давлени\w*\s+.*должн\w*|щуп\s+толщиной)",
                            nxt,
                            re.IGNORECASE,
                        )
                        and not _INSPECTION_DISALLOWED_REPAIR_RE.search(nxt)
                        and len(work_sent) + len(nxt) + 2 <= 420
                        and f"{quote_sent.rstrip('.')}. {nxt}" in normalize_oem_text(allowed_no_hdr)
                    ):
                        work_sent = f"{work_sent.rstrip('.')}. {nxt.rstrip('.')}."
                        quote_sent = f"{quote_sent.rstrip('.')}. {nxt}"

                # Skip checks overlapping a conflicted topic from sibling manuals.
                sent_stems = set(tokenize_and_stem(work_sent))
                sent_topic_stems = _conflict_topic_stems(
                    work_sent,
                    engine_model=canonical,
                    engine_group=group,
                )
                if any(len(sent_topic_stems & c_stems) >= 2 for c_stems in conflicted_topic_stem_sets):
                    continue

                # Require genuine topical relevance to the ML anomaly unit/subsystem.
                rel_overlap = len(sent_stems & unit_stems) if unit_stems else 1
                if unit_stems and rel_overlap == 0:
                    continue

                # Collect preconditions present in work_sent, inheriting non-conflicting preconditions only from
                # a section heading or immediately preceding setup/same-topic sentence.
                work_sent, item_conds = _collect_and_inherit_conditions(work_sent, sentences, s_idx)

                # Skip if numeric norms exist on a chunk whose OCR numeric confidence failed.
                if (
                    extract_quantities(work_sent, allow_table_header_inheritance=False)
                    and not chunk.numeric_norms_eligible
                ):
                    continue

                # Build server-bound TicketReference directly from chunk.
                ref = chunk.to_ticket_reference(verbatim_quote=quote_sent)
                candidate_item = GroundedItem(
                    text=work_sent.rstrip(".") + ".",
                    references=[ref],
                    item_kind="check",
                    required_conditions=item_conds,
                )

                # Independently self-verify every extracted check through the exact same verifier pipeline.
                _, check_codes, _ = self._verify_grounded_item(
                    candidate_item,
                    expected_kinds={"check"},
                    engine_model=canonical,
                    engine_group=group,
                    chunk_map={chunk.chunk_id: chunk},
                    all_retrieved=retrieved_chunks,
                    ml=ml,
                    enforce_ticket_gates=True,
                )
                if check_codes:
                    continue

                dedup_key = normalize_for_matching(candidate_item.text)
                if dedup_key in seen_texts:
                    continue
                seen_texts.add(dedup_key)
                candidates.append((-rel_overlap, ch_idx, candidate_item))

        candidates.sort(key=lambda entry: (entry[0], entry[1]))
        return [item for _, _, item in candidates]

    def extract_verified_repair_actions(
        self,
        engine_model: str,
        ml: MLDiagnosis,
        retrieved_chunks: list[EvidenceChunk],
        conflicts: list[SourceConflict],
        *,
        finding_query: str | None = None,
    ) -> list[GroundedItem]:
        """Extract independently attested F7 repair GroundedItems (prose, intact multi-stage, troubleshooting rows)."""
        canonical = normalize_engine_model(engine_model)
        group = resolve_engine_group(canonical)

        if ml.status != "anomaly" or not ml.anomaly_type:
            return []
        if self._registry.get_capability_status(canonical, ml.anomaly_type) != CapabilityStatus.SUPPORTED_IN_MANUAL:
            return []

        all_conflicts = self._merge_conflicts(canonical, retrieved_chunks, conflicts)
        conflicted_chunk_ids: set[str] = set()
        conflicted_topic_stem_sets: list[set[str]] = []
        for conflict in all_conflicts:
            conflicted_chunk_ids.add(conflict.source_a.chunk_id)
            conflicted_chunk_ids.add(conflict.source_b.chunk_id)
            topic_stems = _conflict_topic_stems(
                conflict.source_a.verbatim_quote,
                engine_model=canonical,
                engine_group=group,
            ) | _conflict_topic_stems(
                conflict.source_b.verbatim_quote,
                engine_model=canonical,
                engine_group=group,
            )
            if topic_stems:
                conflicted_topic_stem_sets.append(topic_stems)

        unit_stems = _target_unit_stems(ml)
        finding_stems = {
            s
            for s in tokenize_and_stem(finding_query or "")
            if s not in _GENERIC_UNIT_STOP_STEMS and len(s) >= 3
        }
        all_topic_stems = unit_stems | finding_stems
        candidates: list[tuple[int, int, int, int, GroundedItem]] = []
        seen_texts: set[str] = set()

        def _try_register(
            work_sent: str,
            quote_sent: str,
            item_conds: list[str],
            chunk: EvidenceChunk,
            ch_idx: int,
        ) -> None:
            clean_text = work_sent.strip()
            if not clean_text:
                return
            if not clean_text.endswith("."):
                clean_text = f"{clean_text}."
            if classify_grounded_item_kind(clean_text) != "repair_action":
                return

            sent_topic_stems = _conflict_topic_stems(
                clean_text,
                engine_model=canonical,
                engine_group=group,
            )
            if any(len(sent_topic_stems & c_stems) >= 2 for c_stems in conflicted_topic_stem_sets):
                return

            sent_stems = set(tokenize_and_stem(clean_text))
            unit_ov = len(sent_stems & unit_stems) if unit_stems else 1
            finding_ov = len(sent_stems & finding_stems) if finding_stems else 0
            if all_topic_stems and (unit_ov + finding_ov) == 0:
                return

            qtys = extract_quantities(clean_text, allow_table_header_inheritance=False)
            if qtys and not chunk.numeric_norms_eligible:
                return

            ref = chunk.to_ticket_reference(verbatim_quote=quote_sent)
            item = GroundedItem(
                text=clean_text,
                references=[ref],
                item_kind="repair_action",
                required_conditions=item_conds,
            )
            _, repair_codes, _ = self._verify_grounded_item(
                item,
                expected_kinds={"repair_action"},
                engine_model=canonical,
                engine_group=group,
                chunk_map={chunk.chunk_id: chunk},
                all_retrieved=retrieved_chunks,
                ml=ml,
                enforce_ticket_gates=True,
            )
            if repair_codes:
                return

            dedup_key = normalize_for_matching(item.text)
            if dedup_key in seen_texts:
                return
            seen_texts.add(dedup_key)
            candidates.append((-finding_ov, -unit_ov, 0 if qtys else 1, ch_idx, item))

        for ch_idx, chunk in enumerate(retrieved_chunks):
            if chunk.engine_group != group or not (chunk.provenance_verified and chunk.citation_eligible):
                continue
            if chunk.manual not in OFFICIAL_MANUAL_CITATIONS:
                continue
            if chunk.chunk_id in conflicted_chunk_ids:
                continue
            if (
                _is_toc_chunk(chunk)
                or is_garbled_table_text(chunk.text)
                or _is_generic_maintenance_without_unit(chunk, ml)
            ):
                continue

            allowed_text, _ = _partition_source_clauses_for_submodel(chunk.text, canonical, group)
            if not allowed_text.strip():
                continue
            allowed_no_hdr = _strip_chunk_printed_page_headers(allowed_text, _extract_chunk_printed_pages(chunk))
            prose_no_tables = "\n".join(ln for ln in allowed_no_hdr.splitlines() if "|" not in ln).strip()

            # Path A: Intact multi-stage tightening sequences (never truncated to a single stage).
            if prose_no_tables and _MULTI_STAGE_TIGHTENING_RE.search(prose_no_tables):
                for block, quote_slice in _extract_intact_multistage_blocks(prose_no_tables, chunk.text):
                    conds = [m.group(0).strip() for m in _MANDATORY_CONDITION_RE.finditer(block)]
                    conds = list(dict.fromkeys(conds))
                    _try_register(block, quote_slice, conds, chunk, ch_idx)
                continue

            # Path B: Actionable prose repair procedures (optionally pairing immediate torque/spec continuation).
            if prose_no_tables:
                sentences = _split_source_sentences(prose_no_tables)
                norm_allowed = normalize_oem_text(allowed_no_hdr)
                for s_idx, sent in enumerate(sentences):
                    clean_sent = normalize_oem_text(sent).strip()
                    if len(clean_sent) < 16 or len(clean_sent) > 460 or clean_sent.endswith(":"):
                        continue
                    if _PDF_CHROME_LINE_RE.match(clean_sent):
                        continue
                    if _OPERATION_BAN_EXPLICIT_RE.search(clean_sent) and not _MAINTENANCE_BAN_CONTEXT_RE.search(
                        clean_sent
                    ):
                        continue
                    if _CAUSE_NOUN_START_RE.match(normalize_for_matching(clean_sent)):
                        continue
                    if not _REPAIR_CLASSIFICATION_RE.search(clean_sent):
                        continue

                    work_sent = clean_sent
                    quote_sent = clean_sent
                    if s_idx + 1 < len(sentences):
                        nxt = normalize_oem_text(sentences[s_idx + 1]).strip()
                        if (
                            re.match(
                                r"^(?:момент\w*\s+затяжк\w*|затян\w*|доверн\w*|зазор\w*\s+должн\w*|"
                                r"повторн\w*\s+установк\w*|нанес\w*\s+герметик)",
                                nxt,
                                re.IGNORECASE,
                            )
                            and len(work_sent) + len(nxt) + 2 <= 460
                            and f"{quote_sent.rstrip('.')}. {nxt}" in norm_allowed
                        ):
                            work_sent = f"{work_sent.rstrip('.')}. {nxt.rstrip('.')}."
                            quote_sent = f"{quote_sent.rstrip('.')}. {nxt}"

                    work_sent, item_conds = _collect_and_inherit_conditions(work_sent, sentences, s_idx)
                    _try_register(work_sent, quote_sent, item_conds, chunk, ch_idx)

            # Path C: Structured troubleshooting table rows (cause -> repair action).
            if "|" in allowed_no_hdr:
                for table_action_text, raw_row_line in _extract_troubleshooting_table_repairs(allowed_no_hdr):
                    conds = [m.group(0).strip() for m in _MANDATORY_CONDITION_RE.finditer(table_action_text)]
                    conds = list(dict.fromkeys(conds))
                    _try_register(table_action_text, raw_row_line, conds, chunk, ch_idx)

        candidates.sort(key=lambda entry: (entry[0], entry[1], entry[2], entry[3]))
        return [item for _, _, _, _, item in candidates]

    def extract_verified_repairs(
        self,
        engine_model: str,
        ml: MLDiagnosis,
        retrieved_chunks: list[EvidenceChunk],
        conflicts: list[SourceConflict],
        *,
        finding_query: str | None = None,
    ) -> list[GroundedItem]:
        """Backward-compatible alias for extract_verified_repair_actions."""
        return self.extract_verified_repair_actions(
            engine_model,
            ml,
            retrieved_chunks,
            conflicts,
            finding_query=finding_query,
        )

    def extract_verified_spare_parts(
        self,
        engine_model: str,
        retrieved_chunks: Sequence[EvidenceChunk],
        *,
        operations: Sequence[GroundedItem] = (),
        candidate_parts: Sequence[str] | None = None,
    ) -> list[str]:
        """Extract or strictly filter F7 spare parts/consumables grounded in cited applicable manual chunks."""
        canonical = normalize_engine_model(engine_model)
        group = resolve_engine_group(canonical)

        eligible_chunks: list[EvidenceChunk] = []
        for ch in retrieved_chunks:
            if ch.engine_group != group or not (ch.provenance_verified and ch.citation_eligible):
                continue
            if ch.manual not in OFFICIAL_MANUAL_CITATIONS:
                continue
            if _is_toc_chunk(ch) or is_garbled_table_text(ch.text):
                continue
            if group == "G4" and check_g4_text_applicability(ch.text, canonical):
                continue
            eligible_chunks.append(ch)

        if operations:
            op_chunk_ids = {ref.chunk_id for op in operations for ref in op.references}
            scoped_chunks = [ch for ch in eligible_chunks if ch.chunk_id in op_chunk_ids]
        else:
            scoped_chunks = eligible_chunks

        if not scoped_chunks:
            return []

        allowed_per_chunk: list[tuple[EvidenceChunk, str, set[str]]] = []
        for ch in scoped_chunks:
            allowed_txt, _ = _partition_source_clauses_for_submodel(ch.text, canonical, group)
            if allowed_txt.strip():
                allowed_per_chunk.append((ch, allowed_txt, set(tokenize_and_stem(allowed_txt))))
        if not allowed_per_chunk:
            return []

        allowed_joined = "\n".join(txt for _, txt, _ in allowed_per_chunk)
        allowed_joined_norm = re.sub(r"\s+", " ", normalize_for_matching(allowed_joined))
        scoped_chunk_objs = [ch for ch, _, _ in allowed_per_chunk]

        def _is_part_grounded(raw_part: str, *, require_whole_phrase: bool = False) -> bool:
            part = re.sub(r"\s+", " ", (raw_part or "").strip(" .,;:-–—"))
            if len(part) < 4 or len(part) > 120:
                return False
            norm_part = normalize_for_matching(part)
            skus = [m.group(0) for m in PART_SKU_RE.finditer(part)]
            if not skus and _SPARE_PART_NUMERIC_ONLY_RE.fullmatch(norm_part):
                return False
            if norm_part in _SPARE_PART_STOPWORDS:
                return False
            if " " not in norm_part and _EXECUTABLE_ACTION_VERB_RE.fullmatch(norm_part):
                return False
            if _has_confirmed_defect_claim(part):
                return False
            p_sub, p_cross = _detect_engine_violations(part, canonical, group)
            if p_sub or p_cross:
                return False
            if _find_ungrounded_foreign_entities(part, scoped_chunk_objs, ml=None):
                return False
            for sku in skus:
                if sku not in allowed_joined:
                    return False
            if require_whole_phrase and not skus:
                if not re.search(rf"(?<![а-яёa-z0-9]){re.escape(norm_part)}(?![а-яёa-z0-9])", allowed_joined_norm):
                    return False
            p_stems = [s for s in dict.fromkeys(tokenize_and_stem(part)) if len(s) >= 3]
            if not p_stems and not skus:
                return False
            if not p_stems:
                return True
            req = len(p_stems) if len(p_stems) <= 2 else max(2, int(round(0.70 * len(p_stems))))
            return any(sum(1 for s in p_stems if s in ch_stems) >= req for _, _, ch_stems in allowed_per_chunk)

        if candidate_parts is not None:
            accepted: list[str] = []
            seen: set[str] = set()
            for raw in candidate_parts:
                cleaned = re.sub(r"\s+", " ", (raw or "").strip(" .,;:-–—"))
                key = normalize_for_matching(cleaned)
                if cleaned and key not in seen and _is_part_grounded(cleaned):
                    seen.add(key)
                    accepted.append(cleaned)
            return accepted

        # Deterministic extraction strictly from repair operations (or cited applicable passages).
        scan_texts = [op.text for op in operations] if operations else [txt for _, txt, _ in allowed_per_chunk]
        extracted: list[str] = []
        seen_keys: set[str] = set()

        def _try_add(part_raw: str) -> None:
            cleaned = re.sub(r"\s+", " ", part_raw.strip(" .,;:-–—()"))
            cleaned = _TRAILING_PART_PREP_RE.sub("", cleaned).strip(" .,;:-–—()")
            if not cleaned:
                return
            key = normalize_for_matching(cleaned)
            if key in seen_keys:
                return
            if _is_part_grounded(cleaned, require_whole_phrase=True):
                seen_keys.add(key)
                extracted.append(cleaned)

        for txt in scan_texts:
            for m in _REPAIR_PART_TRIGGER_RE.finditer(txt):
                raw_target = m.group("target")
                cut_target = _PART_CLAUSE_CUT_RE.split(raw_target, maxsplit=1)[0].strip()
                for sub_part in re.split(r"\s+или\s+", cut_target, flags=re.IGNORECASE):
                    sub_clean = _TRAILING_PART_PREP_RE.sub("", sub_part.strip()).strip()
                    if _REPLACEABLE_PART_NOUN_RE.search(sub_clean):
                        _try_add(sub_clean)
            for sm in _SEALANT_BRAND_RE.finditer(txt):
                _try_add(sm.group(0))
            for sku_m in PART_SKU_RE.finditer(txt):
                _try_add(sku_m.group(0))

        return extracted
