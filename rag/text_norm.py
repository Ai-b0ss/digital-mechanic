"""Manual text normalization, Russian/English stemming, OEM synonym expansion, and shared clause matchers."""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import snowballstemmer

_THREAD_LOCAL = threading.local()
_HSPACE_RE = re.compile(r"[ \t]+")
_WS_RE = re.compile(r"\s+")

_BROKEN_GLYPH_BREAK_RE = re.compile(r"[\ufffe\x02\u00ad]\s*\r?\n?\s*")
_KERN_SPACE_BEFORE_HYPHEN_RE = re.compile(r"([а-яё]{2,}) ([а-яё])-\s*\r?\n\s*([а-яё]{2,})", re.IGNORECASE)
_HYPHEN_LINEBREAK_RE = re.compile(r"([а-яёa-z])-\s*\r?\n\s*([а-яёa-z])", re.IGNORECASE)
_ASCII_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NUMERIC_ELLIPSIS_RANGE_RE = re.compile(r"(\d(?:[.,]\d+)?)\s*(?:\.{2,3}|…)\s*(\d(?:[.,]\d+)?)")
_GLUED_FOOTNOTE_RE = re.compile(r"([а-яё]{3,})([1-9])\)")
_KGF_CM2_SPACE_RE = re.compile(r"(кгс\s*/\s*см)\s+([2²])(?![а-яёa-z0-9])", re.IGNORECASE)
_KGF_CM2_ASCII_RE = re.compile(r"(кгс\s*/\s*см)2(?![а-яёa-z0-9])", re.IGNORECASE)

_PDF_KERN_SPLIT_ZERO_RE = re.compile(
    r"(\b(?:на|до|свыше|более|менее|диаметром|длиной|высотой|толщиной|зазором)\s+)"
    r"(\d{1,2})\s+(0|00|50)(?=\s+(?:градус\w*|°|мм|см|кпа|мпа|бар|об\s*/\s*мин|мин\s*[-−–]\s*1))",
    re.IGNORECASE,
)
_PDF_SPLIT_ANGLE_TOL_RE = re.compile(
    r"((?:на\s+угол|угол|доверн\w*(?:\s+болт\w*|\s+гайк\w*)?\s+на)\s+)"
    r"(\d{1,3})\s*\n?\s*0\s*±\s*(\d{1,2})\s*\n?\s*0(?![\d.,])",
    re.IGNORECASE,
)
_PDF_SPLIT_ANGLE_SINGLE_RE = re.compile(
    r"((?:на\s+угол|угол)\s+)(\d{2,3})\s*\n\s*0(?![\d.,])",
    re.IGNORECASE,
)
_TOC_HEADING_EXACT_RE = re.compile(
    r"^\s*(?:содержание|оглавление|перечень\s+рисунков|алфавитный\s+указатель|table\s+of\s+contents)\s*[:.]?\s*$",
    re.IGNORECASE,
)
_TOC_DOTTED_PAGE_LINE_RE = re.compile(
    r"(?:(?:\.\s*){4,}|…{2,})\s*\d{1,4}\s*$"
)
_TOC_NUMBERED_PAGE_LINE_RE = re.compile(
    r"^\s*\d+(?:\.\d+)*\.?\s+[^\n]{3,90}\s+\d{1,4}\s*$"
)
_TOC_ENGINEERING_UNIT_RE = re.compile(
    r"(?:н\s*[·*•.]?\s*м|кгс|кпа|мпа|бар|атм|°\s*[сc]?|об\s*/\s*мин|\b(?:мм|см|квт|л\.с\.|кдж)\b)",
    re.IGNORECASE,
)
_TOC_STEP_VERB_START_RE = re.compile(
    r"^\s*\d+(?:\.\d+)*\.?\s+(?:снять|установить|проверить|отвернуть|затянуть|смазать|"
    r"вывернуть|провертывать|осторожно|присоединить|промыть|очистить|вынуть|заменить)\b",
    re.IGNORECASE,
)

FAULT_CODE_RE = re.compile(r"\bF(?:0[1-9]|1[0-4])\b", re.IGNORECASE)
WORD_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
DIAGRAM_LABEL_RE = re.compile(
    r"\b(?:Рис\.|Рисунок)\s*(?:[А-ЯЁ]\.\d+|\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

PART_SKU_RE = re.compile(r"(?<![а-яёa-z0-9])\d{3,6}[.\-]\d{5,8}(?:[.\-]\d{1,3})?(?![а-яёa-z0-9])")
G4_FOREIGN_409051_RE = re.compile(r"\b(?:змз[\s\-–_]*)?409051(?:\.10)?(?![.\-]\d{4,})\b", re.IGNORECASE)
G4_40904_RE = re.compile(r"(?<!\d)40904(?!\d)")
G4_40905_RE = re.compile(r"(?<!\d)40905(?!\d)")
G4_JOINT_PAIR_RE = re.compile(
    r"(?:(?:змз|zmz)[\s\-–_./]*)?"
    r"(?:40904(?:\.10)?\s*(?:/|и|,)\s*(?:(?:змз|zmz)[\s\-–_./]*)?40905(?:\.10)?|"
    r"40905(?:\.10)?\s*(?:/|и|,)\s*(?:(?:змз|zmz)[\s\-–_./]*)?40904(?:\.10)?)"
    r"(?!\d)",
    re.IGNORECASE,
)

G1_FOREIGN_SUBMODEL_RE = re.compile(
    r"(?<![а-яёa-z0-9])(?:(?:ямз|yamz|ymz)[\s\-–_./]*(?:238|240|236[\s\-–_./]*(?:не|ne)\s*2)|"
    r"238\s*(?:км2|м2|к|н|б|д|л|ф)?(?:\b)|1-5-4-2-6-3-7-8|восьмицилиндров\w*\s+двигател\w*)(?![а-яёa-z0-9])",
    re.IGNORECASE,
)

CONFLICT_QTY_RE = re.compile(
    r"(?P<val>\d+(?:[.,]\d+)?(?:\s*(?:±|-|–|—|…)\s*\d+(?:[.,]\d+)?)?)\s*"
    r"(?P<unit>н\s*[·*•⋅.]?\s*м|n\s*[·*•⋅.]?\s*m|кгс\s*/\s*см\s*[2²]|кгс\s*[·*•⋅.]?\s*м|°\s*[сc]|°|мм|см|бар|атм|кпа|мпа)",
    re.IGNORECASE,
)
WAIT_LESS_CONFLICT_RE = re.compile(
    r"(?<!не\s)(?:менее\s*,?\s*чем\s+через\s+\d+\s*мин\w*|не\s+позднее\s*,?\s*(?:чем\s+через\s+)?\d+\s*мин\w*|"
    r"на\s+(?:горяч\w+|прогрет\w+)\s+двигател\w*)",
    re.IGNORECASE,
)
WAIT_NOT_EARLIER_CONFLICT_RE = re.compile(
    r"(?:не\s+ранее\s*,?\s*чем\s+через\s+\d+\s*мин\w*|не\s+менее\s*,?\s*(?:чем\s+через\s+)?\d+\s*мин\w*|"
    r"более\s*,?\s*чем\s+через\s+\d+\s*мин\w*|на\s+холодн\w+\s+двигател\w*)",
    re.IGNORECASE,
)
FORBID_POLARITY_RE = re.compile(r"\b(?:запреща\w*|запрещен\w*|не\s+допуска\w*)\b", re.IGNORECASE)
ALLOW_POLARITY_RE = re.compile(r"\b(?:допуска\w*|разреша\w*)\b", re.IGNORECASE)

RU_STOPWORDS: frozenset[str] = frozenset(
    {
        "и",
        "в",
        "во",
        "на",
        "с",
        "со",
        "к",
        "ко",
        "по",
        "от",
        "до",
        "из",
        "за",
        "при",
        "для",
        "без",
        "под",
        "над",
        "об",
        "обо",
        "о",
        "про",
        "через",
        "между",
        "или",
        "либо",
        "а",
        "но",
        "да",
        "не",
        "ни",
        "что",
        "чтобы",
        "как",
        "если",
        "то",
        "же",
        "ли",
        "бы",
        "это",
        "этот",
        "эта",
        "эти",
        "его",
        "ее",
        "их",
        "все",
        "всех",
        "какой",
        "какая",
        "какие",
        "сколько",
        "нужно",
        "надо",
        "должен",
        "должна",
        "должны",
        "быть",
        "после",
        "перед",
        "также",
        "далее",
        "затем",
        "у",
    }
)

OEM_SYNONYM_PHRASES: tuple[tuple[str, ...], ...] = (
    ("egr", "егр", "срог", "рециркуляция", "рециркуляция отработавших газов"),
    ("тнвд", "топливный насос высокого давления"),
    ("гбц", "головка блока цилиндров"),
    ("кпп", "коробка передач"),
    ("гур", "гидроусилитель руля"),
    ("грм", "газораспределительный механизм"),
    ("дмрв", "датчик массового расхода воздуха"),
    ("вмт", "верхняя мертвая точка"),
)

_CANONICAL_STEM_PREFIXES: tuple[tuple[str, str], ...] = (
    ("затяж", "затяж"),
    ("затян", "затяж"),
    ("подтян", "затяж"),
    ("дотян", "затяж"),
    ("затяг", "затяж"),
    ("доверн", "доверн"),
    ("поверн", "доверн"),
    ("доворот", "доверн"),
    ("головк", "головк"),
    ("головок", "головк"),
    ("крышк", "крышк"),
    ("крышек", "крышк"),
    ("гайк", "гайк"),
    ("гаек", "гайк"),
    ("пробк", "пробк"),
    ("пробок", "пробк"),
    ("стойк", "стойк"),
    ("стоек", "стойк"),
    ("поршн", "поршн"),
    ("поршен", "поршн"),
    ("клапан", "клапан"),
    ("клапа", "клапан"),
    ("форсунк", "форсунк"),
    ("форсунок", "форсунк"),
    ("коленвал", "коленч"),
    ("коленч", "коленч"),
    ("прокладк", "прокладк"),
    ("прокладок", "прокладк"),
    ("коромысл", "коромысл"),
    ("коромысел", "коромысл"),
    ("отрегулир", "регулир"),
    ("подрегулир", "регулир"),
    ("регулир", "регулир"),
    ("проворач", "проворот"),
    ("проверну", "проворот"),
    ("прокрут", "проворот"),
    ("прокруч", "проворот"),
    ("проворот", "проворот"),
    ("запуст", "пуст"),
    ("запуск", "пуст"),
    ("пуст", "пуст"),
    ("пуск", "пуст"),
    ("снимит", "снят"),
    ("снима", "снят"),
    ("снят", "снят"),
    ("снять", "снят"),
    ("шестерен", "шестерн"),
    ("шестерн", "шестерн"),
    ("фланец", "фланц"),
    ("фланц", "фланц"),
)

_GENERIC_MODEL_STEMS: frozenset[str] = frozenset(
    {
        "ямз",
        "змз",
        "536",
        "236",
        "236м2",
        "5234",
        "409",
        "40904",
        "40905",
        "двигател",
        "двиг",
        "руководств",
        "эксплуатац",
        "ремонт",
    }
)


class _Stemmer(Protocol):
    def stemWord(self, word: str) -> str: ...


def _get_stemmers() -> tuple[_Stemmer, _Stemmer]:
    """Return thread-local Snowball stemmer instances to guarantee thread safety."""
    pair = getattr(_THREAD_LOCAL, "stemmers", None)
    if pair is None:
        pair = (
            snowballstemmer.stemmer("russian"),
            snowballstemmer.stemmer("english"),
        )
        _THREAD_LOCAL.stemmers = pair
    return pair


@lru_cache(maxsize=4096)
def _normalize_oem_text_cached(text: str) -> str:
    out = text.replace("\r\n", "\n").replace("\r", "\n")
    out = _BROKEN_GLYPH_BREAK_RE.sub("", out)
    out = _KERN_SPACE_BEFORE_HYPHEN_RE.sub(r"\1\2\3", out)
    out = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", out)
    out = _ASCII_CONTROL_RE.sub("", out)
    out = out.replace("\uf0c6", "∅")
    out = out.replace("\u00ba", "°").replace("\uf0b0", "°")
    out = out.replace("\uf0b1", "±")
    out = out.replace("\uf02d", "-").replace("\uf02b", "+").replace("\uf0b7", "•")
    out = _NUMERIC_ELLIPSIS_RANGE_RE.sub(r"\1–\2", out)
    out = _KGF_CM2_SPACE_RE.sub(r"\1²", out)
    out = _GLUED_FOOTNOTE_RE.sub(r"\1 [прим. \2]", out)
    lines = [_HSPACE_RE.sub(" ", ln).strip() for ln in out.split("\n")]
    return "\n".join(lines).strip()


def normalize_oem_text(text: str) -> str:
    """Clean PDF extraction artifacts, normalize ranges/glyphs, and detach glued footnotes."""
    if not text:
        return ""
    if len(text) <= 8192:
        return _normalize_oem_text_cached(text)
    out = text.replace("\r\n", "\n").replace("\r", "\n")
    out = _BROKEN_GLYPH_BREAK_RE.sub("", out)
    out = _KERN_SPACE_BEFORE_HYPHEN_RE.sub(r"\1\2\3", out)
    out = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", out)
    out = _ASCII_CONTROL_RE.sub("", out)
    out = out.replace("\uf0c6", "∅")
    out = out.replace("\u00ba", "°").replace("\uf0b0", "°")
    out = out.replace("\uf0b1", "±")
    out = out.replace("\uf02d", "-").replace("\uf02b", "+").replace("\uf0b7", "•")
    out = _NUMERIC_ELLIPSIS_RANGE_RE.sub(r"\1–\2", out)
    out = _KGF_CM2_SPACE_RE.sub(r"\1²", out)
    out = _GLUED_FOOTNOTE_RE.sub(r"\1 [прим. \2]", out)
    lines = [_HSPACE_RE.sub(" ", ln).strip() for ln in out.split("\n")]
    return "\n".join(lines).strip()


def normalize_pdf_source_quantities(text: str) -> str:
    """Repair kerning-split digits, split degree superscripts, and unit superscripts on source manual text only."""
    out = _PDF_SPLIT_ANGLE_TOL_RE.sub(r"\1\2°±\3°", text)
    out = _PDF_SPLIT_ANGLE_SINGLE_RE.sub(r"\1\2°", out)
    out = _PDF_KERN_SPLIT_ZERO_RE.sub(r"\1\2\3", out)
    out = _KGF_CM2_SPACE_RE.sub(r"\1²", out)
    out = _KGF_CM2_ASCII_RE.sub(r"\1²", out)
    return out


def is_toc_chunk(text: str, breadcrumb: str = "") -> bool:
    """Detect genuine table-of-contents chunks while excluding technical spec tables and numbered procedure lists."""
    stripped = (text or "").strip()
    if not stripped:
        return True
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if not lines:
        return True

    bc_clean = (breadcrumb or "").strip()
    has_toc_heading = bool(_TOC_HEADING_EXACT_RE.match(bc_clean)) or any(
        _TOC_HEADING_EXACT_RE.match(ln) for ln in lines[:3]
    )

    dotted_lines = sum(1 for ln in lines if _TOC_DOTTED_PAGE_LINE_RE.search(ln))
    if dotted_lines >= 3:
        return True

    numbered_page_lines = [
        ln
        for ln in lines
        if _TOC_NUMBERED_PAGE_LINE_RE.match(ln)
        and not _TOC_ENGINEERING_UNIT_RE.search(ln)
        and not _TOC_STEP_VERB_START_RE.match(ln)
    ]
    if has_toc_heading and (dotted_lines >= 1 or len(numbered_page_lines) >= 2):
        return True

    if "|" in stripped:
        # Only pipe tables extracted from an explicit TOC page with dotted leaders are TOC.
        return has_toc_heading and dotted_lines >= 1

    if len(numbered_page_lines) >= 6:
        unit_lines = sum(1 for ln in lines if _TOC_ENGINEERING_UNIT_RE.search(ln))
        if unit_lines == 0:
            return True
    return False


def is_garbled_table_text(text: str) -> bool:
    """Detect sideways/rotated vertical-text Markdown tables composed of 1-2 character letter fragments."""
    if not text or "|" not in text:
        return False
    pipe_lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|") and "---" not in ln]
    if len(pipe_lines) < 3:
        return False
    alpha_cells: list[str] = []
    short_frag = 0
    for ln in pipe_lines:
        for raw_cell in ln.strip("|").split("|"):
            cell = re.sub(r"\s+", "", raw_cell)
            if not cell or not any(ch.isalpha() for ch in cell):
                continue
            alpha_cells.append(cell)
            if len(cell) <= 2:
                short_frag += 1
    if len(alpha_cells) < 10:
        return False
    return (short_frag / len(alpha_cells)) >= 0.35


@lru_cache(maxsize=4096)
def _normalize_for_matching_cached(text: str) -> str:
    cleaned = normalize_oem_text(text).lower().replace("ё", "е")
    cleaned = cleaned.replace("—", "-").replace("–", "-").replace("−", "-")
    cleaned = _KGF_CM2_ASCII_RE.sub(r"\1²", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def normalize_for_matching(text: str) -> str:
    """Lowercase, fold ё->е, normalize dashes and superscript units for matching."""
    if not text:
        return ""
    if len(text) <= 8192:
        return _normalize_for_matching_cached(text)
    cleaned = normalize_oem_text(text).lower().replace("ё", "е")
    cleaned = cleaned.replace("—", "-").replace("–", "-").replace("−", "-")
    cleaned = _KGF_CM2_ASCII_RE.sub(r"\1²", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def strip_fault_codes(text: str) -> str:
    """Remove synthetic fault taxonomy codes F01..F14 prior to lexical retrieval scoring."""
    return _WS_RE.sub(" ", FAULT_CODE_RE.sub(" ", text)).strip()


@lru_cache(maxsize=65536)
def stem_word(word: str) -> str:
    """Stem a single Russian or English token deterministically via BSD-3 snowballstemmer."""
    w = word.strip().lower().replace("ё", "е")
    if len(w) <= 2:
        return w
    for prefix, canonical in _CANONICAL_STEM_PREFIXES:
        if w.startswith(prefix):
            return canonical
    ru_stemmer, en_stemmer = _get_stemmers()
    if any("а" <= ch <= "я" for ch in w):
        return str(ru_stemmer.stemWord(w))
    if any("a" <= ch <= "z" for ch in w):
        return str(en_stemmer.stemWord(w))
    return w


@lru_cache(maxsize=4096)
def _tokenize_and_stem_cached(text: str, strip_f_codes: bool, drop_stopwords: bool) -> tuple[str, ...]:
    cleaned = strip_fault_codes(text) if strip_f_codes else text
    norm = normalize_for_matching(cleaned)
    out: list[str] = []
    for match in WORD_TOKEN_RE.finditer(norm):
        tok = match.group(0)
        if drop_stopwords and (tok in RU_STOPWORDS or len(tok) <= 1):
            continue
        out.append(stem_word(tok))
    return tuple(out)


def tokenize_and_stem(
    text: str,
    *,
    strip_f_codes: bool = True,
    drop_stopwords: bool = True,
) -> list[str]:
    """Tokenize and stem text into normalized search/matching stems."""
    if not text:
        return []
    if len(text) <= 8192:
        return list(_tokenize_and_stem_cached(text, strip_f_codes, drop_stopwords))
    cleaned = strip_fault_codes(text) if strip_f_codes else text
    norm = normalize_for_matching(cleaned)
    out: list[str] = []
    for match in WORD_TOKEN_RE.finditer(norm):
        tok = match.group(0)
        if drop_stopwords and (tok in RU_STOPWORDS or len(tok) <= 1):
            continue
        out.append(stem_word(tok))
    return out


def expand_synonyms(text: str) -> list[str]:
    """Return additional stemmed OEM synonym terms triggered by tokens or phrases in text."""
    norm = normalize_for_matching(strip_fault_codes(text))
    base_tokens = set(WORD_TOKEN_RE.findall(norm))
    base_stems = {stem_word(t) for t in base_tokens if t not in RU_STOPWORDS and len(t) > 1}
    extra: list[str] = []
    seen = set(base_stems)

    for group in OEM_SYNONYM_PHRASES:
        triggered = False
        for phrase in group:
            p_norm = phrase.lower().replace("ё", "е")
            if " " in p_norm:
                p_stems = {stem_word(w) for w in WORD_TOKEN_RE.findall(p_norm) if w not in RU_STOPWORDS}
                if p_norm in norm or (p_stems and p_stems.issubset(base_stems)):
                    triggered = True
                    break
            else:
                if p_norm in base_tokens or stem_word(p_norm) in base_stems:
                    triggered = True
                    break
        if triggered:
            for phrase in group:
                for tok in WORD_TOKEN_RE.findall(phrase.lower().replace("ё", "е")):
                    if tok in RU_STOPWORDS or len(tok) <= 1:
                        continue
                    st = stem_word(tok)
                    if st not in seen:
                        seen.add(st)
                        extra.append(st)
    return extra


def extract_diagram_labels(text: str) -> tuple[str, ...]:
    """Extract ordered, deduplicated figure labels (e.g. 'Рис. 12') from page or chunk text."""
    labels: list[str] = []
    seen: set[str] = set()
    for match in DIAGRAM_LABEL_RE.finditer(text):
        raw = re.sub(r"\s+", " ", match.group(0).strip())
        normalized = re.sub(r"^рисунок\b", "Рис.", raw, flags=re.IGNORECASE)
        normalized = re.sub(r"^рис\.", "Рис.", normalized, flags=re.IGNORECASE)
        key = normalized.lower()
        if key not in seen:
            seen.add(key)
            labels.append(normalized)
    return tuple(labels)


def check_g4_text_applicability(text: str, locked_engine_model: str) -> list[str]:
    """Enforce conservative adjacent joint-pair and part-SKU-safe 409051 rules for G4 texts.

    Returns a list of offending foreign G4 designations (empty list means applicable).
    """
    cleaned = PART_SKU_RE.sub(" ", text)
    bad: list[str] = []

    for m in G4_FOREIGN_409051_RE.finditer(cleaned):
        bad.append(m.group(0).strip())

    without_joint = G4_JOINT_PAIR_RE.sub(" ", cleaned)
    low_locked = locked_engine_model.lower()
    if "40905" in low_locked:
        for m in G4_40904_RE.finditer(without_joint):
            bad.append(m.group(0).strip())
    elif "40904" in low_locked:
        for m in G4_40905_RE.finditer(without_joint):
            bad.append(m.group(0).strip())

    return sorted(set(bad))


@lru_cache(maxsize=2048)
def partition_source_clauses_for_submodel(
    chunk_text: str,
    locked_engine_model: str,
    locked_group: str,
) -> tuple[str, str]:
    """Split chunk_text into (applicable_text, excluded_foreign_submodel_text) at clause/row granularity."""
    segments: list[str] = []
    for raw_line in chunk_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("|") and "|" in line:
            segments.append(line)
            continue
        parts = re.split(r"(?<=[.!?])\s+|;\s*", line)
        segments.extend(p.strip() for p in parts if p.strip())

    allowed_parts: list[str] = []
    excluded_parts: list[str] = []

    for seg in segments:
        seg_no_sku = PART_SKU_RE.sub(" ", seg)
        is_foreign = False
        if locked_group == "G1":
            has_foreign_238 = bool(G1_FOREIGN_SUBMODEL_RE.search(seg_no_sku))
            has_own_236 = bool(
                re.search(
                    r"(?:ямз|yamz|ymz)[\s\-–_./]*236(?!\s*(?:не|ne)\s*2)|шестицилиндров\w*\s+двигател\w*",
                    seg_no_sku,
                    re.IGNORECASE,
                )
            )
            if has_foreign_238 and not has_own_236:
                is_foreign = True
            elif has_foreign_238 and has_own_236:
                sub_clauses = re.split(
                    r"(?=(?:,\s*)?(?:а\s+)?(?:для\s+)?(?:ямз|yamz)[\s\-–_./]*238)",
                    seg,
                    flags=re.IGNORECASE,
                )
                for sub in sub_clauses:
                    if G1_FOREIGN_SUBMODEL_RE.search(PART_SKU_RE.sub(" ", sub)):
                        excluded_parts.append(sub.strip())
                    else:
                        allowed_parts.append(sub.strip())
                continue
        elif locked_group == "G4":
            if G4_FOREIGN_409051_RE.search(seg_no_sku):
                is_foreign = True
            else:
                without_joint = G4_JOINT_PAIR_RE.sub(" ", seg_no_sku)
                has_40904 = bool(G4_40904_RE.search(without_joint))
                has_40905 = bool(G4_40905_RE.search(without_joint))
                if has_40904 and has_40905:
                    sub_clauses = re.split(
                        r"(?=(?:,\s*)?(?:а\s+)?(?:для\s+)?(?:змз|zmz)[\s\-–_./]*4090[45])",
                        seg,
                        flags=re.IGNORECASE,
                    )
                    for sub in sub_clauses:
                        sub_bad = check_g4_text_applicability(sub, locked_engine_model)
                        if sub_bad:
                            excluded_parts.append(sub.strip())
                        else:
                            allowed_parts.append(sub.strip())
                    continue
                if check_g4_text_applicability(seg_no_sku, locked_engine_model):
                    is_foreign = True

        if is_foreign:
            excluded_parts.append(seg)
        else:
            allowed_parts.append(seg)

    return "\n".join(allowed_parts), "\n".join(excluded_parts)


@dataclass(frozen=True)
class RawConflictMatch:
    """Intermediate source-conflict record shared between retriever and verifier."""

    conflict_kind: str
    topic: str
    index_a: int
    claim_a: str
    quote_a: str
    index_b: int
    claim_b: str
    quote_b: str
    conservative_guidance: str


@dataclass(frozen=True)
class _NormEntry:
    """Normalized physical or procedural norm extracted with semantic topic and operating context."""

    dimension: str
    primary_unit: str
    unit_values: tuple[tuple[str, float, float], ...]
    comparator: str  # "range" | "exact" | "ge" | "le"
    display_claim: str
    topic_stems: frozenset[str]
    regime_tags: frozenset[str]
    explicit_rpm: float | None
    explicit_temp_bounds: tuple[float, float] | None
    thread_size: str | None
    quote: str


_CONFLICT_UNIT_STEMS: frozenset[str] = frozenset(
    {
        "мм",
        "см",
        "нм",
        "кгс",
        "кпа",
        "мпа",
        "бар",
        "атм",
        "град",
        "н",
        "м",
        "с",
        "c",
        "mm",
        "cm",
        "nm",
        "kpa",
        "mpa",
        "bar",
    }
)

_CONFLICT_NORM_STOP_STEMS: frozenset[str] = (
    _GENERIC_MODEL_STEMS
    | _CONFLICT_UNIT_STEMS
    | frozenset(
        {
            "должн",
            "предел",
            "составля",
            "наход",
            "поддержива",
            "производ",
            "выполн",
            "выполня",
            "провед",
            "провод",
            "осуществл",
            "осуществля",
            "указа",
            "раздел",
            "соответств",
            "последовательн",
            "предвар",
            "предварительн",
            "окончательн",
            "момент",
            "сил",
            "величин",
            "значен",
            "норм",
            "порядк",
            "следующ",
            "этап",
            "прием",
            "один",
            "два",
            "две",
            "три",
            "четыр",
            "пят",
            "мен",
            "бол",
            "ниж",
            "выш",
            "чем",
            "об",
            "мин",
            "оборот",
            "частот",
            "вращен",
            "номинальн",
            "минимальн",
            "максимальн",
            "холост",
            "ход",
            "прогрет",
            "горяч",
            "холодн",
            "температур",
            "допуска",
            "увеличен",
            "снижен",
            "бывш",
            "длительн",
            "работ",
            "провер",
            "проверк",
            "контрол",
            "замер",
            "измерен",
            "сборк",
            "установк",
            "установ",
            "применен",
            "примен",
            "вертикальн",
            "горизонтальн",
        }
    )
)

_CONFLICT_CONCEPT_CANON: dict[str, str] = {
    "маслян": "масл",
    "смазочн": "смазк",
    "охлажда": "охлажд",
    "клапанн": "клапан",
}

_GENERIC_TORQUE_STEMS: frozenset[str] = frozenset(
    {
        "затяж",
        "болт",
        "гайк",
        "шпильк",
        "винт",
        "креплен",
        "резьбов",
        "соединен",
        "момент",
        "доверн",
        "доворот",
        "угол",
        "при",
        "недопустим",
    }
)

_DISTINCT_FASTENER_PART_STEMS: frozenset[str] = frozenset(
    {
        "прокладк",
        "кронштейн",
        "кожух",
        "фланц",
        "шкив",
        "ролик",
        "маховик",
        "поддон",
        "натяжител",
        "компрессор",
        "генератор",
        "вентилятор",
        "стартер",
        "насос",
    }
)

_GENERIC_GEOM_ONLY_STEMS: frozenset[str] = frozenset(
    {
        "отверст",
        "расстоян",
        "центр",
        "глубин",
        "ширин",
        "высот",
        "длин",
        "диаметр",
        "радиус",
        "размер",
        "толщин",
        "биен",
        "торцев",
        "осе",
        "ос",
        "плоскост",
        "поверхност",
        "лини",
        "точк",
        "кра",
        "отклонен",
        "превыша",
        "допустим",
        "величин",
    }
)

_UNIT_DIMENSION_MAP: dict[str, tuple[str, str]] = {
    "кпа": ("pressure", "kpa"),
    "kpa": ("pressure", "kpa"),
    "мпа": ("pressure", "mpa"),
    "mpa": ("pressure", "mpa"),
    "бар": ("pressure", "bar"),
    "bar": ("pressure", "bar"),
    "атм": ("pressure", "atm"),
    "кгс/см²": ("pressure", "kgf_cm2"),
    "н·м": ("torque", "nm"),
    "nm": ("torque", "nm"),
    "кгс·м": ("torque", "kgfm"),
    "мм": ("length", "mm"),
    "mm": ("length", "mm"),
    "см": ("length", "cm"),
    "cm": ("length", "cm"),
    "°с": ("temp", "temp_c"),
    "°c": ("temp", "temp_c"),
    "°": ("angle", "deg"),
}

_UNIT_DISPLAY_MAP: dict[str, str] = {
    "kpa": "кПа",
    "mpa": "МПа",
    "bar": "бар",
    "atm": "атм",
    "kgf_cm2": "кгс/см²",
    "nm": "Н·м",
    "kgfm": "кгс·м",
    "mm": "мм",
    "cm": "см",
    "temp_c": "°С",
    "deg": "°",
    "stages": "приемов",
}

_DIMENSION_TOPIC_MAP: dict[str, str] = {
    "pressure": "Расхождение числовой нормы давления (кПа)",
    "torque": "Расхождение числовой нормы момента затяжки (Н·м)",
    "length": "Расхождение числовой нормы размера/зазора (мм)",
    "temp": "Расхождение числовой нормы температуры (°С)",
    "angle": "Расхождение числовой нормы угла (°)",
    "stages": "Расхождение числа приёмов затяжки",
}

_NUM_PAT = r"\d+(?:[.,]\d+)?"
_RANGE_VAL_PAT = rf"{_NUM_PAT}(?:\s*(?:±|[-–—…]|\.\.\.?)\s*[+]?{_NUM_PAT})?"
_UNIT_ALT_PAT = (
    r"н\s*[·*•⋅.]?\s*м|n\s*[·*•⋅.]?\s*m|"
    r"кгс\s*/\s*см\s*[2²]|кгс\s*[·*•⋅.]?\s*м|"
    r"°\s*[сc]|°|мм|mm|см|cm|бар|bar|атм|кпа|kpa|мпа|mpa"
)
_EXPLICIT_NORM_RE = re.compile(
    rf"(?:"
    rf"(?P<deg_val>{_NUM_PAT})\s*[°º]\s*±\s*(?P<deg_tol>{_NUM_PAT})\s*[°º]?"
    rf"|(?:(?P<ot_prefix>\bот\s+(?:(?:кр|мкр)\s+)?)(?P<ot_v1>{_NUM_PAT})\s+до\s+(?P<ot_v2>{_NUM_PAT})"
    rf"|(?P<val>{_RANGE_VAL_PAT}))"
    rf"\s*(?P<unit>{_UNIT_ALT_PAT})(?![а-яёa-z])"
    rf")",
    re.IGNORECASE,
)
_BROKEN_KGF_PAREN_RE = re.compile(
    rf"^\s*\(\s*(?:от\s+)?{_RANGE_VAL_PAT}(?:\s+до\s+{_NUM_PAT})?\s*кгс\s*/\s*см\s*\)",
    re.IGNORECASE,
)
_SPEC_DUAL_HEADER_RE = re.compile(
    r"^(?P<label>[^|\n]{3,140}?),\s*"
    r"(?P<u1>кпа|мпа|н\s*[·*•⋅.]?\s*м)\s*\(\s*(?P<u2>кгс\s*/\s*см\s*[2²]|кгс\s*[·*•⋅.]?\s*м)\s*\)\s*$",
    re.IGNORECASE,
)
_SPEC_UNIT_ONLY_LINE_RE = re.compile(
    r"^(?P<u1>кпа|мпа|н\s*[·*•⋅.]?\s*м)\s*\(\s*(?P<u2>кгс\s*/\s*см\s*[2²]|кгс\s*[·*•⋅.]?\s*м)\s*\)\s*$",
    re.IGNORECASE,
)
_SPEC_INLINE_DUAL_ROW_RE = re.compile(
    rf"^(?P<label>[^|\n]{{2,160}}?)\s+(?P<v1>{_RANGE_VAL_PAT})\s*\(\s*(?P<v2>{_RANGE_VAL_PAT})\s*\)\s*$"
)
_SPEC_BULLET_PREFIX_RE = re.compile(r"^[\-\–\—−•\uf02d\uf0b7]+\s*")
_TEST_WARMUP_TEMP_RE = re.compile(
    r"(?:для\s+(?:проверк|регулировк)\w*|прогре\w+\s+двигател\w*(?:\s*,\s*)?\s+до\s+температур)",
    re.IGNORECASE,
)
_SPEC_PAIR_VAL_LINE_RE = re.compile(
    rf"^\s*(?P<v1>{_RANGE_VAL_PAT})\s*\(\s*(?P<v2>{_RANGE_VAL_PAT})\s*\)\s*$"
)
_SPEC_INLINE_ROW_RE = re.compile(
    rf"^(?P<label>[^|\n]{{3,140}}),\s*(?P<unit>{_UNIT_ALT_PAT})\s+"
    rf"(?P<vals>(?:{_RANGE_VAL_PAT})(?:\s+{_RANGE_VAL_PAT})*)\s*$",
    re.IGNORECASE,
)
_TABLE_PAIR_CELL_RE = re.compile(
    rf"(?P<v1>{_RANGE_VAL_PAT})\s*\(\s*(?P<v2>{_RANGE_VAL_PAT})\s*\)"
)
_STAGES_WORD_MAP: dict[str, float] = {
    "один": 1.0,
    "одного": 1.0,
    "два": 2.0,
    "две": 2.0,
    "двух": 2.0,
    "три": 3.0,
    "трех": 3.0,
    "трёх": 3.0,
    "четыре": 4.0,
    "четырех": 4.0,
    "четырёх": 4.0,
    "пять": 5.0,
    "пяти": 5.0,
}
_STAGES_NORM_RE = re.compile(
    r"(?:"
    r"(?P<comp1>\bне\s+менее|\bне\s+более)(?:\s*,?\s*чем)?\s+(?:в|за)\s+"
    r"(?P<cnt1>один|два|две|три|четыре|пять|\d+)\s+при[её]м(?:а|ов)?\b|"
    r"(?P<comp2>\bне\s+менее|\bне\s+более)\s+"
    r"(?P<cnt2>одного|двух|трех|трёх|четырех|четырёх|пяти|\d+)\s+при[её]м(?:а|ов)?\b|"
    r"(?<!не\sменее,\sчем\s)(?<!не\sменее\sчем\s)(?<!не\sболее,\sчем\s)(?<!не\sболее\sчем\s)"
    r"\b(?:в|за)\s+(?P<cnt3>один|два|две|три|четыре|пять|\d+)\s+при[её]м(?:а|ов)?\b"
    r")",
    re.IGNORECASE,
)
_RPM_COND_RE = re.compile(r"\bпри\s+(?P<rpm>\d{3,4})\s*об\s*/\s*мин", re.IGNORECASE)
_TEMP_COND_RE = re.compile(
    rf"\bпри\s+температур\w*(?:\s+[а-яё]+){{0,3}}\s+(?:от\s+)?(?P<t1>{_NUM_PAT})"
    rf"(?:\s*(?:[-–—…]|до)\s*(?P<t2>{_NUM_PAT}))?\s*°\s*[сc]?",
    re.IGNORECASE,
)
_THREAD_SIZE_RE = re.compile(r"(?<![а-яёa-z0-9])[мm]\s*(?P<sz>\d{1,2})(?![\d.,а-яёa-z])", re.IGNORECASE)
_CONDITION_PREFIX_RE = re.compile(
    r"(?:\bпри\s+(?:температур\w*|давлен\w*|напряжен\w*|нагрузк\w*|скорост\w*|частот\w*)"
    r"(?:\s+[а-яё]+){0,3}\s*(?:ниже|выше|свыше|более|менее|до|от)?\s*)$",
    re.IGNORECASE,
)
_ENGINE_HEADER_MODEL_RE = re.compile(
    r"(?:ямз|yamz|ymz|змз|zmz)[\s\-–_./]*\d{3,6}[а-яёa-z0-9.]*",
    re.IGNORECASE,
)
_WEAR_OR_SERVICE_RE = re.compile(
    r"(?:после\s+длительн\w*\s+эксплуатац\w*|бывш\w*\s+в\s+эксплуатац\w*|"
    r"предельно\s+допустим\w*|при\s+износ\w*|кратковременн\w*|"
    r"допускается\s+(?:увеличен\w*|повышен\w*|снижен\w*|работа\s+двигател\w*\s+при))",
    re.IGNORECASE,
)
_IDLE_MIN_RE = re.compile(
    r"(?:холост\w*\s+ход\w*|минимальн\w*\s+(?:оборот\w*|частот\w*))",
    re.IGNORECASE,
)
_NOMINAL_REGIME_RE = re.compile(
    r"номинальн\w*\s+(?:оборот\w*|частот\w*|режим\w*|мощност\w*)",
    re.IGNORECASE,
)
_MAX_REGIME_RE = re.compile(
    r"максимальн\w*\s+(?:оборот\w*|частот\w*)",
    re.IGNORECASE,
)
_COLD_START_RE = re.compile(
    r"(?:в\s+начале\s+(?:холодн\w*\s+)?обкатк\w*|при\s+пуск\w*|на\s+холодн\w*\s+масл\w*)",
    re.IGNORECASE,
)
_RUN_IN_RE = re.compile(r"\bобкатк\w*\b", re.IGNORECASE)
_IN_SERVICE_RE = re.compile(r"\bпри\s+эксплуатац\w*\b", re.IGNORECASE)
_COLD_ENGINE_COND_RE = re.compile(r"\b(?:на\s+)?холодн\w*\s+двигател\w*", re.IGNORECASE)
_HOT_ENGINE_COND_RE = re.compile(r"\b(?:на\s+)?(?:горяч\w*|прогрет\w*)\s+двигател\w*", re.IGNORECASE)
_REPAIR_SIZE_RE = re.compile(r"\b(?:ремонтн\w*\s+(?:размер|групп)|увеличенн\w*\s+размер)", re.IGNORECASE)
_POST_ROTATION_CHECK_RE = re.compile(
    r"(?:после\s+проворачиван\w*|при\s+последующ\w*\s+прокрутк\w*|"
    r"из-?за\s+(?:возможн\w*\s+)?биен\w*\s+(?:поверхност\w*\s+)?сопрягаем\w*\s+детал\w*)",
    re.IGNORECASE,
)
_VARIANT_CONFIG_RE = re.compile(
    r"(?:на\s+ряде\s+комплектац\w*|новой\s+конструкц\w*|повышенн\w*\s+производительност\w*|"
    r"вариантн\w*\s+исполнен\w*|для\s+отдельн\w*\s+комплектац\w*)",
    re.IGNORECASE,
)
_TOOL_SIZE_PREFIX_RE = re.compile(
    r"(?:\bключ\w*\s+(?:на\s+)?|\bs(?:вн)?\s*=\s*|\bсверл\w*\s+(?:диаметр\w*\s+)?)$",
    re.IGNORECASE,
)
_GE_COMP_RE = re.compile(r"(?:\bне\s+менее|\bне\s+ниже|\bболее|\bсвыше)\s*,?\s*(?:чем\s+)?$", re.IGNORECASE)
_LE_COMP_RE = re.compile(r"(?:\bне\s+более|\bне\s+выше|\bдо|\bменее)\s*,?\s*(?:чем\s+)?$", re.IGNORECASE)


def _norm_conflict_val(raw_v: str) -> str:
    s = re.sub(r"\s+", "", raw_v.replace(",", ".").replace("–", "-").replace("—", "-").replace("…", "-"))
    return re.sub(r"\d+(?:\.\d+)?", lambda m: f"{float(m.group(0)):g}", s)


def _parse_conflict_bounds(norm_s: str) -> tuple[float, float] | None:
    if "±" in norm_s:
        parts = norm_s.split("±", 1)
        try:
            center, tol = float(parts[0]), float(parts[1])
            return (center - tol, center + tol)
        except ValueError:
            return None
    if "-" in norm_s:
        parts = norm_s.split("-", 1)
        try:
            lo, hi = float(parts[0]), float(parts[1])
            return (min(lo, hi), max(lo, hi))
        except ValueError:
            return None
    try:
        val = float(norm_s)
        return (val, val)
    except ValueError:
        return None


def _conflict_vals_compatible(x: str, y: str) -> bool:
    if x == y:
        return True
    bx, by = _parse_conflict_bounds(x), _parse_conflict_bounds(y)
    if bx is None or by is None:
        return False
    if bx[0] == bx[1] and by[0] <= bx[0] <= by[1]:
        return True
    if by[0] == by[1] and bx[0] <= by[0] <= bx[1]:
        return True
    return False


def _canonicalize_unit_token(raw_u: str) -> tuple[str, str] | None:
    compact = re.sub(r"\s+", "", raw_u.lower().replace("ё", "е"))
    compact = compact.replace("кгс/см2", "кгс/см²")
    compact = re.sub(r"^(н)[*•⋅.]?(м)$", r"\1·\2", compact)
    compact = re.sub(r"^(n)[*•⋅.]?(m)$", "nm", compact)
    compact = re.sub(r"^(кгс)[*•⋅.]?(м)$", r"\1·\2", compact)
    return _UNIT_DIMENSION_MAP.get(compact)


def _canonical_topic_stems(text: str) -> frozenset[str]:
    out: set[str] = set()
    for st in tokenize_and_stem(text):
        mapped = _CONFLICT_CONCEPT_CANON.get(st, st)
        if (
            mapped not in _CONFLICT_NORM_STOP_STEMS
            and any(ch.isalpha() for ch in mapped)
            and len(mapped) >= 2
        ):
            out.add(mapped)
    return frozenset(out)


def _extract_regime_context(
    clause_text: str,
    *,
    section_text: str = "",
    dimension: str = "",
) -> tuple[frozenset[str], float | None, tuple[float, float] | None, str | None]:
    tags: set[str] = set()
    low = normalize_for_matching(clause_text)
    sec_low = normalize_for_matching(section_text)

    if _WEAR_OR_SERVICE_RE.search(low):
        tags.add("wear_or_service")
    if _COLD_START_RE.search(low):
        tags.add("cold_start")
    if _RUN_IN_RE.search(low) or (dimension == "temp" and _RUN_IN_RE.search(sec_low)):
        tags.add("run_in")
    if _IN_SERVICE_RE.search(low) or (dimension == "temp" and _IN_SERVICE_RE.search(sec_low)):
        tags.add("in_service")

    has_idle = bool(_IDLE_MIN_RE.search(low))
    has_nom = bool(_NOMINAL_REGIME_RE.search(low))
    has_max = bool(_MAX_REGIME_RE.search(low))
    rpm_val: float | None = None
    rpm_m = _RPM_COND_RE.search(low)
    if rpm_m:
        try:
            rpm_val = float(rpm_m.group("rpm"))
        except ValueError:
            rpm_val = None
    if has_idle and not has_nom:
        tags.add("idle_min")
    elif has_nom and not has_idle:
        tags.add("nominal")
    elif has_max and not has_idle and not has_nom:
        tags.add("max_idle")
    elif rpm_val is not None:
        tags.add("idle_min" if rpm_val < 1000.0 else "high_rpm")

    has_cold = bool(_COLD_ENGINE_COND_RE.search(low))
    has_hot = bool(_HOT_ENGINE_COND_RE.search(low))
    if has_cold and not has_hot:
        tags.add("cold_engine")
    elif has_hot and not has_cold:
        tags.add("hot_engine")

    has_intake = bool(re.search(r"\bвпускн\w*", low))
    has_exhaust = bool(re.search(r"\bвыпускн\w*", low))
    if has_intake and not has_exhaust:
        tags.add("intake_only")
    elif has_exhaust and not has_intake:
        tags.add("exhaust_only")

    if dimension == "length":
        has_axial = bool(re.search(r"\bосев\w*", low))
        has_lateral = bool(re.search(r"\bбоков\w*", low))
        has_radial = bool(re.search(r"\bрадиальн\w*", low))
        has_thermal = bool(re.search(r"\bтеплов\w*", low))
        for flag, tag in (
            (has_axial, "clr_axial"),
            (has_lateral, "clr_lateral"),
            (has_radial, "clr_radial"),
            (has_thermal, "clr_thermal"),
        ):
            if flag:
                tags.add(tag)

    if dimension in {"torque", "stages"}:
        if re.search(r"\bстяжн\w*", low):
            tags.add("tie_bolt")
        has_vert = bool(re.search(r"\bвертикальн\w*", low))
        has_horiz = bool(re.search(r"\bгоризонтальн\w*", low))
        if has_vert and not has_horiz:
            tags.add("vertical_only")
        elif has_horiz and not has_vert:
            # Horizontal main bearing cap bolts are the same physical fastener as tie bolts (стяжные болты).
            if re.search(r"\bкорен\w*", low) and re.search(r"\bподшипник\w*", low):
                tags.add("tie_bolt")
            else:
                tags.add("horizontal_only")
        if dimension == "torque":
            has_prelim = bool(re.search(r"\bпредварительн\w*|\b1\s*[-–]?\s*й\s+при[её]м", low))
            has_final = bool(re.search(r"\bокончательн\w*|\b[23]\s*[-–]?\s*й\s+при[её]м", low))
            if has_prelim and not has_final:
                tags.add("stage_prelim")
            elif has_final and not has_prelim:
                tags.add("stage_final")

    if dimension == "temp" and _TEST_WARMUP_TEMP_RE.search(low):
        tags.add("test_warmup_precondition")

    if _REPAIR_SIZE_RE.search(low):
        tags.add("repair_size")
    if _POST_ROTATION_CHECK_RE.search(low):
        tags.add("post_rotation_check")
    if _VARIANT_CONFIG_RE.search(low) or _VARIANT_CONFIG_RE.search(sec_low):
        tags.add("variant_config")

    if dimension == "length":
        has_long_branch = bool(re.search(r"\bдлинн\w*\s+ветв\w*", low))
        has_short_branch = bool(re.search(r"\bкоротк\w*\s+ветв\w*", low))
        if has_long_branch and not has_short_branch:
            tags.add("branch_long")
        elif has_short_branch and not has_long_branch:
            tags.add("branch_short")
        has_bal_static = bool(re.search(r"\bстатическ\w*", low) or re.search(r"\bстатическ\w*", sec_low))
        has_bal_dynamic = bool(
            re.search(r"\bдинамическ\w*|\bв\s+сборе\b", low)
            or re.search(r"\bдинамическ\w*|\bв\s+сборе\b", sec_low)
        )
        if has_bal_static and not has_bal_dynamic:
            tags.add("bal_static")
        elif has_bal_dynamic and not has_bal_static:
            tags.add("bal_dynamic")

    temp_bounds: tuple[float, float] | None = None
    if dimension != "temp":
        tm = _TEMP_COND_RE.search(low)
        if tm:
            try:
                t1 = float(tm.group("t1").replace(",", "."))
                t2 = float(tm.group("t2").replace(",", ".")) if tm.group("t2") else t1
                temp_bounds = (min(t1, t2), max(t1, t2))
            except ValueError:
                temp_bounds = None

    thread_size: str | None = None
    if dimension == "torque":
        th_m = _THREAD_SIZE_RE.search(low)
        if th_m:
            thread_size = f"m{th_m.group('sz')}"

    return frozenset(tags), rpm_val, temp_bounds, thread_size


def _regimes_compatible(ea: _NormEntry, eb: _NormEntry) -> bool:
    ta, tb = ea.regime_tags, eb.regime_tags
    if ("wear_or_service" in ta) != ("wear_or_service" in tb):
        return False
    if ("cold_start" in ta) != ("cold_start" in tb):
        return False
    if ("repair_size" in ta) != ("repair_size" in tb):
        return False
    if ("post_rotation_check" in ta) != ("post_rotation_check" in tb):
        return False
    if ("variant_config" in ta) != ("variant_config" in tb):
        return False
    if ("branch_long" in ta and "branch_short" in tb) or ("branch_short" in ta and "branch_long" in tb):
        return False
    if ("bal_static" in ta and "bal_dynamic" in tb) or ("bal_dynamic" in ta and "bal_static" in tb):
        return False
    if ("run_in" in ta and "in_service" in tb) or ("in_service" in ta and "run_in" in tb):
        return False
    if ("cold_engine" in ta and "hot_engine" in tb) or ("hot_engine" in ta and "cold_engine" in tb):
        return False
    if ("intake_only" in ta and "exhaust_only" in tb) or ("exhaust_only" in ta and "intake_only" in tb):
        return False
    if ("vertical_only" in ta and "horizontal_only" in tb) or ("horizontal_only" in ta and "vertical_only" in tb):
        return False
    if ("tie_bolt" in ta) != ("tie_bolt" in tb):
        return False
    if ("test_warmup_precondition" in ta) != ("test_warmup_precondition" in tb):
        return False
    if ("stage_prelim" in ta and "stage_final" in tb) or ("stage_final" in ta and "stage_prelim" in tb):
        return False

    speed_a = ta & {"idle_min", "nominal", "high_rpm", "max_idle"}
    speed_b = tb & {"idle_min", "nominal", "high_rpm", "max_idle"}
    if "idle_min" in speed_a and (speed_b & {"nominal", "high_rpm", "max_idle"}):
        return False
    if "idle_min" in speed_b and (speed_a & {"nominal", "high_rpm", "max_idle"}):
        return False
    if "max_idle" in speed_a and (speed_b & {"nominal", "idle_min"}):
        return False
    if "max_idle" in speed_b and (speed_a & {"nominal", "idle_min"}):
        return False
    if ea.explicit_rpm is not None and eb.explicit_rpm is not None and abs(ea.explicit_rpm - eb.explicit_rpm) > 100.0:
        return False

    clr_a = ta & {"clr_axial", "clr_lateral", "clr_radial", "clr_thermal"}
    clr_b = tb & {"clr_axial", "clr_lateral", "clr_radial", "clr_thermal"}
    if clr_a and clr_b and not (clr_a & clr_b):
        return False

    if ea.thread_size and eb.thread_size and ea.thread_size != eb.thread_size:
        return False

    if ea.explicit_temp_bounds and eb.explicit_temp_bounds:
        a0, a1 = ea.explicit_temp_bounds
        b0, b1 = eb.explicit_temp_bounds
        if max(a0, b0) > min(a1, b1) + 5.0:
            return False

    return True


def _si_band_for_scalar(val: float, unit_key: str) -> tuple[float, float]:
    """Return physical SI conversion band [min_si, max_si] accounting for g=9.80665 vs OEM g=10 rounding."""
    if unit_key == "kpa":
        return (val, val)
    if unit_key == "mpa":
        return (val * 1000.0, val * 1000.0)
    if unit_key == "bar":
        return (val * 100.0, val * 100.0)
    if unit_key == "atm":
        return (val * 100.0, val * 101.325)
    if unit_key == "kgf_cm2":
        return (val * 98.0665, val * 100.0)
    if unit_key == "nm":
        return (val, val)
    if unit_key == "kgfm":
        return (val * 9.80665, val * 10.0)
    if unit_key == "mm":
        return (val, val)
    if unit_key == "cm":
        return (val * 10.0, val * 10.0)
    return (val, val)


def _scalar_matches_unit_conversion(
    val_a: float,
    unit_a: str,
    val_b: float,
    unit_b: str,
) -> bool:
    """Return True if scalar val_a (unit_a) and val_b (unit_b) agree within exact or g-conversion rounding."""
    if unit_a == unit_b:
        return abs(val_a - val_b) <= 1e-6
    a_lo, a_hi = _si_band_for_scalar(val_a, unit_a)
    b_lo, b_hi = _si_band_for_scalar(val_b, unit_b)
    has_kgf = unit_a in {"kgf_cm2", "kgfm", "atm"} or unit_b in {"kgf_cm2", "kgfm", "atm"}
    if not has_kgf:
        return abs(a_lo - b_lo) <= 1e-6 and abs(a_hi - b_hi) <= 1e-6
    # Allow integer/1-decimal rounding on kgf <-> SI conversions (e.g. 43*9.80665=421.7 -> 421, 9*9.80665=88.3 -> 89).
    ref_scale = max(abs(a_hi), abs(b_hi), 1.0)
    if unit_a in {"nm", "kgfm"} or unit_b in {"nm", "kgfm"}:
        slack = max(1.05, 0.005 * ref_scale)
    elif unit_a in {"kpa", "mpa", "bar", "atm", "kgf_cm2"}:
        slack = max(5.5, 0.005 * ref_scale)
    else:
        slack = 1e-6
    return max(a_lo, b_lo) <= min(a_hi, b_hi) + slack


def _bounds_compatible_across_units(
    a_lo: float,
    a_hi: float,
    unit_a: str,
    b_lo: float,
    b_hi: float,
    unit_b: str,
) -> bool:
    if _scalar_matches_unit_conversion(a_lo, unit_a, b_lo, unit_b) and _scalar_matches_unit_conversion(
        a_hi, unit_a, b_hi, unit_b
    ):
        return True
    # Point inside a range (e.g. 0.25 mm vs 0.25-0.30 mm).
    a_is_pt = abs(a_lo - a_hi) <= 1e-6
    b_is_pt = abs(b_lo - b_hi) <= 1e-6
    if a_is_pt and not b_is_pt:
        pa_lo, pa_hi = _si_band_for_scalar(a_lo, unit_a)
        rb_lo, _ = _si_band_for_scalar(b_lo, unit_b)
        _, rb_hi = _si_band_for_scalar(b_hi, unit_b)
        return rb_lo - 1e-6 <= pa_hi and pa_lo <= rb_hi + 1e-6
    if b_is_pt and not a_is_pt:
        pb_lo, pb_hi = _si_band_for_scalar(b_lo, unit_b)
        ra_lo, _ = _si_band_for_scalar(a_lo, unit_a)
        _, ra_hi = _si_band_for_scalar(a_hi, unit_a)
        return ra_lo - 1e-6 <= pb_hi and pb_lo <= ra_hi + 1e-6
    return False


def _norm_entries_compatible(ea: _NormEntry, eb: _NormEntry) -> bool:
    """Return True if two same-dimension norms agree identically or via valid unit-conversion rounding."""
    if ea.dimension != eb.dimension:
        return True

    if ea.dimension == "stages":
        a_lo, a_hi = ea.unit_values[0][1], ea.unit_values[0][2]
        b_lo, b_hi = eb.unit_values[0][1], eb.unit_values[0][2]
        ia = (a_lo, math.inf) if ea.comparator == "ge" else ((0.0, a_hi) if ea.comparator == "le" else (a_lo, a_hi))
        ib = (b_lo, math.inf) if eb.comparator == "ge" else ((0.0, b_hi) if eb.comparator == "le" else (b_lo, b_hi))
        return max(ia[0], ib[0]) <= min(ia[1], ib[1]) + 1e-6

    # Handle one-sided threshold comparators (ge/le) against ranges or opposite bounds.
    if ea.comparator in {"ge", "le"} or eb.comparator in {"ge", "le"}:
        if ea.comparator != eb.comparator:
            ua0, a0, a1 = ea.unit_values[0]
            ub0, b0, b1 = eb.unit_values[0]
            a_si_lo, _ = _si_band_for_scalar(a0, ua0)
            _, a_si_hi = _si_band_for_scalar(a1, ua0)
            b_si_lo, _ = _si_band_for_scalar(b0, ub0)
            _, b_si_hi = _si_band_for_scalar(b1, ub0)
            if ea.comparator == "ge" and eb.comparator in {"range", "exact"}:
                return a_si_lo <= b_si_hi + 1e-6
            if eb.comparator == "ge" and ea.comparator in {"range", "exact"}:
                return b_si_lo <= a_si_hi + 1e-6
            if ea.comparator == "le" and eb.comparator in {"range", "exact"}:
                return b_si_lo <= a_si_hi + 1e-6
            if eb.comparator == "le" and ea.comparator in {"range", "exact"}:
                return a_si_lo <= b_si_hi + 1e-6
            if ea.comparator == "ge" and eb.comparator == "le":
                return a_si_lo <= b_si_hi + 1e-6
            if eb.comparator == "ge" and ea.comparator == "le":
                return b_si_lo <= a_si_hi + 1e-6

    map_a = {u: (lo, hi) for u, lo, hi in ea.unit_values}
    map_b = {u: (lo, hi) for u, lo, hi in eb.unit_values}
    shared_units = map_a.keys() & map_b.keys()

    # 0. Identical values across all shared units never conflict (even if OEM table has an internal rounding quirk).
    if shared_units and all(
        _bounds_compatible_across_units(map_a[u][0], map_a[u][1], u, map_b[u][0], map_b[u][1], u)
        for u in shared_units
    ):
        return True

    # 1. If any shared unit matches identically (or point-in-range), verify companion units are conversion-consistent.
    for u_same in shared_units:
        a_lo, a_hi = map_a[u_same]
        b_lo, b_hi = map_b[u_same]
        if _bounds_compatible_across_units(a_lo, a_hi, u_same, b_lo, b_hi, u_same):
            other_units = shared_units - {u_same}
            if not other_units:
                return True
            if all(
                _bounds_compatible_across_units(a_lo, a_hi, u_same, map_a[uo][0], map_a[uo][1], uo)
                and _bounds_compatible_across_units(b_lo, b_hi, u_same, map_b[uo][0], map_b[uo][1], uo)
                for uo in other_units
            ):
                return True

    # 2. Cross-unit equivalence (e.g. 400-700 kPa vs 0.4-0.7 MPa, 4-7 kgf/cm² vs 400-700 kPa,
    #    or 430-470 N·m (43-47 kgf·m) vs 421-461 N·m (42-46 kgf·m)) when both entries are internally consistent.
    def _entry_internally_consistent(ent: _NormEntry) -> bool:
        vals = ent.unit_values
        for idx1 in range(len(vals)):
            u1, lo1, hi1 = vals[idx1]
            for idx2 in range(idx1 + 1, len(vals)):
                u2, lo2, hi2 = vals[idx2]
                if u1 != u2 and not _bounds_compatible_across_units(lo1, hi1, u1, lo2, hi2, u2):
                    return False
        return True

    for ua, a_lo, a_hi in ea.unit_values:
        for ub, b_lo, b_hi in eb.unit_values:
            if ua == ub:
                continue
            if _bounds_compatible_across_units(a_lo, a_hi, ua, b_lo, b_hi, ub):
                if _entry_internally_consistent(ea) and _entry_internally_consistent(eb):
                    return True

    return False


def _format_scalar_ru(val: float) -> str:
    txt = f"{val:g}"
    return txt.replace(".", ",")


def _format_bounds_ru(lo: float, hi: float) -> str:
    if abs(lo - hi) <= 1e-6:
        return _format_scalar_ru(lo)
    return f"{_format_scalar_ru(lo)}–{_format_scalar_ru(hi)}"


def _ensure_verbatim_quote(candidate: str, raw_text: str) -> str:
    """Return a clean verbatim substring of raw_text preserving all matching tokens."""
    cand_clean = re.sub(r"\s+", " ", candidate).strip()
    if len(cand_clean) > 360:
        cand_clean = cand_clean[:360].rsplit(" ", 1)[0].strip()
    raw_norm = normalize_for_matching(raw_text)
    if cand_clean and normalize_for_matching(cand_clean) in raw_norm:
        return cand_clean
    # Fall back to best matching contiguous line/sentence in raw_text.
    cand_stems = set(tokenize_and_stem(cand_clean))
    best_seg = ""
    best_score = -1
    for seg in re.split(r"\n+", raw_text):
        s = seg.strip()
        if not s:
            continue
        sc = len(cand_stems & set(tokenize_and_stem(s)))
        if sc > best_score:
            best_score = sc
            best_seg = s
    return best_seg[:360].strip() if best_seg else raw_text.strip()[:360]


def _extract_spec_table_entries(
    text: str,
    raw_text: str,
    *,
    engine_model: str | None = None,
) -> tuple[list[_NormEntry], set[int]]:
    """Extract norms from non-pipe OEM specification tables with header-inherited units."""
    entries: list[_NormEntry] = []
    consumed_lines: set[int] = set()
    lines = text.splitlines()
    n_lines = len(lines)

    # Pre-scan header lines in raw_text for multi-column engine model headers.
    header_models: list[str] = []
    for raw_ln in raw_text.splitlines()[:8]:
        found = _ENGINE_HEADER_MODEL_RE.findall(raw_ln)
        if len(found) >= 2:
            header_models = found
            break

    idx = 0
    while idx < n_lines:
        ln = lines[idx].strip()
        if not ln or ln.startswith("|"):
            idx += 1
            continue

        # Pattern 1: Dual-unit spec block (same-line or label ending with ',' + next line 'u1 (u2)').
        label_text = ""
        u1_raw = ""
        u2_raw = ""
        header_start = idx
        header_end = idx

        m_same = _SPEC_DUAL_HEADER_RE.match(ln)
        if m_same:
            label_text = m_same.group("label").strip()
            u1_raw = m_same.group("u1").strip()
            u2_raw = m_same.group("u2").strip()
        elif ln.endswith(",") and idx + 1 < n_lines:
            m_next = _SPEC_UNIT_ONLY_LINE_RE.match(lines[idx + 1].strip())
            if m_next:
                label_text = ln.rstrip(",").strip()
                u1_raw = m_next.group("u1").strip()
                u2_raw = m_next.group("u2").strip()
                header_end = idx + 1

        if label_text and u1_raw and u2_raw:
            u1_info = _canonicalize_unit_token(u1_raw)
            u2_info = _canonicalize_unit_token(u2_raw)
            if u1_info and u2_info and u1_info[0] == u2_info[0]:
                dim, u1_key = u1_info
                _, u2_key = u2_info
                scan = header_end + 1
                sub_labels: list[str] = []
                while scan < n_lines:
                    cur = lines[scan].strip()
                    if not cur or cur.startswith("|") or _SPEC_PAIR_VAL_LINE_RE.match(cur):
                        break
                    if _SPEC_DUAL_HEADER_RE.match(cur) or _SPEC_UNIT_ONLY_LINE_RE.match(cur):
                        break
                    if not any(ch.isalpha() for ch in cur):
                        break
                    starts_new = (
                        not sub_labels
                        or cur[0].isupper()
                        or bool(re.match(r"^(?:при|на|для|после|перед|без|в|[-–—•])\b", cur, re.IGNORECASE))
                    )
                    if starts_new:
                        sub_labels.append(cur)
                    else:
                        sub_labels[-1] = f"{sub_labels[-1]} {cur}"
                    scan += 1

                pairs: list[tuple[int, str, tuple[float, float], str, tuple[float, float]]] = []
                while scan < n_lines:
                    cur = lines[scan].strip()
                    pm = _SPEC_PAIR_VAL_LINE_RE.match(cur)
                    if not pm:
                        break
                    rv1, rv2 = pm.group("v1").strip(), pm.group("v2").strip()
                    b1 = _parse_conflict_bounds(_norm_conflict_val(rv1))
                    b2 = _parse_conflict_bounds(_norm_conflict_val(rv2))
                    if b1 is None or b2 is None:
                        break
                    pairs.append((scan, rv1, b1, rv2, b2))
                    scan += 1

                if pairs:
                    n_sub = max(1, len(sub_labels))
                    if len(pairs) % n_sub == 0:
                        cols = len(pairs) // n_sub
                        consumed_lines.update(range(header_start, scan))
                        for sub_idx in range(n_sub):
                            col_slice = [pairs[sub_idx + c * n_sub] for c in range(cols)]
                            chosen = None
                            if cols == 1 or all(
                                item[2] == col_slice[0][2] and item[4] == col_slice[0][4] for item in col_slice[1:]
                            ):
                                chosen = col_slice[0]
                            elif engine_model and len(header_models) == cols:
                                eng_norm = re.sub(r"[\s\-–_./]+", "", engine_model.lower().replace("ё", "е"))
                                matched_cols = [
                                    ci
                                    for ci, hm in enumerate(header_models)
                                    if eng_norm in re.sub(r"[\s\-–_./]+", "", hm.lower().replace("ё", "е"))
                                ]
                                if len(matched_cols) == 1:
                                    chosen = col_slice[matched_cols[0]]
                            if chosen is None:
                                continue
                            val_line_idx, rv1, b1, rv2, b2 = chosen
                            sub_txt = sub_labels[sub_idx] if sub_idx < len(sub_labels) else ""
                            ctx_text = f"{label_text} {sub_txt}".strip()
                            sub_low = normalize_for_matching(sub_txt)
                            if "не менее" in sub_low or "не ниже" in sub_low:
                                comp = "ge"
                            elif "не более" in sub_low or "не выше" in sub_low:
                                comp = "le"
                            else:
                                comp = "range" if b1[0] < b1[1] else "exact"
                            # Quote spans verbatim from label header through first column's matching value line.
                            quote_end = pairs[sub_idx][0] + 1
                            raw_quote = "\n".join(lines[header_start:quote_end])
                            quote = _ensure_verbatim_quote(raw_quote, raw_text)
                            t_stems = _canonical_topic_stems(ctx_text)
                            r_tags, rpm_v, t_bnds, th_sz = _extract_regime_context(ctx_text, dimension=dim)
                            u1_disp = _UNIT_DISPLAY_MAP[u1_key]
                            u2_disp = _UNIT_DISPLAY_MAP[u2_key]
                            disp = f"{rv1} {u1_disp} ({rv2} {u2_disp})"
                            entries.append(
                                _NormEntry(
                                    dimension=dim,
                                    primary_unit=u1_key,
                                    unit_values=((u1_key, b1[0], b1[1]), (u2_key, b2[0], b2[1])),
                                    comparator=comp,
                                    display_claim=disp,
                                    topic_stems=t_stems,
                                    regime_tags=r_tags,
                                    explicit_rpm=rpm_v,
                                    explicit_temp_bounds=t_bnds,
                                    thread_size=th_sz,
                                    quote=quote,
                                )
                            )
                    idx = scan
                    continue

        # Pattern 1b: Block-level dual-unit torque/spec table starting with standalone unit header line
        # (e.g., "Момент затяжки\nН·м (кгс·м)\nБолты крышек коренных:\n- вертикальные 430-470 (43-47)").
        m_unit_only = _SPEC_UNIT_ONLY_LINE_RE.match(ln)
        if m_unit_only:
            u1_info = _canonicalize_unit_token(m_unit_only.group("u1").strip())
            u2_info = _canonicalize_unit_token(m_unit_only.group("u2").strip())
            if u1_info and u2_info and u1_info[0] == u2_info[0]:
                dim, u1_key = u1_info
                _, u2_key = u2_info
                scan = idx + 1
                pending_parts: list[str] = []
                pending_start = scan
                active_parent = ""
                parent_start = scan
                block_entries: list[_NormEntry] = []
                while scan < n_lines:
                    cur = lines[scan].strip()
                    if not cur or cur.startswith("|"):
                        break
                    if _SPEC_DUAL_HEADER_RE.match(cur) or _SPEC_UNIT_ONLY_LINE_RE.match(cur):
                        break
                    is_bullet = bool(_SPEC_BULLET_PREFIX_RE.match(cur))
                    cur_clean = _SPEC_BULLET_PREFIX_RE.sub("", cur).strip() if is_bullet else cur
                    m_row = _SPEC_INLINE_DUAL_ROW_RE.match(cur_clean)
                    if m_row:
                        rv1, rv2 = m_row.group("v1").strip(), m_row.group("v2").strip()
                        b1 = _parse_conflict_bounds(_norm_conflict_val(rv1))
                        b2 = _parse_conflict_bounds(_norm_conflict_val(rv2))
                        # Guard against PDF-mangled pairs where outer/inner units disagree (e.g. "430-470 (3-47)").
                        pair_plausible = False
                        if b1 is not None and b2 is not None:
                            s1_lo, s1_hi = _si_band_for_scalar(b1[0], u1_key)[0], _si_band_for_scalar(b1[1], u1_key)[1]
                            s2_lo, s2_hi = _si_band_for_scalar(b2[0], u2_key)[0], _si_band_for_scalar(b2[1], u2_key)[1]
                            both_range_or_pt = (abs(b1[0] - b1[1]) <= 1e-6) == (abs(b2[0] - b2[1]) <= 1e-6)
                            if (
                                both_range_or_pt
                                and s1_lo > 0
                                and s2_lo > 0
                                and 0.70 <= (s1_lo / s2_lo) <= 1.35
                                and 0.70 <= (s1_hi / s2_hi) <= 1.35
                            ):
                                pair_plausible = True
                        row_lbl = m_row.group("label").strip()
                        if is_bullet and active_parent:
                            if pending_parts:
                                row_lbl = " ".join([*pending_parts, row_lbl]).strip()
                            full_lbl = f"{active_parent} {row_lbl}".strip()
                            q_start = parent_start
                        else:
                            active_parent = ""
                            if pending_parts:
                                full_lbl = " ".join([*pending_parts, row_lbl]).strip()
                                q_start = pending_start
                            else:
                                full_lbl = row_lbl
                                q_start = scan
                        pending_parts = []
                        pending_start = scan + 1
                        if pair_plausible and b1 is not None and b2 is not None and any(c.isalpha() for c in full_lbl):
                            t_stems = _canonical_topic_stems(full_lbl)
                            r_tags, rpm_v, t_bnds, th_sz = _extract_regime_context(full_lbl, dimension=dim)
                            if "tie_bolt" in r_tags and "стяжн" not in t_stems:
                                t_stems = t_stems | frozenset({"стяжн"})
                            u1_disp = _UNIT_DISPLAY_MAP[u1_key]
                            u2_disp = _UNIT_DISPLAY_MAP[u2_key]
                            raw_quote = "\n".join(lines[q_start : scan + 1])
                            quote = _ensure_verbatim_quote(raw_quote, raw_text)
                            block_entries.append(
                                _NormEntry(
                                    dimension=dim,
                                    primary_unit=u1_key,
                                    unit_values=((u1_key, b1[0], b1[1]), (u2_key, b2[0], b2[1])),
                                    comparator="range" if b1[0] < b1[1] else "exact",
                                    display_claim=f"{rv1} {u1_disp} ({rv2} {u2_disp})",
                                    topic_stems=t_stems,
                                    regime_tags=r_tags,
                                    explicit_rpm=rpm_v,
                                    explicit_temp_bounds=t_bnds,
                                    thread_size=th_sz,
                                    quote=quote,
                                )
                            )
                    else:
                        if not pending_parts:
                            pending_start = scan
                        if cur_clean.endswith(":"):
                            parent_txt = " ".join([*pending_parts, cur_clean.rstrip(":")]).strip()
                            active_parent = parent_txt
                            parent_start = pending_start
                            pending_parts = []
                        else:
                            if not is_bullet:
                                # Non-bullet continuation line before a parent colon or inline row.
                                pending_parts.append(cur_clean)
                            else:
                                pending_parts.append(cur_clean)
                    scan += 1
                if block_entries:
                    entries.extend(block_entries)
                    consumed_lines.update(range(idx, scan))
                    idx = scan
                    continue

        # Pattern 2: Single-unit inline spec row (optionally wrapped across 2 lines).
        row_start = idx
        row_candidate = ln
        m_inline = _SPEC_INLINE_ROW_RE.match(row_candidate)
        if not m_inline and idx + 1 < n_lines:
            nxt_ln = lines[idx + 1].strip()
            if nxt_ln and not nxt_ln.startswith("|") and not _SPEC_PAIR_VAL_LINE_RE.match(nxt_ln):
                combined = f"{ln} {nxt_ln}"
                m_two = _SPEC_INLINE_ROW_RE.match(combined)
                if m_two:
                    m_inline = m_two
                    row_candidate = combined
                    idx += 1
        if m_inline:
            u_info = _canonicalize_unit_token(m_inline.group("unit"))
            if u_info is not None:
                dim, u_key = u_info
                val_tokens = re.findall(_RANGE_VAL_PAT, m_inline.group("vals"))
                parsed_vals = [(_norm_conflict_val(vt), vt) for vt in val_tokens]
                bounds_list = [(_parse_conflict_bounds(nv), vt) for nv, vt in parsed_vals]
                valid_b = [(b, vt) for b, vt in bounds_list if b is not None]
                if valid_b and all(b == valid_b[0][0] for b, _ in valid_b[1:]):
                    b0, rv0 = valid_b[0]
                    lbl = m_inline.group("label").strip()
                    comp = "range" if b0[0] < b0[1] else "exact"
                    raw_quote = "\n".join(lines[row_start : idx + 1])
                    quote = _ensure_verbatim_quote(raw_quote, raw_text)
                    t_stems = _canonical_topic_stems(lbl)
                    r_tags, rpm_v, t_bnds, th_sz = _extract_regime_context(lbl, dimension=dim)
                    entries.append(
                        _NormEntry(
                            dimension=dim,
                            primary_unit=u_key,
                            unit_values=((u_key, b0[0], b0[1]),),
                            comparator=comp,
                            display_claim=f"{rv0} {_UNIT_DISPLAY_MAP[u_key]}",
                            topic_stems=t_stems,
                            regime_tags=r_tags,
                            explicit_rpm=rpm_v,
                            explicit_temp_bounds=t_bnds,
                            thread_size=th_sz,
                            quote=quote,
                        )
                    )
                    consumed_lines.update(range(row_start, idx + 1))

        idx += 1

    return entries, consumed_lines


def _split_prose_subclauses(sentence: str) -> list[tuple[str, str]]:
    """Split a multi-clause sentence into (local_clause, inherited_prefix) pairs without losing subject context."""
    # Split on contrastive fastener/regime/belt coordinators while preserving the leading subject prefix.
    split_re = re.compile(
        r"(?:,\s*а\s+(?=[а-яё])|"
        r",\s*(?=стяжн\w*\s+болт\w*\b)|"
        r"\s+и\s+(?=не\s+(?:менее|более|ниже|выше)\b|(?:на|при)\s+(?:минимальн|номинальн|холост)\w*\b)|"
        r",\s*(?=для\s+(?:впускн|выпускн)\w*\b|(?:впускн|выпускн)\w*\s+клапан\w*\b|рем(?:ень|ни|ня)\s+))",
        re.IGNORECASE,
    )
    parts = [p.strip() for p in split_re.split(sentence) if p.strip()]
    if len(parts) <= 1:
        return [(sentence, "")]

    # Leading subject prefix before the first numeric value or colon in part 0.
    colon_pos = parts[0].find(":")
    first_num = re.search(r"\d", parts[0])
    if colon_pos != -1 and re.match(r"^рем(?:ень|ни|ня)\s+", parts[1], re.IGNORECASE):
        base_prefix = parts[0][:colon_pos].strip(" ,;:-")
        part0_clean = parts[0][colon_pos + 1 :].strip()
        return [(part0_clean, base_prefix)] + [(p, base_prefix) for p in parts[1:]]

    base_prefix = parts[0][: first_num.start()].strip(" ,;:-") if first_num else parts[0]
    results: list[tuple[str, str]] = []
    for p_idx, part in enumerate(parts):
        if p_idx == 0:
            results.append((part, ""))
        else:
            # If the sub-clause names a different fastener ("стяжных болтов"), inherit only the action ("затяжка"),
            # not the first clause's fastener nouns.
            if re.search(r"\b(?:стяжн\w*|болт\w*|гайк\w*|шпильк\w*|клапан\w*)", part, re.IGNORECASE):
                action_m = re.search(
                    r"\b(?:затяж\w*|затян\w*|зазор\w*|регулир\w*|провер\w*)",
                    base_prefix,
                    re.IGNORECASE,
                )
                inh = action_m.group(0) if action_m else ""
            else:
                inh = base_prefix
            results.append((part, inh))
    return results


def _extract_clause_entries_from_prose(
    clause_text: str,
    *,
    inherited_prefix: str,
    section_text: str,
    full_sentence: str,
    raw_text: str,
    prev_sentence: str = "",
    header_units: tuple[tuple[str, str], tuple[str, str]] | None = None,
) -> list[_NormEntry]:
    """Extract grouped physical norms and tightening-stage counts from a prose clause or Markdown table row."""
    entries: list[_NormEntry] = []
    # Normalize floating superscript '2' lines and broken parens ONLY on a working string.
    work = re.sub(r"\n\s*2\s*\n", " ", clause_text)
    work = re.sub(r"\s*\n\s*", " ", work).strip()
    if not work:
        return entries

    # If the clause has "intro : detail", keep the detail for local regime tags (avoiding leaking intro's secondary noun
    # like "стяжных болтов" into the main-cap bolt detail), while inheriting shared assembly stems from intro.
    local_for_regime = work
    topic_source = f"{inherited_prefix} {work}".strip()
    if ":" in work and "|" not in work:
        intro_part, detail_part = work.split(":", 1)
        if re.search(r"\d|при[её]м", detail_part, re.IGNORECASE) and not re.search(r"\d", intro_part):
            local_for_regime = detail_part.strip()
            # Keep assembly nouns from intro while excluding any secondary fastener after " и ".
            primary_intro = re.split(r"\s+и\s+(?=стяжн\w*)", intro_part, maxsplit=1, flags=re.IGNORECASE)[0]
            topic_source = f"{inherited_prefix} {primary_intro} {detail_part}".strip()

    raw_matches = list(_EXPLICIT_NORM_RE.finditer(work))
    used_idx: set[int] = set()
    covered_spans: list[tuple[int, int]] = []

    for idx_m, m in enumerate(raw_matches):
        if idx_m in used_idx:
            continue
        if m.start() > 0 and work[m.start() - 1] in "∅øØ":
            continue
        if m.group("deg_val") and m.group("deg_tol"):
            dim, u_key = "angle", "deg"
        else:
            u_info = _canonicalize_unit_token(m.group("unit"))
            if u_info is None:
                continue
            dim, u_key = u_info

        # Skip condition-embedded quantities (e.g. "при температуре масла 80-100°С") and wrench/tool sizes ("Sвн=8 мм").
        prefix_before = work[max(0, m.start() - 50) : m.start()]
        if _CONDITION_PREFIX_RE.search(prefix_before):
            continue
        if dim == "length" and _TOOL_SIZE_PREFIX_RE.search(prefix_before):
            continue

        if m.group("deg_val") and m.group("deg_tol"):
            dv, dt = m.group("deg_val").strip(), m.group("deg_tol").strip()
            b = _parse_conflict_bounds(_norm_conflict_val(f"{dv}±{dt}"))
            raw_val_disp = f"{dv}°±{dt}"
        elif m.group("ot_v1") and m.group("ot_v2"):
            v1_s, v2_s = m.group("ot_v1").strip(), m.group("ot_v2").strip()
            b = _parse_conflict_bounds(_norm_conflict_val(f"{v1_s}-{v2_s}"))
            raw_val_disp = f"{v1_s}–{v2_s}"
        else:
            rv = m.group("val").strip()
            b = _parse_conflict_bounds(_norm_conflict_val(rv))
            raw_val_disp = rv
        if b is None:
            continue

        unit_vals: list[tuple[str, float, float]] = [(u_key, b[0], b[1])]
        disp_parts = [f"{raw_val_disp} {_UNIT_DISPLAY_MAP[u_key]}" if u_key != "deg" else f"{raw_val_disp}°"]
        span_end = m.end()

        # Pair immediately following parenthetical companion unit of the same dimension.
        if idx_m + 1 < len(raw_matches) and not m.group("deg_val"):
            m2 = raw_matches[idx_m + 1]
            between = work[m.end() : m2.start()]
            tail_after = work[m2.end() : m2.end() + 4]
            u2_info = ("angle", "deg") if m2.group("deg_val") else _canonicalize_unit_token(m2.group("unit"))
            if (
                u2_info is not None
                and u2_info[0] == dim
                and u2_info[1] != u_key
                and re.fullmatch(r"\s*\(\s*", between)
                and tail_after.lstrip().startswith(")")
            ):
                if m2.group("ot_v1") and m2.group("ot_v2"):
                    rv2_disp = f"{m2.group('ot_v1').strip()}–{m2.group('ot_v2').strip()}"
                    b2 = _parse_conflict_bounds(_norm_conflict_val(rv2_disp))
                else:
                    rv2_disp = m2.group("val").strip()
                    b2 = _parse_conflict_bounds(_norm_conflict_val(rv2_disp))
                if b2 is not None:
                    used_idx.add(idx_m + 1)
                    unit_vals.append((u2_info[1], b2[0], b2[1]))
                    disp_parts.append(f"({rv2_disp} {_UNIT_DISPLAY_MAP[u2_info[1]]})")
                    close_pos = work.find(")", m2.end())
                    span_end = close_pos + 1 if close_pos != -1 else m2.end()
        else:
            # Consume broken-superscript parenthetical like "(4-7 кгс/см )" so it never leaks dangling text.
            bm = _BROKEN_KGF_PAREN_RE.match(work[m.end() :])
            if bm:
                span_end = m.end() + bm.end()

        covered_spans.append((m.start(), span_end))
        comp_prefix = work[max(0, m.start() - 28) : m.start()]
        if _GE_COMP_RE.search(comp_prefix):
            comp = "ge"
        elif _LE_COMP_RE.search(comp_prefix):
            comp = "le"
        else:
            comp = "range" if b[0] < b[1] else "exact"

        t_stems = _canonical_topic_stems(topic_source)
        # Inherit preceding-sentence subject when a length sentence contains only generic geometric terms.
        if dim == "length" and prev_sentence and t_stems and t_stems <= _GENERIC_GEOM_ONLY_STEMS:
            t_stems = t_stems | _canonical_topic_stems(prev_sentence)
        r_tags, rpm_v, t_bnds, th_sz = _extract_regime_context(
            local_for_regime,
            section_text=section_text,
            dimension=dim,
        )
        # When a tie-bolt clause ("стяжных болтов") appears inside a main-bearing-cap sentence/paragraph,
        # attach the shared main-bearing-cap assembly stems so it cross-matches torque-table horizontal rows.
        if dim == "torque" and "tie_bolt" in r_tags:
            ctx_around = normalize_for_matching(f"{full_sentence} {prev_sentence} {section_text[:280]}")
            if re.search(r"\bкорен\w*", ctx_around) and re.search(r"\bподшипник\w*", ctx_around):
                t_stems = t_stems | frozenset({"корен", "крышк", "подшипник", "стяжн"})
        quote = _ensure_verbatim_quote(full_sentence if len(full_sentence) <= 360 else clause_text, raw_text)
        entries.append(
            _NormEntry(
                dimension=dim,
                primary_unit=u_key,
                unit_values=tuple(unit_vals),
                comparator=comp,
                display_claim=" ".join(disp_parts),
                topic_stems=t_stems,
                regime_tags=r_tags,
                explicit_rpm=rpm_v,
                explicit_temp_bounds=t_bnds,
                thread_size=th_sz,
                quote=quote,
            )
        )

    # Inherit Markdown table header dual units for bare "v1 (v2)" cells (e.g. "| Болты ... | 421-461 (43-47) |").
    if header_units is not None and "|" in work:
        (dim1, uk1), (dim2, uk2) = header_units
        if dim1 == dim2:
            for pm in _TABLE_PAIR_CELL_RE.finditer(work):
                if any(cs <= pm.start() and pm.end() <= ce for cs, ce in covered_spans):
                    continue
                rv1, rv2 = pm.group("v1").strip(), pm.group("v2").strip()
                b1 = _parse_conflict_bounds(_norm_conflict_val(rv1))
                b2 = _parse_conflict_bounds(_norm_conflict_val(rv2))
                if b1 is None or b2 is None:
                    continue
                t_stems = _canonical_topic_stems(topic_source)
                r_tags, rpm_v, t_bnds, th_sz = _extract_regime_context(
                    local_for_regime,
                    section_text=section_text,
                    dimension=dim1,
                )
                quote = _ensure_verbatim_quote(clause_text, raw_text)
                entries.append(
                    _NormEntry(
                        dimension=dim1,
                        primary_unit=uk1,
                        unit_values=((uk1, b1[0], b1[1]), (uk2, b2[0], b2[1])),
                        comparator="range" if b1[0] < b1[1] else "exact",
                        display_claim=f"{rv1} {_UNIT_DISPLAY_MAP[uk1]} ({rv2} {_UNIT_DISPLAY_MAP[uk2]})",
                        topic_stems=t_stems,
                        regime_tags=r_tags,
                        explicit_rpm=rpm_v,
                        explicit_temp_bounds=t_bnds,
                        thread_size=th_sz,
                        quote=quote,
                    )
                )

    # Extract tightening/assembly stage counts ("в два приема", "не менее, чем в три приема", etc.).
    for sm in _STAGES_NORM_RE.finditer(work):
        comp_raw = (sm.group("comp1") or sm.group("comp2") or "").lower().strip()
        cnt_raw = (sm.group("cnt1") or sm.group("cnt2") or sm.group("cnt3") or "").lower().strip()
        cnt_val = _STAGES_WORD_MAP.get(cnt_raw)
        if cnt_val is None:
            try:
                cnt_val = float(cnt_raw)
            except ValueError:
                continue
        if "не менее" in comp_raw:
            comp = "ge"
        elif "не более" in comp_raw:
            comp = "le"
        else:
            comp = "exact"
        disp = re.sub(r"\s+", " ", sm.group(0)).strip()
        t_stems = _canonical_topic_stems(topic_source)
        r_tags, rpm_v, t_bnds, th_sz = _extract_regime_context(
            local_for_regime,
            section_text=section_text,
            dimension="stages",
        )
        quote = _ensure_verbatim_quote(full_sentence if len(full_sentence) <= 360 else clause_text, raw_text)
        entries.append(
            _NormEntry(
                dimension="stages",
                primary_unit="stages",
                unit_values=(("stages", cnt_val, cnt_val),),
                comparator=comp,
                display_claim=disp,
                topic_stems=t_stems,
                regime_tags=r_tags,
                explicit_rpm=rpm_v,
                explicit_temp_bounds=t_bnds,
                thread_size=th_sz,
                quote=quote,
            )
        )

    return entries


def _detect_md_table_header_units(header_line: str) -> tuple[tuple[str, str], tuple[str, str]] | None:
    low = normalize_for_matching(header_line)
    if ("н·м" in low or "н*м" in low or "нм" in low) and "кгс" in low and "кгс/см²" not in low:
        return (("torque", "nm"), ("torque", "kgfm"))
    if ("кпа" in low or "мпа" in low) and "кгс/см²" in low:
        outer = ("pressure", "kpa") if "кпа" in low else ("pressure", "mpa")
        return (outer, ("pressure", "kgf_cm2"))
    return None


def _extract_norm_entries(
    text: str,
    *,
    raw_text: str | None = None,
    engine_model: str | None = None,
) -> list[_NormEntry]:
    """Extract all physical and procedural norms from spec tables, Markdown tables, and prose."""
    if not text or not text.strip():
        return []
    raw_src = raw_text if raw_text is not None else text
    entries, consumed_lines = _extract_spec_table_entries(text, raw_src, engine_model=engine_model)

    # Split remaining text into Markdown table rows vs logical prose paragraphs.
    lines = text.splitlines()
    prose_blocks: list[list[str]] = []
    cur_block: list[str] = []
    active_md_header_units: tuple[tuple[str, str], tuple[str, str]] | None = None

    def _flush_block() -> None:
        if cur_block:
            prose_blocks.append(list(cur_block))
            cur_block.clear()

    for line_idx, raw_ln in enumerate(lines):
        if line_idx in consumed_lines:
            _flush_block()
            active_md_header_units = None
            continue
        stripped = raw_ln.strip()
        if not stripped:
            _flush_block()
            active_md_header_units = None
            continue
        if stripped.startswith("|") and "|" in stripped:
            _flush_block()
            if "---" in stripped:
                continue
            if line_idx + 1 < len(lines) and "---" in lines[line_idx + 1]:
                active_md_header_units = _detect_md_table_header_units(stripped)
                continue
            entries.extend(
                _extract_clause_entries_from_prose(
                    stripped,
                    inherited_prefix="",
                    section_text="",
                    full_sentence=stripped,
                    raw_text=raw_src,
                    header_units=active_md_header_units,
                )
            )
            continue

        active_md_header_units = None
        # Start a new logical block on bullet / numbered item boundaries.
        is_item_start = bool(
            re.match(r"^(?:[-–—•]\s+|\d+(?:\.\d+)+\s+|\d+[.)]\s+[А-ЯЁA-Z])", stripped)
        )
        if is_item_start and cur_block:
            _flush_block()
        cur_block.append(raw_ln)
    _flush_block()

    # Track active section-level operating/variant context (e.g. "При эксплуатации двигателя", special variants).
    section_banner = ""
    variant_banner = ""
    for block_lines in prose_blocks:
        block_raw = "\n".join(block_lines).strip()
        if not block_raw:
            continue
        if _IN_SERVICE_RE.search(block_raw) and not _RUN_IN_RE.search(block_raw):
            section_banner = block_raw
        elif _RUN_IN_RE.search(block_raw) and not _IN_SERVICE_RE.search(block_raw):
            section_banner = block_raw
        if _VARIANT_CONFIG_RE.search(block_raw):
            variant_banner = block_raw

        # Split block into sentences preserving decimal numbers and Russian abbreviations.
        protected = re.sub(
            r"\b(рис|стр|табл|мин|сек|см|п|гл|разд|т\.е|т\.д|т\.п|прим|л\.с)\.",
            r"\1<DOT>",
            block_raw,
            flags=re.IGNORECASE,
        )
        # Protect numbered item prefix like "6.3.6 " or "2. " at start of block.
        protected = re.sub(r"^(\s*\d+(?:\.\d+)*)\.", r"\1<DOT>", protected)
        sents = [
            p.replace("<DOT>", ".").strip()
            for p in re.split(r"(?<!\d)[.!?;](?!\d)(?:\s+|$)", protected)
            if p.strip()
        ]
        block_ctx = " ".join(x for x in (section_banner, variant_banner, block_raw) if x)
        for s_idx, sent in enumerate(sents):
            prev_sent = sents[s_idx - 1] if s_idx > 0 else ""
            for sub_clause, inh_prefix in _split_prose_subclauses(sent):
                entries.extend(
                    _extract_clause_entries_from_prose(
                        sub_clause,
                        inherited_prefix=inh_prefix,
                        section_text=block_ctx,
                        full_sentence=sent,
                        raw_text=raw_src,
                        prev_sentence=prev_sent,
                    )
                )

    return entries


def _extract_clause_unit_entries(text: str) -> dict[str, list[tuple[str, str, set[str], str]]]:
    """Extract numeric norms grouped by canonical display unit."""
    by_unit: dict[str, list[tuple[str, str, set[str], str]]] = {}
    for ent in _extract_norm_entries(text):
        for uk, lo, hi in ent.unit_values:
            disp_u = _UNIT_DISPLAY_MAP.get(uk, uk).lower()
            nv = _norm_conflict_val(f"{lo:g}-{hi:g}" if lo < hi else f"{lo:g}")
            rv = _format_bounds_ru(lo, hi)
            by_unit.setdefault(disp_u, []).append((nv, rv, set(ent.topic_stems), ent.quote))
    return by_unit


_POLARITY_TOPIC_STOP_STEMS: frozenset[str] = _GENERIC_MODEL_STEMS | frozenset(
    {
        "проверк",
        "провер",
        "контрол",
        "контрольн",
        "провод",
        "выполня",
        "выполн",
        "производ",
        "осуществля",
        "осуществл",
        "горяч",
        "холодн",
        "прогрет",
        "остановк",
        "остановлен",
        "неработа",
        "минут",
        "мин",
        "ран",
        "мен",
        "поздн",
        "бол",
        "услов",
    }
)


_DIRECTIVE_POLARITY_STOP_STEMS: frozenset[str] = _POLARITY_TOPIC_STOP_STEMS | frozenset(
    {
        "допуска",
        "допустим",
        "недопустим",
        "разреша",
        "разрешен",
        "запреща",
        "запрещен",
        "работ",
        "должн",
        "следует",
        "можн",
        "возможн",
    }
)


def _directive_topic_stems(sentence: str) -> set[str]:
    return {
        s
        for s in tokenize_and_stem(sentence)
        if s not in _DIRECTIVE_POLARITY_STOP_STEMS and any(ch.isalpha() for ch in s)
    }


def _split_conflict_sentences(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    protected = re.sub(r"\b(рис|стр|табл|мин|сек|см|п)\.", r"\1<DOT>", text, flags=re.IGNORECASE)
    parts = re.split(r"(?<!\d)[.!?;](?!\d)\s+|\n+", protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def _polarity_topic_stems(sentence: str) -> set[str]:
    return {s for s in tokenize_and_stem(sentence) if s not in _POLARITY_TOPIC_STOP_STEMS}


def _has_topic_overlap(stems_a: set[str], stems_b: set[str], *, min_jacc: float = 0.0) -> bool:
    shared = stems_a & stems_b
    if len(shared) < 2 or not any(any(ch.isalpha() for ch in tok) for tok in shared):
        return False
    if min_jacc > 0.0:
        union_sz = len(stems_a | stems_b)
        return (len(shared) / union_sz) >= min_jacc if union_sz else False
    return True


def _score_norm_topic_similarity(ea: _NormEntry, eb: _NormEntry, *, single_norm_pair: bool) -> tuple[float, int] | None:
    """Compute (similarity_score, overlap_count) for two same-dimension compatible norms, or None."""
    del single_norm_pair  # Similarity is judged strictly by semantic topic overlap, not entry cardinality.
    sa, sb = ea.topic_stems, eb.topic_stems
    if not sa or not sb:
        return None
    shared = sa & sb
    ov = len(shared)
    if ov == 0:
        return None
    union_sz = len(sa | sb)
    min_sz = min(len(sa), len(sb))
    jacc = ov / union_sz if union_sz else 0.0
    containment = ov / min_sz if min_sz else 0.0

    # For torque, tightening stages, and bolt angle-turns, require matching specific assembly stems
    # beyond generic fastener/tightening words and reject asymmetric distinct part modifiers (e.g. head vs head cover).
    is_fastener_angle = ea.dimension == "angle" and bool(
        (sa | sb) & {"доверн", "доворот", "болт", "гайк", "шпильк"}
    )
    if ea.dimension in {"torque", "stages"} or is_fastener_angle:
        if "головк" in shared and ("крышк" in sa) != ("крышк" in sb):
            return None
        if (sa ^ sb) & _DISTINCT_FASTENER_PART_STEMS:
            return None
        asm_a = sa - _GENERIC_TORQUE_STEMS
        asm_b = sb - _GENERIC_TORQUE_STEMS
        if is_fastener_angle and (not asm_a or not asm_b):
            return None
        if asm_a and asm_b:
            asm_shared = asm_a & asm_b
            if not asm_shared:
                return None
            asm_union = len(asm_a | asm_b)
            asm_jacc = len(asm_shared) / asm_union if asm_union else 0.0
            if asm_jacc < 0.45:
                return None

    matched = (ov >= 2 and jacc >= 0.40) or (ov == 1 and sa == sb)
    if not matched:
        return None
    return (round(0.65 * jacc + 0.35 * containment, 6), ov)


def _has_shared_covering_range(
    ea: _NormEntry,
    eb: _NormEntry,
    entries_a: Sequence[_NormEntry],
    entries_b: Sequence[_NormEntry],
) -> bool:
    """Return True if both items share an identical covering range containing both ea and eb."""
    for ca in entries_a:
        if ca.dimension != ea.dimension or ca.comparator != "range":
            continue
        if not _norm_entries_compatible(ea, ca) or not _norm_entries_compatible(eb, ca):
            continue
        for cb in entries_b:
            if cb.dimension != ea.dimension or cb.comparator != "range":
                continue
            if _norm_entries_compatible(ca, cb) and ca.unit_values == cb.unit_values:
                return True
    return False


def find_raw_source_conflicts(
    items: Sequence[tuple[str, str, str]],
    *,
    pages: Sequence[int | None] | None = None,
    numeric_eligible: Sequence[bool] | None = None,
    raw_texts: Sequence[str] | None = None,
    engine_model: str | None = None,
) -> list[RawConflictMatch]:
    """Detect numeric, stage-count, and condition-polarity conflicts across same-engine sources.

    Each element of `items` is `(document_id, engine_group, text)`. When `pages` is provided,
    same-document passages on distinct pages are compared alongside cross-manual passages.
    """
    if len(items) < 2:
        return []

    raw_src_list = list(raw_texts) if raw_texts is not None else [txt for _, _, txt in items]
    page_list: list[int | None] = list(pages) if pages is not None else [None] * len(items)
    num_elig_list: list[bool] = list(numeric_eligible) if numeric_eligible is not None else [True] * len(items)

    stems_cache: list[set[str]] = [
        {_CONFLICT_CONCEPT_CANON.get(s, s) for s in tokenize_and_stem(txt) if s not in _GENERIC_MODEL_STEMS}
        for _, _, txt in items
    ]
    norms_cache: list[list[_NormEntry]] = [
        _extract_norm_entries(txt, raw_text=raw_src_list[idx], engine_model=engine_model)
        if num_elig_list[idx]
        else []
        for idx, (_, _, txt) in enumerate(items)
    ]
    sents_cache: list[list[tuple[str, set[str], re.Match[str] | None, re.Match[str] | None]]] = [
        [
            (
                sent,
                _polarity_topic_stems(sent),
                WAIT_LESS_CONFLICT_RE.search(sent),
                WAIT_NOT_EARLIER_CONFLICT_RE.search(sent),
            )
            for sent in _split_conflict_sentences(txt)
        ]
        for _, _, txt in items
    ]

    conflicts: list[RawConflictMatch] = []
    seen_keys: set[tuple[object, ...]] = set()
    # Collect numeric candidates first so the strongest semantic match wins per deduplication bucket.
    numeric_candidates: list[tuple[float, int, int, int, str, _NormEntry, _NormEntry, bool]] = []

    for i in range(len(items)):
        doc_a, grp_a, _ = items[i]
        page_a = page_list[i]
        a_less_sents = [(s, st, m_l) for s, st, m_l, m_ne in sents_cache[i] if m_l is not None and m_ne is None]
        a_not_earlier_sents = [(s, st, m_ne) for s, st, m_l, m_ne in sents_cache[i] if m_ne is not None and m_l is None]

        for j in range(i + 1, len(items)):
            doc_b, grp_b, _ = items[j]
            page_b = page_list[j]
            if grp_a != grp_b:
                continue
            same_doc = doc_a == doc_b
            if same_doc:
                if page_a is None or page_b is None or page_a == page_b:
                    continue

            overlap = stems_cache[i] & stems_cache[j]
            if len(overlap) < 2:
                continue

            pair_dedup_base: tuple[object, ...] = (
                (doc_a, min(page_a, page_b), max(page_a, page_b))
                if same_doc and page_a is not None and page_b is not None
                else (min(doc_a, doc_b), max(doc_a, doc_b))
            )

            # 1. Sentence-scoped temporal / thermal condition polarity conflict.
            b_less_sents = [(s, st, m_l) for s, st, m_l, m_ne in sents_cache[j] if m_l is not None and m_ne is None]
            b_not_earlier_sents = [
                (s, st, m_ne) for s, st, m_l, m_ne in sents_cache[j] if m_ne is not None and m_l is None
            ]
            pol_min_jacc = 0.50 if same_doc else 0.0
            timing_pair: tuple[str, str, str, str] | None = None
            for sa, st_a, m_a in a_less_sents:
                for sb, st_b, m_b in b_not_earlier_sents:
                    if _has_topic_overlap(st_a, st_b, min_jacc=pol_min_jacc):
                        timing_pair = (m_a.group(0).strip(), sa, m_b.group(0).strip(), sb)
                        break
                if timing_pair is not None:
                    break
            if timing_pair is None:
                for sa, st_a, m_a in a_not_earlier_sents:
                    for sb, st_b, m_b in b_less_sents:
                        if _has_topic_overlap(st_a, st_b, min_jacc=pol_min_jacc):
                            timing_pair = (m_a.group(0).strip(), sa, m_b.group(0).strip(), sb)
                            break
                    if timing_pair is not None:
                        break

            if timing_pair is not None:
                key = (*pair_dedup_base, "condition_polarity:timing")
                if key not in seen_keys:
                    seen_keys.add(key)
                    claim_a, quote_a, claim_b, quote_b = timing_pair
                    conflicts.append(
                        RawConflictMatch(
                            conflict_kind="condition_polarity",
                            topic="Условие выдержки и теплового состояния двигателя",
                            index_a=i,
                            claim_a=claim_a,
                            quote_a=_ensure_verbatim_quote(quote_a, raw_src_list[i]),
                            index_b=j,
                            claim_b=claim_b,
                            quote_b=_ensure_verbatim_quote(quote_b, raw_src_list[j]),
                            conservative_guidance=(
                                "Применять консервативное правило: выполнять проверку на холодном двигателе "
                                "и уточнить регламент у профильного специалиста."
                            ),
                        )
                    )
            else:
                # 2. Sentence-scoped allow-vs-forbid polarity conflict on overlapping technical stems.
                sent_a_all = [s for s, _, _, _ in sents_cache[i]]
                sent_b_all = [s for s, _, _, _ in sents_cache[j]]
                a_forbid = [s for s in sent_a_all if FORBID_POLARITY_RE.search(s)]
                a_allow = [s for s in sent_a_all if ALLOW_POLARITY_RE.search(s) and not FORBID_POLARITY_RE.search(s)]
                b_forbid = [s for s in sent_b_all if FORBID_POLARITY_RE.search(s)]
                b_allow = [s for s in sent_b_all if ALLOW_POLARITY_RE.search(s) and not FORBID_POLARITY_RE.search(s)]
                dir_min_jacc = 0.55 if same_doc else 0.0
                pol_pair: tuple[str, str] | None = None
                for fs in a_forbid:
                    fs_stems = _directive_topic_stems(fs)
                    if len(fs_stems) < 2:
                        continue
                    for als in b_allow:
                        al_stems = _directive_topic_stems(als)
                        if _has_topic_overlap(fs_stems, al_stems, min_jacc=dir_min_jacc):
                            pol_pair = (fs, als)
                            break
                    if pol_pair:
                        break
                if pol_pair is None:
                    for fs in b_forbid:
                        fs_stems = _directive_topic_stems(fs)
                        if len(fs_stems) < 2:
                            continue
                        for als in a_allow:
                            al_stems = _directive_topic_stems(als)
                            if _has_topic_overlap(fs_stems, al_stems, min_jacc=dir_min_jacc):
                                pol_pair = (als, fs)
                                break
                        if pol_pair:
                            break
                if pol_pair is not None:
                    key = (*pair_dedup_base, "condition_polarity:directive")
                    if key not in seen_keys:
                        seen_keys.add(key)
                        conflicts.append(
                            RawConflictMatch(
                                conflict_kind="condition_polarity",
                                topic=(
                                    "Противоречие допустимости операции между страницами руководства"
                                    if same_doc
                                    else "Противоречие допустимости операции между руководствами"
                                ),
                                index_a=i,
                                claim_a=pol_pair[0],
                                quote_a=_ensure_verbatim_quote(pol_pair[0], raw_src_list[i]),
                                index_b=j,
                                claim_b=pol_pair[1],
                                quote_b=_ensure_verbatim_quote(pol_pair[1], raw_src_list[j]),
                                conservative_guidance=(
                                    "Придерживаться более строгого ограничения до уточнения у специалиста."
                                ),
                            )
                        )

            # 3. Generalized semantic numeric & tightening-stage conflict comparison.
            if not (num_elig_list[i] and num_elig_list[j]):
                continue
            a_norms = norms_cache[i]
            b_norms = norms_cache[j]
            if len(overlap) < 2 or not a_norms or not b_norms:
                continue

            dims_a = {e.dimension for e in a_norms}
            dims_b = {e.dimension for e in b_norms}
            for dim in sorted(dims_a & dims_b):
                a_dim = [e for e in a_norms if e.dimension == dim]
                b_dim = [e for e in b_norms if e.dimension == dim]
                single_pair = len(a_dim) == 1 and len(b_dim) == 1

                for ea in a_dim:
                    scored_b: list[tuple[float, int, _NormEntry]] = []
                    for eb in b_dim:
                        if not _regimes_compatible(ea, eb):
                            continue
                        sim = _score_norm_topic_similarity(ea, eb, single_norm_pair=single_pair)
                        if sim is not None:
                            scored_b.append((sim[0], sim[1], eb))
                    if not scored_b:
                        continue
                    max_sim = max(item[0] for item in scored_b)
                    top_matches = [item for item in scored_b if item[0] >= max_sim - 1e-6]
                    if any(_norm_entries_compatible(ea, eb) for _, _, eb in top_matches):
                        continue
                    best_sim, best_ov, top_eb = max(top_matches, key=lambda item: (item[0], item[1]))
                    if _has_shared_covering_range(ea, top_eb, a_dim, b_dim):
                        continue
                    numeric_candidates.append((best_sim, best_ov, i, j, dim, ea, top_eb, same_doc))

    # Rank numeric candidates by highest semantic similarity first for deterministic best-source selection.
    numeric_candidates.sort(key=lambda item: (-item[0], -item[1], item[2], item[3], item[4]))
    for _, _, i, j, dim, ea, eb, same_doc in numeric_candidates:
        doc_a, _, _ = items[i]
        doc_b, _, _ = items[j]
        page_a, page_b = page_list[i], page_list[j]
        pair_dedup_base = (
            (doc_a, min(page_a, page_b), max(page_a, page_b))
            if same_doc and page_a is not None and page_b is not None
            else (min(doc_a, doc_b), max(doc_a, doc_b))
        )
        key = (*pair_dedup_base, f"numeric:{dim}")
        if key in seen_keys:
            continue
        seen_keys.add(key)
        guidance = (
            "Указать обе страницы руководства и условия применимости; уточнить действующую норму у специалиста."
            if same_doc
            else "Указать оба источника и условия применимости; уточнить действующую норму у специалиста."
        )
        conflicts.append(
            RawConflictMatch(
                conflict_kind="numeric",
                topic=_DIMENSION_TOPIC_MAP.get(dim, f"Расхождение числовой нормы ({dim})"),
                index_a=i,
                claim_a=ea.display_claim,
                quote_a=ea.quote,
                index_b=j,
                claim_b=eb.display_claim,
                quote_b=eb.quote,
                conservative_guidance=guidance,
            )
        )

    return conflicts
