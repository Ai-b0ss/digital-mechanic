"""Manual text normalization, Russian/English stemming, OEM synonym expansion, and shared clause matchers."""

from __future__ import annotations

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

CONFLICT_QTY_RE = re.compile(
    r"(?P<val>\d+(?:[.,]\d+)?(?:\s*(?:±|-|–)\s*\d+(?:[.,]\d+)?)?)\s*"
    r"(?P<unit>н\s*[·*•.]?\s*м|кгс\s*/\s*см\s*[2²]|кгс\s*[·*•.]?\s*м|°\s*[сc]|°|мм|бар|кпа|мпа)",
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
    out = _NUMERIC_ELLIPSIS_RANGE_RE.sub(r"\1–\2", out)
    out = _KGF_CM2_SPACE_RE.sub(r"\1²", out)
    out = _GLUED_FOOTNOTE_RE.sub(r"\1 [прим. \2]", out)
    lines = [_HSPACE_RE.sub(" ", ln).strip() for ln in out.split("\n")]
    return "\n".join(lines).strip()


def normalize_pdf_source_quantities(text: str) -> str:
    """Repair kerning-split digits and unit superscripts on source manual text only."""
    out = _PDF_KERN_SPLIT_ZERO_RE.sub(r"\1\2\3", text)
    out = _KGF_CM2_SPACE_RE.sub(r"\1²", out)
    out = _KGF_CM2_ASCII_RE.sub(r"\1²", out)
    return out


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


def _extract_clause_unit_entries(text: str) -> dict[str, list[tuple[str, str, set[str], str]]]:
    """Extract numeric norms with local alphabetic domain stems while preserving Markdown table row cells ('|')."""
    by_unit: dict[str, list[tuple[str, str, set[str], str]]] = {}
    for m in CONFLICT_QTY_RE.finditer(text):
        u_raw = m.group("unit").lower().strip()
        if u_raw == "мм" and m.start() > 0 and text[m.start() - 1] in "∅øØ":
            continue
        unit = re.sub(r"\s+", "", u_raw).replace("кгс/см2", "кгс/см²")
        raw_v = m.group("val").strip()
        nv = _norm_conflict_val(raw_v)
        left = text[max(0, m.start() - 100) : m.start()]
        right = text[m.end() : min(len(text), m.end() + 55)]
        # Split on sentence punctuation or newlines ONLY — never on Markdown pipe '|'.
        left_clause = re.split(r"(?<!\d)[.!?;](?!\d)\s*|\n", left)[-1]
        right_clause = re.split(r"(?<!\d)[.!?;](?!\d)\s*|\n", right)[0]
        clause_text = f"{left_clause}{m.group(0)}{right_clause}".strip()
        loc_stems = {
            s
            for s in tokenize_and_stem(clause_text)
            if s not in _GENERIC_MODEL_STEMS
            and s not in _CONFLICT_UNIT_STEMS
            and any(ch.isalpha() for ch in s)
        }
        by_unit.setdefault(unit, []).append((nv, raw_v, loc_stems, clause_text))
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


def _has_topic_overlap(stems_a: set[str], stems_b: set[str]) -> bool:
    shared = stems_a & stems_b
    return len(shared) >= 2 and any(any(ch.isalpha() for ch in tok) for tok in shared)


def find_raw_source_conflicts(
    items: Sequence[tuple[str, str, str]],
) -> list[RawConflictMatch]:
    """Detect numeric and condition-polarity conflicts across distinct manuals of the same engine group.

    Each element of `items` is `(document_id, engine_group, text)`.
    """
    if len(items) < 2:
        return []

    stems_cache: list[set[str]] = [
        {s for s in tokenize_and_stem(txt) if s not in _GENERIC_MODEL_STEMS}
        for _, _, txt in items
    ]
    entries_cache = [_extract_clause_unit_entries(txt) for _, _, txt in items]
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
    seen_keys: set[tuple[str, str, str]] = set()

    for i in range(len(items)):
        doc_a, grp_a, txt_a = items[i]
        a_less_sents = [(s, st, m_l) for s, st, m_l, m_ne in sents_cache[i] if m_l is not None and m_ne is None]
        a_not_earlier_sents = [(s, st, m_ne) for s, st, m_l, m_ne in sents_cache[i] if m_ne is not None and m_l is None]

        for j in range(i + 1, len(items)):
            doc_b, grp_b, txt_b = items[j]
            if doc_a == doc_b or grp_a != grp_b:
                continue
            overlap = stems_cache[i] & stems_cache[j]
            if len(overlap) < 2:
                continue

            # 1. Sentence-scoped temporal / thermal condition polarity conflict.
            b_less_sents = [(s, st, m_l) for s, st, m_l, m_ne in sents_cache[j] if m_l is not None and m_ne is None]
            b_not_earlier_sents = [
                (s, st, m_ne) for s, st, m_l, m_ne in sents_cache[j] if m_ne is not None and m_l is None
            ]
            timing_pair: tuple[str, str, str, str] | None = None
            for sa, st_a, m_a in a_less_sents:
                for sb, st_b, m_b in b_not_earlier_sents:
                    if _has_topic_overlap(st_a, st_b):
                        timing_pair = (m_a.group(0).strip(), sa, m_b.group(0).strip(), sb)
                        break
                if timing_pair is not None:
                    break
            if timing_pair is None:
                for sa, st_a, m_a in a_not_earlier_sents:
                    for sb, st_b, m_b in b_less_sents:
                        if _has_topic_overlap(st_a, st_b):
                            timing_pair = (m_a.group(0).strip(), sa, m_b.group(0).strip(), sb)
                            break
                    if timing_pair is not None:
                        break

            if timing_pair is not None:
                key = (min(doc_a, doc_b), max(doc_a, doc_b), "condition_polarity:timing")
                if key not in seen_keys:
                    seen_keys.add(key)
                    claim_a, quote_a, claim_b, quote_b = timing_pair
                    conflicts.append(
                        RawConflictMatch(
                            conflict_kind="condition_polarity",
                            topic="Условие выдержки и теплового состояния двигателя",
                            index_a=i,
                            claim_a=claim_a,
                            quote_a=quote_a,
                            index_b=j,
                            claim_b=claim_b,
                            quote_b=quote_b,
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
                pol_pair: tuple[str, str] | None = None
                for fs in a_forbid:
                    fs_stems = _directive_topic_stems(fs)
                    if len(fs_stems) < 2:
                        continue
                    for als in b_allow:
                        al_stems = _directive_topic_stems(als)
                        if len(fs_stems & al_stems) >= 2:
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
                            if len(fs_stems & al_stems) >= 2:
                                pol_pair = (als, fs)
                                break
                        if pol_pair:
                            break
                if pol_pair is not None:
                    key = (min(doc_a, doc_b), max(doc_a, doc_b), "condition_polarity:directive")
                    if key not in seen_keys:
                        seen_keys.add(key)
                        conflicts.append(
                            RawConflictMatch(
                                conflict_kind="condition_polarity",
                                topic="Противоречие допустимости операции между руководствами",
                                index_a=i,
                                claim_a=pol_pair[0],
                                quote_a=pol_pair[0],
                                index_b=j,
                                claim_b=pol_pair[1],
                                quote_b=pol_pair[1],
                                conservative_guidance=(
                                    "Придерживаться более строгого ограничения до уточнения у специалиста."
                                ),
                            )
                        )

            # 3. Clause-first best-context numeric norm conflict (preserves Markdown '|' cells).
            a_by_u = entries_cache[i]
            b_by_u = entries_cache[j]
            if len(overlap) < 3 or not a_by_u or not b_by_u:
                continue

            for unit in sorted(a_by_u.keys() & b_by_u.keys()):
                a_entries = a_by_u[unit]
                b_entries = b_by_u[unit]
                single_norm_pair = len(a_entries) == 1 and len(b_entries) == 1
                best_conflict: tuple[str, str, str, str] | None = None

                for na, ra, a_scope, qa in a_entries:
                    if not a_scope:
                        continue
                    scored_b: list[tuple[float, int, str, str, str]] = []
                    for nb, rb, b_scope, qb in b_entries:
                        if not b_scope:
                            continue
                        ov = len(a_scope & b_scope)
                        union_sz = len(a_scope | b_scope)
                        jacc = (ov / union_sz) if union_sz else 0.0
                        shares_scope = (ov >= 2 and jacc >= 0.45) or (single_norm_pair and ov >= 2)
                        if shares_scope or (ov == 1 and a_scope == b_scope):
                            scored_b.append((jacc, ov, nb, rb, qb))
                    if not scored_b:
                        continue
                    max_jacc = max(item[0] for item in scored_b)
                    top_matches = [item for item in scored_b if item[0] >= max_jacc - 1e-6]
                    if any(_conflict_vals_compatible(na, nb) for _, _, nb, _, _ in top_matches):
                        continue
                    top_nb = top_matches[0][2]
                    # Do not flag two endpoints of the same tolerance range shared verbatim by both manuals.
                    shared_covering_range = False
                    for ra_n, _, _, _ in a_entries:
                        bounds = _parse_conflict_bounds(ra_n)
                        if (
                            bounds is not None
                            and bounds[0] < bounds[1]
                            and _conflict_vals_compatible(na, ra_n)
                            and _conflict_vals_compatible(top_nb, ra_n)
                            and any(rb_n == ra_n for rb_n, _, _, _ in b_entries)
                        ):
                            shared_covering_range = True
                            break
                    if shared_covering_range:
                        continue
                    best_conflict = (ra, qa, top_matches[0][3], top_matches[0][4])
                    break

                if best_conflict is None:
                    continue
                key = (min(doc_a, doc_b), max(doc_a, doc_b), f"numeric:{unit}")
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                ra, qa, rb, qb = best_conflict
                conflicts.append(
                    RawConflictMatch(
                        conflict_kind="numeric",
                        topic=f"Расхождение числовой нормы ({unit})",
                        index_a=i,
                        claim_a=f"{ra} {unit}",
                        quote_a=qa,
                        index_b=j,
                        claim_b=f"{rb} {unit}",
                        quote_b=qb,
                        conservative_guidance=(
                            "Указать оба источника и условия применимости; уточнить действующую норму у специалиста."
                        ),
                    )
                )

    return conflicts
