"""Engine-locked BM25+ manual retriever with OEM synonym expansion, sibling diversity, and conflict detection."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from contracts.models import (
    OFFICIAL_FAULT_TYPES,
    EngineGroup,
    EvidenceChunk,
    IndexedPage,
    IndexManifest,
    RetrievalResult,
    SourceConflict,
)
from contracts.ports import EngineCapabilityPort, RetrieverPort
from rag.index_store import IndexStore
from rag.manual_registry import DEFAULT_MANUAL_REGISTRY, normalize_engine_model, resolve_engine_group
from rag.text_norm import (
    OEM_SYNONYM_PHRASES,
    RU_STOPWORDS,
    WORD_TOKEN_RE,
    check_g4_text_applicability,
    expand_synonyms,
    find_raw_source_conflicts,
    is_garbled_table_text,
    is_toc_chunk,
    normalize_for_matching,
    partition_source_clauses_for_submodel,
    stem_word,
    strip_fault_codes,
    tokenize_and_stem,
)

_FAULT_BY_CODE = {ft.code: ft for ft in OFFICIAL_FAULT_TYPES}

_ENGINE_NOISE_STEMS: frozenset[str] = frozenset(
    {
        "ямз",
        "yamz",
        "ymz",
        "змз",
        "zmz",
        "236",
        "236м2",
        "536",
        "5234",
        "409",
        "40904",
        "40905",
        "10",
        "двигател",
        "двиг",
        "мотор",
        "руководств",
        "инструкц",
        "автомобил",
        "машин",
    }
)


_QUERY_INTENT_NOISE_STEMS: frozenset[str] = frozenset(
    {
        "проверк",
        "провер",
        "контрол",
        "диагностик",
        "неисправн",
        "состоян",
        "регулировк",
        "услов",
        "норм",
    }
)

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
    "F08": ("дизел", "топливоподач", "топливн", "тнвд", "форсунк", "распылител", "плунжер"),
    "F09": ("турбокомпрес", "турбин", "наддув", "интеркулер", "охладител", "крыльчатк"),
    "F10": ("компрессор", "пневмотормоз", "тормоз", "гур", "гидроусилител", "рулев"),
    "F11": ("рециркуляц", "egr", "егр", "срог", "отработавш", "клапан", "охладител"),
    "F12": ("зажиган", "свеч", "катушк", "модул", "искр", "провод", "пропуск"),
    "F13": ("бензин", "топливн", "рамп", "форсунк", "инжектор", "бензонасос", "карбюратор"),
    "F14": ("цеп", "грм", "гидронатяжител", "натяжител", "башмак", "успокоител", "звездочк"),
}

_AMBIGUOUS_SUBSYSTEM_STEMS: frozenset[str] = frozenset(
    {
        "давлен",
        "клапан",
        "насос",
        "фильтр",
        "подшипник",
        "привод",
        "шкив",
        "датчик",
        "трубк",
        "патрубк",
        "прокладк",
        "вал",
        "диск",
        "жидкост",
        "охладител",
        "натяжител",
        "гбц",
        "грм",
    }
)

_UNIT_STOP_STEMS: frozenset[str] = _ENGINE_NOISE_STEMS | _QUERY_INTENT_NOISE_STEMS | frozenset(
    {
        "шум",
        "стук",
        "вибр",
        "помех",
        "сигнал",
        "отклонен",
        "дефект",
        "работ",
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
        "страниц",
        "обслуживан",
        "осмотр",
        "при",
        "посл",
        "одн",
    }
)

_STORAGE_SECTION_RE = re.compile(
    r"\b(?:консервац\w*|расконсервац\w*|длительн\w*\s+хранен\w*|хранен\w*\s+двигател\w*|транспортирован\w*)\b",
    re.IGNORECASE,
)
_STORAGE_QUERY_STEMS: frozenset[str] = frozenset({"консервац", "расконсервац", "хранен", "транспортир"})


def _is_toc_chunk_fast(chunk: EvidenceChunk) -> bool:
    return is_toc_chunk(chunk.text, chunk.breadcrumb)


def _is_storage_chunk(chunk: EvidenceChunk) -> bool:
    head = f"{chunk.breadcrumb}\n" + "\n".join(chunk.text.splitlines()[:6])
    return bool(_STORAGE_SECTION_RE.search(head))


_CHECK_SENTENCE_RE = re.compile(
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
_REPAIR_DISALLOW_RE = re.compile(
    r"\b(?:заменить|заменять|поменять|ремонтировать|разобрать|разбирать|демонтировать|"
    r"снять|снимать|отвернуть|выкрутить|отсоединить|вынуть|извлечь|расточить|шлифовать|"
    r"притереть|заварить|установить|затянуть|затягивать|довернуть|отрегулировать|"
    r"подрегулировать|долить|слить|промыть|очистить|продуть|закрепить|устранить)\b",
    re.IGNORECASE,
)
_TRAILING_REPAIR_RE = re.compile(
    r"(?:,\s*|\s+)и(?:\s*,\s*при\s+необходимости\s*,?)?\s+"
    r"(?:отрегулировать|подрегулировать|заменить|установить|снять|промыть|затянуть|очистить|довернуть|устранить)\b.*$",
    re.IGNORECASE,
)
_CAUSE_START_RE = re.compile(
    r"^(?:загрязнение|износ|неисправн\w*|отсутств\w*|разжижение|повышенн\w*|пониженн\w*|"
    r"нарушен\w*|ослаблен\w*|утечк\w*|подтекани\w*|заедани\w*|засорени\w*|перекос|"
    r"чрезмерн\w*|недостаточн\w*|поломк\w*|разрушени\w*|обрыв|выход\s+из\s+строя|стук\s+подшипник)\b",
    re.IGNORECASE,
)
_SENT_ABBREV_RE = re.compile(r"\b(рис|стр|табл|п|т\.е|т\.д|т\.п|см)\.", re.IGNORECASE)
_MULTI_STAGE_RE = re.compile(
    r"\b1\s*(?:[-–]\s*й\s+)?при[её]м\b.*\b2\s*(?:[-–]\s*й\s+)?при[её]м\b",
    re.IGNORECASE | re.DOTALL,
)


def _extract_inspection_sentence_stems(chunk: EvidenceChunk) -> set[str]:
    """Collect normalized stems from non-table executable inspection sentences in chunk."""
    if _is_toc_chunk_fast(chunk) or _MULTI_STAGE_RE.search(chunk.text):
        return set()
    prose = "\n".join(ln for ln in chunk.text.splitlines() if "|" not in ln).strip()
    if not prose:
        return set()
    protected = _SENT_ABBREV_RE.sub(r"\1<DOT>", prose)
    parts = re.split(r"(?<!\d)[.!?](?!\d)\s+|\n+", protected)
    stems: set[str] = set()
    for raw in parts:
        sent = re.sub(r"\s+", " ", raw.replace("<DOT>", ".")).strip()
        if len(sent) < 16 or len(sent) > 420 or sent.endswith(":"):
            continue
        if not _CHECK_SENTENCE_RE.search(sent):
            continue
        if _CAUSE_START_RE.match(normalize_for_matching(sent)):
            continue
        work = sent
        if _REPAIR_DISALLOW_RE.search(work):
            trimmed = _TRAILING_REPAIR_RE.sub("", work).strip(" ,;.")
            if (
                trimmed != work
                and _CHECK_SENTENCE_RE.search(trimmed)
                and not _REPAIR_DISALLOW_RE.search(trimmed)
            ):
                work = trimmed
            else:
                continue
        stems.update(tokenize_and_stem(work, strip_f_codes=True))
    return stems


def _build_concept_groups(query_text: str) -> list[set[str]]:
    """Group stripped query domain stems with their bidirectional synonym equivalents."""
    cleaned = strip_fault_codes(query_text)
    norm = normalize_for_matching(cleaned)
    raw_tokens = [
        tok
        for tok in WORD_TOKEN_RE.findall(norm)
        if tok not in RU_STOPWORDS and len(tok) > 1
    ]
    stems = [stem_word(tok) for tok in raw_tokens]
    non_engine_stems = [st for st in stems if st not in _ENGINE_NOISE_STEMS]
    domain_stems = [st for st in non_engine_stems if st not in _QUERY_INTENT_NOISE_STEMS] or non_engine_stems
    if not domain_stems:
        return []

    groups: list[set[str]] = []
    seen_groups: set[frozenset[str]] = set()

    # Check phrase-level synonym triggers first so multi-word phrases collapse into one concept.
    consumed: set[str] = set()
    domain_set = set(domain_stems)
    for syn_group in OEM_SYNONYM_PHRASES:
        group_all_stems: set[str] = set()
        triggered_stems: set[str] = set()
        for phrase in syn_group:
            p_stems = {
                stem_word(w)
                for w in WORD_TOKEN_RE.findall(phrase.lower().replace("ё", "е"))
                if w not in RU_STOPWORDS and len(w) > 1
            }
            group_all_stems.update(p_stems)
            if p_stems and p_stems.issubset(domain_set):
                triggered_stems.update(p_stems)
        if triggered_stems:
            consumed.update(triggered_stems)
            frozen = frozenset(group_all_stems)
            if frozen not in seen_groups:
                seen_groups.add(frozen)
                groups.append(set(group_all_stems))

    for st in domain_stems:
        if st in consumed:
            continue
        bucket = {st}
        frozen = frozenset(bucket)
        if frozen not in seen_groups:
            seen_groups.add(frozen)
            groups.append(bucket)

    return groups


def _build_source_conflicts_from_chunks(
    chunks: Sequence[EvidenceChunk],
    *,
    engine_model: str | None = None,
) -> list[SourceConflict]:
    eligible: list[EvidenceChunk] = []
    raw_items: list[tuple[str, str, str]] = []
    pages: list[int] = []
    numeric_eligible: list[bool] = []
    raw_texts: list[str] = []

    for c in chunks:
        if not (c.provenance_verified and c.citation_eligible):
            continue
        if engine_model is not None:
            if c.engine_group == "G4" and check_g4_text_applicability(c.text, engine_model):
                continue
            allowed_text, _ = partition_source_clauses_for_submodel(c.text, engine_model, c.engine_group)
            if not allowed_text.strip():
                continue
        else:
            allowed_text = c.text
        eligible.append(c)
        raw_items.append((c.document_id, c.engine_group, allowed_text))
        pages.append(c.pdf_page)
        numeric_eligible.append(c.numeric_norms_eligible)
        raw_texts.append(c.text)

    raw_matches = find_raw_source_conflicts(
        raw_items,
        pages=pages,
        numeric_eligible=numeric_eligible,
        raw_texts=raw_texts,
        engine_model=engine_model,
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


class BM25ManualRetriever(RetrieverPort):
    """Engine-locked BM25+ retriever over a verified IndexStore snapshot."""

    def __init__(
        self,
        store: IndexStore,
        registry: EngineCapabilityPort | None = None,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 0.5,
    ) -> None:
        self._store = store
        self._registry = registry or DEFAULT_MANUAL_REGISTRY
        self._k1 = k1
        self._b = b
        self._delta = delta

        self._chunk_tf: dict[str, Counter[str]] = {}
        self._chunk_stems: dict[str, set[str]] = {}
        self._chunk_bigrams: dict[str, set[tuple[str, str]]] = {}
        self._chunk_len: dict[str, int] = {}
        self._chunk_is_toc: dict[str, bool] = {}
        self._chunk_is_garbled: dict[str, bool] = {}
        self._chunk_is_storage: dict[str, bool] = {}
        self._chunk_check_stems: dict[str, set[str]] = {}
        self._df_by_group: dict[EngineGroup, Counter[str]] = {
            "G1": Counter(),
            "G2": Counter(),
            "G3": Counter(),
            "G4": Counter(),
        }
        self._doc_count_by_group: dict[EngineGroup, int] = {"G1": 0, "G2": 0, "G3": 0, "G4": 0}
        self._avg_len_by_group: dict[EngineGroup, float] = {"G1": 1.0, "G2": 1.0, "G3": 1.0, "G4": 1.0}

        total_len_by_group: dict[EngineGroup, int] = {"G1": 0, "G2": 0, "G3": 0, "G4": 0}
        for chunk in self._store.chunks:
            if not (chunk.provenance_verified and chunk.citation_eligible):
                continue
            toc_flag = _is_toc_chunk_fast(chunk)
            garbled_flag = is_garbled_table_text(chunk.text)
            self._chunk_is_toc[chunk.chunk_id] = toc_flag
            self._chunk_is_garbled[chunk.chunk_id] = garbled_flag
            if toc_flag or garbled_flag:
                continue
            self._chunk_is_storage[chunk.chunk_id] = _is_storage_chunk(chunk)
            stems = tokenize_and_stem(f"{chunk.breadcrumb} {chunk.text}", strip_f_codes=True)
            tf = Counter(stems)
            self._chunk_tf[chunk.chunk_id] = tf
            self._chunk_stems[chunk.chunk_id] = set(tf.keys())
            self._chunk_bigrams[chunk.chunk_id] = {
                (stems[i], stems[i + 1]) for i in range(len(stems) - 1)
            }
            self._chunk_check_stems[chunk.chunk_id] = _extract_inspection_sentence_stems(chunk)
            doc_len = max(1, len(stems))
            self._chunk_len[chunk.chunk_id] = doc_len
            grp = chunk.engine_group
            self._doc_count_by_group[grp] += 1
            total_len_by_group[grp] += doc_len
            for st in tf:
                self._df_by_group[grp][st] += 1

        for grp in ("G1", "G2", "G3", "G4"):
            count = self._doc_count_by_group[grp]
            self._avg_len_by_group[grp] = total_len_by_group[grp] / max(1, count)

    @classmethod
    def from_index_dir(
        cls,
        index_dir: Path,
        registry: EngineCapabilityPort | None = None,
    ) -> BM25ManualRetriever:
        """Load an IndexStore snapshot from index_dir and initialize a retriever."""
        store = IndexStore.load(index_dir, verify_integrity=True)
        return cls(store=store, registry=registry)

    def _bm25_plus_score(
        self,
        chunk: EvidenceChunk,
        core_stems: Sequence[str],
        synonym_stems: Sequence[str],
        engine_group: EngineGroup,
    ) -> float:
        tf = self._chunk_tf.get(chunk.chunk_id)
        if not tf:
            return 0.0
        n_docs = max(1, self._doc_count_by_group[engine_group])
        avg_len = self._avg_len_by_group[engine_group]
        doc_len = self._chunk_len[chunk.chunk_id]
        df_map = self._df_by_group[engine_group]

        score = 0.0
        weighted_terms: list[tuple[str, float]] = [(s, 1.0) for s in core_stems]
        core_set = set(core_stems)
        weighted_terms.extend((s, 0.85) for s in synonym_stems if s not in core_set)

        for term, weight in weighted_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = df_map.get(term, 0)
            idf = math.log((n_docs + 1.0) / (df + 0.5))
            if idf < 0.05:
                idf = 0.05
            denom = freq + self._k1 * (1.0 - self._b + self._b * (doc_len / max(1.0, avg_len)))
            term_score = idf * (((freq * (self._k1 + 1.0)) / denom) + self._delta)
            score += weight * term_score

        # Reward exact adjacent-stem phrase collocations (e.g. "давление масла", "момент затяжки").
        if score > 0.0 and len(core_stems) >= 2:
            doc_bigrams = self._chunk_bigrams.get(chunk.chunk_id)
            if doc_bigrams:
                bigram_bonus = 0.0
                seen_bg: set[tuple[str, str]] = set()
                for idx in range(len(core_stems) - 1):
                    bg = (core_stems[idx], core_stems[idx + 1])
                    if bg in seen_bg or bg not in doc_bigrams:
                        continue
                    seen_bg.add(bg)
                    idf_a = max(0.05, math.log((n_docs + 1.0) / (df_map.get(bg[0], 0) + 0.5)))
                    idf_b = max(0.05, math.log((n_docs + 1.0) / (df_map.get(bg[1], 0) + 0.5)))
                    bigram_bonus += 0.45 * (idf_a + idf_b)
                    if len(seen_bg) >= 4:
                        break
                score += bigram_bonus

        # Demote storage/conservation sections unless the query explicitly asks about storage/conservation.
        if score > 0.0 and self._chunk_is_storage.get(chunk.chunk_id, False):
            if not (core_set & _STORAGE_QUERY_STEMS):
                score *= 0.50

        return score

    def _eligible_chunks(self, engine_model: str, engine_group: EngineGroup) -> list[EvidenceChunk]:
        eligible: list[EvidenceChunk] = []
        for chunk in self._store.get_chunks_for_group(engine_group):
            if not (chunk.provenance_verified and chunk.citation_eligible):
                continue
            if self._chunk_is_toc.get(chunk.chunk_id, False) or self._chunk_is_garbled.get(chunk.chunk_id, False):
                continue
            if engine_group == "G4":
                if check_g4_text_applicability(chunk.text, engine_model):
                    continue
            eligible.append(chunk)
        return eligible

    def _passes_coverage(
        self,
        chunk: EvidenceChunk,
        concept_groups: Sequence[set[str]],
        score: float,
        *,
        engine_group: EngineGroup | None = None,
    ) -> bool:
        if score <= 0.0:
            return False
        if not concept_groups:
            return True
        doc_stems = self._chunk_stems.get(chunk.chunk_id, set())
        matched = sum(1 for grp in concept_groups if grp & doc_stems)
        if matched == 0:
            return False
        total = len(concept_groups)
        if total == 1:
            return True
        if total == 2:
            return matched >= 1
        coverage_ratio = matched / total
        if engine_group is not None:
            df_map = self._df_by_group[engine_group]
            has_oov_concept = any(all(df_map.get(st, 0) == 0 for st in grp) for grp in concept_groups)
            if has_oov_concept and coverage_ratio < 0.55:
                return False
        return coverage_ratio >= 0.45 or (matched >= 2 and score >= 2.2)

    def _score_pool(
        self,
        pool: Sequence[EvidenceChunk],
        core_stems: Sequence[str],
        synonym_stems: Sequence[str],
        concept_groups: Sequence[set[str]],
        engine_group: EngineGroup,
        limit: int,
    ) -> list[EvidenceChunk]:
        scored: list[tuple[float, str, EvidenceChunk]] = []
        for chunk in pool:
            sc = self._bm25_plus_score(chunk, core_stems, synonym_stems, engine_group)
            if not self._passes_coverage(chunk, concept_groups, sc, engine_group=engine_group):
                continue
            scored.append((sc, chunk.chunk_id, chunk))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            chunk.model_copy(update={"score": round(sc, 4)})
            for sc, _, chunk in scored[:limit]
        ]

    def _score_pool_fault_aware(
        self,
        pool: Sequence[EvidenceChunk],
        core_stems: Sequence[str],
        synonym_stems: Sequence[str],
        concept_groups: Sequence[set[str]],
        fault_code: str,
        engine_group: EngineGroup,
        limit: int,
    ) -> list[EvidenceChunk]:
        """Score candidates for a diagnosed fault, prioritizing unit-relevant inspection procedures."""
        fault = _FAULT_BY_CODE.get(fault_code)
        if fault is None:
            return self._score_pool(pool, core_stems, synonym_stems, concept_groups, engine_group, limit)

        fault_q = f"{fault.title} {' '.join(_FAULT_SUBSYSTEM_KEYWORDS.get(fault_code, ()))}"
        fault_core = [
            st for st in tokenize_and_stem(fault_q, strip_f_codes=True) if st not in _ENGINE_NOISE_STEMS
        ]
        fault_syns = expand_synonyms(fault_q)
        fault_unit_stems = {
            st for st in (*fault_core, *fault_syns) if st not in _UNIT_STOP_STEMS and len(st) >= 3
        }
        specific_fault_stems = fault_unit_stems - _AMBIGUOUS_SUBSYSTEM_STEMS
        query_topic_stems = {
            st for st in core_stems if st not in _UNIT_STOP_STEMS and len(st) >= 3 and any(c.isalpha() for c in st)
        }

        scored: list[tuple[int, int, float, str, EvidenceChunk]] = []
        for chunk in pool:
            sc_orig = self._bm25_plus_score(chunk, core_stems, synonym_stems, engine_group)
            orig_ok = self._passes_coverage(chunk, concept_groups, sc_orig, engine_group=engine_group)

            doc_stems = self._chunk_stems.get(chunk.chunk_id, set())
            unit_hits = len(doc_stems & fault_unit_stems)
            specific_hits = len(doc_stems & specific_fault_stems)
            sc_fault = (
                self._bm25_plus_score(chunk, fault_core, fault_syns, engine_group)
                if unit_hits >= 1 and not self._chunk_is_toc.get(chunk.chunk_id, False)
                else 0.0
            )
            check_stems = self._chunk_check_stems.get(chunk.chunk_id, set())
            check_unit_overlap = len(check_stems & fault_unit_stems) if check_stems else 0

            fault_ok = (sc_fault > 0.0) and (
                unit_hits >= 2 or (unit_hits >= 1 and check_unit_overlap >= 1 and specific_hits >= 1)
            )
            if not orig_ok and not fault_ok:
                continue

            combined_score = max(sc_orig if orig_ok else 0.0, 0.90 * (sc_fault if fault_ok else 0.0))
            if orig_ok and fault_ok:
                combined_score += 0.15 * min(sc_orig, sc_fault)

            has_unit_check = 1 if check_unit_overlap >= 1 else 0
            # Keep procedural checks that also overlap the incoming ML query terms at the top.
            ml_overlap_tier = 1 if (not query_topic_stems or len(doc_stems & query_topic_stems) >= 2) else 0
            scored.append((has_unit_check, ml_overlap_tier, combined_score, chunk.chunk_id, chunk))

        scored.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
        return [
            chunk.model_copy(update={"score": round(sc, 4)})
            for _, _, sc, _, chunk in scored[:limit]
        ]

    def search(
        self,
        engine_model: str,
        query: str,
        fault_code: str | None = None,
        top_k: int = 6,
    ) -> RetrievalResult:
        """Search indexed manuals strictly locked to engine_model with 2-PDF sibling diversity."""
        canonical_engine = normalize_engine_model(engine_model)
        engine_group: EngineGroup = resolve_engine_group(canonical_engine)
        eff_top_k = max(1, int(top_k))
        index_version = self._store.manifest.index_version

        eligible = self._eligible_chunks(canonical_engine, engine_group)
        if not eligible:
            return RetrievalResult(
                engine_model=canonical_engine,
                engine_group=engine_group,
                query=query,
                index_version=index_version,
                chunks=[],
                conflicts=[],
                sibling_diversity_applied=False,
                coverage_refusal_reason="NO_ELIGIBLE_CHUNKS_FOR_ENGINE",
            )

        # Strip synthetic fault codes F01..F14 prior to tokenization and Layer-2 coverage scoring.
        stripped_query = strip_fault_codes(query)
        concept_groups = _build_concept_groups(stripped_query)
        core_stems = [
            st
            for st in tokenize_and_stem(stripped_query, strip_f_codes=True)
            if st not in _ENGINE_NOISE_STEMS
        ]
        synonym_stems = expand_synonyms(stripped_query)

        normalized_fault = fault_code.strip().upper() if fault_code and fault_code.strip() else None
        if not core_stems and normalized_fault:
            fault = _FAULT_BY_CODE.get(normalized_fault)
            if fault is not None:
                fallback_q = f"{fault.title} {fault.description}"
                core_stems = [
                    st
                    for st in tokenize_and_stem(fallback_q, strip_f_codes=True)
                    if st not in _ENGINE_NOISE_STEMS
                ]
                synonym_stems = expand_synonyms(fallback_q)
                concept_groups = _build_concept_groups(fallback_q)

        if not core_stems and not synonym_stems:
            return RetrievalResult(
                engine_model=canonical_engine,
                engine_group=engine_group,
                query=query,
                index_version=index_version,
                chunks=[],
                conflicts=[],
                sibling_diversity_applied=False,
                coverage_refusal_reason="EMPTY_QUERY_AFTER_NORMALIZATION",
            )

        use_fault_aware = bool(normalized_fault and normalized_fault in _FAULT_BY_CODE)
        if use_fault_aware:
            assert normalized_fault is not None
            primary = self._score_pool_fault_aware(
                eligible,
                core_stems,
                synonym_stems,
                concept_groups,
                normalized_fault,
                engine_group,
                limit=eff_top_k,
            )
        else:
            primary = self._score_pool(
                eligible,
                core_stems,
                synonym_stems,
                concept_groups,
                engine_group,
                limit=eff_top_k,
            )
        if not primary:
            return RetrievalResult(
                engine_model=canonical_engine,
                engine_group=engine_group,
                query=query,
                index_version=index_version,
                chunks=[],
                conflicts=[],
                sibling_diversity_applied=False,
                coverage_refusal_reason="LOW_LEXICAL_COVERAGE",
            )

        # 2-PDF sibling diversity slot for multi-manual engine groups (G1, G2).
        sibling_diversity_applied = False
        available_doc_ids = {ch.document_id for ch in eligible}
        present_doc_ids = {ch.document_id for ch in primary}
        selected = list(primary)

        if len(available_doc_ids) >= 2 and len(present_doc_ids) == 1:
            sibling_pool = [ch for ch in eligible if ch.document_id not in present_doc_ids]
            if use_fault_aware:
                assert normalized_fault is not None
                sibling_hits = self._score_pool_fault_aware(
                    sibling_pool,
                    core_stems,
                    synonym_stems,
                    concept_groups,
                    normalized_fault,
                    engine_group,
                    limit=2,
                )
            else:
                sibling_hits = self._score_pool(
                    sibling_pool,
                    core_stems,
                    synonym_stems,
                    concept_groups,
                    engine_group,
                    limit=2,
                )
            if sibling_hits:
                sibling_diversity_applied = True
                if eff_top_k == 1:
                    selected = [primary[0], sibling_hits[0]]
                else:
                    keep_primary = max(1, eff_top_k - len(sibling_hits))
                    seen_ids: set[str] = set()
                    merged: list[EvidenceChunk] = []
                    for ch in (*primary[:keep_primary], *sibling_hits):
                        if ch.chunk_id not in seen_ids:
                            seen_ids.add(ch.chunk_id)
                            merged.append(ch)
                    selected = merged[:eff_top_k]

        conflicts = _build_source_conflicts_from_chunks(selected, engine_model=canonical_engine)
        return RetrievalResult(
            engine_model=canonical_engine,
            engine_group=engine_group,
            query=query,
            index_version=index_version,
            chunks=selected,
            conflicts=conflicts,
            sibling_diversity_applied=sibling_diversity_applied,
            coverage_refusal_reason=None,
        )

    def get_page_text(self, document_id: str, pdf_page: int) -> IndexedPage | None:
        """Return the reconstructed IndexedPage for (document_id, pdf_page) if present."""
        return self._store.get_page(document_id, pdf_page)

    def get_index_manifest(self) -> IndexManifest:
        """Return the active snapshot IndexManifest."""
        return self._store.manifest
