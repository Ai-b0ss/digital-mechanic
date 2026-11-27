"""Engine-locked BM25+ manual retriever with OEM synonym expansion, sibling diversity, and conflict detection."""

from __future__ import annotations

import math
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
    normalize_for_matching,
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


def _build_source_conflicts_from_chunks(chunks: Sequence[EvidenceChunk]) -> list[SourceConflict]:
    raw_items = [(c.document_id, c.engine_group, c.text) for c in chunks]
    raw_matches = find_raw_source_conflicts(raw_items)
    conflicts: list[SourceConflict] = []
    for match in raw_matches:
        ch_a = chunks[match.index_a]
        ch_b = chunks[match.index_b]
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
        self._chunk_len: dict[str, int] = {}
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
            stems = tokenize_and_stem(f"{chunk.breadcrumb} {chunk.text}", strip_f_codes=True)
            tf = Counter(stems)
            self._chunk_tf[chunk.chunk_id] = tf
            self._chunk_stems[chunk.chunk_id] = set(tf.keys())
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
        return score

    def _eligible_chunks(self, engine_model: str, engine_group: EngineGroup) -> list[EvidenceChunk]:
        eligible: list[EvidenceChunk] = []
        for chunk in self._store.get_chunks_for_group(engine_group):
            if not (chunk.provenance_verified and chunk.citation_eligible):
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
            if not self._passes_coverage(chunk, concept_groups, sc):
                continue
            scored.append((sc, chunk.chunk_id, chunk))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            chunk.model_copy(update={"score": round(sc, 4)})
            for sc, _, chunk in scored[:limit]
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

        if not core_stems and fault_code:
            fault = _FAULT_BY_CODE.get(fault_code.strip().upper())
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

        conflicts = _build_source_conflicts_from_chunks(selected)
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
