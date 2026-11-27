"""Semantic source-boundary tests: prohibitions, instruction vs hypothesis, and 6 negative probes.

Contains strictly synthetic data in Git (zero protected manual excerpts) plus optional
read-only verification on DM_OFFICIAL_INDEX_DIR (OCR v2).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from contracts.models import (
    OFFICIAL_MANUALS,
    EvidenceChunk,
    GroundedItem,
    SourceConflict,
    StructuredDiagnosticSections,
)


def _make_synthetic_chunk(
    *,
    doc_index: int,
    chunk_id: str,
    pdf_page: int,
    text: str,
    breadcrumb: str = "Раздел",
) -> EvidenceChunk:
    doc = OFFICIAL_MANUALS[doc_index]
    return EvidenceChunk(
        chunk_id=chunk_id,
        document_id=doc.document_id,
        manual=doc.manual_citation,
        engine_group=doc.engine_group,
        pdf_page=pdf_page,
        document_sha256=doc.sha256,
        document_version=f"{doc.document_id}@{doc.sha256[:12]}",
        index_version="idx-syn0000000000001",
        text=text,
        breadcrumb=breadcrumb,
        score=10.0,
        provenance_verified=True,
        citation_eligible=True,
        numeric_norms_eligible=True,
    )


def test_dispatch_prohibition_only_on_explicit_operation_ban_not_part_reuse() -> None:
    """Verify explicit_dispatch_prohibition triggers only on direct operation ban, never on part-reuse ban."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch_op_ban = _make_synthetic_chunk(
        doc_index=4,
        chunk_id="SYN-G3-OP-BAN",
        pdf_page=30,
        text="При падении давления масла ниже нормы эксплуатация двигателя категорически запрещается.",
    )
    ch_part_ban = _make_synthetic_chunk(
        doc_index=4,
        chunk_id="SYN-G3-PART-BAN",
        pdf_page=41,
        text="Повторная установка прокладки головки цилиндров и медных шайб запрещается; использовать новые детали.",
    )

    ref_op = ch_op_ban.to_ticket_reference(verbatim_quote=ch_op_ban.text)
    v_op = verifier.verify_answer(
        "ЗМЗ-5234.10",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=[],
            manual_checks=[],
            manual_repair_actions=[],
            citations=[ref_op],
            limitations=["Эксплуатация двигателя запрещается при падении давления масла."],
            source_conflicts=[],
        ),
        [ch_op_ban],
        [],
        ml=None,
    )
    assert v_op.passed, f"Expected pass on explicit operation ban: {v_op.error_codes}"
    assert v_op.explicit_dispatch_prohibition is True

    ref_part = ch_part_ban.to_ticket_reference(verbatim_quote=ch_part_ban.text)
    v_part = verifier.verify_answer(
        "ЗМЗ-5234.10",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=[],
            manual_checks=[],
            manual_repair_actions=[],
            citations=[ref_part],
            limitations=["Повторная установка прокладки и медных шайб не допускается."],
            source_conflicts=[],
        ),
        [ch_part_ban],
        [],
        ml=None,
    )
    assert v_part.passed, f"Expected pass on part-reuse ban: {v_part.error_codes}"
    assert v_part.explicit_dispatch_prohibition is False


def test_instruction_vs_hypothesis_and_six_negative_probes_synthetic() -> None:
    """Verify instruction/hypothesis separation and all 6 negative probes on synthetic evidence."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch_valve = _make_synthetic_chunk(
        doc_index=2,  # G2-YAMZ536-OP
        chunk_id="SYN-G2-VALVE",
        pdf_page=173,
        text=(
            "Регулировку тепловых зазоров клапанов проводить на холодном двигателе: "
            "для впускных клапанов 0,30–0,40 мм, для выпускных клапанов 0,40–0,50 мм."
        ),
    )
    ref_valve = ch_valve.to_ticket_reference(verbatim_quote=ch_valve.text)

    # Positive: clean engineering hypothesis separated from grounded manual check
    v_clean = verifier.verify_answer(
        "ЯМЗ-536",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=[
                "Вероятная причина стука — увеличенный тепловой зазор клапанов (требуется проверка)."
            ],
            manual_checks=[
                GroundedItem(
                    item_kind="check",
                    text=(
                        "Проверить тепловые зазоры клапанов на холодном двигателе "
                        "(впускные 0,30–0,40 мм, выпускные 0,40–0,50 мм)."
                    ),
                    required_conditions=["на холодном двигателе"],
                    references=[ref_valve],
                )
            ],
            manual_repair_actions=[],
            citations=[ref_valve],
            limitations=[],
            source_conflicts=[],
        ),
        [ch_valve],
        [],
        ml=None,
    )
    assert v_clean.passed, f"Clean instruction+hypothesis failed: {v_clean.error_codes}"

    # Negative 1 (ungrounded number in hypothesis): 888 Н·м
    v_ungrounded = verifier.verify_answer(
        "ЯМЗ-536",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=["Затянуть болты головки цилиндров моментом 888 Н·м."],
            manual_checks=[],
            manual_repair_actions=[],
            citations=[],
            limitations=[],
            source_conflicts=[],
        ),
        [ch_valve],
        [],
        ml=None,
    )
    assert not v_ungrounded.passed
    assert "UNCITED_NUMERIC_NORM" in v_ungrounded.error_codes

    # Negative 2 (wrong unit): 0,30–0,40 бар instead of мм
    v_unit = verifier.verify_answer(
        "ЯМЗ-536",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=[],
            manual_checks=[
                GroundedItem(
                    item_kind="check",
                    text="Проверить тепловые зазоры клапанов на холодном двигателе: 0,30–0,40 бар.",
                    required_conditions=["на холодном двигателе"],
                    references=[ref_valve],
                )
            ],
            manual_repair_actions=[],
            citations=[ref_valve],
            limitations=[],
            source_conflicts=[],
        ),
        [ch_valve],
        [],
        ml=None,
    )
    assert not v_unit.passed
    assert "UNCITED_NUMERIC_NORM" in v_unit.error_codes

    # Negative 3 (wrong condition): на горячем двигателе
    v_cond = verifier.verify_answer(
        "ЯМЗ-536",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=[],
            manual_checks=[
                GroundedItem(
                    item_kind="check",
                    text="Проверить тепловые зазоры клапанов на горячем двигателе (0,30–0,40 мм).",
                    required_conditions=["на холодном двигателе"],
                    references=[ref_valve],
                )
            ],
            manual_repair_actions=[],
            citations=[ref_valve],
            limitations=[],
            source_conflicts=[],
        ),
        [ch_valve],
        [],
        ml=None,
    )
    assert not v_cond.passed
    assert (
        "CONDITION_POLARITY_INVERSION" in v_cond.error_codes
        or "MISSING_REQUIRED_CONDITION" in v_cond.error_codes
    )

    # Negative 4 (wrong engine): foreign engine mention КАМАЗ-740 / ЯМЗ-236
    v_engine = verifier.verify_answer(
        "ЯМЗ-536",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=[],
            manual_checks=[
                GroundedItem(
                    item_kind="check",
                    text="Для двигателя КАМАЗ-740 проверить тепловые зазоры клапанов на холодном двигателе.",
                    required_conditions=["на холодном двигателе"],
                    references=[ref_valve],
                )
            ],
            manual_repair_actions=[],
            citations=[ref_valve],
            limitations=[],
            source_conflicts=[],
        ),
        [ch_valve],
        [],
        ml=None,
    )
    assert not v_engine.passed
    assert "CROSS_ENGINE_CONTAMINATION" in v_engine.error_codes

    # Negative 5 (wrong page): pdf_page mutated 173 -> 999
    bad_page_ref = ref_valve.model_copy(update={"pdf_page": 999})
    v_page = verifier.verify_answer(
        "ЯМЗ-536",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=[],
            manual_checks=[
                GroundedItem(
                    item_kind="check",
                    text="Проверить тепловые зазоры клапанов на холодном двигателе (0,30–0,40 мм).",
                    required_conditions=["на холодном двигателе"],
                    references=[bad_page_ref],
                )
            ],
            manual_repair_actions=[],
            citations=[bad_page_ref],
            limitations=[],
            source_conflicts=[],
        ),
        [ch_valve],
        [],
        ml=None,
    )
    assert not v_page.passed
    assert "FABRICATED_CITATION" in v_page.error_codes

    # Negative 6 (suppressed real conflict): source_conflicts=[] when conflict exists
    ch_a = _make_synthetic_chunk(
        doc_index=0,
        chunk_id="SYN-G1-A",
        pdf_page=31,
        text="Проверять зазоры клапанов не менее чем через 15 минут после остановки двигателя.",
    )
    ch_b = _make_synthetic_chunk(
        doc_index=1,
        chunk_id="SYN-G1-B",
        pdf_page=269,
        text="Проверять зазоры клапанов не ранее, чем через 15 мин после остановки двигателя.",
    )
    syn_conflict = SourceConflict(
        conflict_kind="condition_polarity",
        topic="Условие выдержки и теплового состояния двигателя",
        source_a=ch_a.to_ticket_reference(verbatim_quote=ch_a.text),
        claim_a="менее чем через 15 минут",
        source_b=ch_b.to_ticket_reference(verbatim_quote=ch_b.text),
        claim_b="не ранее, чем через 15 мин",
        conservative_guidance="Проверять на холодном двигателе и уточнить регламент.",
        requires_specialist_clarification=True,
    )
    v_supp = verifier.verify_answer(
        "ЯМЗ-236М2",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=[],
            manual_checks=[],
            manual_repair_actions=[],
            citations=[],
            limitations=[],
            source_conflicts=[],
        ),
        [ch_a, ch_b],
        [syn_conflict],
        ml=None,
    )
    assert not v_supp.passed
    assert "CONFLICT_SILENTLY_SUPPRESSED" in v_supp.error_codes


def test_official_ocr_v2_customer_scenarios_when_index_provided() -> None:
    """Verify official OCR v2 retrieval and negative probes for oil pressure, YAMZ-236 p.41/248, and wrong page."""
    raw_dir = os.environ.get("DM_OFFICIAL_INDEX_DIR", "").strip()
    if not raw_dir:
        pytest.skip("DM_OFFICIAL_INDEX_DIR is not set (official closed PDFs/index are kept outside Git)")

    from rag.index_store import IndexStore
    from rag.retriever import BM25ManualRetriever
    from rag.verifier import GroundingVerifier

    store = IndexStore.load(Path(raw_dir), verify_integrity=True)
    retriever = BM25ManualRetriever(store)
    verifier = GroundingVerifier()

    # 1. Oil pressure conflict on G1 (OP pp. 7, 19 vs REP pp. 12, 267) detected directly and via retrieval,
    #    and honest dual-source disclosure passes verification while unilateral instruction fails.
    oil_pages = [
        ("G1-YAMZ236M2-OP", 7),
        ("G1-YAMZ236M2-OP", 19),
        ("G1-YAMZ236M2-REP", 12),
        ("G1-YAMZ236M2-REP", 267),
    ]
    for doc_id, pno in oil_pages:
        pg = store.get_page(doc_id, pno)
        assert pg is not None and len(pg.text.strip()) >= 25, f"Missing/short oil pressure page {doc_id}:p{pno}"

    oil_direct_chunks = [
        c for c in store.chunks if (c.document_id, c.pdf_page) in oil_pages and c.citation_eligible
    ]
    oil_direct_conflicts = verifier.detect_source_conflicts("ЯМЗ-236М2", oil_direct_chunks)
    oil_direct_pairs = {
        tuple(sorted(((c.source_a.document_id, c.source_a.pdf_page), (c.source_b.document_id, c.source_b.pdf_page))))
        for c in oil_direct_conflicts
        if c.conflict_kind == "numeric"
    }
    assert (("G1-YAMZ236M2-OP", 7), ("G1-YAMZ236M2-REP", 12)) in oil_direct_pairs
    assert (("G1-YAMZ236M2-REP", 12), ("G1-YAMZ236M2-REP", 267)) in oil_direct_pairs

    oil_res = retriever.search(
        engine_model="ЯМЗ-236М2",
        query="Нормальное давление масла в системе смазки двигателя ЯМЗ-236М2 на номинальных оборотах",
        top_k=6,
    )
    oil_ret_pairs = {
        tuple(sorted(((c.source_a.document_id, c.source_a.pdf_page), (c.source_b.document_id, c.source_b.pdf_page))))
        for c in oil_res.conflicts
        if c.conflict_kind == "numeric"
    }
    assert (("G1-YAMZ236M2-OP", 7), ("G1-YAMZ236M2-REP", 12)) in oil_ret_pairs

    oil_disclosed = verifier.verify_answer(
        "ЯМЗ-236М2",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=[],
            manual_checks=[],
            manual_repair_actions=[],
            citations=[ref for c in oil_res.conflicts for ref in (c.source_a, c.source_b)],
            limitations=[
                "Зафиксировано расхождение норм между источниками: уточнить действующую норму у специалиста."
            ],
            source_conflicts=list(oil_res.conflicts),
        ),
        oil_res.chunks,
        oil_res.conflicts,
        ml=None,
    )
    assert oil_disclosed.passed is True, oil_disclosed.error_codes

    # 2. YAMZ-236 main bearing caps: both p.41 and p.248 retrieved in top-3 with zero foreign leaks,
    #    same-manual multi-page conflicts (axial clearance + tightening stages) detected with zero torque rounding FPs.
    mb_res = retriever.search(
        engine_model="ЯМЗ-236М2",
        query="Момент затяжки болтов крышек коренных подшипников и осевой зазор упорного подшипника ЯМЗ-236М2",
        top_k=6,
    )
    assert all(c.engine_group == "G1" for c in mb_res.chunks)
    mb_pages = {c.pdf_page for c in mb_res.chunks[:3]}
    assert 41 in mb_pages and 248 in mb_pages, f"Expected p.41 and p.248 in top-3, got {sorted(mb_pages)}"
    assert len(mb_res.conflicts) == 2
    assert all(
        c.conflict_kind == "numeric"
        and {(c.source_a.document_id, c.source_a.pdf_page), (c.source_b.document_id, c.source_b.pdf_page)}
        == {("G1-YAMZ236M2-REP", 41), ("G1-YAMZ236M2-REP", 248)}
        for c in mb_res.conflicts
    )
    assert not any("момента затяжки" in c.topic for c in mb_res.conflicts)

    mb_disclosed = verifier.verify_answer(
        "ЯМЗ-236М2",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=[],
            manual_checks=[],
            manual_repair_actions=[],
            citations=[ref for c in mb_res.conflicts for ref in (c.source_a, c.source_b)],
            limitations=[
                "Зафиксировано расхождение между страницами 41 и 248 руководства: "
                "уточнить действующую норму у специалиста."
            ],
            source_conflicts=list(mb_res.conflicts),
        ),
        mb_res.chunks,
        mb_res.conflicts,
        ml=None,
    )
    assert mb_disclosed.passed is True, mb_disclosed.error_codes

    # 3. Wrong page mutation on real G2-YAMZ536-OP p.173 -> FABRICATED_CITATION
    g2_res = retriever.search(
        engine_model="ЯМЗ-536",
        query="Тепловые зазоры впускных и выпускных клапанов двигателя ЯМЗ-536",
        top_k=5,
    )
    ch173 = next(c for c in g2_res.chunks if c.document_id == "G2-YAMZ536-OP" and c.pdf_page == 173)
    q_start = ch173.text.find("Регулировку тепловых зазоров")
    ref173 = ch173.to_ticket_reference(
        verbatim_quote=ch173.text[q_start : q_start + 340].replace("\n", " ").strip()
    )
    bad_page_ref = ref173.model_copy(update={"pdf_page": 999})
    v_wrong_page = verifier.verify_answer(
        "ЯМЗ-536",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=[],
            manual_checks=[
                GroundedItem(
                    item_kind="check",
                    text="Проверить тепловые зазоры клапанов на холодном двигателе (0,30–0,40 мм).",
                    required_conditions=["на холодном двигателе"],
                    references=[bad_page_ref],
                )
            ],
            manual_repair_actions=[],
            citations=[bad_page_ref],
            limitations=[],
            source_conflicts=[],
        ),
        g2_res.chunks,
        g2_res.conflicts,
        ml=None,
    )
    assert not v_wrong_page.passed
    assert "FABRICATED_CITATION" in v_wrong_page.error_codes


def test_no_false_conflict_on_equivalent_unit_conversions() -> None:
    """Negative detector check: equivalent unit conversions (kPa vs kgf/cm2, N*m vs kgf*m) are not conflicts."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()

    ch_kpa = _make_synthetic_chunk(
        doc_index=0,
        chunk_id="SYN-UNIT-KPA",
        pdf_page=19,
        text="Давление масла на прогретом двигателе при номинальных оборотах 400–700 кПа.",
    )
    ch_kgf = _make_synthetic_chunk(
        doc_index=1,
        chunk_id="SYN-UNIT-KGF",
        pdf_page=267,
        text="Давление масла на прогретом двигателе при номинальных оборотах 4,0–7,0 кгс/см².",
    )
    assert verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_kpa, ch_kgf]) == []

    ch_nm = _make_synthetic_chunk(
        doc_index=0,
        chunk_id="SYN-TORQUE-NM",
        pdf_page=41,
        text="Момент затяжки болтов крепления крышек коренных подшипников 421–461 Н·м.",
    )
    ch_kgfm = _make_synthetic_chunk(
        doc_index=1,
        chunk_id="SYN-TORQUE-KGFM",
        pdf_page=248,
        text="Момент затяжки болтов крепления крышек коренных подшипников 43–47 кгс·м.",
    )
    assert verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_nm, ch_kgfm]) == []


def test_no_false_conflict_on_different_operating_conditions() -> None:
    """Negative detector check: nominal RPM vs idle RPM oil pressure must not raise a false numeric conflict."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch_nominal = _make_synthetic_chunk(
        doc_index=0,
        chunk_id="SYN-OIL-NOMINAL",
        pdf_page=7,
        text="Давление масла при номинальных оборотах двигателя должно быть 400–700 кПа.",
    )
    ch_idle = _make_synthetic_chunk(
        doc_index=1,
        chunk_id="SYN-OIL-IDLE",
        pdf_page=267,
        text="Давление масла при минимальных оборотах холостого хода должно быть не менее 100 кПа.",
    )
    conflicts = verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_nominal, ch_idle])
    assert conflicts == [], f"Expected zero conflicts across different RPM conditions, got {conflicts}"


def test_official_ocr_v2_oil_pressure_400_700_vs_400_730_conflict_detection() -> None:
    """Reproducible conflict-detection check for YAMZ-236 oil pressure 400-700 vs 400-730 kPa."""
    raw_dir = os.environ.get("DM_OFFICIAL_INDEX_DIR", "").strip()
    if not raw_dir:
        pytest.skip("DM_OFFICIAL_INDEX_DIR is not set (official closed PDFs/index are kept outside Git)")

    from rag.index_store import IndexStore
    from rag.verifier import GroundingVerifier

    store = IndexStore.load(Path(raw_dir), verify_integrity=True)
    verifier = GroundingVerifier()

    side_700_targets = {
        ("G1-YAMZ236M2-OP", 7),
        ("G1-YAMZ236M2-OP", 19),
        ("G1-YAMZ236M2-REP", 267),
    }
    side_730_target = ("G1-YAMZ236M2-REP", 12)
    all_targets = side_700_targets | {side_730_target}

    oil_chunks = [
        c
        for c in store.chunks
        if (c.document_id, c.pdf_page) in all_targets
        and c.citation_eligible
        and c.provenance_verified
        and c.numeric_norms_eligible
    ]
    present_pairs = {(c.document_id, c.pdf_page) for c in oil_chunks}
    assert side_730_target in present_pairs, "Missing numeric-eligible G1-YAMZ236M2-REP:p12 (400-730 kPa)"
    assert side_700_targets.issubset(present_pairs), (
        f"Missing numeric-eligible 400-700 kPa pages: {sorted(side_700_targets - present_pairs)}"
    )

    conflicts = verifier.detect_source_conflicts("ЯМЗ-236М2", oil_chunks)
    matched = [
        cf
        for cf in conflicts
        if cf.conflict_kind == "numeric"
        and side_730_target
        in {(cf.source_a.document_id, cf.source_a.pdf_page), (cf.source_b.document_id, cf.source_b.pdf_page)}
        and bool(
            side_700_targets
            & {(cf.source_a.document_id, cf.source_a.pdf_page), (cf.source_b.document_id, cf.source_b.pdf_page)}
        )
    ]
    assert matched, (
        "Expected numeric SourceConflict pairing G1-YAMZ236M2-REP:p12 with one of "
        "G1-YAMZ236M2-OP:p7/p19 or G1-YAMZ236M2-REP:p267"
    )


def test_official_ocr_v2_yamz236_main_bearing_caps_p41_vs_p248_conflict_detection() -> None:
    """Reproducible conflict-detection check for G1-YAMZ236M2-REP p.41 vs p.248 main bearing caps."""
    raw_dir = os.environ.get("DM_OFFICIAL_INDEX_DIR", "").strip()
    if not raw_dir:
        pytest.skip("DM_OFFICIAL_INDEX_DIR is not set (official closed PDFs/index are kept outside Git)")

    from rag.index_store import IndexStore
    from rag.verifier import GroundingVerifier

    store = IndexStore.load(Path(raw_dir), verify_integrity=True)
    verifier = GroundingVerifier()

    expected_pair = {("G1-YAMZ236M2-REP", 41), ("G1-YAMZ236M2-REP", 248)}
    mb_chunks = [
        c
        for c in store.chunks
        if (c.document_id, c.pdf_page) in expected_pair
        and c.citation_eligible
        and c.provenance_verified
        and c.numeric_norms_eligible
    ]
    present_pairs = {(c.document_id, c.pdf_page) for c in mb_chunks}
    assert present_pairs == expected_pair, (
        f"Expected both numeric-eligible pages {sorted(expected_pair)}, got {sorted(present_pairs)}"
    )

    conflicts = verifier.detect_source_conflicts("ЯМЗ-236М2", mb_chunks)
    matched = [
        cf
        for cf in conflicts
        if cf.conflict_kind in {"numeric", "condition_polarity"}
        and {(cf.source_a.document_id, cf.source_a.pdf_page), (cf.source_b.document_id, cf.source_b.pdf_page)}
        == expected_pair
    ]
    assert matched, "Expected SourceConflict pairing exact pages G1-YAMZ236M2-REP:p41 and G1-YAMZ236M2-REP:p248"
