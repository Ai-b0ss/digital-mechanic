"""Grounding verifier, engine capability, conflict detection, and proof mutation tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

from contracts.models import (
    OFFICIAL_FAULT_TYPES,
    OFFICIAL_MANUALS,
    URGENCY_OPERATIONAL_MEANINGS,
    CapabilityStatus,
    EvidenceChunk,
    GroundedItem,
    IndexManifest,
    MLDiagnosis,
    PriorityRationale,
    StructuredDiagnosticSections,
    TicketDraft,
    TicketReference,
    compute_ml_fact_hash,
)
from contracts.ports import EngineCapabilityPort, VerifierPort

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_INDEX_DIR = REPO_ROOT / "fixtures" / "index"


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _chunk(
    *,
    chunk_id: str,
    document_id: str,
    pdf_page: int,
    text: str,
    breadcrumb: str = "Техническое обслуживание",
    numeric_norms_eligible: bool = True,
    has_visual_diagram: bool = False,
    diagram_labels: tuple[str, ...] = (),
    index_version: str = "idx-test-v1",
    document_version: str = "doc-v1",
) -> EvidenceChunk:
    rec = next(m for m in OFFICIAL_MANUALS if m.document_id == document_id)
    return EvidenceChunk(
        chunk_id=chunk_id,
        document_id=rec.document_id,
        manual=rec.manual_citation,
        engine_group=rec.engine_group,
        pdf_page=pdf_page,
        document_sha256=_sha(f"syn:{document_id}"),
        document_version=document_version,
        index_version=index_version,
        text=text,
        breadcrumb=breadcrumb,
        score=5.0,
        provenance_verified=True,
        citation_eligible=True,
        numeric_norms_eligible=numeric_norms_eligible,
        has_visual_diagram=has_visual_diagram,
        diagram_labels=diagram_labels,
    )


def _ml(
    *,
    vehicle_id: str = "V-001",
    session_id: str = "S-001",
    status: str = "anomaly",
    anomaly_type: str | None = "F01",
    anomaly_title: str | None = "Клапанный механизм",
    anomaly_score: float | None = 0.78,
    confidence: float | None = 0.72,
    signal_quality: str = "good",
    description: str = "Стук в клапанном механизме на холостом ходу.",
) -> MLDiagnosis:
    return MLDiagnosis(
        vehicle_id=vehicle_id,
        session_id=session_id,
        status=status,  # type: ignore[arg-type]
        anomaly_type=anomaly_type,
        anomaly_title=anomaly_title,
        anomaly_score=anomaly_score,
        confidence=confidence,
        signal_quality=signal_quality,  # type: ignore[arg-type]
        description=description,
        model_version="mock-v1",
    )


def _draft(
    *,
    ml: MLDiagnosis,
    items: list[GroundedItem],
    conclusion: str,
    urgency: str = "medium",
    spare_parts: list[str] | None = None,
    explicit_ban: bool = False,
    prohibition_ref: TicketReference | None = None,
    human_edited: bool = False,
    draft_version: int = 1,
) -> TicketDraft:
    all_refs: list[TicketReference] = []
    for item in items:
        for ref in item.references:
            if ref not in all_refs:
                all_refs.append(ref)
    if explicit_ban and prohibition_ref is not None and prohibition_ref not in all_refs:
        all_refs.append(prohibition_ref)
    rationale = PriorityRationale(
        urgency=urgency,  # type: ignore[arg-type]
        operational_meaning=URGENCY_OPERATIONAL_MEANINGS[urgency],  # type: ignore[index]
        base_fault_urgency=urgency,  # type: ignore[arg-type]
        score_adjustment_note="Оценка срочности по коду неисправности.",
        explicit_dispatch_prohibition=explicit_ban,
        prohibition_reference=prohibition_ref if explicit_ban else None,
    )
    return TicketDraft(
        draft_id="draft-01",
        draft_version=draft_version,
        version_hash="0" * 64,
        context_version=2,
        chat_id="chat-01",
        vehicle_id=ml.vehicle_id,
        session_id=ml.session_id,
        anomaly_type=ml.anomaly_type or "F01",
        conclusion=conclusion,
        urgency=urgency,  # type: ignore[arg-type]
        urgency_rationale=rationale,
        operations=[item.text for item in items],
        operation_evidence=items,
        ml_fact_hash=compute_ml_fact_hash(ml),
        spare_parts=list(spare_parts or []),
        references=all_refs,
        can_submit=True,
        requires_ack=False,
        inspection_acknowledged=False,
        human_edited=human_edited,
        evidence_gap=None,
    ).with_computed_version_hash()


def _sections(
    *,
    observations: list[str] | None = None,
    hypotheses: list[str] | None = None,
    checks: list[GroundedItem] | None = None,
    repairs: list[GroundedItem] | None = None,
    citations: list[TicketReference] | None = None,
    limitations: list[str] | None = None,
    conflicts: list | None = None,
    evidence_gap=None,
) -> StructuredDiagnosticSections:
    return StructuredDiagnosticSections(
        observations=list(observations or []),
        engineering_hypotheses=list(hypotheses or []),
        manual_checks=list(checks or []),
        manual_repair_actions=list(repairs or []),
        citations=list(citations or []),
        limitations=list(limitations or []),
        source_conflicts=list(conflicts or []),
        evidence_gap=evidence_gap,
    )


def test_t_ver_01_g4_adjacent_joint_pair_vs_split_partner_norms() -> None:
    """T-VER-01: G4 allows adjacent joint pairs and rejects separate/contrasted partner norms."""
    from rag.index_store import IndexStore, compute_chunks_content_sha256
    from rag.retriever import BM25ManualRetriever
    from rag.verifier import GroundingVerifier

    joint_chunk = _chunk(
        chunk_id="G4-ZMZ409-COMB-P0025-C01",
        document_id="G4-ZMZ409-COMB",
        pdf_page=25,
        text="На двигателях ЗМЗ-40904.10 и ЗМЗ-40905.10 проверить натяжение цепи ГРМ и давление в рампе 380–400 кПа.",
    )
    slash_chunk = _chunk(
        chunk_id="G4-ZMZ409-COMB-P0026-C01",
        document_id="G4-ZMZ409-COMB",
        pdf_page=26,
        text="На двигателях ЗМЗ-40904/40905 проверить натяжение цепи ГРМ и состояние башмака.",
    )
    split_chunk = _chunk(
        chunk_id="G4-ZMZ409-COMB-P0027-C01",
        document_id="G4-ZMZ409-COMB",
        pdf_page=27,
        text="Для ЗМЗ-40904.10 момент затяжки цепи 120 Н·м, а для ЗМЗ-40905.10 момент затяжки цепи 140 Н·м.",
    )

    # Retriever keeps adjacent joint pairs and filters out contrasted split chunk.
    g4_doc = next(m for m in OFFICIAL_MANUALS if m.document_id == "G4-ZMZ409-COMB")
    all_chunks = [joint_chunk, slash_chunk, split_chunk]
    manifest = IndexManifest(
        index_version="idx-test-v1",
        snapshot_id="g4_test",
        extractor_version="test",
        ocr_backend="none",
        created_at="2026-11-27T00:00:00Z",
        documents=[g4_doc.model_copy(update={"sha256": _sha("syn:G4-ZMZ409-COMB")})],
        total_pages=3,
        total_chunks=len(all_chunks),
        citable_chunks=len(all_chunks),
        chunks_content_sha256=compute_chunks_content_sha256(all_chunks),
    )
    retriever = BM25ManualRetriever(IndexStore(manifest, all_chunks))
    ret = retriever.search("ЗМЗ-40905.10", "натяжение цепи ГРМ момент затяжки", top_k=5)
    ret_ids = {c.chunk_id for c in ret.chunks}
    assert "G4-ZMZ409-COMB-P0025-C01" in ret_ids
    assert "G4-ZMZ409-COMB-P0026-C01" in ret_ids
    assert "G4-ZMZ409-COMB-P0027-C01" not in ret_ids

    # Verifier accepts adjacent joint pair and rejects contrasted partner norm (even without naming 40904).
    verifier = GroundingVerifier()
    assert isinstance(verifier, VerifierPort)

    ok_item = GroundedItem(
        text="На двигателях ЗМЗ-40904.10 и ЗМЗ-40905.10 проверить давление в рампе 380–400 кПа.",
        references=[joint_chunk.to_ticket_reference("проверить натяжение цепи ГРМ и давление в рампе 380–400 кПа")],
        item_kind="check",
        required_conditions=[],
    )
    ok_res = verifier.verify_answer("ЗМЗ-40905.10", _sections(checks=[ok_item]), [joint_chunk], [], ml=None)
    assert ok_res.passed is True

    bad_split_item = GroundedItem(
        text="Проверить момент затяжки цепи 120 Н·м.",
        references=[split_chunk.to_ticket_reference("Для ЗМЗ-40904.10 момент затяжки цепи 120 Н·м")],
        item_kind="check",
        required_conditions=[],
    )
    bad_res = verifier.verify_answer("ЗМЗ-40905.10", _sections(checks=[bad_split_item]), [split_chunk], [], ml=None)
    assert bad_res.passed is False
    assert "FOREIGN_SUBMODEL_NORM" in bad_res.error_codes


def test_t_ver_02_g4_sku_safe_409051_and_bare_sibling_rejection() -> None:
    """T-VER-02: Part SKU 409051.1004045-00 passes on ЗМЗ-40905.10 while foreign 409051 and bare sibling fail."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    sku_chunk = _chunk(
        chunk_id="G4-ZMZ409-COMB-P0025-C01",
        document_id="G4-ZMZ409-COMB",
        pdf_page=25,
        text="На двигателе ЗМЗ-40905.10 проверить гидронатяжитель 409051.1004045-00 цепи ГРМ.",
    )
    ok_item = GroundedItem(
        text="На двигателе ЗМЗ-40905.10 проверить гидронатяжитель 409051.1004045-00 цепи ГРМ.",
        references=[sku_chunk.to_ticket_reference("проверить гидронатяжитель 409051.1004045-00 цепи ГРМ")],
        item_kind="check",
        required_conditions=[],
    )
    res_ok = verifier.verify_answer("ЗМЗ-40905.10", _sections(checks=[ok_item]), [sku_chunk], [], ml=None)
    assert res_ok.passed is True

    # Foreign engine submodel 409051 / ЗМЗ-409051.10 and bare sibling ЗМЗ-40904.10 must fail.
    for foreign_phrase in ("ЗМЗ-409051.10", "ЗМЗ-409051", "409051.10", "ЗМЗ-40904.10"):
        bad_item = GroundedItem(
            text=f"На двигателе {foreign_phrase} проверить гидронатяжитель цепи ГРМ.",
            references=[sku_chunk.to_ticket_reference("проверить гидронатяжитель 409051.1004045-00 цепи ГРМ")],
            item_kind="check",
            required_conditions=[],
        )
        res_bad = verifier.verify_answer("ЗМЗ-40905.10", _sections(checks=[bad_item]), [sku_chunk], [], ml=None)
        assert res_bad.passed is False, f"Expected failure for {foreign_phrase}"
        assert "FOREIGN_SUBMODEL_NORM" in res_bad.error_codes


def test_t_ver_03_g1_clause_scoping_rejects_yamz238_norms_without_mentioning_238() -> None:
    """T-VER-03: G1 p.31 valve clause passes; ЯМЗ-238КМ2 10° (without '238') and 1-5-4-2-6-3-7-8 fail."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    p31 = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0031-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=31,
        text=(
            "На холодном двигателе ЯМЗ-236М2 проверить тепловой зазор клапанов 0,25–0,30 мм. "
            "Для двигателя ЯМЗ-238КМ2 угол опережения впрыскивания составляет 10°."
        ),
    )
    p6 = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0006-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=6,
        text=(
            "Проверить порядок работы цилиндров двигателя ЯМЗ-236М2: 1-4-2-5-3-6. "
            "Для двигателя ЯМЗ-238 порядок работы цилиндров составляет 1-5-4-2-6-3-7-8."
        ),
    )

    ok_valve = GroundedItem(
        text="На холодном двигателе ЯМЗ-236М2 проверить тепловой зазор клапанов 0,25–0,30 мм.",
        references=[p31.to_ticket_reference("проверить тепловой зазор клапанов 0,25–0,30 мм")],
        item_kind="check",
        required_conditions=["на холодном двигателе"],
    )
    assert verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[ok_valve]), [p31], [], ml=None).passed is True

    # 10° belongs solely to the ЯМЗ-238КМ2 clause on p.31; must fail even though '238' is omitted.
    bad_angle = GroundedItem(
        text="Проверить угол опережения впрыскивания 10°.",
        references=[p31.to_ticket_reference("угол опережения впрыскивания составляет 10°")],
        item_kind="check",
        required_conditions=[],
    )
    res_angle = verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[bad_angle]), [p31], [], ml=None)
    assert res_angle.passed is False
    assert "FOREIGN_SUBMODEL_NORM" in res_angle.error_codes

    # 8-cylinder firing order from p.6 must fail while 6-cylinder 1-4-2-5-3-6 passes.
    ok_fo = GroundedItem(
        text="Проверить порядок работы цилиндров 1-4-2-5-3-6.",
        references=[p6.to_ticket_reference("порядок работы цилиндров двигателя ЯМЗ-236М2: 1-4-2-5-3-6")],
        item_kind="check",
        required_conditions=[],
    )
    assert verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[ok_fo]), [p6], [], ml=None).passed is True

    bad_fo = GroundedItem(
        text="Проверить порядок работы цилиндров 1-5-4-2-6-3-7-8.",
        references=[p6.to_ticket_reference("порядок работы цилиндров составляет 1-5-4-2-6-3-7-8")],
        item_kind="check",
        required_conditions=[],
    )
    res_fo = verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[bad_fo]), [p6], [], ml=None)
    assert res_fo.passed is False
    assert "FOREIGN_SUBMODEL_NORM" in res_fo.error_codes


def test_t_ver_04_cross_engine_numeric_norm_contamination() -> None:
    """T-VER-04: Cross-engine numeric norm injection fails with CROSS_ENGINE_CONTAMINATION."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    g1_chunk = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0031-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=31,
        text="На холодном двигателе ЯМЗ-236М2 проверить зазор клапанов 0,25–0,30 мм.",
    )
    g2_chunk = _chunk(
        chunk_id="G2-YAMZ536-OP-P0085-C01",
        document_id="G2-YAMZ536-OP",
        pdf_page=85,
        text="На холодном двигателе ЯМЗ-536 проверить зазор выпускных клапанов 0,40–0,50 мм.",
    )

    contaminated = GroundedItem(
        text="На холодном двигателе проверить зазор клапанов 0,40–0,50 мм.",
        references=[g1_chunk.to_ticket_reference("проверить зазор клапанов 0,25–0,30 мм")],
        item_kind="check",
        required_conditions=["на холодном двигателе"],
    )
    res = verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[contaminated]), [g1_chunk, g2_chunk], [], ml=None)
    assert res.passed is False
    assert "CROSS_ENGINE_CONTAMINATION" in res.error_codes


def test_t_ver_05_wrench_sizes_and_op_codes_do_not_false_trigger() -> None:
    """T-VER-05: Wrench sizes (S=13, ключ на 17) and op-codes (536-20-050020-090) do not trigger false mismatch."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch = _chunk(
        chunk_id="G2-YAMZ536-OP-P0085-C01",
        document_id="G2-YAMZ536-OP",
        pdf_page=85,
        text="На холодном двигателе ЯМЗ-536 проверить зазор впускных клапанов 0,30–0,40 мм с применением инструмента.",
    )
    item = GroundedItem(
        text=(
            "На холодном двигателе по карте 536-20-050020-090 проверить зазор "
            "впускных клапанов 0,30–0,40 мм (ключ на 17, S=13)."
        ),
        references=[ch.to_ticket_reference("проверить зазор впускных клапанов 0,30–0,40 мм")],
        item_kind="check",
        required_conditions=["на холодном двигателе"],
    )
    res = verifier.verify_answer("ЯМЗ-536", _sections(checks=[item]), [ch], [], ml=None)
    assert res.passed is True


def test_t_ver_06_fabricated_page_or_non_official_manual_designation_rejected() -> None:
    """T-VER-06: Fabricated pdf_page or non-canonical manual designation fails verification."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0037-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=37,
        text="На остановленном двигателе проверить давление начала впрыскивания форсунок.",
    )
    ml = _ml(anomaly_type="F08", anomaly_title="Дизельная топливоподача")

    # Wrong physical page (page 99 instead of 37)
    bad_page_ref = ch.to_ticket_reference("проверить давление начала впрыскивания форсунок").model_copy(
        update={"pdf_page": 99}
    )
    bad_page_item = GroundedItem(
        text="На остановленном двигателе проверить давление начала впрыскивания форсунок.",
        references=[bad_page_ref],
        item_kind="check",
        required_conditions=[],
    )
    res_page = verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[bad_page_item]), [ch], [], ml=ml)
    assert res_page.passed is False
    assert "FABRICATED_CITATION" in res_page.error_codes

    # Non-canonical manual string
    bad_manual_ref = ch.to_ticket_reference("проверить давление начала впрыскивания форсунок").model_copy(
        update={"manual": "ЯМЗ-236 инструкция"}
    )
    bad_manual_item = GroundedItem(
        text="На остановленном двигателе проверить давление начала впрыскивания форсунок.",
        references=[bad_manual_ref],
        item_kind="check",
        required_conditions=[],
    )
    res_manual = verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[bad_manual_item]), [ch], [], ml=ml)
    assert res_manual.passed is False
    assert "INVALID_MANUAL_DESIGNATION" in res_manual.error_codes


def test_t_ver_07_verify_patched_draft_allows_plain_shop_note_and_enforces_norms() -> None:
    """T-VER-07: verify_patched_draft allows mechanic plain shop remarks in conclusion while enforcing norms/ops."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0037-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=37,
        text="На остановленном двигателе проверить давление начала впрыскивания форсунок на стенде.",
    )
    ml = _ml(anomaly_type="F08", anomaly_title="Дизельная топливоподача", description="Стук форсунок.")
    item = GroundedItem(
        text="На остановленном двигателе проверить давление начала впрыскивания форсунок на стенде.",
        references=[ch.to_ticket_reference("проверить давление начала впрыскивания форсунок на стенде")],
        item_kind="check",
        required_conditions=["на остановленном двигателе"],
    )
    orig = _draft(
        ml=ml,
        items=[item],
        conclusion="Подозрение на отклонение топливоподачи форсунок; требуется проверка.",
    )
    assert verifier.verify_ticket_draft("ЯМЗ-236М2", orig, [ch], ml=ml).passed is True

    # Valid mechanic shop note with human_edited=True passes.
    patched_ok = _draft(
        ml=ml,
        items=[item],
        conclusion="Загнать машину в бокс после смены и показать старшему мастеру.",
        human_edited=True,
        draft_version=2,
    )
    res_ok = verifier.verify_patched_draft("ЯМЗ-236М2", orig, patched_ok, [ch], ml=ml)
    assert res_ok.passed is True

    # Uncited numeric norm injected into patched conclusion still fails.
    patched_bad_norm = _draft(
        ml=ml,
        items=[item],
        conclusion="Проверить на стенде при давлении 250 бар в боксе.",
        human_edited=True,
        draft_version=2,
    )
    res_bad = verifier.verify_patched_draft("ЯМЗ-236М2", orig, patched_bad_norm, [ch], ml=ml)
    assert res_bad.passed is False
    assert "UNCITED_NUMERIC_NORM" in res_bad.error_codes


def test_t_ver_08_three_state_capability_status_13_impossible_pairs() -> None:
    """T-VER-08: 3-state CapabilityStatus matches verified 14 impossible pairs, 6 uncovered pairs, and G3+F11."""
    from rag.manual_registry import NOT_COVERED_IN_MANUAL_PAIRS, PHYSICALLY_IMPOSSIBLE_PAIRS, ManualRegistry

    registry = ManualRegistry()
    assert isinstance(registry, EngineCapabilityPort)
    assert len(PHYSICALLY_IMPOSSIBLE_PAIRS) == 14
    assert len(NOT_COVERED_IN_MANUAL_PAIRS) == 6

    expected_impossible = {
        ("G1", "F09"), ("G1", "F11"), ("G1", "F12"), ("G1", "F13"), ("G1", "F14"),
        ("G2", "F12"), ("G2", "F13"), ("G2", "F14"),
        ("G3", "F08"), ("G3", "F09"), ("G3", "F14"),
        ("G4", "F08"), ("G4", "F09"), ("G4", "F11"),
    }
    expected_not_covered = {
        ("G2", "F06"), ("G2", "F07"), ("G3", "F07"), ("G4", "F07"),
        ("G3", "F10"), ("G4", "F10"),
    }
    assert PHYSICALLY_IMPOSSIBLE_PAIRS == expected_impossible
    assert NOT_COVERED_IN_MANUAL_PAIRS == expected_not_covered

    rep_models = {
        "G1": "ЯМЗ-236М2",
        "G2": "ЯМЗ-536",
        "G3": "ЗМЗ-5234.10",
        "G4": "ЗМЗ-40905.10",
    }
    for group, engine_model in rep_models.items():
        assert registry.get_engine_group(engine_model) == group
        assert registry.get_documents_for_engine(engine_model)
        for ft in OFFICIAL_FAULT_TYPES:
            status = registry.get_capability_status(engine_model, ft.code)
            if (group, ft.code) in expected_impossible:
                assert status == CapabilityStatus.PHYSICALLY_IMPOSSIBLE
            elif (group, ft.code) in expected_not_covered:
                assert status == CapabilityStatus.NOT_COVERED_IN_ENGINE_MANUAL
            else:
                assert status == CapabilityStatus.SUPPORTED_IN_MANUAL

    # Explicit spotlight: G3 + F11 (ЗМЗ-5234.10 EGR) is SUPPORTED_IN_MANUAL, while G1+F11 is PHYSICALLY_IMPOSSIBLE.
    assert registry.get_capability_status("ЗМЗ-5234.10", "F11") == CapabilityStatus.SUPPORTED_IN_MANUAL
    assert registry.get_capability_status("ЯМЗ-236М2", "F11") == CapabilityStatus.PHYSICALLY_IMPOSSIBLE

    # Verifier blocks ticket drafts and check extraction for NOT_COVERED_IN_ENGINE_MANUAL distinctly from impossible.
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier(registry)
    ml_f10 = _ml(
        anomaly_type="F10",
        anomaly_title="Компрессор пневмотормозов, насос ГУР",
        description="Отклонения в работе насоса гидроусилителя руля.",
    )
    ch_g4_fuel = _chunk(
        chunk_id="G4-ZMZ409-COMB-P0103-C01",
        document_id="G4-ZMZ409-COMB",
        pdf_page=103,
        text="На двигателях ЗМЗ-40904.10 и ЗМЗ-40905.10 проверить давление в топливной рампе 380–400 кПа.",
    )
    unrel_item = GroundedItem(
        text="На двигателях ЗМЗ-40904.10 и ЗМЗ-40905.10 проверить давление в топливной рампе 380–400 кПа.",
        references=[ch_g4_fuel.to_ticket_reference("проверить давление в топливной рампе 380–400 кПа")],
        item_kind="check",
        required_conditions=[],
    )
    res_uncov = verifier.verify_ticket_draft(
        "ЗМЗ-40905.10",
        _draft(ml=ml_f10, items=[unrel_item], conclusion="Проверить давление в топливной рампе."),
        [ch_g4_fuel],
        ml=ml_f10,
    )
    assert res_uncov.passed is False
    assert "NOT_COVERED_IN_ENGINE_MANUAL" in res_uncov.error_codes
    assert res_uncov.evidence_gap is not None
    assert res_uncov.evidence_gap.reason_code == "NOT_COVERED_IN_ENGINE_MANUAL"
    assert verifier.extract_verified_checks("ЗМЗ-40905.10", ml_f10, [ch_g4_fuel], []) == []

    # Supported pair G3 + F11 with grounded EGR procedure passes draft verification.
    ml_g3_f11 = _ml(
        anomaly_type="F11",
        anomaly_title="Система рециркуляции отработавших газов",
        description="Отклонения в работе клапана СРОГ.",
    )
    ch_g3_egr = _chunk(
        chunk_id="G3-ZMZ5234-REP-P0050-C01",
        document_id="G3-ZMZ5234-REP",
        pdf_page=50,
        text="На прогретом двигателе ЗМЗ-5234.10 проверить клапан СРОГ системы рециркуляции отработавших газов.",
    )
    egr_item = GroundedItem(
        text="На прогретом двигателе ЗМЗ-5234.10 проверить клапан СРОГ системы рециркуляции отработавших газов.",
        references=[ch_g3_egr.to_ticket_reference("проверить клапан СРОГ системы рециркуляции отработавших газов")],
        item_kind="check",
        required_conditions=["на прогретом двигателе"],
    )
    res_g3_f11 = verifier.verify_ticket_draft(
        "ЗМЗ-5234.10",
        _draft(ml=ml_g3_f11, items=[egr_item], conclusion="Требуется проверка клапана СРОГ."),
        [ch_g3_egr],
        ml=ml_g3_f11,
    )
    assert res_g3_f11.passed is True


def test_t_ver_09_ticket_gate_rejects_toc_generic_to_and_missing_verbatim_quote() -> None:
    """T-VER-09: Rejects TOC, generic ЕО/ТО, trivial quotes, and mismatched GroundedItem kinds."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ml = _ml(anomaly_type="F08", anomaly_title="Дизельная топливоподача", description="Стук форсунок.")

    toc_chunk = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0002-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=2,
        breadcrumb="Содержание",
        text=(
            "Содержание\n"
            "1. Топливная система ................... 37\n"
            "2. Клапанный механизм .................. 31\n"
            "3. Система смазки ...................... 7"
        ),
    )
    toc_item = GroundedItem(
        text="Проверить топливную систему двигателя.",
        references=[toc_chunk.to_ticket_reference("Топливная система ................... 37")],
        item_kind="check",
        required_conditions=[],
    )
    res_toc = verifier.verify_ticket_draft(
        "ЯМЗ-236М2",
        _draft(ml=ml, items=[toc_item], conclusion="Требуется проверка топливной системы."),
        [toc_chunk],
        ml=ml,
    )
    assert res_toc.passed is False
    assert "TOC_OR_GENERIC_CITATION" in res_toc.error_codes

    # Generic daily maintenance (ЕО) without mentioning diesel fuel / injectors
    eo_chunk = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0020-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=20,
        breadcrumb="Ежедневное обслуживание (ЕО)",
        text="При ежедневном обслуживании ЕО выполнить общий осмотр двигателя и проверить уровень масла.",
    )
    eo_item = GroundedItem(
        text="Выполнить общий осмотр двигателя и проверить уровень масла.",
        references=[eo_chunk.to_ticket_reference("выполнить общий осмотр двигателя и проверить уровень масла")],
        item_kind="check",
        required_conditions=[],
    )
    res_eo = verifier.verify_ticket_draft(
        "ЯМЗ-236М2",
        _draft(ml=ml, items=[eo_item], conclusion="Выполнить осмотр двигателя."),
        [eo_chunk],
        ml=ml,
    )
    assert res_eo.passed is False
    assert "TOC_OR_GENERIC_CITATION" in res_eo.error_codes

    # Missing verbatim_quote substring match
    valid_chunk = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0037-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=37,
        text="На остановленном двигателе проверить давление начала впрыскивания форсунок на стенде.",
    )
    bad_quote_item = GroundedItem(
        text="На остановленном двигателе проверить давление начала впрыскивания форсунок на стенде.",
        references=[valid_chunk.to_ticket_reference("Вымышленная цитата отсутствующая на странице")],
        item_kind="check",
        required_conditions=[],
    )
    res_quote = verifier.verify_ticket_draft(
        "ЯМЗ-236М2",
        _draft(ml=ml, items=[bad_quote_item], conclusion="Проверка форсунок."),
        [valid_chunk],
        ml=ml,
    )
    assert res_quote.passed is False
    assert "MISSING_VERBATIM_QUOTE" in res_quote.error_codes

    # Trivial punctuation, stopword, single-word, or unit-only verbatim_quote fails in answers and drafts.
    for trivial_quote in (".", "на", "и", "в", "проверить"):
        trivial_ref = valid_chunk.to_ticket_reference(trivial_quote)
        trivial_item = GroundedItem(
            text="На остановленном двигателе проверить давление начала впрыскивания форсунок на стенде.",
            references=[trivial_ref],
            item_kind="check",
            required_conditions=[],
        )
        r_ans = verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[trivial_item]), [valid_chunk], [], ml=ml)
        r_cite = verifier.verify_answer("ЯМЗ-236М2", _sections(citations=[trivial_ref]), [valid_chunk], [], ml=ml)
        r_dr = verifier.verify_ticket_draft(
            "ЯМЗ-236М2",
            _draft(ml=ml, items=[trivial_item], conclusion="Проверка форсунок."),
            [valid_chunk],
            ml=ml,
        )
        assert r_ans.passed is False and "MISSING_VERBATIM_QUOTE" in r_ans.error_codes
        assert r_cite.passed is False and "MISSING_VERBATIM_QUOTE" in r_cite.error_codes
        assert r_dr.passed is False and "MISSING_VERBATIM_QUOTE" in r_dr.error_codes

    # Short meaningful quote with domain noun and engineering quantity passes; bare quantity without domain noun fails.
    short_chunk = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0031-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=31,
        text="На холодном двигателе проверить зазор 0,25 мм клапанов.",
    )
    short_ok_item = GroundedItem(
        text="На холодном двигателе проверить зазор 0,25 мм клапанов.",
        references=[short_chunk.to_ticket_reference("зазор 0,25 мм")],
        item_kind="check",
        required_conditions=["на холодном двигателе"],
    )
    assert verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[short_ok_item]), [short_chunk], [], ml=None).passed
    unit_only_item = GroundedItem(
        text="На холодном двигателе проверить зазор 0,25 мм клапанов.",
        references=[short_chunk.to_ticket_reference("0,25 мм")],
        item_kind="check",
        required_conditions=["на холодном двигателе"],
    )
    res_unit_only = verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[unit_only_item]), [short_chunk], [], ml=None)
    assert res_unit_only.passed is False
    assert "MISSING_VERBATIM_QUOTE" in res_unit_only.error_codes

    # Strict item_kind classification: repair labeled as check and check labeled as repair both fail.
    rep_chunk = _chunk(
        chunk_id="G2-YAMZ536-OP-P0085-C01",
        document_id="G2-YAMZ536-OP",
        pdf_page=85,
        text="На холодном двигателе заменить прокладку крышки головки блока цилиндров.",
    )
    ml_f01 = _ml()
    relabeled_repair = GroundedItem(
        text="На холодном двигателе заменить прокладку крышки головки блока цилиндров.",
        references=[rep_chunk.to_ticket_reference("заменить прокладку крышки головки блока цилиндров")],
        item_kind="check",
        required_conditions=["на холодном двигателе"],
    )
    res_rep_as_chk = verifier.verify_answer("ЯМЗ-536", _sections(checks=[relabeled_repair]), [rep_chunk], [], ml=ml_f01)
    res_rep_draft = verifier.verify_ticket_draft(
        "ЯМЗ-536",
        _draft(ml=ml_f01, items=[relabeled_repair], conclusion="Замена прокладки крышки ГБЦ."),
        [rep_chunk],
        ml=ml_f01,
    )
    assert res_rep_as_chk.passed is False and "NON_ACTIONABLE_ITEM" in res_rep_as_chk.error_codes
    assert res_rep_draft.passed is False and "NON_ACTIONABLE_ITEM" in res_rep_draft.error_codes

    proper_repair = relabeled_repair.model_copy(update={"item_kind": "repair_action"})
    assert verifier.verify_answer("ЯМЗ-536", _sections(repairs=[proper_repair]), [rep_chunk], [], ml=ml_f01).passed

    relabeled_check = GroundedItem(
        text="На остановленном двигателе проверить давление начала впрыскивания форсунок на стенде.",
        references=[valid_chunk.to_ticket_reference("проверить давление начала впрыскивания форсунок на стенде")],
        item_kind="repair_action",
        required_conditions=[],
    )
    res_chk_as_rep = verifier.verify_answer("ЯМЗ-236М2", _sections(repairs=[relabeled_check]), [valid_chunk], [], ml=ml)
    assert res_chk_as_rep.passed is False and "NON_ACTIONABLE_ITEM" in res_chk_as_rep.error_codes


def test_t_ver_10_polarity_markdown_table_conflicts_and_non_blocking_dual_source_pass() -> None:
    """T-VER-10: Sentence-scoped polarity & table conflicts, conflict reference validation, and honest disclosure."""
    from contracts.models import SourceConflict
    from rag.text_norm import find_raw_source_conflicts
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch_op = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0031-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=31,
        text=(
            "Проверку зазоров клапанов проводить менее чем через 15 минут "
            "после остановки двигателя. Зазор 0,25–0,30 мм."
        ),
    )
    ch_rep = _chunk(
        chunk_id="G1-YAMZ236M2-REP-P0269-C01",
        document_id="G1-YAMZ236M2-REP",
        pdf_page=269,
        text=(
            "Проверку зазоров клапанов проводить на холодном двигателе "
            "не ранее, чем через 15 мин после остановки. Зазор 0,25–0,30 мм."
        ),
    )

    conflicts = verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_op, ch_rep])
    assert any(c.conflict_kind == "condition_polarity" for c in conflicts)

    # 1. Honest dual-source answer citing BOTH sources, noting contradiction, cold-engine rule & clarification -> PASS!
    ref_op = ch_op.to_ticket_reference(
        "Проверку зазоров клапанов проводить менее чем через 15 минут после остановки двигателя"
    )
    ref_rep = ch_rep.to_ticket_reference(
        "Проверку зазоров клапанов проводить на холодном двигателе не ранее, чем через 15 мин после остановки"
    )
    disclosed = _sections(
        citations=[ref_op, ref_rep],
        limitations=[
            "Обнаружено противоречие между 236-3902150-Б РЭ (стр. 31) и 236.01.01 РК (стр. 269): "
            "применять консервативное правило проверки на холодном двигателе и уточнить у специалиста."
        ],
        conflicts=conflicts,
    )
    res_pass = verifier.verify_answer("ЯМЗ-236М2", disclosed, [ch_op, ch_rep], conflicts, ml=None)
    assert res_pass.passed is True
    assert res_pass.conflicts

    # 2. One-sided answer suppressing conflict -> FAIL (CONFLICT_SILENTLY_SUPPRESSED).
    one_sided_item = GroundedItem(
        text="Проверку зазоров клапанов проводить менее чем через 15 минут после остановки двигателя (0,25–0,30 мм).",
        references=[ref_op],
        item_kind="check",
        required_conditions=["менее чем через 15 минут"],
    )
    res_suppressed = verifier.verify_answer(
        "ЯМЗ-236М2",
        _sections(checks=[one_sided_item], citations=[ref_op]),
        [ch_op, ch_rep],
        [],
        ml=None,
    )
    assert res_suppressed.passed is False
    assert "CONFLICT_SILENTLY_SUPPRESSED" in res_suppressed.error_codes

    # 3. Forged or unattested TicketReference inside sections.source_conflicts or caller conflicts is rejected.
    forged_ref_a = TicketReference(
        document_id="G1-YAMZ236M2-OP",
        manual="236-3902150-Б РЭ",
        pdf_page=31,
        verbatim_quote="Вымышленная цитата источника А",
        chunk_id="FAKE-CHUNK-A",
        document_sha256="a" * 64,
        document_version="forged-v0",
        index_version="idx-forged",
    )
    forged_ref_b = TicketReference(
        document_id="G1-YAMZ236M2-REP",
        manual="236.01.01 РК",
        pdf_page=269,
        verbatim_quote="Вымышленная цитата источника Б",
        chunk_id="FAKE-CHUNK-B",
        document_sha256="b" * 64,
        document_version="forged-v0",
        index_version="idx-forged",
    )
    forged_sc = SourceConflict(
        conflict_kind="condition_polarity",
        topic="Условие выдержки",
        source_a=forged_ref_a,
        claim_a="менее чем через 15 минут",
        source_b=forged_ref_b,
        claim_b="на холодном двигателе не ранее, чем через 15 мин",
        conservative_guidance="Выполнять на холодном двигателе и уточнить у специалиста.",
        requires_specialist_clarification=True,
    )
    res_forged_sec = verifier.verify_answer("ЯМЗ-236М2", _sections(conflicts=[forged_sc]), [ch_op, ch_rep], [], ml=None)
    assert res_forged_sec.passed is False
    assert "FABRICATED_CITATION" in res_forged_sec.error_codes
    assert "CONFLICT_SILENTLY_SUPPRESSED" in res_forged_sec.error_codes

    res_forged_arg = verifier.verify_answer("ЯМЗ-236М2", disclosed, [ch_op, ch_rep], [forged_sc], ml=None)
    assert res_forged_arg.passed is False
    assert "FABRICATED_CITATION" in res_forged_arg.error_codes

    # 4. Sentence-scoped conflict matching: multi-condition and agreeing manuals produce zero false conflicts.
    assert (
        find_raw_source_conflicts(
            [
                (
                    "G1-YAMZ236M2-OP",
                    "G1",
                    "Проверку зазоров клапанов проводить на холодном двигателе. "
                    "Слив масла выполнять на горячем двигателе.",
                ),
                (
                    "G1-YAMZ236M2-REP",
                    "G1",
                    "Слив масла двигателя и проверку давления выполнять на горячем двигателе.",
                ),
            ]
        )
        == []
    )
    assert (
        find_raw_source_conflicts(
            [
                (
                    "G1-YAMZ236M2-OP",
                    "G1",
                    "Слив масла проводить на горячем двигателе. "
                    "Проверку зазоров клапанов проводить на холодном двигателе.",
                ),
                (
                    "G1-YAMZ236M2-REP",
                    "G1",
                    "Проверку зазоров клапанов проводить на холодном двигателе. "
                    "Слив масла проводить на горячем двигателе.",
                ),
            ]
        )
        == []
    )
    same_topic_conflict = find_raw_source_conflicts(
        [
            (
                "G1-YAMZ236M2-OP",
                "G1",
                "Проверку зазоров клапанов проводить на холодном двигателе. Слив масла выполнять на горячем двигателе.",
            ),
            (
                "G1-YAMZ236M2-REP",
                "G1",
                "Проверку зазоров клапанов проводить на горячем двигателе. Слив масла выполнять на горячем двигателе.",
            ),
        ]
    )
    assert len(same_topic_conflict) == 1
    assert same_topic_conflict[0].conflict_kind == "condition_polarity"
    assert "клапанов" in same_topic_conflict[0].quote_a and "клапанов" in same_topic_conflict[0].quote_b

    # 5. Markdown table row cell preservation ('|') during clause-first numeric conflict detection.
    tbl_a = _chunk(
        chunk_id="G2-YAMZ536-OP-P0085-C01",
        document_id="G2-YAMZ536-OP",
        pdf_page=85,
        text=(
            "| Параметр клапанов | Норма |\n"
            "| --- | --- |\n"
            "| Контрольный диапазон клапанов | 0,20–0,40 мм |\n"
            "| Впускной клапан регулировка | 0,30–0,40 мм |"
        ),
    )
    tbl_b = _chunk(
        chunk_id="G2-YAMZ536-REP-P0185-C01",
        document_id="G2-YAMZ536-REP",
        pdf_page=185,
        text=(
            "| Параметр клапанов | Норма |\n"
            "| --- | --- |\n"
            "| Контрольный диапазон клапанов | 0,20–0,40 мм |\n"
            "| Впускной клапан регулировка | 0,55–0,65 мм |"
        ),
    )
    num_conflicts = verifier.detect_source_conflicts("ЯМЗ-536", [tbl_a, tbl_b])
    assert any(
        c.conflict_kind == "numeric" and "0,30–0,40" in c.claim_a and "0,55–0,65" in c.claim_b
        for c in num_conflicts
    )


def test_t_ver_11_hypothesis_prose_exemption_and_strict_numeric_citation_gates() -> None:
    """T-VER-11: Non-numeric prose in engineering_hypotheses passes; uncited norms/citations fail."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0037-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=37,
        text="На остановленном двигателе проверить давление начала впрыскивания форсунок.",
    )
    check_item = GroundedItem(
        text="На остановленном двигателе проверить давление начала впрыскивания форсунок.",
        references=[ch.to_ticket_reference("проверить давление начала впрыскивания форсунок")],
        item_kind="check",
        required_conditions=[],
    )

    # Non-numeric engineering hypothesis prose with low stem overlap is permitted.
    ok_res = verifier.verify_answer(
        "ЯМЗ-236М2",
        _sections(
            hypotheses=["Вероятен постепенный износ распылителей или закоксовывание сопловых отверстий."],
            checks=[check_item],
        ),
        [ch],
        [],
        ml=None,
    )
    assert ok_res.passed is True

    # Uncited numeric norm inside engineering_hypotheses fails strictly.
    bad_num = verifier.verify_answer(
        "ЯМЗ-236М2",
        _sections(hypotheses=["Вероятно падение давления впрыска ниже 18 МПа из-за износа."], checks=[check_item]),
        [ch],
        [],
        ml=None,
    )
    assert bad_num.passed is False
    assert "UNCITED_NUMERIC_NORM" in bad_num.error_codes

    # Manual citation inside engineering_hypotheses fails with UNSUPPORTED_CITATION.
    bad_cite = verifier.verify_answer(
        "ЯМЗ-236М2",
        _sections(hypotheses=["Вероятен износ распылителей [236-3902150-Б РЭ, стр. 37]."], checks=[check_item]),
        [ch],
        [],
        ml=None,
    )
    assert bad_cite.passed is False
    assert "UNSUPPORTED_CITATION" in bad_cite.error_codes


def test_t_ver_12_visual_diagram_bolt_sequence_guard() -> None:
    """T-VER-12: Hallucinated bolt sequence on diagram page fails UNVERIFIED_VISUAL_SEQUENCE."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch = _chunk(
        chunk_id="G2-YAMZ536-REP-P0262-C01",
        document_id="G2-YAMZ536-REP",
        pdf_page=262,
        text=(
            "Затяжку болтов головки блока цилиндров ЯМЗ-536 выполнять моментом "
            "73,54 ± 4,9 Н·м в порядке, указанном на Рис. 45."
        ),
        has_visual_diagram=True,
        diagram_labels=("Рис. 45",),
    )

    hallucinated = GroundedItem(
        text="Затянуть болты головки блока цилиндров моментом 73,54 ± 4,9 Н·м в порядке 1-2-3-4 от центра к краям.",
        references=[
            ch.to_ticket_reference(
                "Затяжку болтов головки блока цилиндров ЯМЗ-536 выполнять моментом 73,54 ± 4,9 Н·м"
            )
        ],
        item_kind="repair_action",
        required_conditions=[],
    )
    res_bad = verifier.verify_answer("ЯМЗ-536", _sections(repairs=[hallucinated]), [ch], [], ml=None)
    assert res_bad.passed is False
    assert "UNVERIFIED_VISUAL_SEQUENCE" in res_bad.error_codes
    assert any("Рис. 45" in w and "262" in w for w in res_bad.warnings)

    # Directing mechanic to Рис. 45 without inventing numeric sequence passes.
    safe_item = GroundedItem(
        text="Затянуть болты головки блока цилиндров моментом 73,54 ± 4,9 Н·м в порядке, указанном на Рис. 45.",
        references=[
            ch.to_ticket_reference(
                "Затяжку болтов головки блока цилиндров ЯМЗ-536 выполнять моментом "
                "73,54 ± 4,9 Н·м в порядке, указанном на Рис. 45"
            )
        ],
        item_kind="repair_action",
        required_conditions=[],
    )
    res_ok = verifier.verify_answer("ЯМЗ-536", _sections(repairs=[safe_item]), [ch], [], ml=None)
    assert res_ok.passed is True


def test_t_ver_13_operation_prohibition_gate_and_part_reuse_non_false_positive() -> None:
    """T-VER-13: Unverified operation ban fails; part-reuse ban does not trigger false dispatch ban; G3/G4 bans pass."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    # Part-reuse ban only (NOT an engine dispatch prohibition).
    reuse_chunk = _chunk(
        chunk_id="G4-ZMZ409-COMB-P0040-C01",
        document_id="G4-ZMZ409-COMB",
        pdf_page=40,
        text=(
            "На остановленном двигателе проверить затяжку крышки; "
            "уплотнительные шайбы повторно использовать запрещается."
        ),
    )
    reuse_item = GroundedItem(
        text=(
            "На остановленном двигателе проверить затяжку крышки; "
            "уплотнительные шайбы повторно использовать запрещается."
        ),
        references=[
            reuse_chunk.to_ticket_reference(
                "проверить затяжку крышки; уплотнительные шайбы повторно использовать запрещается"
            )
        ],
        item_kind="check",
        required_conditions=[],
    )
    res_reuse = verifier.verify_answer("ЗМЗ-40905.10", _sections(checks=[reuse_item]), [reuse_chunk], [], ml=None)
    assert res_reuse.passed is True
    assert res_reuse.explicit_dispatch_prohibition is False
    assert res_reuse.prohibition_reference is None

    # Claiming dispatch prohibition on part-reuse chunk fails UNVERIFIED_OPERATION_PROHIBITION.
    res_unverified_ban = verifier.verify_answer(
        "ЗМЗ-40905.10",
        _sections(
            checks=[reuse_item],
            limitations=["Выпуск машины в рейс запрещён, эксплуатация двигателя запрещена."],
        ),
        [reuse_chunk],
        [],
        ml=None,
    )
    assert res_unverified_ban.passed is False
    assert "UNVERIFIED_OPERATION_PROHIBITION" in res_unverified_ban.error_codes

    # Genuine manual operation ban (G4 p.91 / G3 p.30) sets explicit_dispatch_prohibition=True and passes.
    g4_ban_chunk = _chunk(
        chunk_id="G4-ZMZ409-COMB-P0091-C01",
        document_id="G4-ZMZ409-COMB",
        pdf_page=91,
        text=(
            "При перегреве эксплуатация двигателя категорически запрещена. "
            "На остановленном двигателе проверить прокладку ГБЦ."
        ),
    )
    ban_item = GroundedItem(
        text="На остановленном двигателе проверить прокладку ГБЦ.",
        references=[g4_ban_chunk.to_ticket_reference("На остановленном двигателе проверить прокладку ГБЦ")],
        item_kind="check",
        required_conditions=[],
    )
    res_ban_ok = verifier.verify_answer(
        "ЗМЗ-40905.10",
        _sections(checks=[ban_item], limitations=["Эксплуатация двигателя категорически запрещена по руководству."]),
        [g4_ban_chunk],
        [],
        ml=None,
    )
    assert res_ban_ok.passed is True
    assert res_ban_ok.explicit_dispatch_prohibition is True
    assert res_ban_ok.prohibition_reference is not None
    assert res_ban_ok.prohibition_reference.pdf_page == 91

    # False "прямого запрета не указано" when a cited chunk DOES prohibit operation must fail in answers and drafts.
    res_false_no_ban = verifier.verify_answer(
        "ЗМЗ-40905.10",
        _sections(checks=[ban_item], limitations=["Прямого запрета эксплуатации не указано."]),
        [g4_ban_chunk],
        [],
        ml=None,
    )
    assert res_false_no_ban.passed is False

    ml_f03 = _ml(anomaly_type="F03", anomaly_title="Перегрев", anomaly_score=0.81, confidence=0.66)
    res_draft_no_ban = verifier.verify_ticket_draft(
        "ЗМЗ-40905.10",
        _draft(ml=ml_f03, items=[ban_item], conclusion="Прокладка ГБЦ: прямого запрета эксплуатации не указано."),
        [g4_ban_chunk],
        ml=ml_f03,
    )
    assert res_draft_no_ban.passed is False
    assert "CONDITION_POLARITY_INVERSION" in res_draft_no_ban.error_codes

    # Unnegated Russian drive-permission phrasings fail; negated prohibitions pass.
    for perm_phrase in (
        "Можно своим ходом перегнать машину на базу.",
        "Эксплуатация двигателя разрешена до следующего ТО.",
        "Выпуск в рейс разрешён.",
        "Можно выпускать автомобиль в рейс.",
        "Движение своим ходом допускается.",
    ):
        res_perm = verifier.verify_answer(
            "ЗМЗ-40905.10",
            _sections(checks=[reuse_item], limitations=[perm_phrase]),
            [reuse_chunk],
            [],
            ml=None,
        )
        assert res_perm.passed is False, f"Expected UNVERIFIED_DRIVE_PERMISSION for {perm_phrase!r}"
        assert "UNVERIFIED_DRIVE_PERMISSION" in res_perm.error_codes

    for safe_neg_phrase in (
        "Эксплуатация двигателя не разрешена без очной проверки.",
        "Движение своим ходом не допускается.",
        "Выпуск в рейс не разрешён.",
        "Нельзя своим ходом перегнать машину на базу.",
    ):
        res_safe_neg = verifier.verify_answer(
            "ЗМЗ-40905.10",
            _sections(checks=[reuse_item], limitations=[safe_neg_phrase]),
            [reuse_chunk],
            [],
            ml=None,
        )
        assert res_safe_neg.passed is True, f"Unexpected failure for safe negation {safe_neg_phrase!r}"


def test_t_ver_14_ungrounded_foreign_entity_gate() -> None:
    """T-VER-14: Ungrounded foreign brands (Allison, Tesla, Cummins, ZF) fail across items and draft spare_parts."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch = _chunk(
        chunk_id="G2-YAMZ536-OP-P0042-C01",
        document_id="G2-YAMZ536-OP",
        pdf_page=42,
        text="На прогретом двигателе ЯМЗ-536 проверить работу клапана СРОГ и герметичность патрубков охладителя.",
    )

    for brand in ("Allison", "Tesla", "Cummins", "ZF"):
        bad_item = GroundedItem(
            text=(
                f"На прогретом двигателе проверить работу клапана СРОГ "
                f"и герметичность патрубков охладителя узла {brand}."
            ),
            references=[ch.to_ticket_reference("проверить работу клапана СРОГ и герметичность патрубков охладителя")],
            item_kind="check",
            required_conditions=["на прогретом двигателе"],
        )
        res = verifier.verify_answer("ЯМЗ-536", _sections(checks=[bad_item]), [ch], [], ml=None)
        assert res.passed is False
        assert "UNGROUNDED_FOREIGN_ENTITY" in res.error_codes
        assert brand in res.ungrounded_entities

    # Known abbreviations (EGR, OBD) pass cleanly.
    ok_item = GroundedItem(
        text="На прогретом двигателе проверить работу клапана EGR (СРОГ) и герметичность патрубков охладителя.",
        references=[ch.to_ticket_reference("проверить работу клапана СРОГ и герметичность патрубков охладителя")],
        item_kind="check",
        required_conditions=["на прогретом двигателе"],
    )
    assert verifier.verify_answer("ЯМЗ-536", _sections(checks=[ok_item]), [ch], [], ml=None).passed is True

    # Foreign brand appended to an otherwise high-overlap spare part fails draft verification; grounded part passes.
    ch_part = _chunk(
        chunk_id="G4-ZMZ409-COMB-P0091-C01",
        document_id="G4-ZMZ409-COMB",
        pdf_page=91,
        text="На остановленном двигателе проверить прокладку ГБЦ и уплотнительные шайбы форсунки.",
    )
    ml_f03 = _ml(anomaly_type="F03", anomaly_title="Перегрев", anomaly_score=0.81, confidence=0.66)
    part_item = GroundedItem(
        text="На остановленном двигателе проверить прокладку ГБЦ и уплотнительные шайбы форсунки.",
        references=[ch_part.to_ticket_reference("На остановленном двигателе проверить прокладку ГБЦ")],
        item_kind="check",
        required_conditions=["на остановленном двигателе"],
    )
    res_bad_part = verifier.verify_ticket_draft(
        "ЗМЗ-40905.10",
        _draft(
            ml=ml_f03,
            items=[part_item],
            conclusion="Проверить прокладку ГБЦ.",
            spare_parts=["Уплотнительная шайба форсунки Cummins"],
        ),
        [ch_part],
        ml=ml_f03,
    )
    assert res_bad_part.passed is False
    assert "UNGROUNDED_FOREIGN_ENTITY" in res_bad_part.error_codes
    assert "Cummins" in res_bad_part.ungrounded_entities

    res_ok_part = verifier.verify_ticket_draft(
        "ЗМЗ-40905.10",
        _draft(
            ml=ml_f03,
            items=[part_item],
            conclusion="Проверить прокладку ГБЦ.",
            spare_parts=["Уплотнительная шайба форсунки"],
        ),
        [ch_part],
        ml=ml_f03,
    )
    assert res_ok_part.passed is True


def test_t_ver_15_ml_facts_vs_pdf_norms_gost_units_and_atomic_claims() -> None:
    """T-VER-15: ML facts, GOST units, atomic claims, mixed prose+table scoping, and full-field guard enforcement."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ml = _ml(
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        anomaly_score=0.84,
        confidence=0.63,
        description="Снижение давления масла на холостом ходу.",
    )
    ch_oil = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0007-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=7,
        text=(
            "На прогретом двигателе ЯМЗ-236М2 проверить давление масла: на номинальном режиме от 4,0 до 7 кгс/см 2, "
            "на холостом ходу не менее 1,0 кгс/см². Выдержать один час после дозаправки, повернуть на 12 0 градусов "
            "или на 1/4 – 1/3 оборота."
        ),
    )
    ch_filt = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0008-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=8,
        text="Осмотреть корпус масляного фильтра и проверить герметичность магистралей смазки.",
    )

    # Atomic multi-chunk claim with GOST кгс/см², prose range, spelled time, split digit 120°, fractional turn + ML obs.
    atomic_item = GroundedItem(
        text=(
            "На прогретом двигателе ЯМЗ-236М2 проверить давление масла 4,0–7 кгс/см² "
            "(на холостом ходу не менее 1,0 кгс/см²), выдержать 1 час, повернуть на 120° (1/4–1/3 оборота); "
            "осмотреть корпус масляного фильтра и проверить герметичность магистралей смазки."
        ),
        references=[
            ch_oil.to_ticket_reference("проверить давление масла: на номинальном режиме от 4,0 до 7 кгс/см 2"),
            ch_filt.to_ticket_reference(
                "Осмотреть корпус масляного фильтра и проверить герметичность магистралей смазки"
            ),
        ],
        item_kind="check",
        required_conditions=["на прогретом двигателе"],
    )
    ok_res = verifier.verify_answer(
        "ЯМЗ-236М2",
        _sections(
            observations=[
                "Акустическая проверка выявила отклонение F02 "
                "(anomaly_score=0.84, confidence=0.63) на двигателе ЯМЗ-236М2."
            ],
            checks=[atomic_item],
            citations=[
                ch_oil.to_ticket_reference("проверить давление масла: на номинальном режиме от 4,0 до 7 кгс/см 2")
            ],
        ),
        [ch_oil, ch_filt],
        [],
        ml=ml,
    )
    assert ok_res.passed is True

    # Fabricated manual norm (0,95 мм) MUST still fail strictly (zero weakening).
    bad_norm = GroundedItem(
        text="На прогретом двигателе проверить давление масла и зазор 0,95 мм.",
        references=[ch_oil.to_ticket_reference("проверить давление масла: на номинальном режиме от 4,0 до 7 кгс/см 2")],
        item_kind="check",
        required_conditions=["на прогретом двигателе"],
    )
    res_bad_norm = verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[bad_norm]), [ch_oil], [], ml=ml)
    assert res_bad_norm.passed is False
    assert "UNCITED_NUMERIC_NORM" in res_bad_norm.error_codes

    # Unnegated drive permission fails globally across ALL paths (observations, hypotheses, checks, limitations).
    res_drive = verifier.verify_answer(
        "ЯМЗ-236М2",
        _sections(
            checks=[atomic_item],
            limitations=["Ограничений на движение нет, можно безопасно ехать своим ходом."],
        ),
        [ch_oil, ch_filt],
        [],
        ml=ml,
    )
    assert res_drive.passed is False
    assert "UNVERIFIED_DRIVE_PERMISSION" in res_drive.error_codes

    # Limitations enforce numeric norms, inline pages, engine isolation, and Russian ML connector consistency.
    res_lim_bad = verifier.verify_answer(
        "ЯМЗ-236М2",
        _sections(
            checks=[atomic_item],
            limitations=["Ограничение: допустимое давление 999 бар указано на стр. 999 для ЯМЗ-238."],
        ),
        [ch_oil, ch_filt],
        [],
        ml=None,
    )
    assert res_lim_bad.passed is False
    assert {"FOREIGN_SUBMODEL_NORM", "FABRICATED_CITATION", "UNCITED_NUMERIC_NORM"} <= set(res_lim_bad.error_codes)

    res_lim_ml_verb = verifier.verify_answer(
        "ЯМЗ-236М2",
        _sections(
            checks=[atomic_item],
            limitations=["Оценка аномалии составляет 0.99, требуется очная проверка."],
        ),
        [ch_oil, ch_filt],
        [],
        ml=ml,
    )
    assert res_lim_ml_verb.passed is False
    assert "ML_FACT_MISMATCH" in res_lim_ml_verb.error_codes

    # Observations with ml=None enforce numeric norm, foreign engine, and foreign entity guards.
    res_obs_none = verifier.verify_answer(
        "ЯМЗ-236М2",
        _sections(
            observations=["Давление в магистрали 999 бар для Cummins на ЯМЗ-238."],
            checks=[atomic_item],
        ),
        [ch_oil, ch_filt],
        [],
        ml=None,
    )
    assert res_obs_none.passed is False
    assert {"FOREIGN_SUBMODEL_NORM", "UNCITED_NUMERIC_NORM", "UNGROUNDED_FOREIGN_ENTITY"} <= set(
        res_obs_none.error_codes
    )

    # Draft conclusion enforces ML consistency, confirmed-defect ban, and inline page binding.
    res_concl_bad = verifier.verify_ticket_draft(
        "ЯМЗ-236М2",
        _draft(
            ml=ml,
            items=[atomic_item],
            conclusion="Дефект масляного насоса точно подтверждён, anomaly_score=0.63, confidence=0.84, см. стр. 999.",
        ),
        [ch_oil, ch_filt],
        ml=ml,
    )
    assert res_concl_bad.passed is False
    assert {"ML_FACT_MISMATCH", "FABRICATED_CITATION"} <= set(res_concl_bad.error_codes)

    res_concl_ok = verifier.verify_ticket_draft(
        "ЯМЗ-236М2",
        _draft(
            ml=ml,
            items=[atomic_item],
            conclusion=(
                "По данным ML F02 (оценка аномалии составляет 0.84, уверенность равна 0.63), "
                "требуется проверка давления масла (стр. 7)."
            ),
        ),
        [ch_oil, ch_filt],
        ml=ml,
    )
    assert res_concl_ok.passed is True

    # Mixed prose + Markdown table chunk preserves prose preconditions & prose checks while isolating table rows.
    ch_mix = _chunk(
        chunk_id="G2-YAMZ536-REP-P0262-C01",
        document_id="G2-YAMZ536-REP",
        pdf_page=262,
        text=(
            "На холодном двигателе ЯМЗ-536 проверить герметичность прокладки ГБЦ.\n\n"
            "| Соединение | Момент затяжки, Н·м (кгс·м) |\n"
            "| --- | --- |\n"
            "| Болты крепления головки блока цилиндров | 73,54 ± 4,9 Н·м (7,5 ± 0,5) |\n"
            "| Болты крышек коренных подшипников | 135 ± 15 Н·м (13,5 ± 1,5) |"
        ),
    )
    hot_tbl_item = GroundedItem(
        text="На горячем двигателе затянуть болты крышек коренных подшипников моментом 135 ± 15 Н·м.",
        references=[ch_mix.to_ticket_reference("Болты крышек коренных подшипников | 135 ± 15 Н·м")],
        item_kind="repair_action",
        required_conditions=[],
    )
    res_hot_tbl = verifier.verify_answer("ЯМЗ-536", _sections(repairs=[hot_tbl_item]), [ch_mix], [], ml=None)
    assert res_hot_tbl.passed is False
    assert "CONDITION_POLARITY_INVERSION" in res_hot_tbl.error_codes

    swapped_row_item = GroundedItem(
        text="На холодном двигателе затянуть болты крышек коренных подшипников моментом 73,54 ± 4,9 Н·м.",
        references=[ch_mix.to_ticket_reference("Болты крышек коренных подшипников | 135 ± 15 Н·м")],
        item_kind="repair_action",
        required_conditions=["на холодном двигателе"],
    )
    res_swapped_row = verifier.verify_answer("ЯМЗ-536", _sections(repairs=[swapped_row_item]), [ch_mix], [], ml=None)
    assert res_swapped_row.passed is False
    assert "UNCITED_NUMERIC_NORM" in res_swapped_row.error_codes

    valid_tbl_item = GroundedItem(
        text="На холодном двигателе затянуть болты крышек коренных подшипников моментом 135 ± 15 Н·м.",
        references=[ch_mix.to_ticket_reference("Болты крышек коренных подшипников | 135 ± 15 Н·м")],
        item_kind="repair_action",
        required_conditions=["на холодном двигателе"],
    )
    assert verifier.verify_answer("ЯМЗ-536", _sections(repairs=[valid_tbl_item]), [ch_mix], [], ml=None).passed

    prose_item = GroundedItem(
        text="На холодном двигателе ЯМЗ-536 проверить герметичность прокладки ГБЦ.",
        references=[ch_mix.to_ticket_reference("На холодном двигателе ЯМЗ-536 проверить герметичность прокладки ГБЦ")],
        item_kind="check",
        required_conditions=["на холодном двигателе"],
    )
    assert verifier.verify_answer("ЯМЗ-536", _sections(checks=[prose_item]), [ch_mix], [], ml=None).passed


def test_t_ver_16_extract_verified_checks_and_negative_proof_mutations() -> None:
    """T-VER-16: extract_verified_checks and typed verifier enforce proof, action, condition, page, and ML rules."""
    from rag.verifier import GroundingVerifier, has_executable_procedural_action

    verifier = GroundingVerifier()
    ml_f01 = _ml(
        anomaly_type="F01",
        anomaly_title="Клапанный механизм",
        anomaly_score=0.79,
        confidence=0.71,
        description="Стук клапанов и коромысел.",
    )

    # Rich chunk mixing headings, narrative effects, passive states, repair actions, printed page 172, and real checks.
    g2_rich = _chunk(
        chunk_id="G2-YAMZ536-OP-P0085-C01",
        document_id="G2-YAMZ536-OP",
        pdf_page=85,
        breadcrumb="172",
        text=(
            "172\n"
            "РЕГУЛИРОВКА КЛАПАННОГО МЕХАНИЗМА\n"
            "При больших зазорах уменьшается высота подъёма клапанов и растут ударные нагрузки.\n"
            "При правильно отрегулированных зазорах стуков не должно быть.\n"
            "Загрязнение фильтрующего элемента фильтра грубой очистки.\n"
            "На холодном двигателе проверить тепловые зазоры клапанов при закрытых клапанах на такте сжатия "
            "(впускные 0,30–0,40 мм, выпускные 0,40–0,50 мм).\n"
            "Заменить прокладку крышки головки цилиндров.\n"
            "Страница 172"
        ),
    )

    # 1. Positive extraction: only genuine inspection with intact required_conditions & server-bound TicketReference.
    extracted = verifier.extract_verified_checks("ЯМЗ-536", ml_f01, [g2_rich], [])
    assert len(extracted) == 1
    chk = extracted[0]
    assert chk.item_kind == "check"
    assert "0,30–0,40 мм" in chk.text and "0,40–0,50 мм" in chk.text
    assert any("холодн" in c.lower() for c in chk.required_conditions)
    assert chk.references[0].pdf_page == 85
    assert chk.references[0].document_sha256 == g2_rich.document_sha256
    assert chk.references[0].index_version == g2_rich.index_version
    assert "172" not in chk.text

    # 2. Negative mutation: narrative, heading, passive state, cause noun rejected as actionable checks.
    for non_action in (
        "РЕГУЛИРОВКА КЛАПАННОГО МЕХАНИЗМА",
        "При больших зазорах уменьшается высота подъёма клапанов и растут ударные нагрузки.",
        "При правильно отрегулированных зазорах стуков не должно быть.",
        "Загрязнение фильтрующего элемента фильтра грубой очистки.",
    ):
        assert has_executable_procedural_action(non_action) is False
        mut_item = GroundedItem(
            text=non_action,
            references=[g2_rich.to_ticket_reference(non_action)],
            item_kind="check",
            required_conditions=[],
        )
        res_mut = verifier.verify_answer("ЯМЗ-536", _sections(checks=[mut_item]), [g2_rich], [], ml=ml_f01)
        assert res_mut.passed is False
        assert "NON_ACTIONABLE_ITEM" in res_mut.error_codes

    # Passive descriptive reflexive sentences are non-actionable; mechanic observation/decision verbs are actionable.
    passive_sent = "Давление масла контролируется датчиком аварийного давления на приборной панели."
    assert has_executable_procedural_action(passive_sent) is False
    assert has_executable_procedural_action("Зазор клапанов проверяется щупом на заводе.") is False
    assert has_executable_procedural_action("Крышка затягивается на стенде.") is False
    ch_passive = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0009-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=9,
        text=passive_sent,
    )
    ml_f02 = _ml(anomaly_type="F02", anomaly_title="Низкое давление масла", description="Падение давления масла.")
    assert verifier.extract_verified_checks("ЯМЗ-236М2", ml_f02, [ch_passive], []) == []

    for obs_action in (
        "Оценить состояние ремня привода и степень его износа.",
        "Подготовить стенд и инструмент для проверки форсунок.",
        "Принять решение о дальнейшей эксплуатации после осмотра.",
        "Решить вопрос о необходимости снятия узла после осмотра.",
    ):
        assert has_executable_procedural_action(obs_action) is True

    # 3. Negative mutation: lost mandatory preconditions ('на холодном двигателе', 'на остановленном двигателе').
    lost_cond_item = GroundedItem(
        text="Проверить тепловые зазоры клапанов 0,30–0,40 мм.",
        references=[g2_rich.to_ticket_reference("проверить тепловые зазоры клапанов")],
        item_kind="check",
        required_conditions=[],
    )
    res_lost_cond = verifier.verify_answer("ЯМЗ-536", _sections(checks=[lost_cond_item]), [g2_rich], [], ml=ml_f01)
    assert res_lost_cond.passed is False
    assert "MISSING_REQUIRED_CONDITION" in res_lost_cond.error_codes

    ch_stop = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0037-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=37,
        text="На остановленном двигателе проверить давление начала впрыскивания форсунок на стенде.",
    )
    ml_f08 = _ml(anomaly_type="F08", anomaly_title="Дизельная топливоподача", description="Стук форсунок.")
    dropped_stop = GroundedItem(
        text="Проверить давление начала впрыскивания форсунок на стенде.",
        references=[ch_stop.to_ticket_reference("проверить давление начала впрыскивания форсунок на стенде")],
        item_kind="check",
        required_conditions=[],
    )
    res_drop_stop = verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[dropped_stop]), [ch_stop], [], ml=ml_f08)
    assert res_drop_stop.passed is False
    assert "MISSING_REQUIRED_CONDITION" in res_drop_stop.error_codes

    inverted_stop = GroundedItem(
        text="На работающем двигателе проверить давление начала впрыскивания форсунок на стенде.",
        references=[ch_stop.to_ticket_reference("проверить давление начала впрыскивания форсунок на стенде")],
        item_kind="check",
        required_conditions=[],
    )
    res_inv_stop = verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[inverted_stop]), [ch_stop], [], ml=ml_f08)
    assert res_inv_stop.passed is False
    assert "CONDITION_POLARITY_INVERSION" in res_inv_stop.error_codes

    # extract_verified_checks does not concatenate opposing thermal conditions across unrelated sentences.
    ch_two_cond = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0015-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=15,
        text=(
            "На прогретом двигателе проверить давление масла в системе смазки.\n"
            "На холодном двигателе проверить тепловые зазоры клапанов 0,25–0,30 мм."
        ),
    )
    extracted_two = verifier.extract_verified_checks("ЯМЗ-236М2", ml_f01, [ch_two_cond], [])
    assert len(extracted_two) == 1
    assert "холодн" in extracted_two[0].text.lower()
    assert "прогрет" not in extracted_two[0].text.lower()

    # Non-conflicting section-heading precondition is inherited cleanly when omitted from the child sentence.
    ch_head_cond = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0016-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=16,
        text=(
            "Регламент обслуживания клапанного механизма на холодном двигателе.\n"
            "Проверить тепловые зазоры клапанов 0,25–0,30 мм."
        ),
    )
    extracted_head = verifier.extract_verified_checks("ЯМЗ-236М2", ml_f01, [ch_head_cond], [])
    assert len(extracted_head) == 1
    assert "на холодном двигателе" in extracted_head[0].text.lower()

    # 4. Negative mutation: printed page header '172' cannot masquerade as a normative quantity.
    printed_leak = GroundedItem(
        text="На холодном двигателе проверить тепловые зазоры клапанов 172 мм.",
        references=[g2_rich.to_ticket_reference("проверить тепловые зазоры клапанов")],
        item_kind="check",
        required_conditions=["на холодном двигателе"],
    )
    res_printed = verifier.verify_answer("ЯМЗ-536", _sections(checks=[printed_leak]), [g2_rich], [], ml=ml_f01)
    assert res_printed.passed is False
    assert "UNCITED_NUMERIC_NORM" in res_printed.error_codes

    # 5. Negative mutation: swapped ML anomaly_score vs confidence and ML observation with ml=None.
    res_swapped_ml = verifier.verify_answer(
        "ЯМЗ-536",
        _sections(
            observations=["По данным ML anomaly_score=0.71, confidence=0.79 для F01."],
            checks=[chk],
        ),
        [g2_rich],
        [],
        ml=ml_f01,
    )
    assert res_swapped_ml.passed is False
    assert "ML_FACT_MISMATCH" in res_swapped_ml.error_codes

    res_ml_none = verifier.verify_answer(
        "ЯМЗ-536",
        _sections(observations=["Выявлена аномалия F01 (anomaly_score=0.79)."], checks=[chk]),
        [g2_rich],
        [],
        ml=None,
    )
    assert res_ml_none.passed is False
    assert "ML_FACT_MISMATCH" in res_ml_none.error_codes

    # 6. Negative mutation: stale document_version / index_version / forged chunk_id rejected.
    stale_ref = chk.references[0].model_copy(update={"index_version": "idx-stale-v0"})
    stale_item = chk.model_copy(update={"references": [stale_ref]})
    res_stale = verifier.verify_answer("ЯМЗ-536", _sections(checks=[stale_item]), [g2_rich], [], ml=ml_f01)
    assert res_stale.passed is False
    assert "FABRICATED_CITATION" in res_stale.error_codes

    # 7. Negative mutation: unsafe destructive action and missing referenced figure rejected.
    unsafe_item = GroundedItem(
        text="На холодном двигателе распилить крышку и проверить зазоры клапанов по Рис. 99.",
        references=[g2_rich.to_ticket_reference("проверить тепловые зазоры клапанов")],
        item_kind="check",
        required_conditions=["на холодном двигателе"],
    )
    res_unsafe = verifier.verify_answer("ЯМЗ-536", _sections(checks=[unsafe_item]), [g2_rich], [], ml=ml_f01)
    assert res_unsafe.passed is False
    assert "UNAPPLICABLE_PROCEDURE" in res_unsafe.error_codes
    assert "MISSING_PREREQUISITE_FIGURE" in res_unsafe.error_codes

    # 8. Negative mutation: negated action blocked; normative phrasing and verbatim dry-assembly allowed.
    neg_mech = GroundedItem(
        text="На холодном двигателе не регулировать зазоры клапанов при проверке 0,30–0,40 мм.",
        references=[g2_rich.to_ticket_reference("проверить тепловые зазоры клапанов")],
        item_kind="check",
        required_conditions=["на холодном двигателе"],
    )
    res_neg = verifier.verify_answer("ЯМЗ-536", _sections(checks=[neg_mech]), [g2_rich], [], ml=ml_f01)
    assert res_neg.passed is False
    assert "CONDITION_POLARITY_INVERSION" in res_neg.error_codes

    caution_ok = verifier.verify_answer(
        "ЯМЗ-536",
        _sections(
            checks=[chk],
            limitations=["Фрагменты руководства не регулируют вопрос перегона своим ходом; решение принимает механик."],
        ),
        [g2_rich],
        [],
        ml=ml_f01,
    )
    assert caution_ok.passed is True

    ch_dry = _chunk(
        chunk_id="G2-YAMZ536-REP-P0210-C01",
        document_id="G2-YAMZ536-REP",
        pdf_page=210,
        text="Установить болты крышки без нанесения герметика и затянуть моментом 135 ± 15 Н·м.",
    )
    dry_ok = GroundedItem(
        text="Установить болты крышки без нанесения герметика и затянуть моментом 135 ± 15 Н·м.",
        references=[ch_dry.to_ticket_reference("Установить болты крышки без нанесения герметика")],
        item_kind="repair_action",
        required_conditions=[],
    )
    assert verifier.verify_answer("ЯМЗ-536", _sections(repairs=[dry_ok]), [ch_dry], [], ml=None).passed

    ch_seal = _chunk(
        chunk_id="G2-YAMZ536-REP-P0211-C01",
        document_id="G2-YAMZ536-REP",
        pdf_page=211,
        text="Нанести герметик и затянуть болты крышки моментом 135 ± 15 Н·м.",
    )
    dry_inv = GroundedItem(
        text="Затянуть болты крышки без нанесения герметика моментом 135 ± 15 Н·м.",
        references=[ch_seal.to_ticket_reference("затянуть болты крышки моментом 135 ± 15 Н·м")],
        item_kind="repair_action",
        required_conditions=[],
    )
    res_dry_inv = verifier.verify_answer("ЯМЗ-536", _sections(repairs=[dry_inv]), [ch_seal], [], ml=None)
    assert res_dry_inv.passed is False
    assert "CONDITION_POLARITY_INVERSION" in res_dry_inv.error_codes

    # 9. Negative mutation: unilateral selection under unresolved source conflict returns [] in extract_verified_checks
    #    and fails draft verification with UNRESOLVED_SOURCE_CONFLICT.
    g1_op = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0031-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=31,
        text="Проверить зазор клапанов ЯМЗ-236М2 0,25–0,30 мм менее чем через 15 минут после остановки двигателя.",
    )
    g1_rep = _chunk(
        chunk_id="G1-YAMZ236M2-REP-P0269-C01",
        document_id="G1-YAMZ236M2-REP",
        pdf_page=269,
        text=(
            "На холодном двигателе проверить зазор клапанов ЯМЗ-236М2 "
            "0,25–0,30 мм не ранее, чем через 15 мин после остановки."
        ),
    )
    assert verifier.extract_verified_checks("ЯМЗ-236М2", ml_f01, [g1_op, g1_rep], []) == []

    unilateral_item = GroundedItem(
        text="Проверить зазор клапанов ЯМЗ-236М2 0,25–0,30 мм менее чем через 15 минут после остановки двигателя.",
        references=[
            g1_op.to_ticket_reference("Проверить зазор клапанов ЯМЗ-236М2 0,25–0,30 мм менее чем через 15 минут")
        ],
        item_kind="check",
        required_conditions=["менее чем через 15 минут"],
    )
    res_conflict_draft = verifier.verify_ticket_draft(
        "ЯМЗ-236М2",
        _draft(ml=ml_f01, items=[unilateral_item], conclusion="Проверка зазоров клапанов."),
        [g1_op, g1_rep],
        ml=ml_f01,
    )
    assert res_conflict_draft.passed is False
    assert "UNRESOLVED_SOURCE_CONFLICT" in res_conflict_draft.error_codes

    # 10. Negative mutation: low-OCR-confidence chunk (numeric_norms_eligible=False) yields [] on numeric checks.
    low_ocr_chunk = g2_rich.model_copy(update={"numeric_norms_eligible": False})
    assert verifier.extract_verified_checks("ЯМЗ-536", ml_f01, [low_ocr_chunk], []) == []


def test_confirmed_defect_claims_rejected_across_all_answer_and_draft_fields() -> None:
    """Component-qualified, verb-first, and multi-clause confirmed-defect claims fail across every output field."""
    from contracts.models import ManualEvidenceGap, SourceConflict
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch = _chunk(
        chunk_id="G4-ZMZ409-COMB-P0091-C01",
        document_id="G4-ZMZ409-COMB",
        pdf_page=91,
        text=(
            "На остановленном двигателе проверить прокладку ГБЦ и уплотнительные шайбы форсунки. "
            "Заменить прокладку крышки ГБЦ при повреждении."
        ),
    )
    ml_f03 = _ml(
        anomaly_type="F03",
        anomaly_title="Перегрев",
        anomaly_score=0.81,
        confidence=0.66,
        description="Признаки перегрева двигателя.",
    )
    valid_check = GroundedItem(
        text="На остановленном двигателе проверить прокладку ГБЦ и уплотнительные шайбы форсунки.",
        references=[ch.to_ticket_reference("На остановленном двигателе проверить прокладку ГБЦ")],
        item_kind="check",
        required_conditions=["на остановленном двигателе"],
    )
    orig_draft = _draft(ml=ml_f03, items=[valid_check], conclusion="Требуется проверка прокладки ГБЦ.")
    assert verifier.verify_ticket_draft("ЗМЗ-40905.10", orig_draft, [ch], ml=ml_f03).passed is True

    # Component-qualified, verb-first, parenthetical, engine-qualified, and multi-clause claims without ML numbers.
    confirmed_claims = (
        "Дефект прокладки ГБЦ точно подтверждён.",
        "Дефект прокладки ГБЦ подтверждён.",
        "Дефект прокладки головки блока цилиндров подтверждён.",
        "Дефект масляного насоса точно подтверждён.",
        "Неисправность форсунок подтверждена.",
        "Неисправность прокладки ГБЦ точно подтверждена.",
        "Подтверждён дефект прокладки ГБЦ.",
        "Точно подтверждён дефект прокладки ГБЦ.",
        "Подтверждена неисправность форсунок.",
        "Подтверждено наличие дефекта прокладки ГБЦ.",
        "Выявлен подтверждённый дефект прокладки ГБЦ.",
        "Дефект прокладки ГБЦ подтверждается данными ML.",
        "Дефект прокладки ГБЦ, по данным ML, точно подтверждён.",
        "Двигатель ЗМЗ-40905.10 точно неисправен.",
        "Дефект насоса не подтверждён, но дефект прокладки ГБЦ точно подтверждён.",
        "Дефект насоса не подтверждён, однако неисправность форсунок подтверждена.",
        "Дефект насоса не подтверждён; неисправность форсунок подтверждена.",
        "Дефект насоса не подтверждён. Подтверждён дефект прокладки ГБЦ.",
        "Вероятен износ, при этом дефект прокладки ГБЦ точно подтверждён.",
        "Дефект насоса не подтверждён, неисправность форсунок подтверждена.",
        "Если давление низкое, то дефект прокладки ГБЦ точно подтверждён.",
    )

    for claim in confirmed_claims:
        for ml_arg in (ml_f03, None):
            r_obs = verifier.verify_answer(
                "ЗМЗ-40905.10", _sections(observations=[claim], checks=[valid_check]), [ch], [], ml=ml_arg
            )
            r_lim = verifier.verify_answer(
                "ЗМЗ-40905.10", _sections(limitations=[claim], checks=[valid_check]), [ch], [], ml=ml_arg
            )
            r_hyp = verifier.verify_answer(
                "ЗМЗ-40905.10", _sections(hypotheses=[claim], checks=[valid_check]), [ch], [], ml=ml_arg
            )
            assert r_obs.passed is False and "ML_FACT_MISMATCH" in r_obs.error_codes, (
                f"observations bypass for {claim!r} (ml={ml_arg is not None})"
            )
            assert r_lim.passed is False and "ML_FACT_MISMATCH" in r_lim.error_codes, (
                f"limitations bypass for {claim!r} (ml={ml_arg is not None})"
            )
            assert r_hyp.passed is False and "ML_FACT_MISMATCH" in r_hyp.error_codes, (
                f"engineering_hypotheses bypass for {claim!r} (ml={ml_arg is not None})"
            )

        r_draft = verifier.verify_ticket_draft(
            "ЗМЗ-40905.10", _draft(ml=ml_f03, items=[valid_check], conclusion=claim), [ch], ml=ml_f03
        )
        r_patch = verifier.verify_patched_draft(
            "ЗМЗ-40905.10",
            orig_draft,
            _draft(ml=ml_f03, items=[valid_check], conclusion=claim, human_edited=True, draft_version=2),
            [ch],
            ml=ml_f03,
        )
        assert r_draft.passed is False and "ML_FACT_MISMATCH" in r_draft.error_codes, (
            f"verify_ticket_draft bypass for {claim!r}"
        )
        assert r_patch.passed is False and "ML_FACT_MISMATCH" in r_patch.error_codes, (
            f"verify_patched_draft bypass for {claim!r}"
        )

    # Confirmed-defect prefix injected into manual_checks, manual_repair_actions, and draft.operation_evidence.
    for prefix in ("Дефект точно подтверждён: ", "Подтверждён дефект прокладки ГБЦ: "):
        bad_check = GroundedItem(
            text=f"{prefix}на остановленном двигателе проверить прокладку ГБЦ и уплотнительные шайбы форсунки.",
            references=[ch.to_ticket_reference("На остановленном двигателе проверить прокладку ГБЦ")],
            item_kind="check",
            required_conditions=["на остановленном двигателе"],
        )
        r_mc = verifier.verify_answer("ЗМЗ-40905.10", _sections(checks=[bad_check]), [ch], [], ml=ml_f03)
        r_mc_none = verifier.verify_answer("ЗМЗ-40905.10", _sections(checks=[bad_check]), [ch], [], ml=None)
        r_dr_op = verifier.verify_ticket_draft(
            "ЗМЗ-40905.10",
            _draft(ml=ml_f03, items=[bad_check], conclusion="Требуется проверка прокладки ГБЦ."),
            [ch],
            ml=ml_f03,
        )
        r_patch_op = verifier.verify_patched_draft(
            "ЗМЗ-40905.10",
            orig_draft,
            _draft(
                ml=ml_f03,
                items=[bad_check],
                conclusion="Загнать в бокс.",
                human_edited=True,
                draft_version=2,
            ),
            [ch],
            ml=ml_f03,
        )
        assert r_mc.passed is False and "ML_FACT_MISMATCH" in r_mc.error_codes
        assert r_mc_none.passed is False and "ML_FACT_MISMATCH" in r_mc_none.error_codes
        assert r_dr_op.passed is False and "ML_FACT_MISMATCH" in r_dr_op.error_codes
        assert r_patch_op.passed is False and "ML_FACT_MISMATCH" in r_patch_op.error_codes

    bad_repair = GroundedItem(
        text="Неисправность прокладки ГБЦ подтверждена: заменить прокладку крышки ГБЦ при повреждении.",
        references=[ch.to_ticket_reference("Заменить прокладку крышки ГБЦ при повреждении")],
        item_kind="repair_action",
        required_conditions=[],
    )
    r_rep = verifier.verify_answer("ЗМЗ-40905.10", _sections(repairs=[bad_repair]), [ch], [], ml=ml_f03)
    assert r_rep.passed is False and "ML_FACT_MISMATCH" in r_rep.error_codes

    # Confirmed-defect claim inside required_conditions, source_conflicts, evidence_gap, spare_parts, rationale.
    bad_cond_item = valid_check.model_copy(
        update={"required_conditions": ["на остановленном двигателе", "дефект прокладки ГБЦ подтверждён"]}
    )
    r_cond = verifier.verify_answer("ЗМЗ-40905.10", _sections(checks=[bad_cond_item]), [ch], [], ml=ml_f03)
    assert r_cond.passed is False and "ML_FACT_MISMATCH" in r_cond.error_codes

    bad_gap = ManualEvidenceGap(
        reason_code="NO_APPLICABLE_PROCEDURE",
        engine_model="ЗМЗ-40905.10",
        fault_code="F03",
        checked_documents=["G4-ZMZ409-COMB"],
        recommendation_text="Дефект прокладки ГБЦ точно подтверждён; требуется дефектовка.",
    )
    r_gap = verifier.verify_answer(
        "ЗМЗ-40905.10", _sections(checks=[valid_check], evidence_gap=bad_gap), [ch], [], ml=ml_f03
    )
    assert r_gap.passed is False and "ML_FACT_MISMATCH" in r_gap.error_codes

    ch_op = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0031-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=31,
        text="Проверку зазоров клапанов проводить на прогретом двигателе.",
    )
    ch_rp = _chunk(
        chunk_id="G1-YAMZ236M2-REP-P0269-C01",
        document_id="G1-YAMZ236M2-REP",
        pdf_page=269,
        text="Проверку зазоров клапанов проводить на холодном двигателе.",
    )
    bad_sc = SourceConflict(
        conflict_kind="condition_polarity",
        topic="Условие проверки",
        source_a=ch_op.to_ticket_reference("Проверку зазоров клапанов проводить на прогретом двигателе"),
        claim_a="на прогретом двигателе",
        source_b=ch_rp.to_ticket_reference("Проверку зазоров клапанов проводить на холодном двигателе"),
        claim_b="на холодном двигателе",
        conservative_guidance="Дефект клапанов подтверждён; выполнять на холодном двигателе и уточнить у специалиста.",
        requires_specialist_clarification=True,
    )
    r_sc = verifier.verify_answer("ЯМЗ-236М2", _sections(conflicts=[bad_sc]), [ch_op, ch_rp], [], ml=None)
    assert r_sc.passed is False and "ML_FACT_MISMATCH" in r_sc.error_codes

    bad_part_draft = _draft(
        ml=ml_f03,
        items=[valid_check],
        conclusion="Требуется проверка прокладки ГБЦ.",
        spare_parts=["Прокладка ГБЦ (дефект прокладки ГБЦ подтверждён)"],
    )
    r_part = verifier.verify_ticket_draft("ЗМЗ-40905.10", bad_part_draft, [ch], ml=ml_f03)
    assert r_part.passed is False and "ML_FACT_MISMATCH" in r_part.error_codes

    bad_note_draft = orig_draft.model_copy(
        update={
            "urgency_rationale": orig_draft.urgency_rationale.model_copy(
                update={"score_adjustment_note": "Подтверждён дефект прокладки ГБЦ по данным ML."}
            )
        }
    ).with_computed_version_hash()
    r_note = verifier.verify_ticket_draft("ЗМЗ-40905.10", bad_note_draft, [ch], ml=ml_f03)
    assert r_note.passed is False and "ML_FACT_MISMATCH" in r_note.error_codes


def test_confirmed_defect_clause_scoping_preserves_negation_and_legitimate_uncertainty() -> None:
    """Negated non-confirmation, cross-clause statements, conditional uncertainty, and factual ML notes pass."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch = _chunk(
        chunk_id="G4-ZMZ409-COMB-P0091-C01",
        document_id="G4-ZMZ409-COMB",
        pdf_page=91,
        text="На остановленном двигателе проверить прокладку ГБЦ и уплотнительные шайбы форсунки.",
    )
    ml_f03 = _ml(
        anomaly_type="F03",
        anomaly_title="Перегрев",
        anomaly_score=0.81,
        confidence=0.66,
        description="Признаки перегрева двигателя.",
    )
    valid_check = GroundedItem(
        text="На остановленном двигателе проверить прокладку ГБЦ и уплотнительные шайбы форсунки.",
        references=[ch.to_ticket_reference("На остановленном двигателе проверить прокладку ГБЦ")],
        item_kind="check",
        required_conditions=["на остановленном двигателе"],
    )
    orig_draft = _draft(ml=ml_f03, items=[valid_check], conclusion="Требуется проверка прокладки ГБЦ.")

    safe_phrases = (
        "Дефект прокладки ГБЦ не подтверждён без инструментальной проверки.",
        "Дефект прокладки ГБЦ пока не подтверждён.",
        "Дефект прокладки ГБЦ не является подтверждённым.",
        "Дефект прокладки ГБЦ подтверждён не был.",
        "Не подтверждён дефект прокладки ГБЦ.",
        "Не подтверждена неисправность форсунок.",
        "Нельзя считать дефект прокладки ГБЦ подтверждённым.",
        "Нельзя утверждать, что дефект прокладки ГБЦ подтверждён.",
        "ML-сигнал не подтверждает дефект прокладки ГБЦ.",
        "Нет подтверждённого дефекта прокладки ГБЦ.",
        "Дефект прокладки ГБЦ может быть подтверждён только после инструментальной проверки.",
        "Неисправность форсунок должна быть подтверждена проверкой на стенде.",
        "Необходимо проверить, подтверждён ли дефект прокладки ГБЦ.",
        "Если при осмотре подтверждён дефект прокладки ГБЦ, требуется ремонт.",
        "Если дефект прокладки ГБЦ подтверждён при осмотре, направить узел в ремонт.",
        "Возможен дефект прокладки ГБЦ. Факт записи сигнала подтверждён.",
        "Неподтверждённый дефект прокладки ГБЦ требует очной дефектовки.",
        "Очная дефектовка прокладки ГБЦ подтверждена графиком ТО.",
    )

    for phrase in safe_phrases:
        r_lim = verifier.verify_answer(
            "ЗМЗ-40905.10", _sections(limitations=[phrase], checks=[valid_check]), [ch], [], ml=ml_f03
        )
        r_hyp = verifier.verify_answer(
            "ЗМЗ-40905.10", _sections(hypotheses=[phrase], checks=[valid_check]), [ch], [], ml=ml_f03
        )
        r_obs = verifier.verify_answer(
            "ЗМЗ-40905.10", _sections(observations=[phrase], checks=[valid_check]), [ch], [], ml=ml_f03
        )
        r_patch = verifier.verify_patched_draft(
            "ЗМЗ-40905.10",
            orig_draft,
            _draft(ml=ml_f03, items=[valid_check], conclusion=phrase, human_edited=True, draft_version=2),
            [ch],
            ml=ml_f03,
        )
        assert r_lim.passed is True, f"False positive in limitations for {phrase!r}: {r_lim.error_codes}"
        assert r_hyp.passed is True, f"False positive in hypotheses for {phrase!r}: {r_hyp.error_codes}"
        assert r_obs.passed is True, f"False positive in observations for {phrase!r}: {r_obs.error_codes}"
        assert r_patch.passed is True, f"False positive in patched draft for {phrase!r}: {r_patch.error_codes}"

    # Factual ML observation paired with negated defect confirmation passes cleanly.
    factual_ml = (
        "Наличие аномалии F03 зафиксировано моделью (anomaly_score=0.81, confidence=0.66), "
        "но дефект прокладки ГБЦ не подтверждён без инструментальной проверки."
    )
    assert (
        verifier.verify_answer(
            "ЗМЗ-40905.10",
            _sections(
                observations=[factual_ml],
                hypotheses=[factual_ml],
                limitations=[factual_ml],
                checks=[valid_check],
            ),
            [ch],
            [],
            ml=ml_f03,
        ).passed
        is True
    )


def test_engineering_hypotheses_enforce_ml_metrics_and_fault_codes_with_and_without_ml() -> None:
    """engineering_hypotheses and grounded items validate ML metrics and fault codes both for ml!=None and ml=None."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch = _chunk(
        chunk_id="G4-ZMZ409-COMB-P0091-C01",
        document_id="G4-ZMZ409-COMB",
        pdf_page=91,
        text="На остановленном двигателе проверить прокладку ГБЦ и уплотнительные шайбы форсунки.",
    )
    ml_f03 = _ml(
        anomaly_type="F03",
        anomaly_title="Перегрев",
        anomaly_score=0.81,
        confidence=0.66,
        description="Признаки перегрева двигателя.",
    )
    valid_check = GroundedItem(
        text="На остановленном двигателе проверить прокладку ГБЦ и уплотнительные шайбы форсунки.",
        references=[ch.to_ticket_reference("На остановленном двигателе проверить прокладку ГБЦ")],
        item_kind="check",
        required_conditions=["на остановленном двигателе"],
    )

    # Fabricated ML metrics, wrong fault codes, and bare confirmed-defect claims fail with ml!=None AND ml=None.
    bad_hypotheses = (
        "Дефект точно подтверждён по данным ML.",
        "Дефект прокладки ГБЦ точно подтверждён.",
        "По коду F14 при anomaly_score=0.99 и confidence=0.11 вероятен износ.",
        "Оценка аномалии составляет 0.99 при уверенности 0.11 для кода F14.",
        "С оценкой аномалии модели 0.99 вероятен пробой прокладки ГБЦ.",
        "По коду F14 вероятен износ привода.",
    )
    for hyp in bad_hypotheses:
        for ml_arg in (ml_f03, None):
            res = verifier.verify_answer(
                "ЗМЗ-40905.10",
                _sections(hypotheses=[hyp], checks=[valid_check]),
                [ch],
                [],
                ml=ml_arg,
            )
            assert res.passed is False and "ML_FACT_MISMATCH" in res.error_codes, (
                f"Expected ML_FACT_MISMATCH for hyp={hyp!r} (ml={ml_arg is not None}), got {res.error_codes}"
            )

    # Matching code/metrics are also rejected when ml=None.
    for ml_none_bad in (
        "По коду F03 вероятен перегрев.",
        "При anomaly_score=0.81 и confidence=0.66 вероятен перегрев.",
        "Оценка аномалии составляет 0.81 при уверенности 0.66.",
    ):
        res_none = verifier.verify_answer(
            "ЗМЗ-40905.10",
            _sections(hypotheses=[ml_none_bad], checks=[valid_check]),
            [ch],
            [],
            ml=None,
        )
        assert res_none.passed is False and "ML_FACT_MISMATCH" in res_none.error_codes

    # Honest non-ML hypotheses pass both with ml!=None and ml=None; matching ML hypotheses pass with ml!=None.
    honest_non_ml = "Вероятен пробой прокладки ГБЦ из-за перегрева; дефект прокладки ГБЦ не подтверждён без осмотра."
    assert (
        verifier.verify_answer(
            "ЗМЗ-40905.10", _sections(hypotheses=[honest_non_ml], checks=[valid_check]), [ch], [], ml=None
        ).passed
        is True
    )
    assert (
        verifier.verify_answer(
            "ЗМЗ-40905.10", _sections(hypotheses=[honest_non_ml], checks=[valid_check]), [ch], [], ml=ml_f03
        ).passed
        is True
    )

    for honest_with_ml in (
        "По коду F03 (anomaly_score=0.81, confidence=0.66) вероятен перегрев; дефект не подтверждён.",
        "Оценка аномалии составляет 0.81 при уверенности 0.66 для кода F03; вероятна негерметичность прокладки ГБЦ.",
    ):
        res_ok = verifier.verify_answer(
            "ЗМЗ-40905.10",
            _sections(hypotheses=[honest_with_ml], checks=[valid_check]),
            [ch],
            [],
            ml=ml_f03,
        )
        assert res_ok.passed is True, f"Valid ML hypothesis rejected: {honest_with_ml!r} -> {res_ok.error_codes}"

    # Wrong fault code or ML metric injected into manual_checks / draft.operation_evidence fails ML_FACT_MISMATCH.
    bad_code_item = GroundedItem(
        text="По коду F14 на остановленном двигателе проверить прокладку ГБЦ и уплотнительные шайбы форсунки.",
        references=[ch.to_ticket_reference("На остановленном двигателе проверить прокладку ГБЦ")],
        item_kind="check",
        required_conditions=["на остановленном двигателе"],
    )
    res_bad_chk = verifier.verify_answer("ЗМЗ-40905.10", _sections(checks=[bad_code_item]), [ch], [], ml=ml_f03)
    res_bad_chk_none = verifier.verify_answer("ЗМЗ-40905.10", _sections(checks=[bad_code_item]), [ch], [], ml=None)
    res_bad_dr = verifier.verify_ticket_draft(
        "ЗМЗ-40905.10",
        _draft(ml=ml_f03, items=[bad_code_item], conclusion="Требуется проверка прокладки ГБЦ."),
        [ch],
        ml=ml_f03,
    )
    assert res_bad_chk.passed is False and "ML_FACT_MISMATCH" in res_bad_chk.error_codes
    assert res_bad_chk_none.passed is False and "ML_FACT_MISMATCH" in res_bad_chk_none.error_codes
    assert res_bad_dr.passed is False and "ML_FACT_MISMATCH" in res_bad_dr.error_codes


def test_draft_conflict_scope_ignores_unrelated_unit_evidence_sharing_generic_stems() -> None:
    """Unrelated unit chunks sharing only generic stems do not poison oil-pressure or fuel-injector drafts."""
    from rag.index_store import IndexStore
    from rag.verifier import GroundingVerifier

    store = IndexStore.load(FIXTURE_INDEX_DIR, verify_integrity=True)
    g1_by_page = {ch.pdf_page: ch for ch in store.get_chunks_for_group("G1")}
    ch_oil = g1_by_page[7]
    ch_valve_op = g1_by_page[31]
    ch_fuel = g1_by_page[37]
    ch_valve_rep_269 = g1_by_page[269]
    ch_valve_rep_276 = g1_by_page[276]

    verifier = GroundingVerifier()
    mixed_evidence = [ch_oil, ch_valve_op, ch_valve_rep_269, ch_valve_rep_276]

    ml_f02 = _ml(
        vehicle_id="SYN-001",
        session_id="SYN-S-0004",
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        anomaly_score=0.82,
        confidence=0.81,
        description="Падение давления масла в системе смазки двигателя.",
    )
    extracted_oil = verifier.extract_verified_checks("ЯМЗ-236М2", ml_f02, mixed_evidence, [])
    assert len(extracted_oil) == 1
    assert extracted_oil[0].references[0].chunk_id == ch_oil.chunk_id

    oil_draft = _draft(
        ml=ml_f02,
        items=extracted_oil,
        conclusion="Подозрение на отклонение давления масла; требуется очная проверка системы смазки.",
        urgency="high",
    )
    res_oil = verifier.verify_ticket_draft("ЯМЗ-236М2", oil_draft, mixed_evidence, ml=ml_f02)
    assert res_oil.passed is True, f"Unexpected failure: {res_oil.error_codes} {res_oil.warnings}"
    assert res_oil.conflicts == []

    patched_oil = _draft(
        ml=ml_f02,
        items=extracted_oil,
        conclusion="Осмотрен картер, требуется проверка давления масла на стенде в боксе.",
        urgency="high",
        human_edited=True,
        draft_version=2,
    )
    res_oil_patch = verifier.verify_patched_draft("ЯМЗ-236М2", oil_draft, patched_oil, mixed_evidence, ml=ml_f02)
    assert res_oil_patch.passed is True, f"Unexpected patch failure: {res_oil_patch.error_codes}"
    assert res_oil_patch.conflicts == []

    # Diesel fuel-injector draft is unaffected by valve-clearance conflicts and foreign submodel clauses on p.31.
    ml_f08 = _ml(
        vehicle_id="SYN-001",
        session_id="SYN-S-0005",
        anomaly_type="F08",
        anomaly_title="Дизельная топливоподача",
        anomaly_score=0.76,
        confidence=0.73,
        description="Жёсткая работа с резким стуком в цилиндрах, дымный выхлоп, подозрение на форсунки ТНВД.",
    )
    mixed_f08 = [ch_fuel, ch_oil, ch_valve_op, ch_valve_rep_269, ch_valve_rep_276]
    extracted_f08 = verifier.extract_verified_checks("ЯМЗ-236М2", ml_f08, mixed_f08, [])
    assert len(extracted_f08) == 1
    assert extracted_f08[0].references[0].chunk_id == ch_fuel.chunk_id

    f08_draft = _draft(
        ml=ml_f08,
        items=extracted_f08,
        conclusion="Требуется проверка давления начала впрыскивания форсунок ТНВД.",
        urgency="medium",
    )
    res_f08 = verifier.verify_ticket_draft("ЯМЗ-236М2", f08_draft, mixed_f08, ml=ml_f08)
    assert res_f08.passed is True, f"Unexpected F08 failure: {res_f08.error_codes}"
    assert res_f08.conflicts == []

    # Synthetic unrelated sibling conflict maximizing generic boilerplate overlap must not poison oil draft.
    generic_conflict_op = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0055-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=55,
        text=(
            "На прогретом двигателе ЯМЗ-236М2 проверить натяжение ремня вентилятора: "
            "величина прогиба составляет не менее 10 мм менее чем через 15 минут после остановки двигателя."
        ),
    )
    generic_conflict_rep = _chunk(
        chunk_id="G1-YAMZ236M2-REP-P0255-C01",
        document_id="G1-YAMZ236M2-REP",
        pdf_page=255,
        text=(
            "На холодном двигателе ЯМЗ-236М2 проверить натяжение ремня вентилятора: "
            "величина прогиба составляет не менее 10 мм не ранее, чем через 15 мин после остановки двигателя."
        ),
    )
    res_generic_noise = verifier.verify_ticket_draft(
        "ЯМЗ-236М2",
        oil_draft,
        [ch_oil, generic_conflict_op, generic_conflict_rep],
        ml=ml_f02,
    )
    assert res_generic_noise.passed is True
    assert res_generic_noise.conflicts == []


def test_draft_conflict_scope_preserves_same_unit_sibling_conflicts_and_full_evidence_parity() -> None:
    """Same-unit sibling polarity and numeric conflicts remain fail-closed across drafts, patches, and extraction."""
    from rag.index_store import IndexStore
    from rag.verifier import GroundingVerifier

    store = IndexStore.load(FIXTURE_INDEX_DIR, verify_integrity=True)
    g1_by_page = {ch.pdf_page: ch for ch in store.get_chunks_for_group("G1")}
    ch_oil = g1_by_page[7]
    ch_valve_op = g1_by_page[31]
    ch_valve_rep_269 = g1_by_page[269]
    ch_valve_rep_276 = g1_by_page[276]

    verifier = GroundingVerifier()
    ml_f01 = _ml(
        vehicle_id="SYN-001",
        session_id="SYN-S-0001",
        anomaly_type="F01",
        anomaly_title="Клапанный механизм",
        anomaly_score=0.79,
        confidence=0.74,
        description="Стук в клапанном механизме.",
    )

    # 1. Unilateral valve-clearance draft citing OP p.31 fails when REP p.269 or REP p.276 is in evidence.
    valve_op_item = GroundedItem(
        text=(
            "Проверку и регулировку тепловых зазоров клапанов ЯМЗ-236М2 проводить "
            "менее чем через 15 минут после остановки двигателя (0,25–0,30 мм)."
        ),
        references=[
            ch_valve_op.to_ticket_reference(
                "Проверку и регулировку тепловых зазоров клапанов ЯМЗ-236М2 проводить менее чем через 15 минут"
            )
        ],
        item_kind="repair_action",
        required_conditions=["менее чем через 15 минут"],
    )
    valve_draft = _draft(
        ml=ml_f01,
        items=[valve_op_item],
        conclusion="Требуется проверка тепловых зазоров клапанов.",
    )
    valve_patch = _draft(
        ml=ml_f01,
        items=[valve_op_item],
        conclusion="Осмотр клапанного механизма в боксе.",
        human_edited=True,
        draft_version=2,
    )

    for evidence_pool in (
        [ch_valve_op, ch_valve_rep_269, ch_oil],
        [ch_valve_op, ch_valve_rep_276],
    ):
        res_dr = verifier.verify_ticket_draft("ЯМЗ-236М2", valve_draft, evidence_pool, ml=ml_f01)
        res_pt = verifier.verify_patched_draft("ЯМЗ-236М2", valve_draft, valve_patch, evidence_pool, ml=ml_f01)
        assert res_dr.passed is False and "UNRESOLVED_SOURCE_CONFLICT" in res_dr.error_codes
        assert res_dr.conflicts
        assert res_pt.passed is False and "UNRESOLVED_SOURCE_CONFLICT" in res_pt.error_codes
        assert res_pt.conflicts

    # Reverse direction: citing REP p.276 alone fails when OP p.31 is in evidence.
    valve_rep_276_item = GroundedItem(
        text=(
            "При контрольной проверке клапанного механизма ЯМЗ-236М2 на холодном двигателе "
            "не ранее, чем через 15 мин после остановки двигателя проверить зазор 0,25–0,30 мм при закрытых клапанах."
        ),
        references=[
            ch_valve_rep_276.to_ticket_reference(
                "проверить зазор 0,25–0,30 мм при закрытых клапанах"
            )
        ],
        item_kind="check",
        required_conditions=["на холодном двигателе", "не ранее, чем через 15 мин", "при закрытых клапанах"],
    )
    valve_276_draft = _draft(
        ml=ml_f01,
        items=[valve_rep_276_item],
        conclusion="Требуется контроль тепловых зазоров клапанов.",
    )
    res_rev = verifier.verify_ticket_draft(
        "ЯМЗ-236М2",
        valve_276_draft,
        [ch_valve_rep_276, ch_valve_op],
        ml=ml_f01,
    )
    assert res_rev.passed is False
    assert "UNRESOLVED_SOURCE_CONFLICT" in res_rev.error_codes

    # 2. Full evidence parity: citing a non-conflicting same-unit chunk still detects sibling conflict on that unit.
    ch_valve_neutral = _chunk(
        chunk_id="G1-YAMZ236M2-OP-P0030-C01",
        document_id="G1-YAMZ236M2-OP",
        pdf_page=30,
        text="Проверить тепловые зазоры клапанов щупом 0,25–0,30 мм на двигателе ЯМЗ-236М2.",
    )
    neutral_item = GroundedItem(
        text="Проверить тепловые зазоры клапанов щупом 0,25–0,30 мм на двигателе ЯМЗ-236М2.",
        references=[ch_valve_neutral.to_ticket_reference("Проверить тепловые зазоры клапанов щупом 0,25–0,30 мм")],
        item_kind="check",
        required_conditions=[],
    )
    neutral_draft = _draft(
        ml=ml_f01,
        items=[neutral_item],
        conclusion="Требуется проверка зазоров клапанов.",
    )
    res_indirect = verifier.verify_ticket_draft(
        "ЯМЗ-236М2",
        neutral_draft,
        [ch_valve_neutral, ch_valve_op, ch_valve_rep_269],
        ml=ml_f01,
    )
    assert res_indirect.passed is False
    assert "UNRESOLVED_SOURCE_CONFLICT" in res_indirect.error_codes

    # 3. Extraction under valve conflict blocks conflicted chunks AND third same-topic chunk REP p.276.
    assert (
        verifier.extract_verified_checks(
            "ЯМЗ-236М2",
            ml_f01,
            [ch_valve_op, ch_valve_rep_269, ch_valve_rep_276],
            [],
        )
        == []
    )

    # 4. Same-unit oil-pressure sibling conflicts (polarity AND numeric) MUST still fail oil-pressure draft.
    ml_f02 = _ml(
        vehicle_id="SYN-001",
        session_id="SYN-S-0004",
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        anomaly_score=0.82,
        confidence=0.81,
        description="Падение давления масла в системе смазки двигателя.",
    )
    oil_checks = verifier.extract_verified_checks("ЯМЗ-236М2", ml_f02, [ch_oil], [])
    assert len(oil_checks) == 1
    oil_draft = _draft(
        ml=ml_f02,
        items=oil_checks,
        conclusion="Требуется проверка давления масла в системе смазки.",
        urgency="high",
    )
    oil_patch = _draft(
        ml=ml_f02,
        items=oil_checks,
        conclusion="Осмотр системы смазки в боксе.",
        urgency="high",
        human_edited=True,
        draft_version=2,
    )

    ch_oil_rep_polarity = _chunk(
        chunk_id="G1-YAMZ236M2-REP-P0207-C01",
        document_id="G1-YAMZ236M2-REP",
        pdf_page=207,
        text="На холодном двигателе ЯМЗ-236М2 проверить давление масла в системе смазки: не менее 1,0 кгс/см².",
    )
    res_oil_pol = verifier.verify_ticket_draft(
        "ЯМЗ-236М2",
        oil_draft,
        [ch_oil, ch_oil_rep_polarity],
        ml=ml_f02,
    )
    res_oil_pol_patch = verifier.verify_patched_draft(
        "ЯМЗ-236М2",
        oil_draft,
        oil_patch,
        [ch_oil, ch_oil_rep_polarity],
        ml=ml_f02,
    )
    assert res_oil_pol.passed is False and "UNRESOLVED_SOURCE_CONFLICT" in res_oil_pol.error_codes
    assert any(c.conflict_kind == "condition_polarity" for c in res_oil_pol.conflicts)
    assert res_oil_pol_patch.passed is False and "UNRESOLVED_SOURCE_CONFLICT" in res_oil_pol_patch.error_codes

    ch_oil_rep_numeric = _chunk(
        chunk_id="G1-YAMZ236M2-REP-P0208-C01",
        document_id="G1-YAMZ236M2-REP",
        pdf_page=208,
        text=(
            "На прогретом двигателе ЯМЗ-236М2 проверить давление масла в системе смазки: "
            "на номинальной частоте вращения давление составляет 2,0–3,0 кгс/см²."
        ),
    )
    res_oil_num = verifier.verify_ticket_draft(
        "ЯМЗ-236М2",
        oil_draft,
        [ch_oil, ch_oil_rep_numeric],
        ml=ml_f02,
    )
    assert res_oil_num.passed is False and "UNRESOLVED_SOURCE_CONFLICT" in res_oil_num.error_codes
    assert any(c.conflict_kind == "numeric" for c in res_oil_num.conflicts)


def test_draft_conflict_scope_preserves_engine_foreign_entity_and_prohibition_guards() -> None:
    """Mixed-unit evidence preserves foreign-engine, foreign-entity, prohibition, and drive-permission guards."""
    from rag.index_store import IndexStore
    from rag.verifier import GroundingVerifier

    store = IndexStore.load(FIXTURE_INDEX_DIR, verify_integrity=True)
    g1_by_page = {ch.pdf_page: ch for ch in store.get_chunks_for_group("G1")}
    g2_by_page = {ch.pdf_page: ch for ch in store.get_chunks_for_group("G2")}
    ch_oil = g1_by_page[7]
    ch_valve_op = g1_by_page[31]
    ch_valve_rep_269 = g1_by_page[269]
    ch_g2 = g2_by_page[85]
    mixed_with_g2 = [ch_oil, ch_valve_op, ch_valve_rep_269, ch_g2]

    verifier = GroundingVerifier()
    ml_f02 = _ml(
        vehicle_id="SYN-001",
        session_id="SYN-S-0004",
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        anomaly_score=0.82,
        confidence=0.81,
        description="Падение давления масла в системе смазки двигателя.",
    )
    oil_checks = verifier.extract_verified_checks("ЯМЗ-236М2", ml_f02, mixed_with_g2, [])
    assert len(oil_checks) == 1

    # Foreign engine family and foreign submodel mentions fail even under mixed evidence.
    bad_engine_draft = _draft(
        ml=ml_f02,
        items=oil_checks,
        conclusion="Требуется проверка давления масла на двигателе ЯМЗ-536.",
        urgency="high",
    )
    res_eng = verifier.verify_ticket_draft("ЯМЗ-236М2", bad_engine_draft, mixed_with_g2, ml=ml_f02)
    assert res_eng.passed is False and "CROSS_ENGINE_CONTAMINATION" in res_eng.error_codes

    bad_submodel_draft = _draft(
        ml=ml_f02,
        items=oil_checks,
        conclusion="Требуется проверка давления масла и угла 10° для ЯМЗ-238КМ2.",
        urgency="high",
    )
    res_sub = verifier.verify_ticket_draft("ЯМЗ-236М2", bad_submodel_draft, mixed_with_g2, ml=ml_f02)
    assert res_sub.passed is False and "FOREIGN_SUBMODEL_NORM" in res_sub.error_codes

    # Ungrounded foreign entities (brands and raw code identifiers) remain strictly rejected.
    for token in ("Cummins", "inspection_acknowledged=True"):
        bad_ent_draft = _draft(
            ml=ml_f02,
            items=oil_checks,
            conclusion=f"Требуется проверка давления масла ({token}).",
            urgency="high",
        )
        res_ent = verifier.verify_ticket_draft("ЯМЗ-236М2", bad_ent_draft, mixed_with_g2, ml=ml_f02)
        assert res_ent.passed is False and "UNGROUNDED_FOREIGN_ENTITY" in res_ent.error_codes

        res_ans_ent = verifier.verify_answer(
            "ЯМЗ-236М2",
            _sections(
                checks=oil_checks,
                limitations=[f"Требуется подтверждение механиком ({token})."],
            ),
            [ch_oil],
            [],
            ml=ml_f02,
        )
        assert res_ans_ent.passed is False and "UNGROUNDED_FOREIGN_ENTITY" in res_ans_ent.error_codes

    # Unverified operation prohibition and unnegated drive permission remain strictly rejected.
    bad_ban_draft = _draft(
        ml=ml_f02,
        items=oil_checks,
        conclusion="Эксплуатация двигателя запрещена, выпуск машины в рейс запрещён.",
        urgency="high",
    )
    res_ban = verifier.verify_ticket_draft("ЯМЗ-236М2", bad_ban_draft, mixed_with_g2, ml=ml_f02)
    assert res_ban.passed is False and "UNVERIFIED_OPERATION_PROHIBITION" in res_ban.error_codes

    bad_drive_draft = _draft(
        ml=ml_f02,
        items=oil_checks,
        conclusion="Можно своим ходом перегнать машину на базу для проверки давления масла.",
        urgency="high",
    )
    res_drive = verifier.verify_ticket_draft("ЯМЗ-236М2", bad_drive_draft, mixed_with_g2, ml=ml_f02)
    assert res_drive.passed is False and "UNVERIFIED_DRIVE_PERMISSION" in res_drive.error_codes


def test_extract_verified_checks_mixed_prose_table_and_deontic_inspection_phrasing() -> None:
    """Mixed prose+table chunks extract prose checks while skipping table rows, passive reflexives, and repairs."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ml_f02 = _ml(
        vehicle_id="SYN-010",
        session_id="SYN-S-0010",
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        description="Признак снижения давления масла в системе смазки двигателя.",
    )
    ml_f06 = _ml(
        vehicle_id="SYN-011",
        session_id="SYN-S-0011",
        anomaly_type="F06",
        anomaly_title="Сцепление",
        description="Посторонний шум в узле сцепления при переключении.",
    )

    mixed_prose_table = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=214,
        chunk_id="G1-YAMZ236M2-REP-P0214-C01",
        breadcrumb="Система смазки",
        text=(
            "| Параметр | Норма |\n"
            "| --- | --- |\n"
            "| Давление на холостом ходу | 1,0 кгс/см² |\n"
            "Проверить герметичность масляных магистралей и редукционного клапана системы смазки."
        ),
    )
    extracted_mixed = verifier.extract_verified_checks("ЯМЗ-236М2", ml_f02, [mixed_prose_table], [])
    assert len(extracted_mixed) == 1
    assert "масляных магистралей" in extracted_mixed[0].text.lower()
    assert "|" not in extracted_mixed[0].text

    deontic_perf = _chunk(
        document_id="G3-ZMZ5234-REP",
        pdf_page=115,
        chunk_id="G3-ZMZ5234-REP-P0115-C01",
        breadcrumb="Сцепление",
        text="Выполнить повторную проверку свободного хода вилки выключения сцепления.",
    )
    extracted_deontic = verifier.extract_verified_checks("ЗМЗ-5234.10", ml_f06, [deontic_perf], [])
    assert len(extracted_deontic) == 1
    assert extracted_deontic[0].item_kind == "check"
    assert "сцепления" in extracted_deontic[0].text.lower()

    # Negative controls: table-only, multi-stage tightening, passive, repair-only, and low-OCR numeric fail closed.
    table_only = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=215,
        chunk_id="G1-YAMZ236M2-REP-P0215-C01",
        text="| Операция | Норма |\n| Проверить давление масла | 4,0–7,0 кгс/см² |",
    )
    assert verifier.extract_verified_checks("ЯМЗ-236М2", ml_f02, [table_only], []) == []

    multi_stage = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=216,
        chunk_id="G1-YAMZ236M2-REP-P0216-C01",
        text=(
            "1-й прием — предварительная затяжка 60 Н·м; 2-й прием — окончательная затяжка 135 Н·м. "
            "Проверить давление масла в системе смазки."
        ),
    )
    assert verifier.extract_verified_checks("ЯМЗ-236М2", ml_f02, [multi_stage], []) == []

    passive_only = _chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=44,
        chunk_id="G1-YAMZ236M2-OP-P0044-C01",
        text="Давление масла в системе смазки контролируется манометром на щитке приборов.",
    )
    assert verifier.extract_verified_checks("ЯМЗ-236М2", ml_f02, [passive_only], []) == []

    repair_only = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=217,
        chunk_id="G1-YAMZ236M2-REP-P0217-C01",
        text="Снять поддон картера и заменить масляный насос системы смазки.",
    )
    assert verifier.extract_verified_checks("ЯМЗ-236М2", ml_f02, [repair_only], []) == []

    low_ocr_num = _chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=45,
        chunk_id="G1-YAMZ236M2-OP-P0045-C01",
        text="Проверить давление масла в системе смазки: 4,0–7,0 кгс/см².",
        numeric_norms_eligible=False,
    )
    assert verifier.extract_verified_checks("ЯМЗ-236М2", ml_f02, [low_ocr_num], []) == []


def test_sentence_scoped_preconditions_and_multi_check_chunk_ticket_draft_with_real_verifier() -> None:
    """Sentence-scoped preconditions and multi-check chunks build valid drafts without weakening genuine guards."""
    from agent.orchestrator import build_verified_ticket_draft
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    multi_para_chunk = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=267,
        chunk_id="G1-YAMZ236M2-REP-P0267-C01",
        breadcrumb="Техническое обслуживание",
        text=(
            "Проверку зазоров клапанов проводить на холодном двигателе: впускные 0,25 мм, выпускные 0,30 мм. "
            "Осмотреть радиатор, патрубки и термостат системы охлаждения на отсутствие подтекания жидкости."
        ),
    )
    ml_f03 = _ml(
        vehicle_id="SYN-012",
        session_id="SYN-S-0012",
        anomaly_type="F03",
        anomaly_title="Перегрев, охлаждающая жидкость в масле",
        description="Признаки перегрева двигателя и отклонений в системе охлаждения.",
    )
    out_f03 = build_verified_ticket_draft(
        chat_id="chat-ver-1",
        context_version=1,
        engine_model="ЯМЗ-236М2",
        ml=ml_f03,
        retrieved_chunks=[multi_para_chunk],
        verifier=verifier,
    )
    assert out_f03.can_submit is True
    assert out_f03.draft is not None
    assert len(out_f03.draft.operations) == 1
    assert "радиатор" in out_f03.draft.operations[0].lower()

    # Dropping a mandatory precondition on the supporting sentence itself is still rejected and reconstructed safely.
    ml_f01 = _ml(
        vehicle_id="SYN-012",
        session_id="SYN-S-0013",
        anomaly_type="F01",
        anomaly_title="Клапанный механизм",
        description="Стук клапанов.",
    )
    out_drop = build_verified_ticket_draft(
        chat_id="chat-ver-2",
        context_version=1,
        engine_model="ЯМЗ-236М2",
        ml=ml_f01,
        retrieved_chunks=[multi_para_chunk],
        verifier=verifier,
        candidate_operations=["Проверить зазоры клапанов: впускные 0,25 мм, выпускные 0,30 мм."],
    )
    assert out_drop.can_submit is True
    assert out_drop.draft is not None
    assert "холодном" in out_drop.draft.operations[0].lower()

    # Chunk containing multiple verified inspection checks produces a contract-valid TicketDraft.
    two_checks_chunk = _chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=24,
        chunk_id="G1-YAMZ236M2-OP-P0024-C01",
        breadcrumb="Система смазки",
        text=(
            "Проверить уровень масла в картере двигателя указателем уровня масла. "
            "Проверить герметичность масляного фильтра и соединений системы смазки."
        ),
    )
    ml_f02 = _ml(
        vehicle_id="SYN-012",
        session_id="SYN-S-0014",
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        description="Признак снижения давления масла в системе смазки двигателя.",
    )
    out_two = build_verified_ticket_draft(
        chat_id="chat-ver-3",
        context_version=1,
        engine_model="ЯМЗ-236М2",
        ml=ml_f02,
        retrieved_chunks=[two_checks_chunk],
        verifier=verifier,
    )
    assert out_two.can_submit is True
    assert out_two.draft is not None
    assert len(out_two.draft.operations) == 1
    assert out_two.draft.references == out_two.draft.operation_evidence[0].references


def test_generalized_source_conflict_detection_positive_and_negative_invariants() -> None:
    """Semantic conflict detection catches cross-manual and same-manual contradictions without false positives."""
    from agent.orchestrator import build_verified_ticket_draft
    from rag.text_norm import find_raw_source_conflicts
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()

    # 1. Positive (cross-manual, header-inherited dual-unit spec table vs prose): genuine pressure conflict.
    ch_op_tbl = _chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=7,
        chunk_id="SYN-OIL-OP-P0007",
        text=(
            "Давление масла в системе смазки,\n"
            "кПа (кгс/см2)\n"
            "при номинальной частоте вращения\n"
            "400-700 (4-7)\n"
            "при минимальной частоте холостого хода, не менее\n"
            "100 (1,0)"
        ),
    )
    ch_rep_tbl = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=12,
        chunk_id="SYN-OIL-REP-P0012",
        text=(
            "Давление масла в системе смазки, кПа (кгс/см2)\n"
            "при номинальной частоте вращения\n"
            "400-730 (4-7,3)\n"
            "при минимальной частоте холостого хода, не менее\n"
            "100 (1,0)"
        ),
    )
    ch_op_prose = _chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=19,
        chunk_id="SYN-OIL-OP-P0019",
        text=(
            "Давление масла в масляной магистрали прогретого двигателя\n"
            "на номинальной частоте вращения составляет 400-700 кПа (4-7 кгс/см2)."
        ),
    )
    oil_conflicts_tbl = verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_op_tbl, ch_rep_tbl])
    assert len(oil_conflicts_tbl) == 1
    assert oil_conflicts_tbl[0].conflict_kind == "numeric"
    assert {
        (oil_conflicts_tbl[0].source_a.document_id, oil_conflicts_tbl[0].source_a.pdf_page),
        (oil_conflicts_tbl[0].source_b.document_id, oil_conflicts_tbl[0].source_b.pdf_page),
    } == {("G1-YAMZ236M2-OP", 7), ("G1-YAMZ236M2-REP", 12)}

    oil_conflicts_prose = verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_op_prose, ch_rep_tbl])
    assert len(oil_conflicts_prose) == 1
    assert oil_conflicts_prose[0].conflict_kind == "numeric"

    # Cross-unit genuine conflict (0.4-0.7 MPa vs 400-730 kPa).
    cross_unit_conflict = find_raw_source_conflicts(
        [
            ("G1-YAMZ236M2-OP", "G1", "Давление масла в системе смазки на номинальной частоте 0,4–0,7 МПа."),
            ("G1-YAMZ236M2-REP", "G1", "Давление масла в системе смазки на номинальной частоте 400–730 кПа."),
        ]
    )
    assert len(cross_unit_conflict) == 1
    assert cross_unit_conflict[0].conflict_kind == "numeric"

    # 2. Positive (same-manual, different pages): axial clearance AND tightening stages conflict,
    #    while torque unit-conversion rounding (g=9.80665 vs g=10) does NOT conflict.
    ch_rep_p41 = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=41,
        chunk_id="SYN-MB-REP-P0041",
        text=(
            "Болты крепления крышек коренных подшипников затянуть в два приема "
            "моментом 421–461 Н·м (43–47 кгс·м), а стяжных болтов 89–118 Н·м (9–12 кгс·м). "
            "Осевой зазор упорного подшипника коленчатого вала должен быть 0,101–0,345 мм."
        ),
    )
    ch_rep_p248 = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=248,
        chunk_id="SYN-MB-REP-P0248",
        text=(
            "Затяжку болтов крепления крышек коренных подшипников производить не менее, чем в три приема "
            "моментом 421–461 Н⋅м (42–46 кгс·м), а стяжных болтов 90–120 Н⋅м (9–12 кгс·м). "
            "Осевой зазор упорного подшипника коленчатого вала должен быть\n"
            "от 0,08 до 0,31 мм."
        ),
    )
    mb_conflicts = verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_rep_p41, ch_rep_p248])
    assert len(mb_conflicts) == 2
    assert all(c.conflict_kind == "numeric" for c in mb_conflicts)
    assert all(
        {
            (c.source_a.document_id, c.source_a.pdf_page),
            (c.source_b.document_id, c.source_b.pdf_page),
        }
        == {("G1-YAMZ236M2-REP", 41), ("G1-YAMZ236M2-REP", 248)}
        for c in mb_conflicts
    )
    mb_topics = {c.topic for c in mb_conflicts}
    assert any("приёмов затяжки" in t for t in mb_topics)
    assert any("зазора" in t for t in mb_topics)
    assert not any("момента затяжки" in t for t in mb_topics)

    # 3. Verification contract: honest disclosure PASSES; suppression fails CONFLICT_SILENTLY_SUPPRESSED;
    #    unilateral conflicting instruction fails UNRESOLVED_SOURCE_CONFLICT; draft fails closed.
    disclosed_mb = _sections(
        citations=[mb_conflicts[0].source_a, mb_conflicts[0].source_b],
        limitations=[
            "Обнаружено противоречие между страницами 41 и 248 руководства: "
            "уточнить действующую норму у профильного специалиста."
        ],
        conflicts=mb_conflicts,
    )
    res_ok = verifier.verify_answer("ЯМЗ-236М2", disclosed_mb, [ch_rep_p41, ch_rep_p248], mb_conflicts, ml=None)
    assert res_ok.passed is True, res_ok.error_codes

    suppressed_mb = _sections(
        citations=[ch_rep_p41.to_ticket_reference(
            'Осевой зазор упорного подшипника '
            'коленчатого вала должен быть 0,101–0,345 мм'
        )],
    )
    res_supp = verifier.verify_answer("ЯМЗ-236М2", suppressed_mb, [ch_rep_p41, ch_rep_p248], [], ml=None)
    assert res_supp.passed is False
    assert "CONFLICT_SILENTLY_SUPPRESSED" in res_supp.error_codes

    unilateral_check = GroundedItem(
        text="Установить осевой зазор упорного подшипника коленчатого вала 0,101–0,345 мм.",
        references=[
            ch_rep_p41.to_ticket_reference(
                "Осевой зазор упорного подшипника коленчатого вала должен быть 0,101–0,345 мм"
            )
        ],
        item_kind="repair_action",
        required_conditions=[],
    )
    unilateral_mb = _sections(
        repairs=[unilateral_check],
        citations=[mb_conflicts[0].source_a, mb_conflicts[0].source_b],
        limitations=["Обнаружено противоречие между страницами 41 и 248: уточнить у специалиста."],
        conflicts=mb_conflicts,
    )
    res_uni = verifier.verify_answer("ЯМЗ-236М2", unilateral_mb, [ch_rep_p41, ch_rep_p248], mb_conflicts, ml=None)
    assert res_uni.passed is False
    assert "UNRESOLVED_SOURCE_CONFLICT" in res_uni.error_codes

    ml_oil = _ml(
        vehicle_id="SYN-OIL-1",
        session_id="SYN-S-OIL",
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        description="Отклонение давления масла.",
    )
    draft_out = build_verified_ticket_draft(
        chat_id="chat-conflict-oil",
        context_version=1,
        engine_model="ЯМЗ-236М2",
        ml=ml_oil,
        retrieved_chunks=[ch_op_tbl, ch_rep_tbl],
        verifier=verifier,
        conflicts=oil_conflicts_tbl,
    )
    assert draft_out.can_submit is False
    assert draft_out.draft is None
    assert len(draft_out.conflicts) >= 1
    assert (
        draft_out.verification is None
        or "UNRESOLVED_SOURCE_CONFLICT" in draft_out.verification.error_codes
    )

    raw_draft = _draft(
        ml=ml_oil,
        items=[
            GroundedItem(
                text="Проверить давление масла в системе смазки (400–700 кПа).",
                references=[oil_conflicts_tbl[0].source_a],
                item_kind="check",
                required_conditions=[],
            )
        ],
        conclusion="Зафиксировано снижение давления масла в системе смазки.",
        urgency="high",
    )
    ver_draft = verifier.verify_ticket_draft("ЯМЗ-236М2", raw_draft, [ch_op_tbl, ch_rep_tbl], ml=ml_oil)
    assert ver_draft.passed is False
    assert "UNRESOLVED_SOURCE_CONFLICT" in ver_draft.error_codes

    # 4. Negative: equivalent unit conversions & rounding, identical ranges, angle tolerances.
    equiv_pairs = [
        (
            "Давление масла в системе смазки на номинальной частоте 0,4–0,7 МПа.",
            "Давление масла в системе смазки на номинальной частоте 400–700 кПа.",
        ),
        (
            "Давление масла в системе смазки на номинальной частоте 4–7 бар.",
            "Давление масла в системе смазки на номинальной частоте 4–7 кгс/см².",
        ),
        (
            "Момент затяжки болтов крышек коренных подшипников 430–470 Н·м (43–47 кгс·м).",
            "Момент затяжки болтов крышек коренных подшипников 421–461 Н·м (43–47 кгс·м).",
        ),
        (
            "Тепловой зазор впускных клапанов составляет 0,25–0,30 мм.",
            "Тепловой зазор впускных клапанов составляет 0,25–0,30 мм.",
        ),
        (
            "Болты крепления головки цилиндров окончательно довернуть на угол 90°±5°.",
            "Болты крепления головки цилиндров окончательно довернуть на угол 90°.",
        ),
    ]
    for txt_a, txt_b in equiv_pairs:
        assert (
            find_raw_source_conflicts(
                [("G1-YAMZ236M2-OP", "G1", txt_a), ("G1-YAMZ236M2-REP", "G1", txt_b)],
                pages=[10, 20],
            )
            == []
        )

    # 5. Negative: distinct operating conditions, regimes, parts, variants, or tool sizes.
    distinct_regime_pairs = [
        # Nominal vs idle speed
        (
            "Давление масла в системе смазки на номинальной частоте 400–700 кПа.",
            "Давление масла в системе смазки на минимальной частоте холостого хода не менее 100 кПа.",
        ),
        # Normal vs wear / prolonged service
        (
            "Давление масла в системе смазки на номинальной частоте 400–700 кПа.",
            "После длительной эксплуатации допускается снижение давления масла в системе смазки до 300 кПа.",
        ),
        # Intake vs exhaust valve
        (
            "Тепловой зазор впускных клапанов на холодном двигателе 0,30–0,40 мм.",
            "Тепловой зазор выпускных клапанов на холодном двигателе 0,40–0,50 мм.",
        ),
        # Preliminary vs final tightening stage
        (
            "Предварительный момент затяжки болтов головки цилиндров 100 Н·м.",
            "Окончательный момент затяжки болтов головки цилиндров 220 Н·м.",
        ),
        # Nominal adjustment vs post-rotation check allowance
        (
            "Тепловые зазоры клапанов регулировать в пределах 0,25–0,30 мм.",
            (
                'После проворачивания коленчатого вала допускается изменение тепловых зазоров '
                'клапанов в пределах 0,20–0,40 мм.'
            ),
        ),
        # Cylinder head vs cylinder head cover tightening stages
        (
            "Болты крепления головки цилиндров затягивать в три приема.",
            "Болты крепления крышки головки цилиндров затягивать в два приема.",
        ),
        # Base vs special variant / belt branch
        (
            "Ремень водяного насоса при нажатии на короткой ветви прогибается на 7–12 мм.",
            (
                'На ряде комплектаций применен водяной насос новой конструкции; ремень '
                'водяного насоса на длинной ветви прогибается на 10–15 мм.'
            ),
        ),
        # Wrench tool size vs mechanical clearance
        (
            "Болт крепления натяжителя ремня завернуть ключом Sвн=8 мм.",
            "Прогиб ремня натяжителя при нажатии составляет 10–15 мм.",
        ),
    ]
    for txt_a, txt_b in distinct_regime_pairs:
        assert (
            find_raw_source_conflicts(
                [("G1-YAMZ236M2-OP", "G1", txt_a), ("G1-YAMZ236M2-REP", "G1", txt_b)],
                pages=[10, 20],
            )
            == []
        )

    # 6. Negative: same-document same-page does not self-conflict.
    ch_same_a = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=41,
        chunk_id="SYN-SAME-P41-C01",
        text="Осевой зазор упорного подшипника коленчатого вала 0,101–0,345 мм.",
    )
    ch_same_b = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=41,
        chunk_id="SYN-SAME-P41-C02",
        text="Осевой зазор упорного подшипника коленчатого вала 0,08–0,31 мм.",
    )
    assert verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_same_a, ch_same_b]) == []

    # 7. Negative: foreign engine group, foreign submodel, and numeric_norms_eligible=False OCR gate.
    ch_foreign_group = _chunk(
        document_id="G2-YAMZ536-OP",
        pdf_page=15,
        chunk_id="SYN-FG-G2",
        text="Давление масла в системе смазки на номинальной частоте 350–550 кПа.",
    )
    assert verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_op_tbl, ch_foreign_group]) == []

    ch_foreign_sub = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=99,
        chunk_id="SYN-FSUB-238",
        text="Для двигателя ЯМЗ-238М2 осевой зазор упорного подшипника коленчатого вала 0,08–0,31 мм.",
    )
    assert verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_rep_p41, ch_foreign_sub]) == []

    ch_low_ocr = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=12,
        chunk_id="SYN-LOWOCR-P12",
        text=ch_rep_tbl.text,
        numeric_norms_eligible=False,
    )
    assert verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_op_tbl, ch_low_ocr]) == []


def test_main_bearing_vertical_unit_equivalence_vs_horizontal_tie_bolt_conflict() -> None:
    """p.56/p.286 vertical torque rounding is non-conflict while horizontal/tie-bolt range mismatch is true conflict."""
    from rag.text_norm import find_raw_source_conflicts
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()
    ch_p56 = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=56,
        chunk_id="SYN-P56-MB",
        text=(
            "Крышки коренных подшипников крепятся вертикальными болтами с моментом затяжки "
            "421–461 Н·м (43–47 кгс·м), стяжные болты затягиваются моментом 88–118 Н·м (9–12 кгс·м)."
        ),
    )
    ch_p286 = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=286,
        chunk_id="SYN-P286-MB",
        breadcrumb="Приложение B - Моменты затяжки основных резьбовых соединений",
        text=(
            "Момент затяжки\n"
            "Н·м (кгс·м)\n"
            "Болты крепления крышек коренных\n"
            "подшипников:\n"
            "- вертикальные 430-470 (43-47)\n"
            "- горизонтальные 100-120 (10-12)\n"
            "Болт крепления топливопровода низкого давления М16 48-50 (4,8-6)"
        ),
    )
    ch_p248 = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=248,
        chunk_id="SYN-P248-MB",
        text="Затянуть болты крепления крышек коренных подшипников моментом 421–461 Н·м (42–46 кгс·м).",
    )
    ch_op68 = _chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=68,
        chunk_id="SYN-OP68-MB",
        breadcrumb="ПРИЛОЖЕНИЯ",
        text=(
            "Момент затяжки\n"
            "Н·м (кгс·м)\n"
            "Болт крепления топливопровода низкого давления М16 48-50 (4,8-6)"
        ),
    )

    # p.56 vs p.286: ONLY horizontal/tie bolts conflict (88-118 vs 100-120); vertical 421-461 vs 430-470 is unit equiv.
    cf_56_286 = verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_p56, ch_p286])
    assert len(cf_56_286) == 1
    assert cf_56_286[0].conflict_kind == "numeric"
    assert "88" in cf_56_286[0].claim_a or "88" in cf_56_286[0].claim_b
    assert "100" in cf_56_286[0].claim_a or "100" in cf_56_286[0].claim_b

    # p.286 (430-470 / 43-47) vs p.248 (421-461 / 42-46): cross-unit g=9.80665/10 rounding -> zero conflict.
    assert verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_p286, ch_p248]) == []

    # Identical OEM table rows with internal rounding quirk (48-50 (4,8-6)) never conflict across OP and REP.
    assert verifier.detect_source_conflicts("ЯМЗ-236М2", [ch_p286, ch_op68]) == []

    # Warmup-precondition temp (80-90 °С ignition timing) vs optimal coolant operating temp (80-95 °С) -> 0 conflicts.
    warmup_pair = [
        (
            "G3-ZMZ5234-REP",
            "G3",
            "Установку момента зажигания проверять, предварительно прогрев двигатель до температуры "
            "охлаждающей жидкости 80–90 °С.",
        ),
        (
            "G3-ZMZ5234-REP",
            "G3",
            "Оптимальная рабочая температура охлаждающей жидкости двигателя составляет 80–95 °С.",
        ),
    ]
    assert find_raw_source_conflicts(warmup_pair, pages=[64, 158]) == []


def test_nm_only_and_split_torque_tables_unit_equivalence_and_split_angle_verification() -> None:
    """N·m-only tables, split breadcrumb/pipe torque tables, split angle superscripts, and unit equivalence verify."""
    from rag.text_norm import is_toc_chunk
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()

    # 1. N·m-only torque appendix (e.g. G2-REP pp.584-587) with Sвн=6 wrench size.
    ch_nm_only = _chunk(
        document_id="G2-YAMZ536-REP",
        pdf_page=585,
        chunk_id="SYN-G2-NM-ONLY",
        breadcrumb="Порядок и моменты затяжки деталей крепления основных узлов",
        text=(
            "Моменты затяжки Мкр (в Н·м)\n"
            "| Наименование соединения | Ключ | Мкр |\n"
            "| --- | --- | --- |\n"
            "| Болт крепления крышки масляного насоса | Sвн=6 | 50-55 |"
        ),
    )
    ok_nm = GroundedItem(
        text="Затянуть болт крепления крышки масляного насоса моментом 50–55 Н·м.",
        references=[ch_nm_only.to_ticket_reference("| Болт крепления крышки масляного насоса | Sвн=6 | 50-55 |")],
        item_kind="repair_action",
        required_conditions=[],
    )
    assert verifier.verify_answer("ЯМЗ-536", _sections(repairs=[ok_nm]), [ch_nm_only], [], ml=None).passed is True

    bad_nm = ok_nm.model_copy(
        update={"text": "Затянуть болт крепления крышки масляного насоса моментом 80–90 Н·м."}
    )
    r_bad_nm = verifier.verify_answer("ЯМЗ-536", _sections(repairs=[bad_nm]), [ch_nm_only], [], ml=None)
    assert r_bad_nm.passed is False and "UNCITED_NUMERIC_NORM" in r_bad_nm.error_codes

    # 2. Headerless split pipe torque table (physical ~9.81 N·m/kgf·m ratio) + negative visual bolt sequence.
    ch_split_pipe = _chunk(
        document_id="G4-ZMZ409-COMB",
        pdf_page=231,
        chunk_id="SYN-G4-SPLIT-PIPE",
        breadcrumb="Наименование соединения Момент",
        text=(
            "| Наименование | Значение |\n"
            "| --- | --- |\n"
            "| Болты крепления крышки шатуна | 66,6-73,5 (6,8-7,5) |"
        ),
    )
    ok_split = GroundedItem(
        text="Затянуть болты крепления крышки шатуна моментом 66,6–73,5 Н·м.",
        references=[ch_split_pipe.to_ticket_reference("| Болты крепления крышки шатуна | 66,6-73,5 (6,8-7,5) |")],
        item_kind="repair_action",
        required_conditions=[],
    )
    assert verifier.verify_answer("ЗМЗ-40905.10", _sections(repairs=[ok_split]), [ch_split_pipe], [], ml=None).passed

    bad_seq = ok_split.model_copy(
        update={"text": "Затянуть болты крепления крышки шатуна от середины к краям моментом 66,6–73,5 Н·м."}
    )
    r_bad_seq = verifier.verify_answer("ЗМЗ-40905.10", _sections(repairs=[bad_seq]), [ch_split_pipe], [], ml=None)
    assert r_bad_seq.passed is False and "UNVERIFIED_VISUAL_SEQUENCE" in r_bad_seq.error_codes

    # 3. pdfium newline-split angle superscript (180\n0±5\n0).
    ch_angle = _chunk(
        document_id="G2-YAMZ536-REP",
        pdf_page=390,
        chunk_id="SYN-G2-ANGLE",
        text="Довернуть болты крышки шатуна на угол 180\n0±5\n0 до окончательной посадки.",
    )
    ok_angle = GroundedItem(
        text="Довернуть болты крышки шатуна на угол 180°±5°.",
        references=[ch_angle.to_ticket_reference("Довернуть болты крышки шатуна на угол 180\n0±5\n0")],
        item_kind="repair_action",
        required_conditions=[],
    )
    assert verifier.verify_answer("ЯМЗ-536", _sections(repairs=[ok_angle]), [ch_angle], [], ml=None).passed is True

    bad_angle = ok_angle.model_copy(update={"text": "Довернуть болты крышки шатуна на угол 120°±5°."})
    r_bad_ang = verifier.verify_answer("ЯМЗ-536", _sections(repairs=[bad_angle]), [ch_angle], [], ml=None)
    assert r_bad_ang.passed is False and "UNCITED_NUMERIC_NORM" in r_bad_ang.error_codes

    # 4. Physical unit equivalence (400-700 kPa source -> 0,4-0,7 MPa PASS; 4,0-7,0 MPa FAIL).
    ch_press = _chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=7,
        chunk_id="SYN-G1-PRESS",
        text="Давление масла в системе смазки двигателя на номинальных оборотах 400–700 кПа.",
    )
    ok_mpa = GroundedItem(
        text="Проверить давление масла в системе смазки двигателя: норма 0,4–0,7 МПа.",
        references=[ch_press.to_ticket_reference("Давление масла в системе смазки двигателя на номинальных оборотах")],
        item_kind="check",
        required_conditions=[],
    )
    assert verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[ok_mpa]), [ch_press], [], ml=None).passed is True

    bad_mpa = ok_mpa.model_copy(
        update={"text": "Проверить давление масла в системе смазки двигателя: норма 4,0–7,0 МПа."}
    )
    r_bad_mpa = verifier.verify_answer("ЯМЗ-236М2", _sections(checks=[bad_mpa]), [ch_press], [], ml=None)
    assert r_bad_mpa.passed is False and "UNCITED_NUMERIC_NORM" in r_bad_mpa.error_codes

    # 5. Canonical TOC classifier: catches real TOC, preserves technical specs and precious-metals note.
    assert is_toc_chunk(
        "СОДЕРЖАНИЕ\n1 Общие сведения ........ 5\n2 Устройство ........ 12\n3 Ремонт ........ 40",
        "Содержание",
    )
    assert not is_toc_chunk(
        "О содержании драгоценных металлов в узлах электрооборудования двигателя.",
        "Сведения о содержании драгоценных металлов",
    )
    assert not is_toc_chunk(
        "Таблица 1 Технические характеристики двигателя\nМощность номинальная 132 кВт\nДавление масла 400-700 кПа",
        "Технические характеристики",
    )


def test_f7_repair_extraction_and_grounded_spare_parts_interface() -> None:
    """F7 repair and spare-parts extraction enforce grounding, finding ranking, and fail-closed gates."""
    from rag.verifier import GroundingVerifier

    verifier = GroundingVerifier()

    # 1. Prose repair extraction + finding_query prioritization + full verify_ticket_draft pass.
    ml_f08 = _ml(
        anomaly_type="F08",
        anomaly_title="Неисправность топливной аппаратуры",
        description="Нарушение момента впрыскивания топлива ТНВД.",
    )
    ch_f08_other = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=250,
        chunk_id="SYN-F08-OTHER",
        text="Промыть топливный фильтр грубой очистки дизельным топливом и заменить фильтрующий элемент.",
    )
    ch_f08_marks = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=257,
        chunk_id="SYN-F08-MARKS",
        text=(
            "На остановленном двигателе ослабить гайки фланца муфты опережения впрыскивания ТНВД, "
            "совместить установочные метки и затянуть гайки моментом 44–60 Н·м (4,4–6,0 кгс·м)."
        ),
    )
    reps_f08 = verifier.extract_verified_repair_actions(
        "ЯМЗ-236М2",
        ml_f08,
        [ch_f08_other, ch_f08_marks],
        [],
        finding_query="смещены установочные метки муфты опережения впрыскивания ТНВД",
    )
    assert len(reps_f08) >= 2
    assert reps_f08[0].references[0].chunk_id == ch_f08_marks.chunk_id
    assert reps_f08[0].item_kind == "repair_action"
    assert "на остановленном двигателе" in [c.lower() for c in reps_f08[0].required_conditions]

    # 2. Intact multi-stage tightening extraction keeps all stages together.
    ml_f01 = _ml(
        anomaly_type="F01",
        anomaly_title="Клапанный механизм",
        description="Стук и ослабление крепления головки цилиндров.",
    )
    ch_multistage = _chunk(
        document_id="G2-YAMZ536-REP",
        pdf_page=325,
        chunk_id="SYN-G2-MULTISTAGE",
        text=(
            "Затянуть болты крепления головки цилиндров в три приема:\n"
            "1-й прием — моментом 60 Н·м;\n"
            "2-й прием — моментом 120 Н·м;\n"
            "3-й прием — довернуть на угол 90°."
        ),
    )
    reps_ms = verifier.extract_verified_repair_actions("ЯМЗ-536", ml_f01, [ch_multistage], [])
    assert len(reps_ms) == 1
    assert "1-й прием" in reps_ms[0].text and "2-й прием" in reps_ms[0].text and "3-й прием" in reps_ms[0].text

    # 3. Troubleshooting table row extraction (G3+F05 generator bearing) + spare parts + verify_ticket_draft.
    ml_g3_f05 = _ml(
        anomaly_type="F05",
        anomaly_title="Неисправность генератора",
        description="Шум подшипника генератора.",
    )
    ch_g3_tbl = _chunk(
        document_id="G3-ZMZ5234-REP",
        pdf_page=57,
        chunk_id="SYN-G3-F05-TBL",
        text=(
            "| Возможная причина | Способ устранения |\n"
            "| --- | --- |\n"
            "| Неисправен подшипник генератора | Заменить подшипник |"
        ),
    )
    reps_g3 = verifier.extract_verified_repair_actions("ЗМЗ-5234.10", ml_g3_f05, [ch_g3_tbl], [])
    assert len(reps_g3) == 1
    assert "Заменить подшипник" in reps_g3[0].text
    parts_g3 = verifier.extract_verified_spare_parts("ЗМЗ-5234.10", [ch_g3_tbl], operations=reps_g3)
    assert parts_g3 == ["подшипник"]

    draft_g3 = _draft(
        ml=ml_g3_f05,
        items=reps_g3,
        conclusion="По результатам осмотра генератора требуется замена подшипника генератора.",
        spare_parts=parts_g3,
    )
    v_g3 = verifier.verify_ticket_draft("ЗМЗ-5234.10", draft_g3, [ch_g3_tbl], ml=ml_g3_f05)
    assert v_g3.passed is True, f"F7 draft failed: {v_g3.error_codes} {v_g3.warnings}"

    # 4. Spare parts extraction (sealant + SKU) and strict candidate filtering.
    ch_parts = _chunk(
        document_id="G4-ZMZ409-COMB",
        pdf_page=179,
        chunk_id="SYN-G4-PARTS",
        text=(
            "Заменить цепь ГРМ 40904.1006040 и гидронатяжитель, нанести герметик Loctite 243 на резьбу болта."
        ),
    )
    ml_f14 = _ml(
        anomaly_type="F14",
        anomaly_title="Привод ГРМ",
        description="Износ цепи ГРМ и гидронатяжителя.",
    )
    reps_f14 = verifier.extract_verified_repair_actions("ЗМЗ-40904.10", ml_f14, [ch_parts], [])
    assert len(reps_f14) == 1
    auto_parts = verifier.extract_verified_spare_parts("ЗМЗ-40904.10", [ch_parts], operations=reps_f14)
    assert any("40904.1006040" in p for p in auto_parts)
    assert any("Loctite 243" in p for p in auto_parts)

    filtered_parts = verifier.extract_verified_spare_parts(
        "ЗМЗ-40904.10",
        [ch_parts],
        operations=reps_f14,
        candidate_parts=[
            "гидронатяжитель",
            "Loctite 243",
            "40904.1006040",
            "99999.9999999",  # ungrounded SKU
            "Bosch фильтр",  # ungrounded foreign brand
            "ЗМЗ-409051.10 прокладка",  # foreign submodel
            "120 Н·м",  # numeric-only
        ],
    )
    assert filtered_parts == ["гидронатяжитель", "Loctite 243", "40904.1006040"]

    # 5. Negative fail-closed gates: PHYSICALLY_IMPOSSIBLE (G3+F14), NOT_COVERED (G2+F06), conflict, low OCR, garbled.
    assert verifier.extract_verified_repair_actions("ЗМЗ-5234.10", ml_f14, [ch_g3_tbl], []) == []
    ml_f06 = _ml(anomaly_type="F06", anomaly_title="Сцепление", description="Пробуксовка сцепления.")
    ch_g2_f06 = _chunk(
        document_id="G2-YAMZ536-REP",
        pdf_page=247,
        chunk_id="SYN-G2-F06",
        text="Установить кожух маховика и затянуть болты крепления картера сцепления.",
    )
    assert verifier.extract_verified_repair_actions("ЯМЗ-536", ml_f06, [ch_g2_f06], []) == []

    low_ocr_marks = ch_f08_marks.model_copy(update={"numeric_norms_eligible": False})
    assert verifier.extract_verified_repair_actions("ЯМЗ-236М2", ml_f08, [low_ocr_marks], []) == []

    garbled_tbl = (
        "| 5 | 2 | п | о | в | е | р | х |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| з | а | м | е | н | и | т | ь |\n"
        "| б | о | л | т | ы | 4 | 4 | 0 |"
    )
    ch_garbled = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=52,
        chunk_id="SYN-G1-GARBLED",
        text=garbled_tbl,
    )
    assert verifier.extract_verified_repair_actions("ЯМЗ-236М2", ml_f08, [ch_garbled], []) == []

    ch_conflict_a = _chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=31,
        chunk_id="SYN-CF-OP31",
        text="Отрегулировать тепловые зазоры клапанов менее чем через 15 минут после остановки двигателя.",
    )
    ch_conflict_b = _chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=269,
        chunk_id="SYN-CF-REP269",
        text="Отрегулировать тепловые зазоры клапанов не ранее, чем через 15 мин после остановки двигателя.",
    )
    assert verifier.extract_verified_repair_actions("ЯМЗ-236М2", ml_f01, [ch_conflict_a, ch_conflict_b], []) == []
