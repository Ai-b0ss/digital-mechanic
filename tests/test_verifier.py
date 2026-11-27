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
) -> StructuredDiagnosticSections:
    return StructuredDiagnosticSections(
        observations=list(observations or []),
        engineering_hypotheses=list(hypotheses or []),
        manual_checks=list(checks or []),
        manual_repair_actions=list(repairs or []),
        citations=list(citations or []),
        limitations=list(limitations or []),
        source_conflicts=list(conflicts or []),
        evidence_gap=None,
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
    """T-VER-08: 3-state CapabilityStatus matches exact 13 impossible pairs, 5 uncovered pairs, and G3+F11 supported."""
    from rag.manual_registry import NOT_COVERED_IN_MANUAL_PAIRS, PHYSICALLY_IMPOSSIBLE_PAIRS, ManualRegistry

    registry = ManualRegistry()
    assert isinstance(registry, EngineCapabilityPort)
    assert len(PHYSICALLY_IMPOSSIBLE_PAIRS) == 13
    assert len(NOT_COVERED_IN_MANUAL_PAIRS) == 5

    expected_impossible = {
        ("G1", "F09"), ("G1", "F11"), ("G1", "F12"), ("G1", "F13"), ("G1", "F14"),
        ("G2", "F12"), ("G2", "F13"), ("G2", "F14"),
        ("G3", "F08"), ("G3", "F09"),
        ("G4", "F08"), ("G4", "F09"), ("G4", "F11"),
    }
    expected_not_covered = {
        ("G2", "F07"), ("G3", "F07"), ("G4", "F07"),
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


def test_t_ver_09_ticket_gate_rejects_toc_generic_to_and_missing_verbatim_quote() -> None:
    """T-VER-09: verify_ticket_draft rejects TOC, generic ЕО/ТО without unit mention, and bad verbatim_quote."""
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


def test_t_ver_10_polarity_markdown_table_conflicts_and_non_blocking_dual_source_pass() -> None:
    """T-VER-10: Detects condition_polarity & Markdown-table numeric conflicts; honest dual-source PASSES."""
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

    # 3. Markdown table row cell preservation ('|') during clause-first numeric conflict detection.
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

    # False "прямого запрета не указано" when a cited chunk DOES prohibit operation must fail.
    res_false_no_ban = verifier.verify_answer(
        "ЗМЗ-40905.10",
        _sections(checks=[ban_item], limitations=["Прямого запрета эксплуатации не указано."]),
        [g4_ban_chunk],
        [],
        ml=None,
    )
    assert res_false_no_ban.passed is False


def test_t_ver_14_ungrounded_foreign_entity_gate() -> None:
    """T-VER-14: Ungrounded foreign brands (Allison, Tesla, Cummins, ZF) fail even at high stem overlap."""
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


def test_t_ver_15_ml_facts_vs_pdf_norms_gost_units_and_atomic_claims() -> None:
    """T-VER-15: ML facts, verbatim GOST units, split-digits, prose ranges, and atomic multi-chunk pass; fakes fail."""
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

    # 3. Negative mutation: lost mandatory precondition ('на холодном двигателе') rejected.
    lost_cond_item = GroundedItem(
        text="Проверить тепловые зазоры клапанов 0,30–0,40 мм.",
        references=[g2_rich.to_ticket_reference("проверить тепловые зазоры клапанов")],
        item_kind="check",
        required_conditions=[],
    )
    res_lost_cond = verifier.verify_answer("ЯМЗ-536", _sections(checks=[lost_cond_item]), [g2_rich], [], ml=ml_f01)
    assert res_lost_cond.passed is False
    assert "MISSING_REQUIRED_CONDITION" in res_lost_cond.error_codes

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

    # 8. Negative mutation: negated mechanical action blocked; 'не регулируют вопрос перегона' allowed.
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
