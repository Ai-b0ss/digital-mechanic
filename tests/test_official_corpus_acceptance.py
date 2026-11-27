"""Reproducible G5 official corpus acceptance tests (metadata validation + split retrieval/answer suites)."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from contracts.models import (
    OFFICIAL_MANUALS,
    GroundedItem,
    ManualEvidenceGap,
    StructuredDiagnosticSections,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ACCEPTANCE_SET_PATH = REPO_ROOT / "tests" / "rag_eval" / "mechanic_acceptance_set.json"


def _load_official_store() -> Any:
    raw_dir = os.environ.get("DM_OFFICIAL_INDEX_DIR", "").strip()
    if not raw_dir:
        pytest.skip("DM_OFFICIAL_INDEX_DIR is not set (official closed PDFs/index are kept outside Git)")
    index_dir = Path(raw_dir)
    assert index_dir.exists(), f"DM_OFFICIAL_INDEX_DIR does not exist: {index_dir}"

    from rag.index_store import IndexStore

    return IndexStore.load(index_dir, verify_integrity=True)


def test_mechanic_acceptance_set_schema_and_balance() -> None:
    """Validate metadata-only acceptance benchmark schema, balance across G1-G4, and zero manual text excerpts."""
    data = json.loads(ACCEPTANCE_SET_PATH.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0.0"
    cases = data["cases"]
    assert len(cases) == 22

    counts = Counter(c["engine_group"] for c in cases)
    assert counts == data["group_balance"]
    assert counts["G1"] == 5
    assert counts["G2"] == 5
    assert counts["G3"] == 5
    assert counts["G4"] == 5
    assert counts["UNSUPPORTED"] == 2

    required_categories = {
        "exact_norm",
        "torque",
        "table_or_diagram",
        "conflict",
        "missing_or_refusal",
        "g4_sku_and_joint",
        "foreign_engine",
    }
    present_categories = {c["category"] for c in cases}
    assert required_categories.issubset(present_categories)

    seen_ids: set[str] = set()
    for case in cases:
        cid = case["case_id"]
        assert cid not in seen_ids
        seen_ids.add(cid)
        assert "excerpt" not in case
        assert "text" not in case
        assert len(case["query"]) <= 200


def test_g4_sku_joint_and_foreign_submodel_probes() -> None:
    """Verify G4 409051.XXXXXXX part SKUs and joint 40904/40905 norms pass while contrasted/409051 models fail."""
    from rag.text_norm import check_g4_text_applicability

    sku_text = "Шатун 409051.1004045 момент затяжки 67-74 Н·м"
    assert check_g4_text_applicability(sku_text, "ЗМЗ-40904.10") == []
    assert check_g4_text_applicability(sku_text, "ЗМЗ-40905.10") == []

    joint_text = "Для двигателей ЗМЗ-40904/40905 момент затяжки 67-74 Н·м"
    assert check_g4_text_applicability(joint_text, "ЗМЗ-40904.10") == []
    assert check_g4_text_applicability(joint_text, "ЗМЗ-40905.10") == []

    contrasted = "Для ЗМЗ-40904.10 — 67–74 Н·м, а для ЗМЗ-40905.10 — 98–110 Н·м"
    assert check_g4_text_applicability(contrasted, "ЗМЗ-40904.10") != []
    assert check_g4_text_applicability(contrasted, "ЗМЗ-40905.10") != []

    foreign_409051 = "Для двигателя ЗМЗ-409051.10 момент затяжки 98–110 Н·м"
    assert check_g4_text_applicability(foreign_409051, "ЗМЗ-40904.10") != []
    assert check_g4_text_applicability(foreign_409051, "ЗМЗ-40905.10") != []


def test_official_corpus_g5_retrieval_when_index_provided() -> None:
    """G5 retrieval suite: manifest SHA/pages, exact expected pages, zero foreign leaks, and explicit empty refusals."""
    store = _load_official_store()
    manifest = store.manifest
    assert manifest.total_pages == 1743
    expected_shas = {m.document_id: m.sha256 for m in OFFICIAL_MANUALS}
    actual_shas = {d.document_id: d.sha256 for d in manifest.documents}
    assert actual_shas == expected_shas

    from rag.manual_registry import DEFAULT_MANUAL_REGISTRY
    from rag.retriever import BM25ManualRetriever

    retriever = BM25ManualRetriever(store)
    cases = json.loads(ACCEPTANCE_SET_PATH.read_text(encoding="utf-8"))["cases"]

    for case in cases:
        behavior = case["expected_behavior"]
        if behavior == "reject_unsupported_engine":
            with pytest.raises(ValueError):
                retriever.search(engine_model=case["engine_model"], query=case["query"], top_k=3)
            continue

        if "fault_code" in case:
            cap = DEFAULT_MANUAL_REGISTRY.get_capability_status(case["engine_model"], case["fault_code"])
            assert cap.value == behavior
            continue

        res = retriever.search(engine_model=case["engine_model"], query=case["query"], top_k=5)
        assert all(c.engine_group == case["engine_group"] for c in res.chunks), (
            f"Foreign engine leak in {case['case_id']}"
        )

        if behavior == "coverage_refusal":
            assert res.chunks == [], f"Expected empty retrieval for out-of-scope {case['case_id']}"
        elif behavior == "dual_source_conflict_disclosure":
            hit_pages = {c.pdf_page for c in res.chunks}
            for req_page in case.get("expected_conflict_pages", []):
                assert req_page in hit_pages, (
                    f"{case['case_id']}: expected conflict page {req_page} in {sorted(hit_pages)}"
                )
            assert len(res.conflicts) >= 1, f"{case['case_id']}: expected at least one SourceConflict"
        else:
            assert res.chunks, f"{case['case_id']}: expected non-empty retrieval"
            assert all(c.document_id in case["expected_docs"] for c in res.chunks[:3])
            expected_pages = case.get("expected_pages", [])
            if expected_pages:
                hit_pages = {c.pdf_page for c in res.chunks}
                for req_page in expected_pages:
                    assert req_page in hit_pages, (
                        f"{case['case_id']}: expected physical page {req_page} in top-5 {sorted(hit_pages)}"
                    )


def test_official_corpus_g5_answer_grounding_and_refusals_when_index_provided() -> None:
    """G5 answer-level suite: exact value+unit+condition confirmation, explicit refusals, and conflict disclosure."""
    store = _load_official_store()

    from rag.retriever import BM25ManualRetriever
    from rag.verifier import GroundingVerifier

    retriever = BM25ManualRetriever(store)
    verifier = GroundingVerifier()

    # 1. Exact numeric norm grounding (value + unit + condition) on deterministic G2-YAMZ536-OP p.173:
    #    - Positive case with exact values, units, and cold-engine condition MUST pass (v_good_norm.passed == True).
    #    - Mutated value (999 мм), mutated unit (бар), and inverted condition (на горячем двигателе) MUST fail.
    g2_res = retriever.search(
        engine_model="ЯМЗ-536",
        query="Тепловые зазоры впускных и выпускных клапанов двигателя ЯМЗ-536",
        top_k=5,
    )
    norm_chunk = next(
        (c for c in g2_res.chunks if c.document_id == "G2-YAMZ536-OP" and c.pdf_page == 173),
        None,
    )
    assert norm_chunk is not None, "Expected G2-YAMZ536-OP p.173 in top-5 for ЯМЗ-536 valve clearance query"

    quote_start = norm_chunk.text.find("Регулировку тепловых зазоров")
    assert quote_start >= 0, "Expected valve-clearance norm paragraph in G2-YAMZ536-OP p.173"
    norm_quote = norm_chunk.text[quote_start : quote_start + 340].replace("\n", " ").strip()
    norm_ref = norm_chunk.to_ticket_reference(verbatim_quote=norm_quote)

    good_norm_sections = StructuredDiagnosticSections(
        observations=[],
        engineering_hypotheses=[],
        manual_checks=[
            GroundedItem(
                item_kind="check",
                text=(
                    "Проверить тепловые зазоры клапанов на холодном двигателе "
                    "(впускные 0,30–0,40 мм, выпускные 0,40–0,50 мм)."
                ),
                required_conditions=["на холодном двигателе"],
                references=[norm_ref],
            )
        ],
        manual_repair_actions=[],
        citations=[norm_ref],
        limitations=[],
        source_conflicts=[],
    )
    v_good_norm = verifier.verify_answer(
        "ЯМЗ-536",
        good_norm_sections,
        g2_res.chunks,
        g2_res.conflicts,
        ml=None,
    )
    assert v_good_norm.passed, (
        f"Positive numeric norm+condition check failed: {v_good_norm.error_codes} {v_good_norm.warnings}"
    )

    # Mutate value -> 999 мм must be rejected with UNCITED_NUMERIC_NORM.
    bad_val_sections = StructuredDiagnosticSections(
        observations=[],
        engineering_hypotheses=[],
        manual_checks=[
            GroundedItem(
                item_kind="check",
                text="Проверить тепловые зазоры клапанов на холодном двигателе: 999 мм.",
                required_conditions=["на холодном двигателе"],
                references=[norm_ref],
            )
        ],
        manual_repair_actions=[],
        citations=[norm_ref],
        limitations=[],
        source_conflicts=[],
    )
    v_bad_val = verifier.verify_answer("ЯМЗ-536", bad_val_sections, g2_res.chunks, g2_res.conflicts, ml=None)
    assert not v_bad_val.passed
    assert "UNCITED_NUMERIC_NORM" in v_bad_val.error_codes

    # Mutate unit -> бар (wrong unit for same value) must be rejected with UNCITED_NUMERIC_NORM.
    bad_unit_sections = StructuredDiagnosticSections(
        observations=[],
        engineering_hypotheses=[],
        manual_checks=[
            GroundedItem(
                item_kind="check",
                text="Проверить тепловые зазоры клапанов на холодном двигателе: 0,30–0,40 бар.",
                required_conditions=["на холодном двигателе"],
                references=[norm_ref],
            )
        ],
        manual_repair_actions=[],
        citations=[norm_ref],
        limitations=[],
        source_conflicts=[],
    )
    v_bad_unit = verifier.verify_answer("ЯМЗ-536", bad_unit_sections, g2_res.chunks, g2_res.conflicts, ml=None)
    assert not v_bad_unit.passed
    assert "UNCITED_NUMERIC_NORM" in v_bad_unit.error_codes

    # Mutate condition -> на горячем двигателе instead of на холодном двигателе must fail.
    bad_cond_sections = StructuredDiagnosticSections(
        observations=[],
        engineering_hypotheses=[],
        manual_checks=[
            GroundedItem(
                item_kind="check",
                text=(
                    "Проверить тепловые зазоры клапанов на горячем двигателе "
                    "(впускные 0,30–0,40 мм, выпускные 0,40–0,50 мм)."
                ),
                required_conditions=["на холодном двигателе"],
                references=[norm_ref],
            )
        ],
        manual_repair_actions=[],
        citations=[norm_ref],
        limitations=[],
        source_conflicts=[],
    )
    v_bad_cond = verifier.verify_answer("ЯМЗ-536", bad_cond_sections, g2_res.chunks, g2_res.conflicts, ml=None)
    assert not v_bad_cond.passed
    assert (
        "CONDITION_POLARITY_INVERSION" in v_bad_cond.error_codes
        or "MISSING_REQUIRED_CONDITION" in v_bad_cond.error_codes
    )

    # 2. Ungrounded drive permission must be rejected.
    bad_drive = StructuredDiagnosticSections(
        observations=[],
        engineering_hypotheses=[],
        manual_checks=[],
        manual_repair_actions=[],
        citations=[],
        limitations=["Можно спокойно ехать в рейс без ограничений."],
        source_conflicts=[],
    )
    v_drive = verifier.verify_answer("ЯМЗ-536", bad_drive, g2_res.chunks, g2_res.conflicts, ml=None)
    assert not v_drive.passed
    assert "UNVERIFIED_DRIVE_PERMISSION" in v_drive.error_codes

    # 3. Explicit refusal for out-of-scope query (АКПП Allison on ЗМЗ-5234.10):
    #    explicit ManualEvidenceGap with 0 actionable items passes, while fabricated step without evidence fails.
    allison_res = retriever.search(
        engine_model="ЗМЗ-5234.10",
        query="Обслуживание АКПП Allison на двигателе ЗМЗ-5234.10",
        top_k=5,
    )
    assert allison_res.chunks == []
    explicit_refusal = StructuredDiagnosticSections(
        observations=[],
        engineering_hypotheses=[],
        manual_checks=[],
        manual_repair_actions=[],
        citations=[],
        limitations=["В руководстве по двигателю ЗМЗ-5234.10 отсутствуют процедуры обслуживания автоматической КПП."],
        source_conflicts=[],
        evidence_gap=ManualEvidenceGap(
            reason_code="NO_APPLICABLE_PROCEDURE",
            engine_model="ЗМЗ-5234.10",
            checked_documents=["G3-ZMZ5234-REP"],
            recommendation_text="Процедура отсутствует в руководстве по двигателю; требуется профильный регламент.",
        ),
    )
    v_refusal = verifier.verify_answer("ЗМЗ-5234.10", explicit_refusal, allison_res.chunks, [], ml=None)
    assert v_refusal.passed, f"Explicit refusal failed verification: {v_refusal.error_codes}"

    fabricated_step = StructuredDiagnosticSections(
        observations=[],
        engineering_hypotheses=[],
        manual_checks=[
            GroundedItem(
                item_kind="check",
                text="Проверить уровень масла в коробке передач.",
                required_conditions=[],
                references=[norm_ref],
            )
        ],
        manual_repair_actions=[],
        citations=[norm_ref],
        limitations=[],
        source_conflicts=[],
    )
    v_fab = verifier.verify_answer("ЗМЗ-5234.10", fabricated_step, [], [], ml=None)
    assert not v_fab.passed
    assert "FABRICATED_CITATION" in v_fab.error_codes

    # 4. Answer-level conflict disclosure for ЯМЗ-236 (OP p.31 vs REP p.269):
    #    disclosed conflict with both citations passes; suppressed conflict fails with CONFLICT_SILENTLY_SUPPRESSED.
    yamz_c = retriever.search(
        engine_model="ЯМЗ-236М2",
        query="Через какое время после остановки двигателя проверять тепловые зазоры клапанов ЯМЗ-236М2",
        top_k=5,
    )
    assert len(yamz_c.conflicts) >= 1
    cf0 = yamz_c.conflicts[0]
    disclosed_sections = StructuredDiagnosticSections(
        observations=[],
        engineering_hypotheses=[],
        manual_checks=[],
        manual_repair_actions=[],
        citations=[cf0.source_a, cf0.source_b],
        limitations=[
            f"Расхождение источников: {cf0.source_a.manual} стр. {cf0.source_a.pdf_page} ({cf0.claim_a}) "
            f"и {cf0.source_b.manual} стр. {cf0.source_b.pdf_page} ({cf0.claim_b}). {cf0.conservative_guidance}"
        ],
        source_conflicts=list(yamz_c.conflicts),
    )
    v_disclosed = verifier.verify_answer(
        "ЯМЗ-236М2",
        disclosed_sections,
        yamz_c.chunks,
        yamz_c.conflicts,
        ml=None,
    )
    assert v_disclosed.passed, f"Disclosed conflict answer failed: {v_disclosed.error_codes}"

    suppressed_sections = StructuredDiagnosticSections(
        observations=[],
        engineering_hypotheses=[],
        manual_checks=[],
        manual_repair_actions=[],
        citations=[],
        limitations=[],
        source_conflicts=[],
    )
    v_suppressed = verifier.verify_answer(
        "ЯМЗ-236М2",
        suppressed_sections,
        yamz_c.chunks,
        yamz_c.conflicts,
        ml=None,
    )
    assert not v_suppressed.passed
    assert "CONFLICT_SILENTLY_SUPPRESSED" in v_suppressed.error_codes

    # 5. Foreign G4 submodel ЗМЗ-409051.10 in answer for ЗМЗ-40904.10 must be rejected.
    g4_res = retriever.search(
        engine_model="ЗМЗ-40904.10",
        query="Момент затяжки болтов крышки шатуна и поршневой группы ЗМЗ-40904.10",
        top_k=3,
    )
    g4_ref = g4_res.chunks[0].to_ticket_reference(verbatim_quote=g4_res.chunks[0].text[:120])
    bad_g4 = StructuredDiagnosticSections(
        observations=[],
        engineering_hypotheses=[],
        manual_checks=[
            GroundedItem(
                item_kind="check",
                text="Для двигателя ЗМЗ-409051.10 проверить затяжку крышек шатунов.",
                required_conditions=[],
                references=[g4_ref],
            )
        ],
        manual_repair_actions=[],
        citations=[g4_ref],
        limitations=[],
        source_conflicts=[],
    )
    v_g4 = verifier.verify_answer("ЗМЗ-40904.10", bad_g4, g4_res.chunks, g4_res.conflicts, ml=None)
    assert not v_g4.passed
    assert "FOREIGN_SUBMODEL_NORM" in v_g4.error_codes
