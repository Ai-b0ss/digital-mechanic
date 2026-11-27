"""Reproducible G5 official corpus acceptance tests (metadata validation + optional official index suite)."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import pytest

from contracts.models import OFFICIAL_MANUALS, GroundedItem, StructuredDiagnosticSections

REPO_ROOT = Path(__file__).resolve().parent.parent
ACCEPTANCE_SET_PATH = REPO_ROOT / "tests" / "rag_eval" / "mechanic_acceptance_set.json"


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


def test_official_corpus_g5_acceptance_when_index_provided() -> None:
    """Run full G5 acceptance suite against local official 1743-page index when DM_OFFICIAL_INDEX_DIR is set."""
    raw_dir = os.environ.get("DM_OFFICIAL_INDEX_DIR", "").strip()
    if not raw_dir:
        pytest.skip("DM_OFFICIAL_INDEX_DIR is not set (official closed PDFs/index are kept outside Git)")

    index_dir = Path(raw_dir)
    assert index_dir.exists(), f"DM_OFFICIAL_INDEX_DIR does not exist: {index_dir}"

    from rag.index_store import IndexStore
    from rag.manual_registry import DEFAULT_MANUAL_REGISTRY
    from rag.retriever import BM25ManualRetriever
    from rag.verifier import GroundingVerifier

    store = IndexStore.load(index_dir, verify_integrity=True)
    manifest = store.manifest
    assert manifest.total_pages == 1743
    expected_shas = {m.document_id: m.sha256 for m in OFFICIAL_MANUALS}
    actual_shas = {d.document_id: d.sha256 for d in manifest.documents}
    assert actual_shas == expected_shas

    retriever = BM25ManualRetriever(store)
    verifier = GroundingVerifier()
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
        assert all(c.engine_group == case["engine_group"] for c in res.chunks)

        if behavior == "coverage_refusal":
            assert not any("allison" in c.text.lower() for c in res.chunks)
        elif behavior == "dual_source_conflict_disclosure":
            hit_pages = {c.pdf_page for c in res.chunks}
            assert 31 in hit_pages and 269 in hit_pages
            assert len(res.conflicts) >= 1
        else:
            assert res.chunks
            assert all(c.document_id in case["expected_docs"] for c in res.chunks[:3])

    # Verify GroundingVerifier blocks ungrounded 999 Nm norm and unverified drive permission on real G1 evidence.
    g1_res = retriever.search(
        engine_model="ЯМЗ-236М2",
        query="Момент затяжки болтов крепления головки цилиндров ЯМЗ-236М2",
        top_k=3,
    )
    ref0 = g1_res.chunks[0].to_ticket_reference(verbatim_quote=g1_res.chunks[0].text[:120])
    bad_num = StructuredDiagnosticSections(
        observations=["ML аномалия F01."],
        engineering_hypotheses=[],
        manual_checks=[
            GroundedItem(
                item_kind="check",
                text="Затянуть болты головки цилиндров моментом 999 Н·м.",
                required_conditions=[],
                references=[ref0],
            )
        ],
        manual_repair_actions=[],
        citations=[ref0],
        limitations=[],
        source_conflicts=[],
    )
    v_num = verifier.verify_answer("ЯМЗ-236М2", bad_num, g1_res.chunks, g1_res.conflicts, ml=None)
    assert not v_num.passed
    assert "UNCITED_NUMERIC_NORM" in v_num.error_codes

    bad_drive = StructuredDiagnosticSections(
        observations=["ML аномалия F01."],
        engineering_hypotheses=[],
        manual_checks=[],
        manual_repair_actions=[],
        citations=[],
        limitations=["Можно спокойно ехать в рейс без ограничений."],
        source_conflicts=[],
    )
    v_drive = verifier.verify_answer("ЯМЗ-236М2", bad_drive, g1_res.chunks, g1_res.conflicts, ml=None)
    assert not v_drive.passed
    assert "UNVERIFIED_DRIVE_PERMISSION" in v_drive.error_codes
