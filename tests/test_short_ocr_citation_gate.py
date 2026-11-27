"""Targeted tests for short OCR noise citation gating and reproducible metadata-only snapshot rebuild."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from contracts.models import OFFICIAL_MANUALS, IndexedPage, IndexManifest


def test_short_ocr_noise_and_blank_notes_gated_non_citable() -> None:
    """Short OCR diagram noise (<25 clean chars) and blank stubs must be citation_eligible=False."""
    from rag.pdf_ingest import chunk_indexed_page, is_citation_ineligible_text

    doc = OFFICIAL_MANUALS[1]  # G1-YAMZ236M2-REP
    assert is_citation_ineligible_text("< са а «| р р 9 \\ ays}") is True
    assert is_citation_ineligible_text("ДЛЯ ЗАМЕТОК 284") is True
    assert is_citation_ineligible_text("49") is True
    assert (
        is_citation_ineligible_text(
            "Проверить тепловые зазоры клапанов на холодном двигателе: 0,30–0,40 мм."
        )
        is False
    )

    short_ocr_page = IndexedPage(
        document_id=doc.document_id,
        manual_citation=doc.manual_citation,
        engine_group=doc.engine_group,
        pdf_page=49,
        text="< са а «| р р 9 \\ ays}",
        tables=[],
        extraction_mode="ocr",
        rotation_deg=0,
        ocr_confidence=0.55,
        ocr_min_numeric_confidence=0.60,
        numeric_norms_eligible=False,
        has_visual_diagram=False,
        diagram_labels=[],
    )
    chunks_short = chunk_indexed_page(
        doc,
        short_ocr_page,
        document_sha256=doc.sha256,
        document_version=f"{doc.document_id}@{doc.sha256[:12]}",
        index_version="idx-test000000000001",
    )
    assert len(chunks_short) == 1
    assert chunks_short[0]["citation_eligible"] is False
    assert chunks_short[0]["numeric_norms_eligible"] is False

    # Valid OCR page (>=25 clean chars) with low numeric confidence stays citable but numeric-gated.
    valid_ocr_page = IndexedPage(
        document_id=doc.document_id,
        manual_citation=doc.manual_citation,
        engine_group=doc.engine_group,
        pdf_page=144,
        text="Проверка и регулировка тепловых зазоров клапанного механизма после остановки двигателя.",
        tables=[],
        extraction_mode="ocr",
        rotation_deg=0,
        ocr_confidence=0.72,
        ocr_min_numeric_confidence=0.25,
        numeric_norms_eligible=False,
        has_visual_diagram=False,
        diagram_labels=[],
    )
    chunks_valid = chunk_indexed_page(
        doc,
        valid_ocr_page,
        document_sha256=doc.sha256,
        document_version=f"{doc.document_id}@{doc.sha256[:12]}",
        index_version="idx-test000000000001",
    )
    assert len(chunks_valid) == 1
    assert chunks_valid[0]["citation_eligible"] is True
    assert chunks_valid[0]["numeric_norms_eligible"] is False


def test_rebuild_snapshot_citation_gates_is_immutable_and_fixes_short_ocr_stubs(tmp_path: Path) -> None:
    """Rebuilding metadata gates preserves source snapshot immutability and produces a clean new snapshot."""
    from rag.index_store import IndexStore, compute_chunks_content_sha256, stage_and_publish_snapshot
    from rag.pdf_ingest import rebuild_snapshot_citation_gates
    from scripts.audit_official_corpus_readonly import assert_sanitized_report, run_readonly_audit

    doc = OFFICIAL_MANUALS[1]  # G1-YAMZ236M2-REP
    src_dir = tmp_path / "src_idx"
    dst_dir = tmp_path / "dst_idx"

    raw_records = [
        # Short OCR diagram noise erroneously marked citation_eligible=True in source
        {
            "chunk_id": "G1-YAMZ236M2-REP-P0049-C01",
            "document_id": doc.document_id,
            "manual": doc.manual_citation,
            "engine_group": doc.engine_group,
            "pdf_page": 49,
            "document_sha256": doc.sha256,
            "document_version": f"{doc.document_id}@{doc.sha256[:12]}",
            "index_version": "idx-src0000000000001",
            "text": "< са а «| р р 9 \\ ays}",
            "breadcrumb": "< са а «| р р 9",
            "score": 0.0,
            "provenance_verified": True,
            "citation_eligible": True,
            "numeric_norms_eligible": False,
            "has_visual_diagram": False,
            "diagram_labels": [],
            "extraction_method": "ocr",
            "rotation_deg": 0,
            "ocr_confidence": 0.55,
            "ocr_min_numeric_confidence": 0.60,
            "tables": [],
        },
        # Valid OCR page (>=25 clean chars, low numeric confidence)
        {
            "chunk_id": "G1-YAMZ236M2-REP-P0144-C01",
            "document_id": doc.document_id,
            "manual": doc.manual_citation,
            "engine_group": doc.engine_group,
            "pdf_page": 144,
            "document_sha256": doc.sha256,
            "document_version": f"{doc.document_id}@{doc.sha256[:12]}",
            "index_version": "idx-src0000000000001",
            "text": "Проверка и регулировка тепловых зазоров клапанного механизма после остановки двигателя.",
            "breadcrumb": "Проверка и регулировка тепловых зазоров",
            "score": 0.0,
            "provenance_verified": True,
            "citation_eligible": True,
            "numeric_norms_eligible": True,  # erroneously ungated in source
            "has_visual_diagram": False,
            "diagram_labels": [],
            "extraction_method": "ocr",
            "rotation_deg": 0,
            "ocr_confidence": 0.65,
            "ocr_min_numeric_confidence": 0.20,
            "tables": [],
        },
    ]

    src_sha = compute_chunks_content_sha256(raw_records)
    src_manifest = IndexManifest(
        index_version="idx-src0000000000001",
        snapshot_id="src_v1",
        extractor_version="pdfium-plumber-v1.0",
        ocr_backend="tesseract",
        created_at="2026-11-27T00:00:00Z",
        documents=[doc],
        total_pages=doc.pages,
        total_chunks=len(raw_records),
        citable_chunks=2,
        chunks_content_sha256=src_sha,
    )
    stage_and_publish_snapshot(src_dir, snapshot_id="src_v1", manifest=src_manifest, chunk_records=raw_records)

    before_hashes = {
        str(p.relative_to(src_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(src_dir.rglob("*"))
        if p.is_file()
    }

    with pytest.raises(ValueError, match="distinct"):
        rebuild_snapshot_citation_gates(src_dir, src_dir)

    new_manifest = rebuild_snapshot_citation_gates(src_dir, dst_dir, snapshot_id="src_v2_gated")
    assert new_manifest.snapshot_id == "src_v2_gated"
    assert new_manifest.index_version != src_manifest.index_version
    assert new_manifest.chunks_content_sha256 != src_manifest.chunks_content_sha256
    assert new_manifest.citable_chunks == 1

    # Source snapshot must remain 100% immutable.
    after_hashes = {
        str(p.relative_to(src_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(src_dir.rglob("*"))
        if p.is_file()
    }
    assert before_hashes == after_hashes

    # New snapshot loads cleanly with integrity verification and preserves OCR text verbatim.
    reloaded = IndexStore.load(dst_dir, verify_integrity=True)
    by_id = {c.chunk_id: c for c in reloaded.chunks}
    assert by_id["G1-YAMZ236M2-REP-P0049-C01"].text == raw_records[0]["text"]
    assert by_id["G1-YAMZ236M2-REP-P0049-C01"].citation_eligible is False
    assert by_id["G1-YAMZ236M2-REP-P0049-C01"].numeric_norms_eligible is False
    assert by_id["G1-YAMZ236M2-REP-P0144-C01"].text == raw_records[1]["text"]
    assert by_id["G1-YAMZ236M2-REP-P0144-C01"].citation_eligible is True
    assert by_id["G1-YAMZ236M2-REP-P0144-C01"].numeric_norms_eligible is False

    # Read-only audit on the rebuilt snapshot reports PASS for both pages!
    report = run_readonly_audit(
        index_dir=dst_dir,
        manuals_dir=None,
        require_tesseract=True,
        strict_official_manifest=False,
    )
    assert_sanitized_report(report)
    by_page = {(r["document_id"], r["pdf_page"]): r for r in report["target_complex_pages"]}
    assert by_page[("G1-YAMZ236M2-REP", 49)]["status"] == "PASS"
    assert by_page[("G1-YAMZ236M2-REP", 49)]["reason_code"] == "UNRELIABLE_PAGE_GATED_NON_CITABLE"
    assert by_page[("G1-YAMZ236M2-REP", 144)]["status"] == "PASS"
    assert by_page[("G1-YAMZ236M2-REP", 144)]["reason_code"] == "OCR_LOW_NUM_CONF_GATED"
