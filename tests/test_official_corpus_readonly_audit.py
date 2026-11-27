"""Unit and official-index tests for the read-only metadata-only G5 corpus audit script."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from contracts.models import OFFICIAL_MANUALS, IndexManifest


def _build_synthetic_snapshot(index_dir: Path) -> None:
    """Create a small synthetic snapshot with a bare-stub defect, an ungated low-OCR chunk, and a clean gated chunk."""
    from rag.index_store import compute_chunks_content_sha256, stage_and_publish_snapshot

    doc = OFFICIAL_MANUALS[1]  # G1-YAMZ236M2-REP
    secret_phrase = "CONFIDENTIAL_MANUAL_EXCERPT_DO_NOT_LEAK_9911"

    records = [
        # Defect 1: bare page number stub (<25 chars) marked citation_eligible=True
        {
            "chunk_id": "G1-YAMZ236M2-REP-P0049-C01",
            "document_id": doc.document_id,
            "manual": doc.manual_citation,
            "engine_group": doc.engine_group,
            "pdf_page": 49,
            "document_sha256": doc.sha256,
            "document_version": f"{doc.document_id}@{doc.sha256[:12]}",
            "index_version": "idx-syn0000000000001",
            "text": "49",
            "breadcrumb": "49",
            "score": 0.0,
            "provenance_verified": True,
            "citation_eligible": True,
            "numeric_norms_eligible": True,
            "has_visual_diagram": False,
            "diagram_labels": [],
            "extraction_method": "native",
            "rotation_deg": 0,
            "ocr_confidence": None,
            "ocr_min_numeric_confidence": None,
            "tables": [],
        },
        # Defect 2: OCR min_numeric_confidence < 0.75 but numeric_norms_eligible=True
        {
            "chunk_id": "G1-YAMZ236M2-REP-P0144-C01",
            "document_id": doc.document_id,
            "manual": doc.manual_citation,
            "engine_group": doc.engine_group,
            "pdf_page": 144,
            "document_sha256": doc.sha256,
            "document_version": f"{doc.document_id}@{doc.sha256[:12]}",
            "index_version": "idx-syn0000000000001",
            "text": f"{secret_phrase} Момент затяжки 120 Н·м проверен OCR с низкой уверенностью.",
            "breadcrumb": secret_phrase,
            "score": 0.0,
            "provenance_verified": True,
            "citation_eligible": True,
            "numeric_norms_eligible": True,
            "has_visual_diagram": False,
            "diagram_labels": [],
            "extraction_method": "ocr",
            "rotation_deg": 0,
            "ocr_confidence": 0.62,
            "ocr_min_numeric_confidence": 0.55,
            "tables": [],
        },
        # Clean gated OCR page: low numeric confidence properly gated numeric_norms_eligible=False
        {
            "chunk_id": "G1-YAMZ236M2-REP-P0272-C01",
            "document_id": doc.document_id,
            "manual": doc.manual_citation,
            "engine_group": doc.engine_group,
            "pdf_page": 272,
            "document_sha256": doc.sha256,
            "document_version": f"{doc.document_id}@{doc.sha256[:12]}",
            "index_version": "idx-syn0000000000001",
            "text": f"{secret_phrase} Раздел проверки клапанного механизма после обкатки.",
            "breadcrumb": secret_phrase,
            "score": 0.0,
            "provenance_verified": True,
            "citation_eligible": True,
            "numeric_norms_eligible": False,
            "has_visual_diagram": False,
            "diagram_labels": [],
            "extraction_method": "ocr",
            "rotation_deg": 0,
            "ocr_confidence": 0.80,
            "ocr_min_numeric_confidence": 0.60,
            "tables": [],
        },
    ]

    content_sha = compute_chunks_content_sha256(records)
    manifest = IndexManifest(
        index_version="idx-syn0000000000001",
        snapshot_id="syn_v1",
        extractor_version="pdfium-plumber-v1.0",
        ocr_backend="tesseract",
        created_at="2026-11-27T00:00:00Z",
        documents=[doc],
        total_pages=doc.pages,
        total_chunks=len(records),
        citable_chunks=len(records),
        chunks_content_sha256=content_sha,
    )
    stage_and_publish_snapshot(index_dir, snapshot_id="syn_v1", manifest=manifest, chunk_records=records)


def test_readonly_audit_detects_defects_preserves_files_and_leaks_zero_text(tmp_path: Path) -> None:
    """Verify read-only audit flags bare-stub/ungated-OCR defects, keeps files unchanged, and leaks zero text."""
    from scripts.audit_official_corpus_readonly import assert_sanitized_report, run_readonly_audit

    index_dir = tmp_path / "syn_idx"
    _build_synthetic_snapshot(index_dir)

    before_hashes = {
        str(p.relative_to(index_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(index_dir.rglob("*"))
        if p.is_file()
    }

    report = run_readonly_audit(
        index_dir=index_dir,
        manuals_dir=None,
        require_tesseract=True,
        strict_official_manifest=False,
    )
    assert_sanitized_report(report)

    after_hashes = {
        str(p.relative_to(index_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(index_dir.rglob("*"))
        if p.is_file()
    }
    assert before_hashes == after_hashes, "Read-only audit must never mutate index_dir"

    serialized = json.dumps(report, ensure_ascii=False)
    assert "CONFIDENTIAL_MANUAL_EXCERPT_DO_NOT_LEAK_9911" not in serialized
    assert "Момент затяжки 120" not in serialized

    by_page = {(r["document_id"], r["pdf_page"]): r for r in report["target_complex_pages"]}
    assert by_page[("G1-YAMZ236M2-REP", 49)]["status"] == "FAIL"
    assert by_page[("G1-YAMZ236M2-REP", 49)]["reason_code"] == "BARE_STUB_CITABLE_DEFECT"
    assert by_page[("G1-YAMZ236M2-REP", 144)]["status"] == "FAIL"
    assert by_page[("G1-YAMZ236M2-REP", 144)]["reason_code"] == "LOW_OCR_CONF_NUMERIC_UNGATED"
    assert by_page[("G1-YAMZ236M2-REP", 272)]["status"] == "PASS"
    assert by_page[("G1-YAMZ236M2-REP", 272)]["reason_code"] == "OCR_LOW_NUM_CONF_GATED"
    assert report["overall_status"] == "FAIL"


def test_readonly_audit_on_official_index_when_provided() -> None:
    """Run read-only metadata-only G5 audit on DM_OFFICIAL_INDEX_DIR when configured."""
    raw_idx = os.environ.get("DM_OFFICIAL_INDEX_DIR", "").strip()
    if not raw_idx:
        pytest.skip("DM_OFFICIAL_INDEX_DIR is not set (official closed PDFs/index are kept outside Git)")

    from scripts.audit_official_corpus_readonly import assert_sanitized_report, run_readonly_audit

    raw_manuals = os.environ.get("DM_OFFICIAL_MANUALS_DIR", "").strip()
    report = run_readonly_audit(
        index_dir=Path(raw_idx),
        manuals_dir=Path(raw_manuals) if raw_manuals else None,
        require_tesseract=False,
        strict_official_manifest=True,
    )
    assert_sanitized_report(report)
    assert report["manifest_summary"]["official_manifest_match"] is True
    assert report["manifest_summary"]["total_pages"] == 1743
    assert all(r["status"] == "PASS" for r in report["rotated_pages_10"])
    assert all(r["status"] == "PASS" for r in report["numeric_norms_and_citation_checks"])
    assert all(r["foreign_leaks"] == 0 for r in report["fault_coverage_probe"])
    if report["manifest_summary"]["ocr_backend"] == "tesseract":
        assert report["overall_status"] == "PASS", f"Official OCR audit failed: {report['summary_counts']}"
