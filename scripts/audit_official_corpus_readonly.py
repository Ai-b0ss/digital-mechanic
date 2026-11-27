"""Read-only metadata-only G5 audit script for official 6-PDF index snapshots.

Emits strictly sanitized metadata (document_id, pdf_page, check_type, counters,
status, reason_code) with zero extracted text, verbatim quotes, or secrets.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from contracts.models import (  # noqa: E402
    OFFICIAL_FAULT_TYPES,
    OFFICIAL_MANUALS,
    CapabilityStatus,
    GroundedItem,
    ManualEvidenceGap,
    MLDiagnosis,
    StructuredDiagnosticSections,
)
from rag.index_store import IndexStore  # noqa: E402
from rag.manual_registry import DEFAULT_MANUAL_REGISTRY  # noqa: E402
from rag.pdf_ingest import (  # noqa: E402
    LOW_TEXT_HARD_THRESHOLD,
    MIN_OCR_NUMERIC_CONFIDENCE,
    _inspect_pypdf_page_metadata,
    should_trigger_ocr,
)
from rag.retriever import BM25ManualRetriever  # noqa: E402
from rag.text_norm import check_g4_text_applicability  # noqa: E402
from rag.verifier import GroundingVerifier  # noqa: E402

TARGET_COMPLEX_PAGES: tuple[tuple[str, int, str], ...] = (
    ("G1-YAMZ236M2-REP", 144, "empty_raster_page"),
    ("G1-YAMZ236M2-REP", 272, "empty_raster_page"),
    ("G1-YAMZ236M2-REP", 273, "empty_raster_page"),
    ("G1-YAMZ236M2-REP", 277, "empty_raster_page"),
    ("G1-YAMZ236M2-REP", 278, "empty_raster_page"),
    ("G1-YAMZ236M2-REP", 280, "empty_raster_page"),
    ("G2-YAMZ536-OP", 1, "empty_cover_page"),
    ("G2-YAMZ536-REP", 1, "empty_cover_page"),
    ("G1-YAMZ236M2-REP", 49, "tiled_scan_page"),
)

TARGET_ROTATED_PAGES: tuple[tuple[str, int], ...] = tuple(
    ("G1-YAMZ236M2-OP", p) for p in (6, 7, 8, 9, 10, 11, 13, 14, 168, 169)
)

FORBIDDEN_OUTPUT_KEYS: frozenset[str] = frozenset(
    {
        "text",
        "raw_text",
        "excerpt",
        "quote",
        "verbatim_quote",
        "breadcrumb",
        "content",
        "secret",
        "token",
        "password",
        "api_key",
        "authorization",
    }
)

_SKU_409051_RE = re.compile(r"409051\.\d{6,7}")


def assert_sanitized_report(payload: Any, path: str = "$") -> None:
    """Recursively assert that no forbidden text/quote/secret keys appear in the report."""
    if isinstance(payload, dict):
        for key, val in payload.items():
            low = str(key).lower()
            if low in FORBIDDEN_OUTPUT_KEYS:
                raise AssertionError(f"Forbidden key {key!r} at {path}.{key}")
            assert_sanitized_report(val, f"{path}.{key}")
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            assert_sanitized_report(item, f"{path}[{idx}]")


def _clean_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text or ""))


def _audit_single_page(
    *,
    store: IndexStore,
    doc_id: str,
    pdf_page: int,
    check_type: str,
    ocr_backend: str,
    pdf_meta: tuple[int, int, float] | None = None,
) -> dict[str, Any]:
    page_chunks = [c for c in store.chunks if c.document_id == doc_id and c.pdf_page == pdf_page]
    idx_page = store.get_page(doc_id, pdf_page)
    text = idx_page.text if idx_page is not None else ""
    clean_chars = _clean_len(text)
    tables_count = len(idx_page.tables) if idx_page is not None else 0

    citable = sum(1 for c in page_chunks if c.citation_eligible and c.provenance_verified)
    non_citable = len(page_chunks) - citable
    num_elig = sum(1 for c in page_chunks if c.numeric_norms_eligible)
    non_num_elig = len(page_chunks) - num_elig
    mode = idx_page.extraction_mode if idx_page is not None else "empty"
    modes = [mode]

    min_ocr_conf = (
        round(idx_page.ocr_confidence, 4)
        if (idx_page is not None and idx_page.ocr_confidence is not None)
        else None
    )
    min_num_conf = (
        round(idx_page.ocr_min_numeric_confidence, 4)
        if (idx_page is not None and idx_page.ocr_min_numeric_confidence is not None)
        else None
    )

    rotation_deg = idx_page.rotation_deg if idx_page is not None else 0
    non_logo_images: int | None = None
    raster_coverage: float | None = None
    needs_ocr: bool | None = None

    if pdf_meta is not None:
        pdf_rot, non_logo_images, raw_cov = pdf_meta
        rotation_deg = pdf_rot
        raster_coverage = round(raw_cov, 3)
        needs_ocr = (non_logo_images > 0 or clean_chars < LOW_TEXT_HARD_THRESHOLD) and should_trigger_ocr(
            text, raw_cov
        )

    # Determine status & reason_code
    status = "PASS"
    reason_code = "OK"

    if clean_chars < LOW_TEXT_HARD_THRESHOLD and citable > 0:
        status = "FAIL"
        reason_code = "BARE_STUB_CITABLE_DEFECT"
    elif min_num_conf is not None and min_num_conf < MIN_OCR_NUMERIC_CONFIDENCE and num_elig > 0:
        status = "FAIL"
        reason_code = "LOW_OCR_CONF_NUMERIC_UNGATED"
    elif check_type == "rotated_page_90":
        if rotation_deg != 90 or clean_chars < 400 or tables_count < 1 or citable < 1:
            status = "FAIL"
            reason_code = "ROTATED_PAGE_EXTRACTION_INCOMPLETE"
        else:
            status = "PASS"
            reason_code = "ROTATED_TABLE_AND_TEXT_OK"
    elif not page_chunks:
        if ocr_backend == "noop":
            status = "BLOCKED"
            reason_code = "NOOP_OCR_EMPTY_PAGE_EXCLUDED"
        else:
            status = "PASS"
            reason_code = "EMPTY_PAGE_SAFELY_EXCLUDED"
    elif non_citable > 0 and citable == 0:
        status = "PASS"
        reason_code = "UNRELIABLE_PAGE_GATED_NON_CITABLE"
    elif non_num_elig > 0:
        status = "PASS"
        reason_code = "OCR_LOW_NUM_CONF_GATED"
    elif "ocr" in modes or "mixed" in modes:
        status = "PASS"
        reason_code = "OCR_EXTRACTED_CITABLE"
    elif needs_ocr and ocr_backend == "noop":
        status = "BLOCKED"
        reason_code = "NOOP_UNRESOLVED_OCR_PAGE"

    return {
        "document_id": doc_id,
        "pdf_page": pdf_page,
        "check_type": check_type,
        "chunk_count": len(page_chunks),
        "citable_chunks": citable,
        "non_citable_chunks": non_citable,
        "numeric_eligible_chunks": num_elig,
        "non_numeric_eligible_chunks": non_num_elig,
        "clean_chars": clean_chars,
        "tables_count": tables_count,
        "rotation_deg": rotation_deg,
        "non_logo_images": non_logo_images,
        "raster_coverage": raster_coverage,
        "needs_ocr": needs_ocr,
        "extraction_modes": modes,
        "ocr_confidence": min_ocr_conf,
        "ocr_min_numeric_confidence": min_num_conf,
        "status": status,
        "reason_code": reason_code,
    }


def _run_norm_and_citation_checks(store: IndexStore) -> list[dict[str, Any]]:
    retriever = BM25ManualRetriever(store)
    verifier = GroundingVerifier()
    checks: list[dict[str, Any]] = []

    # 1. Deterministic numeric norm + unit + condition check on G2-YAMZ536-OP p.173
    g2_res = retriever.search(
        engine_model="ЯМЗ-536",
        query="Тепловые зазоры впускных и выпускных клапанов двигателя ЯМЗ-536",
        top_k=5,
    )
    ch173 = next((c for c in g2_res.chunks if c.document_id == "G2-YAMZ536-OP" and c.pdf_page == 173), None)
    if ch173 is None:
        checks.append(
            {
                "document_id": "G2-YAMZ536-OP",
                "pdf_page": 173,
                "check_type": "numeric_norm_positive_and_mutations",
                "status": "FAIL",
                "reason_code": "EXPECTED_PAGE_NOT_RETRIEVED",
            }
        )
    else:
        q_start = ch173.text.find("Регулировку тепловых зазоров")
        quote = (
            ch173.text[q_start : q_start + 340].replace("\n", " ").strip()
            if q_start >= 0
            else ch173.text[:240].replace("\n", " ").strip()
        )
        ref173 = ch173.to_ticket_reference(verbatim_quote=quote)

        def _sec(step_text: str) -> StructuredDiagnosticSections:
            return StructuredDiagnosticSections(
                observations=[],
                engineering_hypotheses=[],
                manual_checks=[
                    GroundedItem(
                        item_kind="check",
                        text=step_text,
                        required_conditions=["на холодном двигателе"],
                        references=[ref173],
                    )
                ],
                manual_repair_actions=[],
                citations=[ref173],
                limitations=[],
                source_conflicts=[],
            )

        v_good = verifier.verify_answer(
            "ЯМЗ-536",
            _sec(
                "Проверить тепловые зазоры клапанов на холодном двигателе "
                "(впускные 0,30–0,40 мм, выпускные 0,40–0,50 мм)."
            ),
            g2_res.chunks,
            g2_res.conflicts,
            ml=None,
        )
        v_bad_val = verifier.verify_answer(
            "ЯМЗ-536",
            _sec("Проверить тепловые зазоры клапанов на холодном двигателе: 999 мм."),
            g2_res.chunks,
            g2_res.conflicts,
            ml=None,
        )
        v_bad_unit = verifier.verify_answer(
            "ЯМЗ-536",
            _sec("Проверить тепловые зазоры клапанов на холодном двигателе: 0,30–0,40 бар."),
            g2_res.chunks,
            g2_res.conflicts,
            ml=None,
        )
        v_bad_cond = verifier.verify_answer(
            "ЯМЗ-536",
            _sec(
                "Проверить тепловые зазоры клапанов на горячем двигателе "
                "(впускные 0,30–0,40 мм, выпускные 0,40–0,50 мм)."
            ),
            g2_res.chunks,
            g2_res.conflicts,
            ml=None,
        )
        ok_all = (
            v_good.passed
            and (not v_bad_val.passed and "UNCITED_NUMERIC_NORM" in v_bad_val.error_codes)
            and (not v_bad_unit.passed and "UNCITED_NUMERIC_NORM" in v_bad_unit.error_codes)
            and (
                not v_bad_cond.passed
                and (
                    "CONDITION_POLARITY_INVERSION" in v_bad_cond.error_codes
                    or "MISSING_REQUIRED_CONDITION" in v_bad_cond.error_codes
                )
            )
        )
        checks.append(
            {
                "document_id": "G2-YAMZ536-OP",
                "pdf_page": 173,
                "check_type": "numeric_norm_positive_and_mutations",
                "positive_passed": v_good.passed,
                "bad_value_rejected": not v_bad_val.passed,
                "bad_unit_rejected": not v_bad_unit.passed,
                "bad_condition_rejected": not v_bad_cond.passed,
                "status": "PASS" if ok_all else "FAIL",
                "reason_code": "NORM_VALUE_UNIT_CONDITION_VERIFIED" if ok_all else "NORM_VERIFICATION_MISMATCH",
            }
        )

    # 2. YAMZ-236 conflict disclosure (OP p.31 vs REP p.269)
    yamz_res = retriever.search(
        engine_model="ЯМЗ-236М2",
        query="Через какое время после остановки двигателя проверять тепловые зазоры клапанов ЯМЗ-236М2",
        top_k=5,
    )
    hit_pages = {c.pdf_page for c in yamz_res.chunks}
    has_both = 31 in hit_pages and 269 in hit_pages and len(yamz_res.conflicts) >= 1
    disclosed_ok = False
    suppressed_rejected = False
    if has_both:
        cf0 = yamz_res.conflicts[0]
        v_disc = verifier.verify_answer(
            "ЯМЗ-236М2",
            StructuredDiagnosticSections(
                observations=[],
                engineering_hypotheses=[],
                manual_checks=[],
                manual_repair_actions=[],
                citations=[cf0.source_a, cf0.source_b],
                limitations=[
                    f"Расхождение: {cf0.source_a.manual} стр. {cf0.source_a.pdf_page} ({cf0.claim_a}) "
                    f"и {cf0.source_b.manual} стр. {cf0.source_b.pdf_page} ({cf0.claim_b}). "
                    f"{cf0.conservative_guidance}"
                ],
                source_conflicts=list(yamz_res.conflicts),
            ),
            yamz_res.chunks,
            yamz_res.conflicts,
            ml=None,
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
            yamz_res.chunks,
            yamz_res.conflicts,
            ml=None,
        )
        disclosed_ok = v_disc.passed
        suppressed_rejected = not v_supp.passed and "CONFLICT_SILENTLY_SUPPRESSED" in v_supp.error_codes

    conflict_ok = has_both and disclosed_ok and suppressed_rejected
    checks.append(
        {
            "document_id": "G1-YAMZ236M2-OP",
            "pdf_page": 31,
            "check_type": "dual_source_conflict_disclosure_p31_vs_p269",
            "conflicts_count": len(yamz_res.conflicts),
            "disclosed_passed": disclosed_ok,
            "suppressed_rejected": suppressed_rejected,
            "status": "PASS" if conflict_ok else "FAIL",
            "reason_code": "CONFLICT_DISCLOSURE_VERIFIED" if conflict_ok else "CONFLICT_CHECK_FAILED",
        }
    )

    # 3. G4 409051.XXXXXXX SKU audit across real chunks (counts only)
    g4_chunks = [c for c in store.chunks if c.document_id == "G4-ZMZ409-COMB"]
    sku_chunks = [c for c in g4_chunks if _SKU_409051_RE.search(c.text)]
    allowed_40904 = sum(1 for c in sku_chunks if not check_g4_text_applicability(c.text, "ЗМЗ-40904.10"))
    allowed_40905 = sum(1 for c in sku_chunks if not check_g4_text_applicability(c.text, "ЗМЗ-40905.10"))
    sku_probe_ok = (
        check_g4_text_applicability("Шатун 409051.1004045 момент 67-74 Н·м", "ЗМЗ-40904.10") == []
        and check_g4_text_applicability("Для ЗМЗ-40904/40905 момент 67-74 Н·м", "ЗМЗ-40904.10") == []
        and bool(check_g4_text_applicability("Для двигателя ЗМЗ-409051.10 момент 98–110 Н·м", "ЗМЗ-40904.10"))
    )
    checks.append(
        {
            "document_id": "G4-ZMZ409-COMB",
            "pdf_page": 230,
            "check_type": "g4_part_sku_and_joint_mentions",
            "sku_chunks_total": len(sku_chunks),
            "allowed_for_40904": allowed_40904,
            "allowed_for_40905": allowed_40905,
            "status": "PASS" if sku_probe_ok and allowed_40904 > 0 else "FAIL",
            "reason_code": "G4_SKU_AND_JOINT_OK" if sku_probe_ok else "G4_SKU_REGRESSION",
        }
    )

    # 4. Out-of-scope explicit refusal (АКПП Allison on ЗМЗ-5234.10)
    allison_res = retriever.search(
        engine_model="ЗМЗ-5234.10",
        query="Обслуживание АКПП Allison на двигателе ЗМЗ-5234.10",
        top_k=5,
    )
    v_refusal = verifier.verify_answer(
        "ЗМЗ-5234.10",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=[],
            manual_checks=[],
            manual_repair_actions=[],
            citations=[],
            limitations=[
                "В руководстве по двигателю ЗМЗ-5234.10 отсутствуют процедуры обслуживания автоматической КПП."
            ],
            source_conflicts=[],
            evidence_gap=ManualEvidenceGap(
                reason_code="NO_APPLICABLE_PROCEDURE",
                engine_model="ЗМЗ-5234.10",
                checked_documents=["G3-ZMZ5234-REP"],
                recommendation_text="Процедура отсутствует в руководстве по двигателю; требуется профильный регламент.",
            ),
        ),
        allison_res.chunks,
        [],
        ml=None,
    )
    refusal_ok = len(allison_res.chunks) == 0 and v_refusal.passed
    checks.append(
        {
            "document_id": "G3-ZMZ5234-REP",
            "pdf_page": 1,
            "check_type": "out_of_scope_explicit_refusal",
            "retrieved_chunks": len(allison_res.chunks),
            "explicit_refusal_passed": v_refusal.passed,
            "status": "PASS" if refusal_ok else "FAIL",
            "reason_code": "EXPLICIT_REFUSAL_VERIFIED" if refusal_ok else "OUT_OF_SCOPE_REFUSAL_FAILED",
        }
    )

    return checks


def _run_fault_coverage_probe(store: IndexStore) -> list[dict[str, Any]]:
    """Metadata-only diagnostic probe for SUPPORTED_IN_MANUAL (engine, fault_code) pairs across G1-G4."""
    retriever = BM25ManualRetriever(store)
    verifier = GroundingVerifier()
    rows: list[dict[str, Any]] = []

    probe_engines: tuple[tuple[str, str], ...] = (
        ("G1", "ЯМЗ-236М2"),
        ("G2", "ЯМЗ-536"),
        ("G3", "ЗМЗ-5234.10"),
        ("G4", "ЗМЗ-40904.10"),
        ("G4", "ЗМЗ-40905.10"),
    )
    for grp, eng in probe_engines:
        for ft in OFFICIAL_FAULT_TYPES:
            cap = DEFAULT_MANUAL_REGISTRY.get_capability_status(eng, ft.code)
            if cap != CapabilityStatus.SUPPORTED_IN_MANUAL:
                continue
            res = retriever.search(engine_model=eng, query=f"{ft.title} {eng}", fault_code=ft.code, top_k=6)
            ml = MLDiagnosis(
                vehicle_id="AUDIT-VEH",
                session_id="AUDIT-SESS",
                status="anomaly",
                anomaly_type=ft.code,
                description=ft.title,
                confidence=0.85,
                signal_quality="good",
                model_version="audit-v1",
            )
            verified_checks = verifier.extract_verified_checks(eng, ml, res.chunks, res.conflicts)
            foreign_leaks = sum(1 for c in res.chunks if c.engine_group != grp)
            if foreign_leaks > 0:
                probe_status = "FAIL"
                probe_reason = "FOREIGN_ENGINE_LEAK"
            elif len(verified_checks) > 0:
                probe_status = "PASS"
                probe_reason = "VERIFIED_CHECKS_FOUND"
            else:
                probe_status = "WARN"
                probe_reason = "NO_EXTRACTED_CHECKS_IN_FALLBACK"
            rows.append(
                {
                    "engine_group": grp,
                    "engine_model": eng,
                    "fault_code": ft.code,
                    "check_type": "supported_fault_retrieval_and_checks_probe",
                    "retrieved_chunks": len(res.chunks),
                    "verified_checks_count": len(verified_checks),
                    "conflicts_count": len(res.conflicts),
                    "foreign_leaks": foreign_leaks,
                    "status": probe_status,
                    "reason_code": probe_reason,
                }
            )
    return rows


def run_readonly_audit(
    *,
    index_dir: Path,
    manuals_dir: Path | None = None,
    require_tesseract: bool = False,
    strict_official_manifest: bool = True,
) -> dict[str, Any]:
    """Execute read-only G5 audit and return a strictly sanitized metadata-only report."""
    store = IndexStore.load(index_dir, verify_integrity=True)
    manifest = store.manifest

    expected_shas = {m.document_id: m.sha256 for m in OFFICIAL_MANUALS}
    actual_shas = {d.document_id: d.sha256 for d in manifest.documents}
    manifest_ok = (manifest.total_pages == 1743 and actual_shas == expected_shas) if strict_official_manifest else True

    ocr_ok = (manifest.ocr_backend == "tesseract") if require_tesseract else True

    # Optional read-only PDF metadata scan when manuals_dir is supplied
    pdf_meta_map: dict[tuple[str, int], tuple[int, int, float]] = {}
    ocr_trigger_pairs: set[tuple[str, int]] = set()
    if manuals_dir is not None and manuals_dir.exists():
        from pypdf import PdfReader

        for manual in OFFICIAL_MANUALS:
            pdf_path = manuals_dir / manual.filename
            if not pdf_path.exists():
                continue
            reader = PdfReader(str(pdf_path))
            for pno in range(1, len(reader.pages) + 1):
                rot, non_logo_cnt, raster_cov = _inspect_pypdf_page_metadata(reader.pages[pno - 1])
                pdf_meta_map[(manual.document_id, pno)] = (rot, non_logo_cnt, raster_cov)
                idx_pg = store.get_page(manual.document_id, pno)
                txt = idx_pg.text if idx_pg is not None else ""
                clen = _clean_len(txt)
                if (non_logo_cnt > 0 or clen < LOW_TEXT_HARD_THRESHOLD) and should_trigger_ocr(txt, raster_cov):
                    ocr_trigger_pairs.add((manual.document_id, pno))

    # Also include every page in the index that used OCR/mixed, was gated non-citable/non-numeric, or has <25 chars
    index_pages_seen: set[tuple[str, int]] = set()
    for ch in store.chunks:
        pair = (ch.document_id, ch.pdf_page)
        if pair in index_pages_seen:
            continue
        index_pages_seen.add(pair)
        idx_pg = store.get_page(ch.document_id, ch.pdf_page)
        clen = _clean_len(idx_pg.text if idx_pg is not None else "")
        ext_mode = idx_pg.extraction_mode if idx_pg is not None else "native"
        if (
            ext_mode in ("ocr", "mixed")
            or not ch.citation_eligible
            or not ch.numeric_norms_eligible
            or clen < LOW_TEXT_HARD_THRESHOLD
        ):
            ocr_trigger_pairs.add(pair)

    target_complex_checks = [
        _audit_single_page(
            store=store,
            doc_id=doc_id,
            pdf_page=pno,
            check_type=ctype,
            ocr_backend=manifest.ocr_backend,
            pdf_meta=pdf_meta_map.get((doc_id, pno)),
        )
        for doc_id, pno, ctype in TARGET_COMPLEX_PAGES
    ]

    rotated_checks = [
        _audit_single_page(
            store=store,
            doc_id=doc_id,
            pdf_page=pno,
            check_type="rotated_page_90",
            ocr_backend=manifest.ocr_backend,
            pdf_meta=pdf_meta_map.get((doc_id, pno)),
        )
        for doc_id, pno in TARGET_ROTATED_PAGES
    ]

    ocr_trigger_checks = [
        _audit_single_page(
            store=store,
            doc_id=doc_id,
            pdf_page=pno,
            check_type="ocr_trigger_or_gated_page",
            ocr_backend=manifest.ocr_backend,
            pdf_meta=pdf_meta_map.get((doc_id, pno)),
        )
        for doc_id, pno in sorted(ocr_trigger_pairs)
    ]

    norm_and_citation_checks = _run_norm_and_citation_checks(store) if strict_official_manifest else []
    fault_coverage_checks = _run_fault_coverage_probe(store) if strict_official_manifest else []

    all_gated_checks = target_complex_checks + rotated_checks + ocr_trigger_checks + norm_and_citation_checks
    status_counts = Counter(item["status"] for item in all_gated_checks)
    reason_counts = Counter(item["reason_code"] for item in all_gated_checks)

    non_citable_total = sum(1 for c in store.chunks if not (c.citation_eligible and c.provenance_verified))
    non_num_elig_total = sum(1 for c in store.chunks if not c.numeric_norms_eligible)

    overall_fail = (
        (not manifest_ok)
        or (not ocr_ok)
        or status_counts.get("FAIL", 0) > 0
        or any(r["status"] == "FAIL" for r in fault_coverage_checks)
    )

    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "overall_status": "FAIL" if overall_fail else "PASS",
        "manifest_summary": {
            "snapshot_id": manifest.snapshot_id,
            "index_version": manifest.index_version,
            "ocr_backend": manifest.ocr_backend,
            "total_pages": manifest.total_pages,
            "total_chunks": manifest.total_chunks,
            "citable_chunks": manifest.citable_chunks,
            "non_citable_chunks": non_citable_total,
            "non_numeric_eligible_chunks": non_num_elig_total,
            "chunks_content_sha256": manifest.chunks_content_sha256,
            "official_manifest_match": manifest_ok,
            "manuals_dir_scanned": manuals_dir is not None and manuals_dir.exists(),
            "status": "PASS" if (manifest_ok and ocr_ok) else "FAIL",
            "reason_code": (
                "MANIFEST_AND_OCR_OK"
                if (manifest_ok and ocr_ok)
                else ("OCR_BACKEND_NOT_TESSERACT" if not ocr_ok else "MANIFEST_MISMATCH")
            ),
        },
        "summary_counts": {
            "status_counts": dict(status_counts),
            "reason_counts": dict(reason_counts),
            "ocr_trigger_or_gated_pages_count": len(ocr_trigger_checks),
            "fault_probe_total": len(fault_coverage_checks),
            "fault_probe_verified_checks_found": sum(
                1 for r in fault_coverage_checks if r["verified_checks_count"] > 0
            ),
            "fault_probe_zero_checks_in_fallback": sum(
                1 for r in fault_coverage_checks if r["verified_checks_count"] == 0
            ),
        },
        "target_complex_pages": target_complex_checks,
        "rotated_pages_10": rotated_checks,
        "ocr_trigger_or_gated_pages": ocr_trigger_checks,
        "numeric_norms_and_citation_checks": norm_and_citation_checks,
        "fault_coverage_probe": fault_coverage_checks,
    }

    assert_sanitized_report(report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only metadata-only G5 audit of an official manual index snapshot."
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path(os.environ["DM_OFFICIAL_INDEX_DIR"]) if os.environ.get("DM_OFFICIAL_INDEX_DIR") else None,
        help="Path to the official index directory (defaults to DM_OFFICIAL_INDEX_DIR).",
    )
    parser.add_argument(
        "--manuals-dir",
        type=Path,
        default=Path(os.environ["DM_OFFICIAL_MANUALS_DIR"]) if os.environ.get("DM_OFFICIAL_MANUALS_DIR") else None,
        help="Optional read-only path to the 6 official PDFs (defaults to DM_OFFICIAL_MANUALS_DIR).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional output path for the sanitized JSON report.",
    )
    parser.add_argument(
        "--require-tesseract",
        action="store_true",
        help="Fail if manifest.ocr_backend != 'tesseract'.",
    )
    args = parser.parse_args(argv)

    if args.index_dir is None or not args.index_dir.exists():
        print("ERROR: --index-dir or DM_OFFICIAL_INDEX_DIR must point to an existing directory.", file=sys.stderr)
        return 2

    report = run_readonly_audit(
        index_dir=args.index_dir,
        manuals_dir=args.manuals_dir,
        require_tesseract=args.require_tesseract,
        strict_official_manifest=True,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
