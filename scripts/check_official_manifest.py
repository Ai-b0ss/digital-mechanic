"""Verify official OCR snapshot metadata without running ingestion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from contracts.models import OFFICIAL_MANUALS, IndexManifest


def validate_manifest(manifest: IndexManifest) -> list[str]:
    expected = {doc.document_id: doc for doc in OFFICIAL_MANUALS}
    actual = {doc.document_id: doc for doc in manifest.documents}
    errors = []
    if len(manifest.documents) != len(expected) or actual.keys() != expected.keys():
        errors.append("Expected exactly one record for each of the six official documents.")
    for document_id in expected.keys() & actual.keys():
        if actual[document_id] != expected[document_id]:
            errors.append(f"{document_id}: metadata differs from the official catalog.")
    if manifest.total_pages != sum(doc.pages for doc in OFFICIAL_MANUALS):
        errors.append("Total physical page count differs from the official catalog.")
    if manifest.ocr_backend != "tesseract":
        errors.append("Expected the Tesseract OCR backend.")
    if not 0 < manifest.citable_chunks <= manifest.total_chunks:
        errors.append("Invalid count of citable chunks.")
    return sorted(errors)


def index_status(index_dir: Path, manifest: IndexManifest) -> str:
    try:
        from rag.index_store import IndexIntegrityError, IndexStore
    except ImportError:
        return "BLOCKED: index loader dependencies unavailable"
    try:
        store = IndexStore.load(index_dir, verify_integrity=True)
    except (IndexIntegrityError, OSError, TypeError, ValueError):
        return "FAIL: active snapshot could not be loaded or failed integrity checks"
    if store.manifest != manifest:
        return "FAIL: active snapshot manifest differs from the supplied manifest"
    return "PASS"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Approved export of the captain's manifest.json.")
    parser.add_argument("--index-dir", type=Path, help="Optional read-only directory containing CURRENT.json.")
    args = parser.parse_args()
    report: dict[str, Any]
    try:
        manifest = IndexManifest.model_validate_json(args.manifest.read_bytes())
    except OSError:
        report = {"manifest": "BLOCKED", "reason": "Manifest unavailable"}
        exit_code = 2
    except ValidationError:
        report = {"manifest": "FAIL", "reason": "Invalid manifest schema"}
        exit_code = 1
    else:
        errors = validate_manifest(manifest)
        if errors:
            report = {"manifest": "FAIL", "errors": errors, "snapshot_integrity": "BLOCKED: manifest failed"}
            exit_code = 1
        else:
            integrity = index_status(args.index_dir, manifest) if args.index_dir else "BLOCKED: index not supplied"
            report = {
                "manifest": "PASS",
                "snapshot_id": manifest.snapshot_id,
                "index_version": manifest.index_version,
                "extractor_version": manifest.extractor_version,
                "ocr_backend": manifest.ocr_backend,
                "documents": len(manifest.documents),
                "total_pages": manifest.total_pages,
                "total_chunks": manifest.total_chunks,
                "citable_chunks": manifest.citable_chunks,
                "chunks_content_sha256": manifest.chunks_content_sha256,
                "snapshot_integrity": integrity,
            }
            exit_code = 0
            if args.index_dir and integrity != "PASS":
                exit_code = 2 if integrity.startswith("BLOCKED") else 1
    print(json.dumps(report, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
