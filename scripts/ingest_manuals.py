"""Offline CLI for ingesting engine manuals into an atomic versioned index snapshot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config.settings import get_settings  # noqa: E402
from rag.manual_registry import DEFAULT_MANUAL_REGISTRY  # noqa: E402
from rag.pdf_ingest import (  # noqa: E402
    DEFAULT_OCR_DPI,
    ingest_manuals_to_snapshot,
    resolve_ocr_backend,
)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Build an atomic versioned manual index snapshot from PDF files."
    )
    parser.add_argument(
        "--manuals-dir",
        type=Path,
        default=Path(settings.dm_manuals_dir) if settings.dm_manuals_dir else None,
        help="Directory containing source engine manual PDF files (defaults to DM_MANUALS_DIR).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path(settings.dm_index_dir),
        help="Output index directory where snapshots/ and CURRENT.json are staged and published.",
    )
    parser.add_argument(
        "--snapshot-id",
        type=str,
        default=None,
        help="Explicit snapshot identifier under snapshots/ (auto-generated UTC timestamp if omitted).",
    )
    parser.add_argument(
        "--ocr-mode",
        choices=("auto", "tesseract", "noop"),
        default="auto",
        help="Offline OCR engine selection for tiled-scan / low-text pages.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_OCR_DPI,
        help="Full-page OCR render resolution in DPI (clamped to 250..300).",
    )
    parser.add_argument(
        "--psm",
        type=int,
        default=6,
        help="Tesseract page segmentation mode (--psm).",
    )
    parser.add_argument(
        "--strict-official",
        action="store_true",
        help="Require exact SHA-256 and physical page count matches against the official 6-manual catalog.",
    )
    args = parser.parse_args(argv)

    if args.manuals_dir is None or not str(args.manuals_dir).strip():
        print("ERROR: --manuals-dir or DM_MANUALS_DIR must be provided.", file=sys.stderr)
        return 2

    ocr = resolve_ocr_backend(args.ocr_mode, psm=args.psm)
    manifest = ingest_manuals_to_snapshot(
        DEFAULT_MANUAL_REGISTRY.manuals,
        args.manuals_dir,
        args.index_dir,
        snapshot_id=args.snapshot_id,
        ocr_backend=ocr,
        dpi=args.dpi,
        validate_hashes_and_pages=args.strict_official,
    )
    print(
        json.dumps(
            {
                "snapshot_id": manifest.snapshot_id,
                "index_version": manifest.index_version,
                "total_pages": manifest.total_pages,
                "total_chunks": manifest.total_chunks,
                "citable_chunks": manifest.citable_chunks,
                "chunks_content_sha256": manifest.chunks_content_sha256,
                "ocr_backend": manifest.ocr_backend,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
