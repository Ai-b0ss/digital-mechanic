"""CLI for reproducibly rebuilding snapshot citation/numeric gates into a new snapshot without re-running OCR."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rag.pdf_ingest import rebuild_snapshot_citation_gates  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproducibly rebuild citation/numeric gates from a read-only source snapshot into a new snapshot."
    )
    parser.add_argument(
        "--source-index-dir",
        type=Path,
        required=True,
        help="Read-only source index directory containing CURRENT.json and snapshots/.",
    )
    parser.add_argument(
        "--out-index-dir",
        type=Path,
        required=True,
        help="Distinct output index directory where the newly versioned snapshot is staged and published.",
    )
    parser.add_argument(
        "--snapshot-id",
        type=str,
        default=None,
        help="Explicit snapshot identifier for the new snapshot (defaults to <source>_gated).",
    )
    args = parser.parse_args(argv)

    manifest = rebuild_snapshot_citation_gates(
        args.source_index_dir,
        args.out_index_dir,
        snapshot_id=args.snapshot_id,
    )
    print(
        json.dumps(
            {
                "snapshot_id": manifest.snapshot_id,
                "index_version": manifest.index_version,
                "ocr_backend": manifest.ocr_backend,
                "total_pages": manifest.total_pages,
                "total_chunks": manifest.total_chunks,
                "citable_chunks": manifest.citable_chunks,
                "chunks_content_sha256": manifest.chunks_content_sha256,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
