"""Versioned atomic index snapshot staging, integrity verification, and chunk/page storage."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from contracts.models import EngineGroup, EvidenceChunk, IndexedPage, IndexManifest, ManualRecord

_EVIDENCE_CHUNK_FIELDS: frozenset[str] = frozenset(EvidenceChunk.model_fields.keys())


class IndexIntegrityError(RuntimeError):
    """Raised when an index snapshot is missing, malformed, or fails content SHA-256 verification."""


def compute_chunks_content_sha256(chunk_records: Sequence[Mapping[str, Any] | EvidenceChunk]) -> str:
    """Compute canonical SHA-256 over chunk provenance, text, extraction method, and OCR numeric confidence."""
    hasher = hashlib.sha256()
    for rec in chunk_records:
        if isinstance(rec, EvidenceChunk):
            row: Mapping[str, Any] = rec.model_dump(mode="json")
        else:
            row = rec
        payload = {
            "chunk_id": row["chunk_id"],
            "pdf_page": int(row["pdf_page"]),
            "text": row["text"],
            "citation_eligible": bool(row.get("citation_eligible", True)),
            "provenance_verified": bool(row.get("provenance_verified", True)),
            "extraction_method": str(row.get("extraction_method", "native")),
            "ocr_min_numeric_confidence": row.get("ocr_min_numeric_confidence", None),
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        hasher.update(encoded)
        hasher.update(b"\n")
    return hasher.hexdigest()


def _extract_chunk_and_meta(raw: Mapping[str, Any]) -> tuple[EvidenceChunk, dict[str, Any]]:
    chunk_data = {k: v for k, v in raw.items() if k in _EVIDENCE_CHUNK_FIELDS}
    if "diagram_labels" in chunk_data and isinstance(chunk_data["diagram_labels"], list):
        chunk_data["diagram_labels"] = tuple(chunk_data["diagram_labels"])
    chunk = EvidenceChunk.model_validate(chunk_data)
    meta = {
        "extraction_method": str(raw.get("extraction_method", "native")),
        "rotation_deg": int(raw.get("rotation_deg", 0)),
        "ocr_confidence": raw.get("ocr_confidence", None),
        "ocr_min_numeric_confidence": raw.get("ocr_min_numeric_confidence", None),
        "tables": list(raw.get("tables", [])),
    }
    return chunk, meta


def _atomic_write_json(target_path: Path, payload: Mapping[str, Any]) -> None:
    tmp_path = target_path.parent / f".{target_path.name}.{uuid.uuid4().hex[:8]}.tmp"
    data = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def stage_and_publish_snapshot(
    index_dir: Path,
    *,
    snapshot_id: str,
    manifest: IndexManifest,
    chunk_records: Sequence[Mapping[str, Any]],
) -> Path:
    """Stage chunks.jsonl and manifest.json, validate hashes/counts, and atomically flip CURRENT.json."""
    if not snapshot_id.strip() or "/" in snapshot_id or "\\" in snapshot_id or ".." in snapshot_id:
        raise ValueError(f"Invalid snapshot_id: {snapshot_id!r}")

    index_root = Path(index_dir).resolve()
    snapshots_root = index_root / "snapshots"
    snapshots_root.mkdir(parents=True, exist_ok=True)

    staging_dir = snapshots_root / f".build_{snapshot_id}_{uuid.uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        validated_records: list[dict[str, Any]] = []
        citable_count = 0
        for rec in chunk_records:
            chunk, meta = _extract_chunk_and_meta(rec)
            if chunk.citation_eligible and chunk.provenance_verified:
                citable_count += 1
            merged = {
                **chunk.model_dump(mode="json"),
                "extraction_method": meta["extraction_method"],
                "rotation_deg": meta["rotation_deg"],
                "ocr_confidence": meta["ocr_confidence"],
                "ocr_min_numeric_confidence": meta["ocr_min_numeric_confidence"],
            }
            if meta["tables"]:
                merged["tables"] = meta["tables"]
            validated_records.append(merged)

        actual_sha = compute_chunks_content_sha256(validated_records)
        if manifest.chunks_content_sha256 != actual_sha:
            raise IndexIntegrityError(
                f"Manifest chunks_content_sha256 mismatch: expected {actual_sha}, got {manifest.chunks_content_sha256}"
            )
        if manifest.total_chunks != len(validated_records):
            raise IndexIntegrityError(
                f"Manifest total_chunks mismatch: expected {len(validated_records)}, got {manifest.total_chunks}"
            )
        if manifest.citable_chunks != citable_count:
            raise IndexIntegrityError(
                f"Manifest citable_chunks mismatch: expected {citable_count}, got {manifest.citable_chunks}"
            )
        if manifest.snapshot_id != snapshot_id:
            raise IndexIntegrityError(
                f"Manifest snapshot_id {manifest.snapshot_id!r} != target {snapshot_id!r}"
            )

        chunks_staged = staging_dir / "chunks.jsonl"
        with chunks_staged.open("w", encoding="utf-8", newline="\n") as fh:
            for item in validated_records:
                fh.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

        manifest_staged = staging_dir / "manifest.json"
        _atomic_write_json(manifest_staged, manifest.model_dump(mode="json"))

        # Re-read staged files before publish to verify serialization roundtrip.
        reloaded_manifest = IndexManifest.model_validate_json(manifest_staged.read_text(encoding="utf-8"))
        reloaded_rows = [
            json.loads(line)
            for line in chunks_staged.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if compute_chunks_content_sha256(reloaded_rows) != reloaded_manifest.chunks_content_sha256:
            raise IndexIntegrityError("Staged snapshot failed post-write content hash verification")

        final_dir = snapshots_root / snapshot_id
        backup_dir: Path | None = None
        if final_dir.exists():
            backup_dir = snapshots_root / f".prev_{snapshot_id}_{uuid.uuid4().hex[:8]}"
            os.replace(final_dir, backup_dir)

        promoted = False
        failed_dir: Path | None = None
        try:
            os.replace(staging_dir, final_dir)
            promoted = True
            current_payload = {
                "snapshot_id": snapshot_id,
                "index_version": manifest.index_version,
                "manifest_path": f"snapshots/{snapshot_id}/manifest.json",
                "chunks_path": f"snapshots/{snapshot_id}/chunks.jsonl",
            }
            _atomic_write_json(index_root / "CURRENT.json", current_payload)
        except Exception:
            if promoted and final_dir.exists():
                failed_dir = snapshots_root / f".failed_{snapshot_id}_{uuid.uuid4().hex[:8]}"
                try:
                    os.replace(final_dir, failed_dir)
                except OSError:
                    shutil.rmtree(final_dir, ignore_errors=True)
            if backup_dir is not None and backup_dir.exists() and not final_dir.exists():
                os.replace(backup_dir, final_dir)
            raise
        finally:
            if failed_dir is not None and failed_dir.exists():
                shutil.rmtree(failed_dir, ignore_errors=True)
            if backup_dir is not None and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)

        return final_dir
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


class IndexStore:
    """Read-only in-memory view over a verified manual index snapshot."""

    def __init__(
        self,
        manifest: IndexManifest,
        chunks: Sequence[EvidenceChunk],
        *,
        chunk_meta: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self._manifest = manifest
        self._chunks: tuple[EvidenceChunk, ...] = tuple(chunks)
        self._by_id: dict[str, EvidenceChunk] = {c.chunk_id: c for c in self._chunks}
        self._by_group: dict[EngineGroup, list[EvidenceChunk]] = {"G1": [], "G2": [], "G3": [], "G4": []}
        self._by_doc: dict[str, list[EvidenceChunk]] = {}
        self._by_doc_page: dict[tuple[str, int], list[EvidenceChunk]] = {}
        self._doc_records: dict[str, ManualRecord] = {doc.document_id: doc for doc in manifest.documents}
        self._chunk_meta: dict[str, dict[str, Any]] = {
            cid: dict(meta) for cid, meta in (chunk_meta or {}).items()
        }

        for chunk in self._chunks:
            self._by_group[chunk.engine_group].append(chunk)
            self._by_doc.setdefault(chunk.document_id, []).append(chunk)
            self._by_doc_page.setdefault((chunk.document_id, chunk.pdf_page), []).append(chunk)

    @property
    def manifest(self) -> IndexManifest:
        """Return the loaded snapshot IndexManifest."""
        return self._manifest

    @property
    def chunks(self) -> tuple[EvidenceChunk, ...]:
        """Return all indexed chunks in snapshot order."""
        return self._chunks

    def get_chunk(self, chunk_id: str) -> EvidenceChunk | None:
        """Look up a chunk by chunk_id."""
        return self._by_id.get(chunk_id)

    def get_chunks_for_group(self, engine_group: EngineGroup) -> tuple[EvidenceChunk, ...]:
        """Return all chunks belonging to the given engine group."""
        return tuple(self._by_group.get(engine_group, ()))

    def get_chunks_for_document(self, document_id: str) -> tuple[EvidenceChunk, ...]:
        """Return all chunks belonging to the given document_id."""
        return tuple(self._by_doc.get(document_id, ()))

    def get_page(self, document_id: str, pdf_page: int) -> IndexedPage | None:
        """Reconstruct a verified IndexedPage for (document_id, pdf_page) from stored chunks."""
        page_chunks = self._by_doc_page.get((document_id, pdf_page))
        if not page_chunks:
            return None
        first = page_chunks[0]
        doc = self._doc_records.get(document_id)
        citation = doc.manual_citation if doc is not None else first.manual
        text = "\n\n".join(c.text for c in page_chunks)

        modes: set[str] = set()
        rot = 0
        ocr_confs: list[float] = []
        ocr_num_confs: list[float] = []
        tables: list[dict[str, Any]] = []
        diagram_labels: list[str] = []
        seen_labels: set[str] = set()

        for chunk in page_chunks:
            meta = self._chunk_meta.get(chunk.chunk_id, {})
            mode_raw = str(meta.get("extraction_method", "native"))
            if mode_raw in {"native", "ocr", "mixed"}:
                modes.add(mode_raw)
            else:
                modes.add("native")
            rot = int(meta.get("rotation_deg", rot))
            if meta.get("ocr_confidence") is not None:
                ocr_confs.append(float(meta["ocr_confidence"]))
            if meta.get("ocr_min_numeric_confidence") is not None:
                ocr_num_confs.append(float(meta["ocr_min_numeric_confidence"]))
            for tbl in meta.get("tables", ()):
                if isinstance(tbl, dict):
                    tables.append(tbl)
            for lbl in chunk.diagram_labels:
                key = lbl.lower()
                if key not in seen_labels:
                    seen_labels.add(key)
                    diagram_labels.append(lbl)

        extraction_mode: Literal["native", "ocr", "mixed"]
        if "mixed" in modes or ("ocr" in modes and "native" in modes):
            extraction_mode = "mixed"
        elif "ocr" in modes:
            extraction_mode = "ocr"
        else:
            extraction_mode = "native"

        return IndexedPage(
            document_id=document_id,
            manual_citation=citation,
            engine_group=first.engine_group,
            pdf_page=pdf_page,
            text=text,
            tables=tables,
            extraction_mode=extraction_mode,
            rotation_deg=rot if rot in (0, 90, 180, 270) else 0,
            ocr_confidence=(sum(ocr_confs) / len(ocr_confs)) if ocr_confs else None,
            ocr_min_numeric_confidence=min(ocr_num_confs) if ocr_num_confs else None,
            numeric_norms_eligible=all(c.numeric_norms_eligible for c in page_chunks),
            has_visual_diagram=any(c.has_visual_diagram for c in page_chunks),
            diagram_labels=tuple(diagram_labels),
        )

    @classmethod
    def load(cls, index_dir: Path, *, verify_integrity: bool = True) -> IndexStore:
        """Load the active snapshot pointed to by CURRENT.json and validate its integrity."""
        root = Path(index_dir).resolve()
        current_path = root / "CURRENT.json"
        if not current_path.exists():
            raise IndexIntegrityError(f"CURRENT.json not found in {root}")

        try:
            current_data = json.loads(current_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise IndexIntegrityError(f"Malformed CURRENT.json in {root}: {exc}") from exc
        if not isinstance(current_data, dict):
            raise IndexIntegrityError(f"CURRENT.json must be a JSON object in {root}")

        snapshot_id = str(current_data.get("snapshot_id", "")).strip()
        if not snapshot_id or "/" in snapshot_id or "\\" in snapshot_id or ".." in snapshot_id:
            raise IndexIntegrityError(f"Invalid snapshot_id in CURRENT.json: {snapshot_id!r}")

        manifest_rel = current_data.get("manifest_path") or f"snapshots/{snapshot_id}/manifest.json"
        chunks_rel = current_data.get("chunks_path") or f"snapshots/{snapshot_id}/chunks.jsonl"
        manifest_path = (root / manifest_rel).resolve()
        chunks_path = (root / chunks_rel).resolve()

        if not manifest_path.is_relative_to(root) or not chunks_path.is_relative_to(root):
            raise IndexIntegrityError("Snapshot paths must remain inside index_dir")
        if not manifest_path.exists() or not chunks_path.exists():
            raise IndexIntegrityError(f"Missing manifest.json or chunks.jsonl for snapshot {snapshot_id!r}")

        try:
            manifest = IndexManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise IndexIntegrityError(f"Invalid manifest.json: {exc}") from exc

        raw_rows: list[dict[str, Any]] = []
        chunks: list[EvidenceChunk] = []
        chunk_meta: dict[str, dict[str, Any]] = {}

        line_no = 0
        try:
            for raw_line in chunks_path.read_text(encoding="utf-8").splitlines():
                line_no += 1
                if not raw_line.strip():
                    continue
                rec = json.loads(raw_line)
                raw_rows.append(rec)
                chunk, meta = _extract_chunk_and_meta(rec)
                chunks.append(chunk)
                chunk_meta[chunk.chunk_id] = meta
        except Exception as exc:
            raise IndexIntegrityError(f"Invalid chunks.jsonl near line {line_no}: {exc}") from exc

        if verify_integrity:
            if manifest.snapshot_id != snapshot_id:
                raise IndexIntegrityError(
                    f"Manifest snapshot_id {manifest.snapshot_id!r} != CURRENT.json snapshot_id {snapshot_id!r}"
                )
            current_index_version = current_data.get("index_version")
            if current_index_version is not None and str(current_index_version) != manifest.index_version:
                raise IndexIntegrityError(
                    f"CURRENT.json index_version {current_index_version!r} != manifest {manifest.index_version!r}"
                )
            actual_sha = compute_chunks_content_sha256(raw_rows)
            if actual_sha != manifest.chunks_content_sha256:
                raise IndexIntegrityError(
                    f"chunks_content_sha256 mismatch for snapshot {snapshot_id!r}: "
                    f"expected {manifest.chunks_content_sha256}, computed {actual_sha}"
                )
            if len(chunks) != manifest.total_chunks:
                raise IndexIntegrityError(
                    f"Chunk count mismatch: manifest says {manifest.total_chunks}, found {len(chunks)}"
                )
            actual_citable = sum(1 for c in chunks if c.citation_eligible and c.provenance_verified)
            if actual_citable != manifest.citable_chunks:
                raise IndexIntegrityError(
                    f"Citable chunk count mismatch: manifest says {manifest.citable_chunks}, found {actual_citable}"
                )

        return cls(manifest=manifest, chunks=chunks, chunk_meta=chunk_meta)
