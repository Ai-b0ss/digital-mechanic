"""Offline PDF ingestion pipeline using pypdfium2 text/render, rotation-aware tables, and full-page OCR."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from contracts.models import IndexedPage, IndexManifest, ManualRecord
from rag.index_store import compute_chunks_content_sha256, stage_and_publish_snapshot
from rag.manual_registry import DEFAULT_MANUAL_REGISTRY
from rag.table_extractor import extract_page_tables
from rag.text_norm import extract_diagram_labels, normalize_oem_text

EXTRACTOR_VERSION = "pdfium-plumber-v1.0"
DEFAULT_OCR_DPI = 300
MIN_OCR_NUMERIC_CONFIDENCE = 0.75
LOGO_MAX_WIDTH_PX = 220
LOGO_MAX_HEIGHT_PX = 80
LOW_TEXT_HARD_THRESHOLD = 25
MIXED_TEXT_THRESHOLD = 80
MIN_RASTER_COVERAGE_FOR_OCR = 0.60

_PDFIUM_LOCK = threading.Lock()
_TABLE_LINE_RE = re.compile(r"^\s*\|.+\|\s*$")
_BARE_PAGE_NUM_RE = re.compile(r"^\d{1,4}$")
_PAGE_NUMBER_LINE_RE = re.compile(
    r"^(?:[-–—·•.*_\s]*)"
    r"(?:(?:стр(?:аница)?\.?|с\.|page|p\.)\s*)?"
    r"\d{1,4}(?:\s*(?:/|из|of)\s*\d{1,4})?"
    r"(?:[-–—·•.*_\s]*)$",
    re.IGNORECASE,
)
_IMAGE_DO_TRANSFORM_RE = re.compile(
    r"([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+"
    r"([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+cm\s+/([A-Za-z0-9_.-]+)\s+Do"
)
_OCR_UNIT_TOKEN_RE = re.compile(
    r"(?:н[·*•.:;-]?м|кгс|мпа|кпа|мм|бар|bar|°c|mpa|kpa|nm)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class OcrPageOutput:
    """Structured OCR output separating page average confidence from minimum numeric confidence."""

    text: str
    confidence: float | None = None
    min_numeric_confidence: float | None = None


class OcrBackend(Protocol):
    """Pluggable full-page OCR engine interface."""

    @property
    def name(self) -> str: ...

    def extract_image_text(
        self,
        pil_image: Any,
        *,
        pdf_page: int,
        rotation_deg: int = 0,
    ) -> OcrPageOutput: ...


@dataclass(frozen=True)
class NoopOcrBackend:
    """No-op OCR backend used when Tesseract is unavailable or disabled."""

    name: str = "noop"

    def extract_image_text(
        self,
        pil_image: Any,
        *,
        pdf_page: int,
        rotation_deg: int = 0,
    ) -> OcrPageOutput:
        return OcrPageOutput(text="", confidence=None, min_numeric_confidence=None)


@dataclass(frozen=True)
class CallableOcrBackend:
    """Adapter wrapping a callable for deterministic OCR testing."""

    fn: Callable[[Any, int, int], OcrPageOutput]
    name: str = "callable"

    def extract_image_text(
        self,
        pil_image: Any,
        *,
        pdf_page: int,
        rotation_deg: int = 0,
    ) -> OcrPageOutput:
        return self.fn(pil_image, pdf_page, rotation_deg)


class TesseractOcrBackend:
    """Offline OCR backend using pytesseract.image_to_data with per-token digit confidence tracking."""

    name: str = "tesseract"

    def __init__(self, *, lang: str = "rus+eng", psm: int = 6) -> None:
        import pytesseract

        if not shutil.which("tesseract"):
            for candidate in (
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            ):
                if os.path.exists(candidate):
                    pytesseract.pytesseract.tesseract_cmd = candidate
                    break
        self._pytesseract = pytesseract
        self._lang = lang
        self._psm = psm

    def extract_image_text(
        self,
        pil_image: Any,
        *,
        pdf_page: int,
        rotation_deg: int = 0,
    ) -> OcrPageOutput:
        config = f"--psm {self._psm}"
        data = self._pytesseract.image_to_data(
            pil_image,
            lang=self._lang,
            config=config,
            output_type=self._pytesseract.Output.DICT,
        )
        words: list[str] = []
        confs: list[float] = []
        num_confs: list[float] = []
        for raw_word, raw_conf in zip(data.get("text", []), data.get("conf", []), strict=False):
            token = str(raw_word or "").strip()
            if not token:
                continue
            words.append(token)
            try:
                conf_val = float(raw_conf)
            except (TypeError, ValueError):
                continue
            if conf_val >= 0.0:
                norm_conf = min(1.0, max(0.0, conf_val / 100.0))
                confs.append(norm_conf)
                if any(ch.isdigit() for ch in token) or _OCR_UNIT_TOKEN_RE.search(token):
                    num_confs.append(norm_conf)
        avg_conf = (sum(confs) / len(confs)) if confs else None
        min_num = min(num_confs) if num_confs else avg_conf
        return OcrPageOutput(
            text=normalize_oem_text(" ".join(words)),
            confidence=avg_conf,
            min_numeric_confidence=min_num,
        )


def resolve_ocr_backend(mode: str = "auto", *, psm: int = 6) -> OcrBackend:
    """Resolve an offline OCR backend ('auto', 'tesseract', or 'noop')."""
    normalized = mode.strip().lower()
    if normalized == "noop":
        return NoopOcrBackend()
    if normalized in {"auto", "tesseract"}:
        has_binary = bool(shutil.which("tesseract")) or any(
            os.path.exists(p)
            for p in (
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            )
        )
        if has_binary:
            return TesseractOcrBackend(psm=psm)
        if normalized == "tesseract":
            raise RuntimeError("Tesseract binary is not installed in the current environment")
    return NoopOcrBackend()


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file on disk."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def preprocess_page_image_for_ocr(pil_image: Any) -> Any:
    """Apply deterministic grayscale and autocontrast preprocessing prior to OCR."""
    from PIL import ImageOps

    gray = ImageOps.grayscale(pil_image)
    return ImageOps.autocontrast(gray)


def render_full_page_image(
    pdf_path: Path,
    pdf_page: int,
    *,
    dpi: int = DEFAULT_OCR_DPI,
) -> Any:
    """Render an entire 1-indexed PDF page ONCE via single-threaded pypdfium2 honoring /Rotate."""
    import pypdfium2 as pdfium

    clamped_dpi = max(250, min(300, int(dpi)))
    scale = clamped_dpi / 72.0
    with _PDFIUM_LOCK:
        doc = pdfium.PdfDocument(str(pdf_path))
        try:
            page = doc[pdf_page - 1]
            try:
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil().copy()
                return pil_img
            finally:
                page.close()
        finally:
            doc.close()


def _extract_native_texts_pdfium(pdf_path: Path) -> list[str]:
    """Extract normalized native text for every page via pypdfium2.get_text_range()."""
    import pypdfium2 as pdfium

    texts: list[str] = []
    with _PDFIUM_LOCK:
        doc = pdfium.PdfDocument(str(pdf_path))
        try:
            for idx in range(len(doc)):
                page = doc[idx]
                try:
                    textpage = page.get_textpage()
                    try:
                        raw = textpage.get_text_range()
                    finally:
                        textpage.close()
                finally:
                    page.close()
                texts.append(normalize_oem_text(raw or ""))
        finally:
            doc.close()
    return texts


def _inspect_pypdf_page_metadata(page_obj: Any) -> tuple[int, int, float]:
    """Return (rotation_deg, non_logo_image_count, non_logo_raster_coverage) for a pypdf page."""
    raw_rot = int(page_obj.get("/Rotate", 0) or 0) % 360
    rotation_deg = raw_rot if raw_rot in (0, 90, 180, 270) else 0

    try:
        box = page_obj.mediabox
        page_area = max(1.0, float(box.width) * float(box.height))
    except Exception:
        page_area = 595.0 * 842.0

    non_logo_images: dict[str, tuple[int, int]] = {}
    try:
        resources = page_obj.get("/Resources")
        if hasattr(resources, "get_object"):
            resources = resources.get_object()
        xobjects = resources.get("/XObject") if hasattr(resources, "get") else None
        if xobjects is not None and hasattr(xobjects, "get_object"):
            xobjects = xobjects.get_object()
        if xobjects is not None and hasattr(xobjects, "items"):
            for raw_name, obj_ref in xobjects.items():
                obj = obj_ref.get_object() if hasattr(obj_ref, "get_object") else obj_ref
                if not hasattr(obj, "get") or obj.get("/Subtype") != "/Image":
                    continue
                width = int(obj.get("/Width", 0) or 0)
                height = int(obj.get("/Height", 0) or 0)
                if width <= LOGO_MAX_WIDTH_PX and height <= LOGO_MAX_HEIGHT_PX:
                    continue
                clean_name = str(raw_name).lstrip("/")
                non_logo_images[clean_name] = (width, height)
    except Exception:
        pass

    if not non_logo_images:
        return rotation_deg, 0, 0.0

    drawn_area = 0.0
    matched_names: set[str] = set()
    try:
        contents = page_obj.get_contents()
        if contents is not None:
            raw_stream = contents.get_data().decode("latin1", errors="ignore")
            for m in _IMAGE_DO_TRANSFORM_RE.finditer(raw_stream):
                name = m.group(7)
                if name not in non_logo_images:
                    continue
                a, b, c, d = float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
                area = abs(a * d - b * c)
                drawn_area += area
                matched_names.add(name)
    except Exception:
        pass

    # Fallback pixel-area estimate for embedded non-logo images whose transform was not parsed.
    fallback_area = 0.0
    for name, (w, h) in non_logo_images.items():
        if name not in matched_names:
            fallback_area += (w * h) / (1654.0 * 2339.0) * page_area

    coverage = min(1.0, (drawn_area + fallback_area) / page_area)
    return rotation_deg, len(non_logo_images), coverage


def _is_non_meaningful_or_page_number_only(text: str) -> bool:
    """Return True when text is empty, punctuation-only, or contains only bare page numbers."""
    non_empty_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not non_empty_lines:
        return True
    for line in non_empty_lines:
        if not any(ch.isalnum() for ch in line):
            continue
        if _BARE_PAGE_NUM_RE.match(line) or _PAGE_NUMBER_LINE_RE.match(line):
            continue
        return False
    return True


def is_citation_ineligible_text(
    text: str,
    *,
    min_clean_chars: int = LOW_TEXT_HARD_THRESHOLD,
) -> bool:
    """Return True when page text is empty, page-number-only, or short OCR/stub noise below min_clean_chars."""
    if _is_non_meaningful_or_page_number_only(text):
        return True
    clean_chars = len(re.sub(r"\s+", "", text))
    return clean_chars < min_clean_chars


def should_trigger_ocr(native_text: str, non_logo_raster_coverage: float) -> bool:
    """Decide whether a page requires full-page OCR based on clean text length and non-logo coverage."""
    clean_chars = len(re.sub(r"\s+", "", native_text))
    if clean_chars < LOW_TEXT_HARD_THRESHOLD:
        return True
    return clean_chars < MIXED_TEXT_THRESHOLD and non_logo_raster_coverage >= MIN_RASTER_COVERAGE_FOR_OCR


def extract_pdf_document(
    manual: ManualRecord,
    pdf_path: Path,
    *,
    ocr_backend: OcrBackend | None = None,
    dpi: int = DEFAULT_OCR_DPI,
    min_ocr_numeric_confidence: float = MIN_OCR_NUMERIC_CONFIDENCE,
) -> list[IndexedPage]:
    """Extract every physical 1-based page of a PDF into canonical IndexedPage objects."""
    import pdfplumber
    from pypdf import PdfReader

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    ocr = ocr_backend or NoopOcrBackend()
    native_texts = _extract_native_texts_pdfium(pdf_path)
    pypdf_reader = PdfReader(str(pdf_path))
    n_pages = max(len(native_texts), len(pypdf_reader.pages))

    indexed_pages: list[IndexedPage] = []
    with pdfplumber.open(str(pdf_path)) as plumber_pdf:
        for idx in range(1, n_pages + 1):
            native_text = native_texts[idx - 1] if idx - 1 < len(native_texts) else ""
            pypdf_page = pypdf_reader.pages[idx - 1] if idx - 1 < len(pypdf_reader.pages) else None
            rotation_deg, non_logo_count, raster_coverage = (
                _inspect_pypdf_page_metadata(pypdf_page) if pypdf_page is not None else (0, 0, 0.0)
            )

            clean_native_len = len(re.sub(r"\s+", "", native_text))
            ocr_required = (
                non_logo_count > 0 or clean_native_len < LOW_TEXT_HARD_THRESHOLD
            ) and should_trigger_ocr(native_text, raster_coverage)

            extraction_mode: Literal["native", "ocr", "mixed"] = "native"
            final_text = native_text
            ocr_conf: float | None = None
            ocr_min_num_conf: float | None = None
            numeric_norms_eligible = True
            ocr_succeeded = False

            if ocr_required and ocr.name != "noop":
                rendered = render_full_page_image(pdf_path, idx, dpi=dpi)
                preprocessed = preprocess_page_image_for_ocr(rendered)
                ocr_out = ocr.extract_image_text(preprocessed, pdf_page=idx, rotation_deg=rotation_deg)
                ocr_text = normalize_oem_text(ocr_out.text)
                if ocr_text and not _is_non_meaningful_or_page_number_only(ocr_text):
                    ocr_succeeded = True
                    ocr_conf = ocr_out.confidence
                    ocr_min_num_conf = ocr_out.min_numeric_confidence
                    if clean_native_len < LOW_TEXT_HARD_THRESHOLD:
                        final_text = ocr_text
                        extraction_mode = "ocr"
                    else:
                        final_text = f"{native_text}\n\n{ocr_text}"
                        extraction_mode = "mixed"
                    if ocr_min_num_conf is None or ocr_min_num_conf < min_ocr_numeric_confidence:
                        numeric_norms_eligible = False

            tables: list[dict[str, Any]] = []
            if idx - 1 < len(plumber_pdf.pages):
                plumber_page = plumber_pdf.pages[idx - 1]
                tables = extract_page_tables(
                    plumber_page,
                    page_text=final_text,
                    rotation_deg=rotation_deg,
                )

            has_md_table = any(_TABLE_LINE_RE.match(ln) for ln in final_text.splitlines())
            md_blocks = [str(tbl["markdown"]) for tbl in tables if tbl.get("markdown")]
            if md_blocks and not has_md_table:
                joined_tables = "\n\n".join(md_blocks)
                final_text = f"{final_text}\n\n{joined_tables}" if final_text else joined_tables

            unresolved_ocr = (
                ocr_required
                and not ocr_succeeded
                and (non_logo_count > 0 or should_trigger_ocr(final_text, raster_coverage))
            )
            if is_citation_ineligible_text(final_text) or unresolved_ocr:
                numeric_norms_eligible = False

            diagram_labels = extract_diagram_labels(final_text)
            indexed_pages.append(
                IndexedPage(
                    document_id=manual.document_id,
                    manual_citation=manual.manual_citation,
                    engine_group=manual.engine_group,
                    pdf_page=idx,
                    text=final_text,
                    tables=tables,
                    extraction_mode=extraction_mode,
                    rotation_deg=rotation_deg,
                    ocr_confidence=ocr_conf,
                    ocr_min_numeric_confidence=ocr_min_num_conf,
                    numeric_norms_eligible=numeric_norms_eligible,
                    has_visual_diagram=bool(diagram_labels),
                    diagram_labels=diagram_labels,
                )
            )

    return indexed_pages


def _clean_breadcrumb(text: str) -> str:
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or _TABLE_LINE_RE.match(line):
            continue
        if _BARE_PAGE_NUM_RE.match(line) or _PAGE_NUMBER_LINE_RE.match(line):
            continue
        return line[:120]
    return ""


def chunk_indexed_page(
    manual: ManualRecord,
    page: IndexedPage,
    *,
    document_sha256: str,
    document_version: str,
    index_version: str,
    max_chars: int = 1200,
) -> list[dict[str, Any]]:
    """Split a single IndexedPage into chunk records while preserving Markdown tables atomically."""
    if not page.text.strip():
        return []

    lines = page.text.splitlines()
    breadcrumb = _clean_breadcrumb(page.text)
    blocks: list[tuple[str, bool]] = []
    buf: list[str] = []
    in_table = False

    def _flush(is_tbl: bool) -> None:
        nonlocal buf
        joined = "\n".join(buf).strip()
        if joined:
            blocks.append((joined, is_tbl))
        buf = []

    for ln in lines:
        is_tbl_line = bool(_TABLE_LINE_RE.match(ln))
        if is_tbl_line != in_table:
            _flush(in_table)
            in_table = is_tbl_line
        if not in_table and not ln.strip():
            _flush(False)
            continue
        buf.append(ln)
    _flush(in_table)

    merged: list[tuple[str, bool]] = []
    for txt, is_tbl in blocks:
        if is_tbl:
            merged.append((txt, True))
            continue
        if merged and not merged[-1][1] and len(merged[-1][0]) + 2 + len(txt) <= max_chars:
            merged[-1] = (f"{merged[-1][0]}\n\n{txt}", False)
        else:
            merged.append((txt, False))

    page_citation_eligible = not is_citation_ineligible_text(page.text) and not (
        page.extraction_mode == "native" and not page.numeric_norms_eligible
    )

    records: list[dict[str, Any]] = []
    for c_idx, (txt, _is_tbl) in enumerate(merged, start=1):
        chunk_citation_eligible = page_citation_eligible and not _is_non_meaningful_or_page_number_only(txt)
        chunk_numeric_eligible = page.numeric_norms_eligible and chunk_citation_eligible
        chunk_labels = extract_diagram_labels(txt) or page.diagram_labels
        records.append(
            {
                "chunk_id": f"{manual.document_id}-P{page.pdf_page:04d}-C{c_idx:02d}",
                "document_id": manual.document_id,
                "manual": manual.manual_citation,
                "engine_group": manual.engine_group,
                "pdf_page": page.pdf_page,
                "document_sha256": document_sha256,
                "document_version": document_version,
                "index_version": index_version,
                "text": txt,
                "breadcrumb": breadcrumb,
                "score": 0.0,
                "provenance_verified": True,
                "citation_eligible": chunk_citation_eligible,
                "numeric_norms_eligible": chunk_numeric_eligible,
                "has_visual_diagram": bool(chunk_labels) or page.has_visual_diagram,
                "diagram_labels": list(chunk_labels),
                "extraction_method": page.extraction_mode,
                "rotation_deg": page.rotation_deg,
                "ocr_confidence": page.ocr_confidence,
                "ocr_min_numeric_confidence": page.ocr_min_numeric_confidence,
                "tables": page.tables if c_idx == 1 else [],
            }
        )
    return records


def ingest_manuals_to_snapshot(
    manuals: Sequence[ManualRecord],
    pdf_root: Path,
    index_dir: Path,
    *,
    snapshot_id: str | None = None,
    ocr_backend: OcrBackend | None = None,
    dpi: int = DEFAULT_OCR_DPI,
    max_chunk_chars: int = 1200,
    validate_hashes_and_pages: bool = False,
) -> IndexManifest:
    """Ingest manuals from pdf_root, validate hashes/page counts, and atomically publish a snapshot."""
    ocr = ocr_backend or NoopOcrBackend()
    created_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    eff_snapshot_id = snapshot_id or f"snap_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"

    all_pages_count = 0
    preliminary_records: list[dict[str, Any]] = []
    manifest_docs: list[ManualRecord] = []

    for manual in manuals:
        pdf_path = Path(pdf_root) / manual.filename
        if not pdf_path.exists():
            raise FileNotFoundError(f"Manual PDF missing: {pdf_path}")
        actual_sha = compute_file_sha256(pdf_path)
        if validate_hashes_and_pages and actual_sha != manual.sha256:
            raise ValueError(
                f"SHA-256 mismatch for {manual.document_id}: expected {manual.sha256}, actual {actual_sha}"
            )
        pages = extract_pdf_document(manual, pdf_path, ocr_backend=ocr, dpi=dpi)
        if validate_hashes_and_pages and len(pages) != manual.pages:
            raise ValueError(
                f"Page count mismatch for {manual.document_id}: expected {manual.pages}, actual {len(pages)}"
            )
        all_pages_count += len(pages)
        effective_doc = manual.model_copy(update={"sha256": actual_sha, "pages": max(1, len(pages))})
        manifest_docs.append(effective_doc)
        doc_version = f"{manual.document_id}@{actual_sha[:12]}"
        for page in pages:
            preliminary_records.extend(
                chunk_indexed_page(
                    effective_doc,
                    page,
                    document_sha256=actual_sha,
                    document_version=doc_version,
                    index_version="pending",
                    max_chars=max_chunk_chars,
                )
            )

    content_sha = compute_chunks_content_sha256(preliminary_records)
    fingerprint_payload = {
        "extractor_version": EXTRACTOR_VERSION,
        "ocr_backend": ocr.name,
        "chunks_content_sha256": content_sha,
        "documents": [doc.model_dump(mode="json") for doc in manifest_docs],
    }
    index_fp = hashlib.sha256(
        json.dumps(fingerprint_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    index_version = f"idx-{index_fp[:16]}"

    final_records = [{**rec, "index_version": index_version} for rec in preliminary_records]
    citable_chunks = sum(
        1 for r in final_records if r.get("citation_eligible", True) and r.get("provenance_verified", True)
    )
    manifest = IndexManifest(
        index_version=index_version,
        snapshot_id=eff_snapshot_id,
        extractor_version=EXTRACTOR_VERSION,
        ocr_backend=ocr.name,
        created_at=created_at,
        documents=manifest_docs,
        total_pages=all_pages_count,
        total_chunks=len(final_records),
        citable_chunks=citable_chunks,
        chunks_content_sha256=content_sha,
    )
    stage_and_publish_snapshot(
        index_dir,
        snapshot_id=eff_snapshot_id,
        manifest=manifest,
        chunk_records=final_records,
    )
    return manifest


def ingest_official_corpus(
    pdf_root: Path,
    index_dir: Path,
    *,
    snapshot_id: str | None = None,
    ocr_backend: OcrBackend | None = None,
    dpi: int = DEFAULT_OCR_DPI,
) -> IndexManifest:
    """Ingest all 6 official manuals with strict SHA-256 and physical page count verification."""
    return ingest_manuals_to_snapshot(
        DEFAULT_MANUAL_REGISTRY.manuals,
        pdf_root,
        index_dir,
        snapshot_id=snapshot_id,
        ocr_backend=ocr_backend,
        dpi=dpi,
        validate_hashes_and_pages=True,
    )


def rebuild_snapshot_citation_gates(
    source_index_dir: Path,
    out_index_dir: Path,
    *,
    snapshot_id: str | None = None,
    min_clean_chars: int = LOW_TEXT_HARD_THRESHOLD,
    min_ocr_numeric_confidence: float = MIN_OCR_NUMERIC_CONFIDENCE,
) -> IndexManifest:
    """Reproducibly rebuild citation/numeric eligibility metadata into a new snapshot without re-running OCR.

    The source snapshot directory is read strictly read-only and never modified; out_index_dir must be distinct.
    """
    from rag.index_store import IndexStore

    src_dir = Path(source_index_dir).resolve()
    dst_dir = Path(out_index_dir).resolve()
    if src_dir == dst_dir:
        raise ValueError("out_index_dir must be distinct from source_index_dir to preserve source immutability")

    store = IndexStore.load(src_dir, verify_integrity=True)
    src_manifest = store.manifest
    src_chunks_path = src_dir / "snapshots" / src_manifest.snapshot_id / "chunks.jsonl"
    raw_records: list[dict[str, Any]] = [
        json.loads(line)
        for line in src_chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Group page texts so page-level clean character threshold matches chunk_indexed_page().
    page_texts: dict[tuple[str, int], list[str]] = {}
    for rec in raw_records:
        key = (str(rec["document_id"]), int(rec["pdf_page"]))
        page_texts.setdefault(key, []).append(str(rec.get("text", "")))
    joined_page_text = {k: "\n\n".join(parts) for k, parts in page_texts.items()}

    preliminary_records: list[dict[str, Any]] = []
    for rec in raw_records:
        key = (str(rec["document_id"]), int(rec["pdf_page"]))
        pg_text = joined_page_text[key]
        chunk_text = str(rec.get("text", ""))
        mode = str(rec.get("extraction_method", "native"))
        num_conf = rec.get("ocr_min_numeric_confidence")

        prev_cit = bool(rec.get("citation_eligible", True))
        prev_num = bool(rec.get("numeric_norms_eligible", True))

        page_ineligible = is_citation_ineligible_text(pg_text, min_clean_chars=min_clean_chars)
        new_cit = prev_cit and (not page_ineligible) and (not _is_non_meaningful_or_page_number_only(chunk_text))

        low_ocr_num = (
            mode in ("ocr", "mixed")
            and (num_conf is None or float(num_conf) < min_ocr_numeric_confidence)
        )
        new_num = prev_num and new_cit and (not low_ocr_num)

        updated = dict(rec)
        updated["citation_eligible"] = new_cit
        updated["numeric_norms_eligible"] = new_num
        updated["index_version"] = "pending"
        preliminary_records.append(updated)

    created_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    eff_snapshot_id = snapshot_id or f"{src_manifest.snapshot_id}_gated"
    content_sha = compute_chunks_content_sha256(preliminary_records)
    fingerprint_payload = {
        "extractor_version": src_manifest.extractor_version,
        "ocr_backend": src_manifest.ocr_backend,
        "chunks_content_sha256": content_sha,
        "documents": [doc.model_dump(mode="json") for doc in src_manifest.documents],
    }
    index_fp = hashlib.sha256(
        json.dumps(fingerprint_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    index_version = f"idx-{index_fp[:16]}"

    final_records = [{**rec, "index_version": index_version} for rec in preliminary_records]
    citable_chunks = sum(
        1 for r in final_records if r.get("citation_eligible", True) and r.get("provenance_verified", True)
    )
    new_manifest = IndexManifest(
        index_version=index_version,
        snapshot_id=eff_snapshot_id,
        extractor_version=src_manifest.extractor_version,
        ocr_backend=src_manifest.ocr_backend,
        created_at=created_at,
        documents=list(src_manifest.documents),
        total_pages=src_manifest.total_pages,
        total_chunks=len(final_records),
        citable_chunks=citable_chunks,
        chunks_content_sha256=content_sha,
    )
    stage_and_publish_snapshot(
        dst_dir,
        snapshot_id=eff_snapshot_id,
        manifest=new_manifest,
        chunk_records=final_records,
    )
    return new_manifest
