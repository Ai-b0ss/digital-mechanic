"""Rotation-aware PDF table extraction with lattice primitive guard and Tier-2 clustering fallback."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Sequence
from typing import Any

from rag.text_norm import normalize_oem_text

logger = logging.getLogger(__name__)
_TABLE_EXTRACTION_ERRORS_LOCK = threading.Lock()
_TABLE_EXTRACTION_ERROR_COUNT: int = 0


def get_table_extraction_error_count() -> int:
    """Return the cumulative count of table extraction errors."""
    with _TABLE_EXTRACTION_ERRORS_LOCK:
        return _TABLE_EXTRACTION_ERROR_COUNT


def reset_table_extraction_error_count() -> None:
    """Reset the cumulative table extraction error counter to zero."""
    global _TABLE_EXTRACTION_ERROR_COUNT
    with _TABLE_EXTRACTION_ERRORS_LOCK:
        _TABLE_EXTRACTION_ERROR_COUNT = 0


def _record_table_extraction_error(
    stage: str,
    exc: Exception,
    errors: list[str] | None = None,
) -> None:
    global _TABLE_EXTRACTION_ERROR_COUNT
    exc_name = type(exc).__name__
    with _TABLE_EXTRACTION_ERRORS_LOCK:
        _TABLE_EXTRACTION_ERROR_COUNT += 1
    logger.warning("table_extractor %s failed: %s", stage, exc_name)
    if errors is not None:
        errors.append(f"{stage}: {exc_name}")

MAX_LATTICE_PRIMITIVES = 600

_TABLE_MARKER_RE = re.compile(
    r"\b(?:табл(?:иц[аыеуой]?|\.)|момент\w*\s+затяжк\w*|параметр\w*|наименовани\w*|соединени\w*|норма\b|зазор\w*)\b",
    re.IGNORECASE,
)


def format_markdown_table(rows: Sequence[Sequence[str]]) -> str:
    """Format cleaned table rows as a Markdown table."""
    cleaned: list[list[str]] = []
    for row in rows:
        cells = [normalize_oem_text(str(cell or "")).replace("\n", " ").strip() for cell in row]
        if any(cells):
            cleaned.append(cells)
    if len(cleaned) < 2:
        return ""
    ncols = max(len(r) for r in cleaned)
    if ncols < 2:
        return ""
    padded = [r + [""] * (ncols - len(r)) for r in cleaned]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(ncols)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def _is_garbled_vertical_table_grid(rows: Sequence[Sequence[str]]) -> bool:
    """Return True when extracted table cells are broken 1-2 char fragments from sideways vertical text."""
    alpha_cells: list[str] = []
    short_frag = 0
    for row in rows:
        for cell in row:
            compact = re.sub(r"\s+", "", str(cell or ""))
            if not compact or not any(ch.isalpha() for ch in compact):
                continue
            alpha_cells.append(compact)
            if len(compact) <= 2:
                short_frag += 1
    if len(alpha_cells) < 10:
        return False
    return (short_frag / len(alpha_cells)) >= 0.35


def _normalize_raw_lattice_table(raw_table: Sequence[Sequence[Any]]) -> dict[str, Any] | None:
    cleaned_rows: list[list[str]] = []
    for row in raw_table:
        if not row:
            continue
        cells = [normalize_oem_text(str(c or "")).replace("\n", " ").strip() for c in row]
        if any(cells):
            cleaned_rows.append(cells)
    if len(cleaned_rows) < 2:
        return None
    if _is_garbled_vertical_table_grid(cleaned_rows):
        return None
    ncols = max(len(r) for r in cleaned_rows)
    if ncols < 2:
        return None
    norm_rows = [r + [""] * (ncols - len(r)) for r in cleaned_rows]
    md = format_markdown_table(norm_rows)
    if not md:
        return None
    return {
        "method": "lattice",
        "headers": norm_rows[0],
        "rows": norm_rows[1:],
        "markdown": md,
    }


def _transform_words_for_rotation(
    words: Sequence[dict[str, Any]],
    *,
    page_width: float,
    page_height: float,
    rotation_deg: int,
    already_rotated: bool,
) -> list[dict[str, float | str]]:
    """Convert word boxes into upright reading coordinates when raw unrotated coordinates are supplied."""
    rot = rotation_deg % 360
    transformed: list[dict[str, float | str]] = []
    for w in words:
        text = normalize_oem_text(str(w.get("text", "")))
        if not text:
            continue
        x0 = float(w.get("x0", 0.0))
        x1 = float(w.get("x1", x0))
        top = float(w.get("top", 0.0))
        bottom = float(w.get("bottom", top))
        if already_rotated or rot == 0:
            nx0, nx1, ntop, nbottom = x0, x1, top, bottom
        elif rot == 90:
            nx0, nx1 = page_height - bottom, page_height - top
            ntop, nbottom = x0, x1
        elif rot == 180:
            nx0, nx1 = page_width - x1, page_width - x0
            ntop, nbottom = page_height - bottom, page_height - top
        elif rot == 270:
            nx0, nx1 = top, bottom
            ntop, nbottom = page_width - x1, page_width - x0
        else:
            nx0, nx1, ntop, nbottom = x0, x1, top, bottom
        transformed.append(
            {
                "text": text,
                "x0": min(nx0, nx1),
                "x1": max(nx0, nx1),
                "top": min(ntop, nbottom),
                "bottom": max(ntop, nbottom),
            }
        )
    return transformed


def extract_tables_tier2_clustering(
    words: Sequence[dict[str, Any]],
    *,
    page_width: float = 595.0,
    page_height: float = 842.0,
    rotation_deg: int = 0,
    already_rotated: bool = True,
    row_tolerance: float = 6.0,
    column_gap_min: float = 18.0,
) -> list[dict[str, Any]]:
    """Cluster aligned word coordinates into tabular rows/columns without O(N^2) lattice grid solving."""
    upright = _transform_words_for_rotation(
        words,
        page_width=page_width,
        page_height=page_height,
        rotation_deg=rotation_deg,
        already_rotated=already_rotated,
    )
    if len(upright) < 4:
        return []

    upright.sort(key=lambda item: (float(item["top"]), float(item["x0"])))

    # 1. Group words into horizontal text lines by vertical proximity.
    lines: list[list[dict[str, float | str]]] = []
    for item in upright:
        top = float(item["top"])
        if not lines or abs(top - float(lines[-1][0]["top"])) > row_tolerance:
            lines.append([item])
        else:
            lines[-1].append(item)
    for line in lines:
        line.sort(key=lambda item: float(item["x0"]))

    # 2. Split each line into horizontal cell segments separated by wide x-gaps.
    segmented_lines: list[list[tuple[float, float, str]]] = []
    for line in lines:
        segments: list[tuple[float, float, str]] = []
        cur_x0 = float(line[0]["x0"])
        cur_x1 = float(line[0]["x1"])
        cur_parts = [str(line[0]["text"])]
        for word in line[1:]:
            wx0 = float(word["x0"])
            wx1 = float(word["x1"])
            if wx0 - cur_x1 >= column_gap_min:
                segments.append((cur_x0, cur_x1, " ".join(cur_parts).strip()))
                cur_x0, cur_x1, cur_parts = wx0, wx1, [str(word["text"])]
            else:
                cur_x1 = max(cur_x1, wx1)
                cur_parts.append(str(word["text"]))
        segments.append((cur_x0, cur_x1, " ".join(cur_parts).strip()))
        segmented_lines.append(segments)

    # 3. Collect contiguous blocks of multi-column rows (>= 2 segments per line).
    tables: list[dict[str, Any]] = []
    block: list[list[tuple[float, float, str]]] = []

    def _flush_block(cur_block: list[list[tuple[float, float, str]]]) -> None:
        if len(cur_block) < 2:
            return
        # Derive column anchor x0 centers by clustering segment x0 positions across the block.
        all_x0 = sorted(seg[0] for row in cur_block for seg in row)
        col_anchors: list[float] = []
        for x in all_x0:
            if not col_anchors or abs(x - col_anchors[-1]) > column_gap_min:
                col_anchors.append(x)
            else:
                col_anchors[-1] = (col_anchors[-1] + x) / 2.0
        if len(col_anchors) < 2:
            return
        grid: list[list[str]] = []
        for row in cur_block:
            cells = [""] * len(col_anchors)
            for seg_x0, _, seg_text in row:
                col_idx = min(range(len(col_anchors)), key=lambda idx: abs(col_anchors[idx] - seg_x0))
                cells[col_idx] = f"{cells[col_idx]} {seg_text}".strip() if cells[col_idx] else seg_text
            if sum(1 for c in cells if c) >= 2:
                grid.append(cells)
        if len(grid) < 2:
            return
        if _is_garbled_vertical_table_grid(grid):
            return
        md = format_markdown_table(grid)
        if md:
            tables.append(
                {
                    "method": "tier2_clustering",
                    "headers": grid[0],
                    "rows": grid[1:],
                    "markdown": md,
                }
            )

    for segs in segmented_lines:
        if len(segs) >= 2:
            block.append(segs)
        else:
            _flush_block(block)
            block = []
    _flush_block(block)
    return tables


def extract_page_tables(
    plumber_page: Any,
    *,
    page_text: str = "",
    rotation_deg: int = 0,
    max_lattice_primitives: int = MAX_LATTICE_PRIMITIVES,
    errors: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Extract tables from a pdfplumber page honoring rotation and the <=600 lattice primitive guard."""
    lines = getattr(plumber_page, "lines", None) or []
    rects = getattr(plumber_page, "rects", None) or []
    n_primitives = len(lines) + len(rects)

    tables: list[dict[str, Any]] = []
    if 0 < n_primitives <= max_lattice_primitives:
        try:
            raw_tables = plumber_page.extract_tables() or []
        except Exception as exc:
            _record_table_extraction_error("extract_tables", exc, errors)
            raw_tables = []
        for raw_tbl in raw_tables:
            parsed = _normalize_raw_lattice_table(raw_tbl)
            if parsed is not None:
                tables.append(parsed)
        if tables:
            return tables

    should_run_tier2 = (
        n_primitives > max_lattice_primitives
        or bool(_TABLE_MARKER_RE.search(page_text))
        or n_primitives == 0
    )
    if not should_run_tier2:
        return []

    try:
        words = plumber_page.extract_words(use_text_flow=False, keep_blank_chars=False) or []
    except Exception as exc:
        _record_table_extraction_error("extract_words", exc, errors)
        return []

    width = float(getattr(plumber_page, "width", 595.0) or 595.0)
    height = float(getattr(plumber_page, "height", 842.0) or 842.0)
    # pdfplumber already applies /Rotate to page.width, page.height, and extract_words() coordinates.
    return extract_tables_tier2_clustering(
        words,
        page_width=width,
        page_height=height,
        rotation_deg=rotation_deg,
        already_rotated=True,
    )
