"""Pure Python stdlib PDF 1.4 generator for deterministic synthetic ingest and table tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

# Custom single-byte encoding table mapping codepoints used in synthetic technical manuals.
_CUSTOM_CHAR_LIST: tuple[str, ...] = (
    # Basic Cyrillic uppercase and lowercase + Yo
    "А", "Б", "В", "Г", "Д", "Е", "Ж", "З", "И", "Й", "К", "Л", "М", "Н", "О", "П",
    "Р", "С", "Т", "У", "Ф", "Х", "Ц", "Ч", "Ш", "Щ", "Ъ", "Ы", "Ь", "Э", "Ю", "Я",
    "а", "б", "в", "г", "д", "е", "ж", "з", "и", "й", "к", "л", "м", "н", "о", "п",
    "р", "с", "т", "у", "ф", "х", "ц", "ч", "ш", "щ", "ъ", "ы", "ь", "э", "ю", "я",
    "Ё", "ё",
    # Technical punctuation & symbols
    "–", "—", "±", "°", "·", "∅", "²", "«", "»", "…", "№",
)

_UNICODE_TO_BYTE: dict[str, int] = {ch: 0x80 + idx for idx, ch in enumerate(_CUSTOM_CHAR_LIST)}


def _build_tounicode_cmap() -> bytes:
    """Build a PDF /ToUnicode CMap covering printable ASCII and the custom Cyrillic/symbol range."""
    entries: list[str] = []
    for code in range(0x20, 0x7F):
        entries.append(f"<{code:02X}> <{code:04X}>")
    for ch, byte_val in _UNICODE_TO_BYTE.items():
        entries.append(f"<{byte_val:02X}> <{ord(ch):04X}>")

    chunks: list[str] = []
    for start in range(0, len(entries), 100):
        batch = entries[start : start + 100]
        chunks.append(f"{len(batch)} beginbfchar\n" + "\n".join(batch) + "\nendbfchar")

    cmap = (
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\n"
        "begincmap\n"
        "/CIDSystemInfo << /Registry (Synthetic) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Synthetic-ToUnicode def\n"
        "/CMapType 2 def\n"
        "1 begincodespacerange\n"
        "<00> <FF>\n"
        "endcodespacerange\n"
        + "\n".join(chunks)
        + "\nendcmap\n"
        "CMapName currentdict /CMap defineresource pop\n"
        "end\n"
        "end\n"
    )
    return cmap.encode("ascii")


def _encode_pdf_hex_string(text: str) -> str:
    """Encode a Unicode string to a PDF hex literal <...> compatible with our /ToUnicode CMap."""
    raw = bytearray()
    for ch in text:
        code = ord(ch)
        if 0x20 <= code <= 0x7E:
            raw.append(code)
        elif ch in _UNICODE_TO_BYTE:
            raw.append(_UNICODE_TO_BYTE[ch])
        else:
            raw.append(ord("?"))
    return "<" + raw.hex().upper() + ">"


@dataclass(frozen=True)
class SyntheticImageSpec:
    """Raw uncompressed RGB or grayscale raster block embedded as a PDF Image XObject."""

    name: str
    width: int
    height: int
    x: float
    y: float
    draw_width: float
    draw_height: float
    gray_level: int = 210


@dataclass(frozen=True)
class SyntheticPageSpec:
    """Definition of one synthetic PDF page (text lines, lines/rects, raster strips, and /Rotate)."""

    width: float = 595.0
    height: float = 842.0
    rotation_deg: int = 0
    text_items: tuple[tuple[float, float, str, float], ...] = ()
    lines: tuple[tuple[float, float, float, float], ...] = ()
    rects: tuple[tuple[float, float, float, float], ...] = ()
    images: tuple[SyntheticImageSpec, ...] = ()
    raw_ops: tuple[str, ...] = field(default=())


def build_synthetic_pdf_bytes(pages: Sequence[SyntheticPageSpec]) -> bytes:
    """Serialize one or more SyntheticPageSpec objects into valid PDF 1.4 bytes using pure stdlib."""
    if not pages:
        raise ValueError("pages must contain at least one page")

    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    # Reserve object IDs 1 (Catalog) and 2 (Pages) first.
    catalog_id = add_obj(b"")
    pages_id = add_obj(b"")

    cmap_bytes = _build_tounicode_cmap()
    cmap_id = add_obj(
        f"<< /Length {len(cmap_bytes)} >>\nstream\n".encode("ascii")
        + cmap_bytes
        + b"\nendstream"
    )

    widths = " ".join(["500"] * 224)
    font_id = add_obj(
        (
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
            "/FirstChar 32 /LastChar 255 "
            f"/Widths [ {widths} ] "
            f"/ToUnicode {cmap_id} 0 R >>"
        ).encode("ascii")
    )

    page_ids: list[int] = []

    for spec in pages:
        xobj_entries: list[str] = []
        for img in spec.images:
            pixel_bytes = bytes([img.gray_level % 256]) * (img.width * img.height)
            img_obj = (
                f"<< /Type /XObject /Subtype /Image /Width {img.width} /Height {img.height} "
                f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Length {len(pixel_bytes)} >>\n"
                "stream\n"
            ).encode("ascii") + pixel_bytes + b"\nendstream"
            img_id = add_obj(img_obj)
            xobj_entries.append(f"/{img.name} {img_id} 0 R")

        ops: list[str] = []
        for img in spec.images:
            ops.append(
                f"q {img.draw_width:.2f} 0 0 {img.draw_height:.2f} {img.x:.2f} {img.y:.2f} cm /{img.name} Do Q"
            )

        if spec.lines or spec.rects:
            ops.append("0.5 w")
            for x0, y0, x1, y1 in spec.lines:
                ops.append(f"{x0:.2f} {y0:.2f} m {x1:.2f} {y1:.2f} l S")
            for rx, ry, rw, rh in spec.rects:
                ops.append(f"{rx:.2f} {ry:.2f} {rw:.2f} {rh:.2f} re S")

        for tx, ty, text, font_size in spec.text_items:
            hex_str = _encode_pdf_hex_string(text)
            ops.append(f"BT /F1 {font_size:.1f} Tf 1 0 0 1 {tx:.2f} {ty:.2f} Tm {hex_str} Tj ET")

        ops.extend(spec.raw_ops)

        content_bytes = ("\n".join(ops) + "\n").encode("ascii")
        content_id = add_obj(
            f"<< /Length {len(content_bytes)} >>\nstream\n".encode("ascii")
            + content_bytes
            + b"\nendstream"
        )

        xobj_dict = f" /XObject << {' '.join(xobj_entries)} >>" if xobj_entries else ""
        rotate_entry = f" /Rotate {spec.rotation_deg % 360}" if (spec.rotation_deg % 360) != 0 else ""
        page_dict = (
            f"<< /Type /Page /Parent {pages_id} 0 R "
            f"/MediaBox [0 0 {spec.width:.2f} {spec.height:.2f}]{rotate_entry} "
            f"/Resources << /Font << /F1 {font_id} 0 R >>{xobj_dict} >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        page_ids.append(add_obj(page_dict))

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [ {kids_str} ] /Count {len(page_ids)} >>"
    ).encode("ascii")
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def write_synthetic_pdf(path: Path, pages: Sequence[SyntheticPageSpec]) -> Path:
    """Write a synthetic PDF 1.4 file to disk and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_synthetic_pdf_bytes(pages))
    return path


def build_text_pdf(path: Path, page_lines: Sequence[Sequence[str]]) -> Path:
    """Build a multi-page synthetic text PDF using pure stdlib."""
    pages: list[SyntheticPageSpec] = []
    for lines in page_lines:
        items: list[tuple[float, float, str, float]] = []
        y = 780.0
        for line in lines:
            items.append((50.0, y, line, 11.0))
            y -= 18.0
        pages.append(SyntheticPageSpec(text_items=tuple(items)))
    return write_synthetic_pdf(path, pages)


def build_rotated_table_pdf(
    path: Path,
    rows: Sequence[Sequence[str]],
    *,
    rotation_deg: int = 90,
) -> Path:
    """Build a synthetic /Rotate 90 landscape PDF page containing a bordered table."""
    # For /Rotate 90 clockwise: unrotated page is 595x842 (portrait MediaBox);
    # visual horizontal axis runs along +Y (0..842), visual vertical-top-down runs along +X (0..595).
    col_count = max(len(r) for r in rows)
    row_count = len(rows)
    x_start = 80.0
    row_step = 42.0
    y_start = 90.0
    col_step = 210.0

    lines: list[tuple[float, float, float, float]] = []
    # Visual horizontal grid lines (constant unrotated X, spanning Y).
    y_end = y_start + col_count * col_step
    for r_idx in range(row_count + 1):
        x_pos = x_start + r_idx * row_step
        lines.append((x_pos, y_start, x_pos, y_end))
    # Visual vertical grid lines (constant unrotated Y, spanning X).
    x_end = x_start + row_count * row_step
    for c_idx in range(col_count + 1):
        y_pos = y_start + c_idx * col_step
        lines.append((x_start, y_pos, x_end, y_pos))

    raw_ops: list[str] = []
    for r_idx, row in enumerate(rows):
        x_text = x_start + r_idx * row_step + 24.0
        for c_idx, cell in enumerate(row):
            y_text = y_start + c_idx * col_step + 10.0
            hex_str = _encode_pdf_hex_string(cell)
            # Rotate glyph baseline +90 deg so text reads left-to-right after /Rotate 90 CW page display.
            raw_ops.append(f"BT /F1 10.0 Tf 0 1 -1 0 {x_text:.2f} {y_text:.2f} Tm {hex_str} Tj ET")

    page = SyntheticPageSpec(
        width=595.0,
        height=842.0,
        rotation_deg=rotation_deg,
        lines=tuple(lines),
        raw_ops=tuple(raw_ops),
    )
    return write_synthetic_pdf(path, [page])


def build_tiled_scan_pdf(
    path: Path,
    *,
    tile_count: int = 20,
) -> Path:
    """Build a 2-page PDF: page 1 tiled scan (>=60% raster), page 2 clean logo + diagram caption."""
    tile_h = 700.0 / max(1, tile_count)
    tiles = tuple(
        SyntheticImageSpec(
            name=f"Tile{i}",
            width=400,
            height=120,
            x=40.0,
            y=70.0 + i * tile_h,
            draw_width=515.0,
            draw_height=tile_h,
            gray_level=200 + (i % 20),
        )
        for i in range(tile_count)
    )
    tiled_page = SyntheticPageSpec(images=tiles)

    # Page 2: small header logo (<=220x80) plus clean native text and a diagram caption.
    logo = SyntheticImageSpec(
        name="Logo0",
        width=160,
        height=50,
        x=40.0,
        y=760.0,
        draw_width=120.0,
        draw_height=38.0,
        gray_level=180,
    )
    diagram_page = SyntheticPageSpec(
        images=(logo,),
        text_items=(
            (50.0, 700.0, "Проверка клапанного механизма двигателя на стенде.", 11.0),
            (50.0, 675.0, "Рис. 12. Схема расположения клапанов и коромысел.", 11.0),
        ),
    )
    return write_synthetic_pdf(path, [tiled_page, diagram_page])


def build_dense_cad_table_pdf(
    path: Path,
    rows: Sequence[Sequence[str]],
    *,
    vector_primitives: int = 650,
) -> Path:
    """Build a synthetic page exceeding 600 vector primitives with an aligned borderless text table."""
    cad_lines = tuple(
        (20.0 + (i % 50) * 10.0, 40.0 + (i // 50) * 8.0, 28.0 + (i % 50) * 10.0, 46.0 + (i // 50) * 8.0)
        for i in range(vector_primitives)
    )
    text_items: list[tuple[float, float, str, float]] = [
        (50.0, 780.0, "Таблица 1. Моменты затяжки резьбовых соединений", 11.0)
    ]
    col_xs = (50.0, 290.0, 430.0)
    y = 740.0
    for row in rows:
        for idx, cell in enumerate(row):
            x = col_xs[idx] if idx < len(col_xs) else col_xs[-1] + (idx - len(col_xs) + 1) * 100.0
            text_items.append((x, y, cell, 10.0))
        y -= 24.0

    page = SyntheticPageSpec(
        lines=cad_lines,
        text_items=tuple(text_items),
    )
    return write_synthetic_pdf(path, [page])
