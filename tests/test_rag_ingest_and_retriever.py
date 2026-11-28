"""Synthetic PDF ingest, table extraction, snapshot staging, and BM25+ retriever tests."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from contracts.models import OFFICIAL_MANUALS, IndexManifest, ManualRecord
from contracts.ports import RetrieverPort

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_INDEX_DIR = REPO_ROOT / "fixtures" / "index"
HOLDOUT_EVAL_PATH = REPO_ROOT / "tests" / "rag_eval" / "holdout_eval_set.json"


def _make_synthetic_manual(doc_id: str, group: str, models: tuple[str, ...], filename: str, pages: int) -> ManualRecord:
    official = next(m for m in OFFICIAL_MANUALS if m.document_id == doc_id)
    return ManualRecord(
        document_id=doc_id,
        engine_group=group,  # type: ignore[arg-type]
        engine_models=models,
        filename=filename,
        manual_citation=official.manual_citation,
        pages=pages,
        sha256=hashlib.sha256(f"test-pdf:{doc_id}:{filename}".encode()).hexdigest(),
    )


def test_t_rag_01_oem_text_normalization_artifacts_ranges_glyphs_and_footnotes() -> None:
    """T-RAG-01: normalize_oem_text strips PDF control artifacts, normalizes ranges/glyphs, detaches footnotes."""
    from rag.text_norm import normalize_oem_text

    raw = (
        "Зазор клапа\ufffe\nнов состав\x02ляет 0,25...0,30 мм и 0,40…0,50 мм.\n"
        "Мяг\u00adкий перенос, диаметр \uf0c610 мм, угол 180\u00ba \uf0b1 5\uf0b0.\n"
        "Давление масла 4,0...7,0 кгс/см 2. Головка цилиндров1) требует проверки."
    )
    cleaned = normalize_oem_text(raw)

    assert "\ufffe" not in cleaned
    assert "\x02" not in cleaned
    assert "\u00ad" not in cleaned
    assert "клапанов составляет 0,25–0,30 мм и 0,40–0,50 мм." in cleaned
    assert "Мягкий перенос" in cleaned
    assert "∅10 мм" in cleaned
    assert "180° ± 5°" in cleaned
    assert "4,0–7,0 кгс/см²" in cleaned
    assert "цилиндров [прим. 1]" in cleaned


def test_t_rag_02_pure_stdlib_synthetic_pdf_and_rotate_90_table_extraction(tmp_path: Path) -> None:
    """T-RAG-02: Pure-stdlib synthetic /Rotate 90 PDF extracts upright text and table without inversion."""
    # Verify fixtures/synthetic_pdf.py uses strictly Python stdlib (zero pypdf/reportlab/pillow).
    synth_src = (REPO_ROOT / "fixtures" / "synthetic_pdf.py").read_text(encoding="utf-8")
    tree = ast.parse(synth_src)
    stdlib_names = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                assert root in stdlib_names, f"Non-stdlib import in synthetic_pdf.py: {root}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            assert root in stdlib_names, f"Non-stdlib import in synthetic_pdf.py: {root}"

    from fixtures.synthetic_pdf import build_rotated_table_pdf
    from rag.pdf_ingest import extract_pdf_document

    pdf_path = build_rotated_table_pdf(
        tmp_path / "rotated_table.pdf",
        rows=[
            ["Соединение", "Момент затяжки", "Условие"],
            ["Болты ГБЦ", "135 ± 15 Н·м", "Холодный"],
            ["Крышки коренных", "240 ± 20 Н·м", "Три приема"],
        ],
        rotation_deg=90,
    )
    manual = _make_synthetic_manual("G1-YAMZ236M2-OP", "G1", ("ЯМЗ-236М2",), pdf_path.name, 1)
    pages = extract_pdf_document(manual, pdf_path)

    assert len(pages) == 1
    page = pages[0]
    assert page.rotation_deg == 90
    assert page.extraction_mode == "native"
    assert page.tables, "Rotated table must be extracted"
    tbl = page.tables[0]
    headers_joined = " ".join(tbl["headers"])
    rows_joined = " ".join(" ".join(r) for r in tbl["rows"])
    assert "Соединение" in headers_joined
    assert "Момент затяжки" in headers_joined
    assert "Болты ГБЦ" in rows_joined
    assert "135 ± 15 Н·м" in rows_joined
    assert "Крышки коренных" in rows_joined
    assert "| Соединение |" in page.text

    # Reconstructing the page from multi-chunk snapshot storage preserves exact table count without duplication.
    from rag.index_store import IndexStore
    from rag.pdf_ingest import ingest_manuals_to_snapshot

    idx_dir = tmp_path / "rot_idx"
    ingest_manuals_to_snapshot([manual], tmp_path, idx_dir, snapshot_id="rot_v1")
    reloaded = IndexStore.load(idx_dir, verify_integrity=True).get_page(manual.document_id, 1)
    assert reloaded is not None
    assert len(reloaded.tables) == len(page.tables) == 1


def test_t_rag_03_tiled_scan_single_full_page_render_logo_filter_and_diagram_labels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-RAG-03: Tiled scan triggers one full-page 250-300 DPI render; small logo skips OCR; detects Рис. N."""
    from fixtures.synthetic_pdf import build_tiled_scan_pdf
    from rag import pdf_ingest
    from rag.pdf_ingest import CallableOcrBackend, OcrPageOutput, extract_pdf_document

    pdf_path = build_tiled_scan_pdf(tmp_path / "tiled_scan.pdf", tile_count=20)
    render_calls: list[tuple[int, int]] = []
    real_render = pdf_ingest.render_full_page_image

    def _counting_render(path: Path, pdf_page: int, *, dpi: int = 300):
        render_calls.append((pdf_page, dpi))
        return real_render(path, pdf_page, dpi=dpi)

    monkeypatch.setattr(pdf_ingest, "render_full_page_image", _counting_render)

    ocr_pages_seen: list[tuple[int, str]] = []

    def _fake_ocr(pil_img: object, pdf_page: int, rotation_deg: int) -> OcrPageOutput:
        ocr_pages_seen.append((pdf_page, getattr(pil_img, "mode", "")))
        return OcrPageOutput(
            text="Проверка давления масла на холодном двигателе: норма 4,5 кгс/см². Рис. 7.",
            confidence=0.92,
            min_numeric_confidence=0.89,
        )

    manual = _make_synthetic_manual("G1-YAMZ236M2-REP", "G1", ("ЯМЗ-236М2",), pdf_path.name, 2)
    pages = extract_pdf_document(manual, pdf_path, ocr_backend=CallableOcrBackend(_fake_ocr), dpi=300)

    assert len(pages) == 2
    # Page 1 (20 tiled scan strips): rendered ONCE full-page at 300 DPI, grayscale preprocessed.
    assert render_calls == [(1, 300)]
    assert ocr_pages_seen == [(1, "L")]
    assert pages[0].extraction_mode == "ocr"
    assert pages[0].numeric_norms_eligible is True
    assert pages[0].has_visual_diagram is True
    assert pages[0].diagram_labels == ("Рис. 7",)

    # Page 2 (small logo <= 220x80 + clean native text): OCR skipped, diagram label extracted natively.
    assert pages[1].extraction_mode == "native"
    assert pages[1].numeric_norms_eligible is True
    assert pages[1].has_visual_diagram is True
    assert pages[1].diagram_labels == ("Рис. 12",)
    assert not list(tmp_path.rglob("*.webp"))


def test_t_rag_04_dense_cad_primitives_bypass_lattice_via_tier2_clustering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-RAG-04: Dense vector page (>600 lines+rects) bypasses pdfplumber lattice and uses Tier-2 clustering."""
    import pdfplumber.page

    from fixtures.synthetic_pdf import build_dense_cad_table_pdf
    from rag.pdf_ingest import extract_pdf_document

    pdf_path = build_dense_cad_table_pdf(
        tmp_path / "dense_cad.pdf",
        rows=[
            ["Соединение", "Момент", "Этап"],
            ["Болты маховика", "180 Н·м", "1 прием"],
            ["Болты шатунов", "110 Н·м", "2 прием"],
        ],
        vector_primitives=650,
    )

    lattice_called = False
    orig_extract_tables = pdfplumber.page.Page.extract_tables

    def _forbid_lattice(self, *args, **kwargs):
        nonlocal lattice_called
        lattice_called = True
        return orig_extract_tables(self, *args, **kwargs)

    monkeypatch.setattr(pdfplumber.page.Page, "extract_tables", _forbid_lattice)

    manual = _make_synthetic_manual("G2-YAMZ536-REP", "G2", ("ЯМЗ-536",), pdf_path.name, 1)
    pages = extract_pdf_document(manual, pdf_path)

    assert lattice_called is False, "Lattice solver must be bypassed when lines+rects > 600"
    assert len(pages) == 1
    assert pages[0].tables, "Tier-2 coordinate clustering must recover table rows"
    assert pages[0].tables[0]["method"] == "tier2_clustering"
    assert "Болты маховика" in pages[0].tables[0]["markdown"]
    assert "180 Н·м" in pages[0].tables[0]["markdown"]


def test_t_rag_05_atomic_snapshot_staging_content_hash_and_current_flip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-RAG-05: Atomic staging validates hashes, flips CURRENT.json, confines paths, and rolls back on failure."""
    from fixtures.synthetic_pdf import build_text_pdf
    from rag import index_store as idx_mod
    from rag.index_store import (
        IndexIntegrityError,
        IndexStore,
        compute_chunks_content_sha256,
        stage_and_publish_snapshot,
    )
    from rag.pdf_ingest import ingest_manuals_to_snapshot

    pdf_dir = tmp_path / "pdfs"
    index_dir = tmp_path / "idx"
    p1 = build_text_pdf(
        pdf_dir / "syn_g1.pdf",
        [["На холодном двигателе ЯМЗ-236М2 проверить тепловой зазор клапанов 0,25–0,30 мм."]],
    )
    manual = _make_synthetic_manual("G1-YAMZ236M2-OP", "G1", ("ЯМЗ-236М2",), p1.name, 1)

    manifest_v1 = ingest_manuals_to_snapshot([manual], pdf_dir, index_dir, snapshot_id="build_v1")
    assert (index_dir / "CURRENT.json").exists()
    assert not list(index_dir.rglob("diagrams.jsonl"))
    assert not list(index_dir.rglob("*.webp"))

    loaded = IndexStore.load(index_dir, verify_integrity=True)
    assert loaded.manifest.index_version == manifest_v1.index_version
    assert loaded.manifest.chunks_content_sha256 == manifest_v1.chunks_content_sha256
    assert len(loaded.chunks) >= 1

    # Verify chunks_content_sha256 changes if pdf_page or ocr_min_numeric_confidence changes.
    base_rec = {
        "chunk_id": "c-1",
        "pdf_page": 1,
        "text": "Норма 0,30 мм",
        "citation_eligible": True,
        "provenance_verified": True,
        "extraction_method": "ocr",
        "ocr_min_numeric_confidence": 0.85,
    }
    h_base = compute_chunks_content_sha256([base_rec])
    assert compute_chunks_content_sha256([{**base_rec, "pdf_page": 2}]) != h_base
    assert compute_chunks_content_sha256([{**base_rec, "ocr_min_numeric_confidence": 0.60}]) != h_base

    # Failed staging (bad manifest hash) MUST preserve existing CURRENT.json untouched.
    bad_manifest = IndexManifest(
        index_version="idx-corrupt",
        snapshot_id="build_bad",
        extractor_version="test",
        ocr_backend="noop",
        created_at="2026-11-27T00:00:00Z",
        documents=[manual],
        total_pages=1,
        total_chunks=1,
        citable_chunks=1,
        chunks_content_sha256="0" * 64,
    )
    with pytest.raises(IndexIntegrityError):
        stage_and_publish_snapshot(
            index_dir,
            snapshot_id="build_bad",
            manifest=bad_manifest,
            chunk_records=[loaded.chunks[0].model_dump(mode="json")],
        )
    current = json.loads((index_dir / "CURRENT.json").read_text(encoding="utf-8"))
    assert current["snapshot_id"] == "build_v1"
    assert not (index_dir / "snapshots" / "build_bad").exists()

    # Sibling-directory prefix traversal (../idx_outside/...) is rejected by strict path confinement.
    outside_dir = tmp_path / "idx_outside"
    ingest_manuals_to_snapshot([manual], pdf_dir, outside_dir, snapshot_id="ext_snap")
    escape_dir = tmp_path / "idx_escape"
    escape_dir.mkdir()
    (escape_dir / "CURRENT.json").write_text(
        json.dumps(
            {
                "snapshot_id": "ext_snap",
                "manifest_path": "../idx_outside/snapshots/ext_snap/manifest.json",
                "chunks_path": "../idx_outside/snapshots/ext_snap/chunks.jsonl",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(IndexIntegrityError):
        IndexStore.load(escape_dir, verify_integrity=True)

    # Same-ID overwrite restores previous snapshot directory when CURRENT.json write fails.
    p2 = build_text_pdf(
        pdf_dir / "syn_g1_v2.pdf",
        [["На холодном двигателе ЯМЗ-236М2 проверить тепловой зазор клапанов 0,30–0,35 мм."]],
    )
    manual_v2 = _make_synthetic_manual("G1-YAMZ236M2-OP", "G1", ("ЯМЗ-236М2",), p2.name, 1)
    orig_atomic = idx_mod._atomic_write_json

    def _fail_current_write(target_path: Path, payload: dict) -> None:
        if target_path.name == "CURRENT.json":
            raise OSError("simulated CURRENT.json write error")
        orig_atomic(target_path, payload)

    with monkeypatch.context() as mp:
        mp.setattr(idx_mod, "_atomic_write_json", _fail_current_write)
        with pytest.raises(OSError):
            ingest_manuals_to_snapshot([manual_v2], pdf_dir, index_dir, snapshot_id="build_v1")

    restored = IndexStore.load(index_dir, verify_integrity=True)
    assert restored.manifest.index_version == manifest_v1.index_version
    assert "0,25–0,30" in restored.chunks[0].text

    # Successful same-ID overwrite atomically updates snapshot and CURRENT.json.
    manifest_v2 = ingest_manuals_to_snapshot([manual_v2], pdf_dir, index_dir, snapshot_id="build_v1")
    assert manifest_v2.index_version != manifest_v1.index_version
    updated = IndexStore.load(index_dir, verify_integrity=True)
    assert updated.manifest.index_version == manifest_v2.index_version

    # Tampered CURRENT.json index_version, snapshot_id mismatch, and citable_chunks mismatch fail integrity load.
    cur_path = index_dir / "CURRENT.json"
    cur_good = json.loads(cur_path.read_text(encoding="utf-8"))
    cur_path.write_text(json.dumps({**cur_good, "index_version": "idx-0000000000000000"}), encoding="utf-8")
    with pytest.raises(IndexIntegrityError):
        IndexStore.load(index_dir, verify_integrity=True)

    cur_path.write_text(json.dumps(cur_good), encoding="utf-8")
    man_path = index_dir / "snapshots" / "build_v1" / "manifest.json"
    man_good = json.loads(man_path.read_text(encoding="utf-8"))
    man_path.write_text(json.dumps({**man_good, "snapshot_id": "other_snap"}), encoding="utf-8")
    with pytest.raises(IndexIntegrityError):
        IndexStore.load(index_dir, verify_integrity=True)

    man_path.write_text(json.dumps({**man_good, "citable_chunks": 0}), encoding="utf-8")
    with pytest.raises(IndexIntegrityError):
        IndexStore.load(index_dir, verify_integrity=True)

    man_path.write_text(json.dumps(man_good), encoding="utf-8")
    assert IndexStore.load(index_dir, verify_integrity=True).manifest.index_version == manifest_v2.index_version


def test_t_rag_06_engine_locked_bm25_across_all_four_groups() -> None:
    """T-RAG-06: Engine-locked BM25+ returns strictly same-engine documents across G1..G4."""
    from rag.retriever import BM25ManualRetriever

    retriever = BM25ManualRetriever.from_index_dir(FIXTURE_INDEX_DIR)
    assert isinstance(retriever, RetrieverPort)
    assert retriever.get_index_manifest().snapshot_id == "fixture_v1"

    cases = [
        ("ЯМЗ-236М2", "G1", "давление масла в системе смазки"),
        ("ЯМЗ-536", "G2", "зазоры впускных и выпускных клапанов"),
        ("ЗМЗ-5234.10", "G3", "проверка свечей зажигания"),
        ("ЗМЗ-40905.10", "G4", "давление в топливной рампе"),
    ]
    for engine_model, expected_group, query in cases:
        res = retriever.search(engine_model, query, top_k=4)
        assert res.engine_group == expected_group
        assert res.chunks, f"Expected hits for {engine_model}"
        assert all(ch.engine_group == expected_group for ch in res.chunks)
        assert res.coverage_refusal_reason is None

    # Verify get_page_text reconstructs IndexedPage from fixture snapshot.
    page = retriever.get_page_text("G2-YAMZ536-REP", 262)
    assert page is not None
    assert page.pdf_page == 262
    assert page.has_visual_diagram is True
    assert "Рис. 45" in page.diagram_labels


def test_t_rag_07_oem_synonym_expansion_egr_and_abbreviations() -> None:
    """T-RAG-07: Bidirectional OEM synonyms resolve EGR<->СРОГ/рециркуляция, ТНВД, ГБЦ, КПП, ГУР, ГРМ, ДМРВ."""
    from rag.retriever import BM25ManualRetriever
    from rag.text_norm import expand_synonyms, stem_word

    assert stem_word("срог") in expand_synonyms("клапан EGR")
    assert stem_word("рециркуляция") in expand_synonyms("клапан ЕГР")
    assert "egr" in expand_synonyms("клапан СРОГ рециркуляция")
    assert stem_word("топливный") in expand_synonyms("проверка ТНВД")
    assert stem_word("головка") in expand_synonyms("болты ГБЦ")
    assert stem_word("коробка") in expand_synonyms("масло КПП")
    assert stem_word("гидроусилитель") in expand_synonyms("насос ГУР")
    assert stem_word("газораспределительный") in expand_synonyms("цепь ГРМ")
    assert stem_word("датчик") in expand_synonyms("проверить ДМРВ")

    retriever = BM25ManualRetriever.from_index_dir(FIXTURE_INDEX_DIR)
    res_g2 = retriever.search("ЯМЗ-536", "проверка клапана EGR", top_k=4)
    assert any(ch.pdf_page == 42 and ch.document_id == "G2-YAMZ536-OP" for ch in res_g2.chunks)

    res_g3 = retriever.search("ЗМЗ-5234.10", "неисправность EGR", top_k=4)
    assert any(ch.pdf_page == 50 and ch.document_id == "G3-ZMZ5234-REP" for ch in res_g3.chunks)

    res_g4 = retriever.search("ЗМЗ-40905.10", "проверка ДМРВ", top_k=4)
    assert any(ch.pdf_page == 77 and ch.document_id == "G4-ZMZ409-COMB" for ch in res_g4.chunks)

    # Query-intent words ("проверка") do not cause false coverage refusal when OEM synonyms match.
    res_g2_tnvd = retriever.search("ЯМЗ-536", "Проверка топливоподачи и ТНВД на двигателе ЯМЗ-536", top_k=6)
    assert res_g2_tnvd.coverage_refusal_reason is None
    assert any(ch.document_id == "G2-YAMZ536-OP" and ch.pdf_page == 112 for ch in res_g2_tnvd.chunks)

    # Out-of-corpus query starting with "Проверка" still triggers clean LOW_LEXICAL_COVERAGE refusal.
    res_ood = retriever.search("ЗМЗ-5234.10", "Проверка объема трансмиссионного масла коробки передач ЗМЗ-5234.10")
    assert res_ood.chunks == []
    assert res_ood.coverage_refusal_reason == "LOW_LEXICAL_COVERAGE"


def test_t_rag_08_fault_code_stripped_before_layer2_coverage_refusal() -> None:
    """T-RAG-08: Mock F01..F14 codes are stripped prior to Layer-2 lexical coverage scoring."""
    from rag.retriever import BM25ManualRetriever
    from rag.text_norm import strip_fault_codes

    assert strip_fault_codes("F01 F08 проверка зазора клапанов") == "проверка зазора клапанов"

    retriever = BM25ManualRetriever.from_index_dir(FIXTURE_INDEX_DIR)
    res = retriever.search("ЯМЗ-236М2", "F08 давление начала впрыскивания форсунок", fault_code="F08", top_k=4)
    assert res.coverage_refusal_reason is None
    assert any(ch.document_id == "G1-YAMZ236M2-OP" and ch.pdf_page == 37 for ch in res.chunks)

    # Code-only query falls back cleanly using fault taxonomy metadata without F-code penalty.
    res_code_only = retriever.search("ЯМЗ-536", "F01", fault_code="F01", top_k=4)
    assert res_code_only.coverage_refusal_reason is None
    assert any(ch.pdf_page == 85 for ch in res_code_only.chunks)


def test_t_rag_09_snowballstemmer_russian_inflections() -> None:
    """T-RAG-09: BSD-3 snowballstemmer normalizes Russian technical inflections consistently."""
    from rag.text_norm import stem_word

    assert stem_word("клапанов") == stem_word("клапаны") == stem_word("клапана")
    assert stem_word("форсунок") == stem_word("форсунки") == stem_word("форсунка")
    assert stem_word("давление") == stem_word("давления") == stem_word("давлению")
    assert stem_word("затяжки") == stem_word("затянуть") == stem_word("подтянуть")


def test_t_rag_10_low_ocr_numeric_confidence_guard_preserves_native_pages(tmp_path: Path) -> None:
    """T-RAG-10: ocr_min_numeric_confidence < 0.75 sets numeric_norms_eligible=False without demoting native."""
    from fixtures.synthetic_pdf import SyntheticImageSpec, SyntheticPageSpec, write_synthetic_pdf
    from rag.pdf_ingest import CallableOcrBackend, OcrPageOutput, extract_pdf_document

    # Page 1: native text page; Page 2: full-page scan with low OCR digit confidence (0.62 < 0.75).
    p_native = SyntheticPageSpec(
        text_items=((50.0, 760.0, "На холодном двигателе проверить зазор клапанов 0,25–0,30 мм на стенде.", 11.0),)
    )
    p_scan = SyntheticPageSpec(
        images=(
            SyntheticImageSpec(
                name="Scan0",
                width=500,
                height=700,
                x=20.0,
                y=40.0,
                draw_width=550.0,
                draw_height=760.0,
                gray_level=220,
            ),
        )
    )
    pdf_path = write_synthetic_pdf(tmp_path / "mixed_native_and_ocr.pdf", [p_native, p_scan])
    manual = _make_synthetic_manual("G1-YAMZ236M2-REP", "G1", ("ЯМЗ-236М2",), pdf_path.name, 2)

    def _low_num_ocr(_img: object, _page: int, _rot: int) -> OcrPageOutput:
        return OcrPageOutput(
            text="Момент затяжки болтов крепления крышек 135 Н·м.",
            confidence=0.84,
            min_numeric_confidence=0.62,
        )

    pages = extract_pdf_document(manual, pdf_path, ocr_backend=CallableOcrBackend(_low_num_ocr), dpi=260)
    assert len(pages) == 2
    assert pages[0].extraction_mode == "native"
    assert pages[0].numeric_norms_eligible is True
    assert pages[1].extraction_mode == "ocr"
    assert pages[1].ocr_min_numeric_confidence == pytest.approx(0.62)
    assert pages[1].numeric_norms_eligible is False


def test_t_rag_11_holdout_eval_set_metadata_only_hygiene_audit() -> None:
    """T-RAG-11: holdout_eval_set.json is balanced 5/5/5/5 G1-G4 and contains metadata only (zero excerpts)."""
    payload = json.loads(HOLDOUT_EVAL_PATH.read_text(encoding="utf-8"))
    cases = payload["cases"]
    assert len(cases) == 20

    by_group: dict[str, int] = {"G1": 0, "G2": 0, "G3": 0, "G4": 0}
    official_by_id = {m.document_id: m for m in OFFICIAL_MANUALS}
    forbidden_keys = {"text", "excerpt", "verbatim_quote", "paragraph", "chunk_text", "manual_text"}

    for case in cases:
        assert forbidden_keys.isdisjoint(case.keys()), f"Forbidden excerpt key in {case['eval_id']}"
        assert len(case["query"]) <= 160
        grp = case["engine_group"]
        by_group[grp] += 1
        doc = official_by_id[case["expected_document_id"]]
        assert doc.engine_group == grp
        assert 1 <= int(case["expected_pdf_page"]) <= doc.pages
        assert isinstance(case["unit_keywords"], list) and case["unit_keywords"]

    assert by_group == {"G1": 5, "G2": 5, "G3": 5, "G4": 5}


def test_t_rag_12_out_of_corpus_query_triggers_clean_refusal() -> None:
    """T-RAG-12: Out-of-corpus query (transmission fluid capacity on ЗМЗ-5234.10) triggers clean refusal."""
    from rag.retriever import BM25ManualRetriever

    retriever = BM25ManualRetriever.from_index_dir(FIXTURE_INDEX_DIR)
    res = retriever.search(
        "ЗМЗ-5234.10",
        "объем трансмиссионного масла коробки передач ЗМЗ-5234.10",
        top_k=6,
    )
    assert res.chunks == []
    assert res.conflicts == []
    assert res.coverage_refusal_reason == "LOW_LEXICAL_COVERAGE"


@pytest.mark.external_pdf
def test_t_rag_13_real_six_pdf_ingest(tmp_path: Path) -> None:
    """T-RAG-13: End-to-end ingestion check over the full official 6-PDF corpus (1,743 pages)."""
    manuals_env = os.environ.get("DM_MANUALS_DIR", "").strip()
    if not manuals_env or not Path(manuals_env).is_dir() or not shutil.which("tesseract"):
        pytest.skip("Requires mounted official 6-PDF corpus (DM_MANUALS_DIR) and tesseract binary")

    from rag.pdf_ingest import ingest_official_corpus, resolve_ocr_backend

    manifest = ingest_official_corpus(
        Path(manuals_env),
        tmp_path / "official_index",
        snapshot_id="official_verify",
        ocr_backend=resolve_ocr_backend("tesseract"),
    )
    assert manifest.total_pages == 1743
    assert manifest.total_chunks > 0


@pytest.mark.external_pdf
def test_t_rag_14_real_tesseract_ocr_and_holdout_accuracy(tmp_path: Path) -> None:
    """T-RAG-14: Real 300 DPI Tesseract OCR and holdout page accuracy check on the official corpus."""
    manuals_env = os.environ.get("DM_MANUALS_DIR", "").strip()
    if not manuals_env or not Path(manuals_env).is_dir() or not shutil.which("tesseract"):
        pytest.skip("Requires mounted official 6-PDF corpus (DM_MANUALS_DIR) and tesseract binary")

    from rag.pdf_ingest import extract_pdf_document, resolve_ocr_backend

    rep_manual = next(m for m in OFFICIAL_MANUALS if m.document_id == "G1-YAMZ236M2-REP")
    pages = extract_pdf_document(
        rep_manual,
        Path(manuals_env) / rep_manual.filename,
        ocr_backend=resolve_ocr_backend("tesseract"),
        dpi=300,
    )
    assert len(pages) == rep_manual.pages
    for page_num in (49, 50, 62, 65, 69):
        text = pages[page_num - 1].text
        assert text.strip(), f"Empty OCR output on page {page_num}"
        assert "H-M" not in text and "Mla" not in text


def test_t_rag_15_two_pdf_sibling_diversity_slot_retrieves_both_g1_manuals() -> None:
    """T-RAG-15: ЯМЗ-236М2 valve-timing query retrieves BOTH OP p.31 and REP pp.269, 276 with conflict."""
    from rag.index_store import IndexStore, compute_chunks_content_sha256
    from rag.retriever import BM25ManualRetriever

    # 1. Verify on committed synthetic fixture index.
    retriever = BM25ManualRetriever.from_index_dir(FIXTURE_INDEX_DIR)
    res = retriever.search(
        "ЯМЗ-236М2",
        "через сколько минут после остановки двигателя проверять зазоры клапанов",
        top_k=6,
    )
    doc_pages = {(ch.document_id, ch.pdf_page) for ch in res.chunks}
    assert ("G1-YAMZ236M2-OP", 31) in doc_pages
    assert ("G1-YAMZ236M2-REP", 269) in doc_pages
    assert ("G1-YAMZ236M2-REP", 276) in doc_pages
    assert any(c.conflict_kind == "condition_polarity" for c in res.conflicts)

    # 2. Explicitly exercise sibling diversity slot when primary top_k hits come exclusively from one PDF.
    store = IndexStore.load(FIXTURE_INDEX_DIR)
    op_31 = store.get_chunk("G1-YAMZ236M2-OP-P0031-C01")
    rep_269 = store.get_chunk("G1-YAMZ236M2-REP-P0269-C01")
    rep_276 = store.get_chunk("G1-YAMZ236M2-REP-P0276-C01")
    assert op_31 is not None and rep_269 is not None and rep_276 is not None

    # Create 3 high-density OP chunks so primary top_k=3 is 100% OP, forcing sibling lookup into REP.
    boosted_chunks = [
        op_31,
        op_31.model_copy(
            update={
                "chunk_id": "G1-YAMZ236M2-OP-P0031-C02",
                "text": (
                    "Регулировка клапанов ЯМЗ-236М2: зазор клапанов 0,25–0,30 мм "
                    "менее чем через 15 минут после остановки."
                ),
            }
        ),
        op_31.model_copy(
            update={
                "chunk_id": "G1-YAMZ236M2-OP-P0031-C03",
                "text": (
                    "Регулировка клапанов ЯМЗ-236М2: проверка зазоров клапанов "
                    "менее чем через 15 минут после остановки двигателя."
                ),
            }
        ),
        rep_269,
        rep_276,
    ]
    custom_manifest = store.manifest.model_copy(
        update={
            "total_chunks": len(boosted_chunks),
            "citable_chunks": len(boosted_chunks),
            "chunks_content_sha256": compute_chunks_content_sha256(boosted_chunks),
        }
    )
    custom_retriever = BM25ManualRetriever(IndexStore(custom_manifest, boosted_chunks))
    div_res = custom_retriever.search(
        "ЯМЗ-236М2",
        "регулировка клапанов менее чем через 15 минут после остановки",
        top_k=3,
    )
    assert div_res.sibling_diversity_applied is True
    assert {"G1-YAMZ236M2-OP", "G1-YAMZ236M2-REP"} == {ch.document_id for ch in div_res.chunks}
    assert any(c.conflict_kind == "condition_polarity" for c in div_res.conflicts)


def _make_tiled_images(tile_count: int = 61) -> tuple:
    from fixtures.synthetic_pdf import SyntheticImageSpec

    tile_h = 700.0 / max(1, tile_count)
    return tuple(
        SyntheticImageSpec(
            name=f"Tile{i}",
            width=240,
            height=10,
            x=40.0,
            y=70.0 + i * tile_h,
            draw_width=515.0,
            draw_height=tile_h,
            gray_level=205 + (i % 15),
        )
        for i in range(tile_count)
    )


def test_ocr_required_and_page_number_only_pages_are_ineligible_without_ocr_text(tmp_path: Path) -> None:
    """Page-number-only and low-text OCR-required pages stay citation/norm ineligible when OCR is noop or empty."""
    from contracts.models import GroundedItem, StructuredDiagnosticSections
    from fixtures.synthetic_pdf import SyntheticImageSpec, SyntheticPageSpec, write_synthetic_pdf
    from rag.index_store import IndexStore
    from rag.pdf_ingest import (
        CallableOcrBackend,
        NoopOcrBackend,
        OcrPageOutput,
        extract_pdf_document,
        ingest_manuals_to_snapshot,
    )
    from rag.retriever import BM25ManualRetriever
    from rag.verifier import GroundingVerifier

    logo = SyntheticImageSpec(
        name="Logo0",
        width=160,
        height=50,
        x=40.0,
        y=760.0,
        draw_width=120.0,
        draw_height=38.0,
        gray_level=185,
    )
    tiles_61 = _make_tiled_images(61)
    pages_spec = [
        # Page 1: Normal native page with small logo and valid numeric norm.
        SyntheticPageSpec(
            images=(logo,),
            text_items=(
                (50.0, 700.0, "На холодном двигателе ЯМЗ-236М2 проверить зазор клапанов 0,25–0,30 мм.", 11.0),
            ),
        ),
        # Page 2: 61 raster tiles with bare page number only.
        SyntheticPageSpec(
            images=tiles_61,
            text_items=((290.0, 30.0, "49", 10.0),),
        ),
        # Page 3: 61 raster tiles with very short caption and page number (<25 clean chars).
        SyntheticPageSpec(
            images=tiles_61,
            text_items=((50.0, 700.0, "Рис. 15", 11.0), (290.0, 30.0, "50", 10.0)),
        ),
        # Page 4: Mixed low-text header (25..79 clean chars) over 61 raster tiles (>=60% coverage).
        SyntheticPageSpec(
            images=tiles_61,
            text_items=(
                (50.0, 780.0, "Таблица 7. Моменты затяжки соединений", 11.0),
                (290.0, 30.0, "62", 10.0),
            ),
        ),
        # Page 5: Standalone page-number-only page with zero images.
        SyntheticPageSpec(
            text_items=((260.0, 30.0, "стр. 65", 10.0),),
        ),
        # Page 6: Pure tiled raster scan with empty native text.
        SyntheticPageSpec(
            images=tiles_61,
        ),
    ]
    pdf_dir = tmp_path / "pdfs"
    pdf_path = write_synthetic_pdf(pdf_dir / "ocr_eligibility_cases.pdf", pages_spec)
    manual = _make_synthetic_manual("G1-YAMZ236M2-REP", "G1", ("ЯМЗ-236М2",), pdf_path.name, len(pages_spec))

    # 1. NoopOcrBackend: only native Page 1 is eligible; Pages 2..6 are ineligible.
    noop_pages = extract_pdf_document(manual, pdf_path, ocr_backend=NoopOcrBackend(), dpi=260)
    assert len(noop_pages) == 6
    assert noop_pages[0].extraction_mode == "native"
    assert noop_pages[0].numeric_norms_eligible is True
    for page_obj in noop_pages[1:]:
        assert page_obj.extraction_mode == "native"
        assert page_obj.numeric_norms_eligible is False

    noop_idx = tmp_path / "idx_noop"
    noop_manifest = ingest_manuals_to_snapshot(
        [manual],
        pdf_dir,
        noop_idx,
        snapshot_id="noop_v1",
        ocr_backend=NoopOcrBackend(),
        dpi=260,
    )
    assert noop_manifest.total_pages == 6
    assert noop_manifest.total_chunks == 5
    assert noop_manifest.citable_chunks == 1

    noop_store = IndexStore.load(noop_idx, verify_integrity=True)
    by_page = {ch.pdf_page: ch for ch in noop_store.chunks}
    assert set(by_page.keys()) == {1, 2, 3, 4, 5}
    assert by_page[1].citation_eligible is True
    assert by_page[1].numeric_norms_eligible is True
    assert by_page[1].provenance_verified is True
    for pg in (2, 3, 4, 5):
        assert by_page[pg].citation_eligible is False
        assert by_page[pg].numeric_norms_eligible is False
        assert by_page[pg].provenance_verified is True

    retriever = BM25ManualRetriever(noop_store)
    hit_native = retriever.search("ЯМЗ-236М2", "тепловой зазор клапанов", top_k=4)
    assert [ch.pdf_page for ch in hit_native.chunks] == [1]
    assert retriever.search("ЯМЗ-236М2", "Таблица 7 моменты затяжки соединений", top_k=4).chunks == []
    assert retriever.search("ЯМЗ-236М2", "49", top_k=4).chunks == []

    verifier = GroundingVerifier()
    ineligible_ref = by_page[4].to_ticket_reference("Таблица 7. Моменты затяжки соединений")
    ineligible_item = GroundedItem(
        text="Проверить моменты затяжки соединений по таблице 7.",
        references=[ineligible_ref],
        item_kind="check",
        required_conditions=[],
    )
    ver_res = verifier.verify_answer(
        "ЯМЗ-236М2",
        StructuredDiagnosticSections(
            observations=[],
            engineering_hypotheses=[],
            manual_checks=[ineligible_item],
            manual_repair_actions=[],
            citations=[ineligible_ref],
            limitations=[],
            source_conflicts=[],
        ),
        [by_page[4]],
        [],
        ml=None,
    )
    assert ver_res.passed is False

    # 2. OCR backend returning empty/whitespace produces the same strict ineligibility.
    empty_seen_pages: list[int] = []

    def _empty_ocr(_img: object, pdf_page: int, _rot: int) -> OcrPageOutput:
        empty_seen_pages.append(pdf_page)
        return OcrPageOutput(text="   \n  " if pdf_page % 2 == 0 else "", confidence=None, min_numeric_confidence=None)

    empty_idx = tmp_path / "idx_empty_ocr"
    empty_manifest = ingest_manuals_to_snapshot(
        [manual],
        pdf_dir,
        empty_idx,
        snapshot_id="empty_ocr_v1",
        ocr_backend=CallableOcrBackend(_empty_ocr),
        dpi=260,
    )
    assert empty_seen_pages == [2, 3, 4, 5, 6]
    assert empty_manifest.citable_chunks == 1
    empty_store = IndexStore.load(empty_idx, verify_integrity=True)
    for ch in empty_store.chunks:
        if ch.pdf_page == 1:
            assert ch.citation_eligible is True and ch.numeric_norms_eligible is True
        else:
            assert ch.citation_eligible is False and ch.numeric_norms_eligible is False

    # 3. OCR echoing only page numbers or punctuation at high confidence stays ineligible.
    def _page_num_only_ocr(_img: object, pdf_page: int, _rot: int) -> OcrPageOutput:
        mapping = {
            2: "49",
            3: "— 50 —",
            4: "Страница 62 из 287",
            5: "...",
            6: "49",
        }
        return OcrPageOutput(text=mapping[pdf_page], confidence=0.96, min_numeric_confidence=0.95)

    echo_idx = tmp_path / "idx_echo_ocr"
    echo_manifest = ingest_manuals_to_snapshot(
        [manual],
        pdf_dir,
        echo_idx,
        snapshot_id="echo_ocr_v1",
        ocr_backend=CallableOcrBackend(_page_num_only_ocr),
        dpi=260,
    )
    assert echo_manifest.citable_chunks == 1
    echo_store = IndexStore.load(echo_idx, verify_integrity=True)
    for ch in echo_store.chunks:
        if ch.pdf_page == 1:
            assert ch.citation_eligible is True and ch.numeric_norms_eligible is True
        else:
            assert ch.citation_eligible is False and ch.numeric_norms_eligible is False
            reconstructed = echo_store.get_page(manual.document_id, ch.pdf_page)
            assert reconstructed is not None
            assert reconstructed.extraction_mode == "native"
            assert reconstructed.ocr_confidence is None
            assert reconstructed.ocr_min_numeric_confidence is None
            assert reconstructed.numeric_norms_eligible is False


def test_ocr_sufficient_confidence_and_native_pages_preserve_eligibility_and_strict_checks(
    tmp_path: Path,
) -> None:
    """Meaningful OCR text with sufficient confidence and native normal pages emit eligible chunks."""
    from fixtures.synthetic_pdf import SyntheticImageSpec, SyntheticPageSpec, write_synthetic_pdf
    from rag.index_store import IndexStore
    from rag.pdf_ingest import (
        CallableOcrBackend,
        NoopOcrBackend,
        OcrPageOutput,
        chunk_indexed_page,
        compute_file_sha256,
        extract_pdf_document,
        ingest_manuals_to_snapshot,
    )
    from rag.retriever import BM25ManualRetriever

    tiles_61 = _make_tiled_images(61)
    large_diagram = SyntheticImageSpec(
        name="Diag0",
        width=500,
        height=500,
        x=40.0,
        y=80.0,
        draw_width=515.0,
        draw_height=620.0,
        gray_level=215,
    )
    pages_spec = [
        # Page 1: Normal native page with rich text (>=80 clean chars) and large diagram (no OCR needed).
        SyntheticPageSpec(
            images=(large_diagram,),
            text_items=(
                (50.0, 790.0, "На прогретом двигателе ЯМЗ-236М2 проверить давление масла в системе смазки.", 11.0),
                (50.0, 770.0, "Номинальное давление масла составляет 4,0–7,0 кгс/см², Рис. 8.", 11.0),
            ),
        ),
        # Page 2: 61 raster tiles + bare page number "49" -> OCR yields meaningful norm with high confidence.
        SyntheticPageSpec(
            images=tiles_61,
            text_items=((290.0, 30.0, "49", 10.0),),
        ),
        # Page 3: Mixed low-text header + 61 tiles -> OCR yields table text with high confidence.
        SyntheticPageSpec(
            images=tiles_61,
            text_items=((50.0, 780.0, "Таблица 7. Моменты затяжки болтов ГБЦ", 11.0),),
        ),
        # Page 4: 61 raster tiles + bare page number "50" -> OCR yields meaningful text with low numeric confidence.
        SyntheticPageSpec(
            images=tiles_61,
            text_items=((290.0, 30.0, "50", 10.0),),
        ),
    ]
    pdf_dir = tmp_path / "pdfs"
    pdf_path = write_synthetic_pdf(pdf_dir / "ocr_positive_and_native.pdf", pages_spec)
    actual_sha = compute_file_sha256(pdf_path)
    manual = _make_synthetic_manual(
        "G1-YAMZ236M2-REP", "G1", ("ЯМЗ-236М2",), pdf_path.name, len(pages_spec)
    ).model_copy(update={"sha256": actual_sha})

    def _ocr_backend(_img: object, pdf_page: int, _rot: int) -> OcrPageOutput:
        if pdf_page == 2:
            return OcrPageOutput(
                text="Момент затяжки болтов крепления головки блока цилиндров 135 ± 15 Н·м.",
                confidence=0.93,
                min_numeric_confidence=0.89,
            )
        if pdf_page == 3:
            return OcrPageOutput(
                text="Крышки коренных подшипников затягивать моментом 240 ± 20 Н·м.",
                confidence=0.91,
                min_numeric_confidence=0.86,
            )
        if pdf_page == 4:
            return OcrPageOutput(
                text="Осмотреть прокладку и проверить зазор 0,25 мм на холодном двигателе.",
                confidence=0.84,
                min_numeric_confidence=0.62,
            )
        raise AssertionError(f"Unexpected OCR invocation on native page {pdf_page}")

    idx_dir = tmp_path / "idx_ok"
    manifest = ingest_manuals_to_snapshot(
        [manual],
        pdf_dir,
        idx_dir,
        snapshot_id="ocr_ok_v1",
        ocr_backend=CallableOcrBackend(_ocr_backend),
        dpi=260,
        validate_hashes_and_pages=True,
    )
    assert manifest.total_pages == 4
    assert manifest.total_chunks == 4
    assert manifest.citable_chunks == 4

    store = IndexStore.load(idx_dir, verify_integrity=True)
    by_page = {ch.pdf_page: ch for ch in store.chunks}

    # Page 1: native normal page preserved.
    assert by_page[1].citation_eligible is True
    assert by_page[1].numeric_norms_eligible is True
    assert "4,0–7,0 кгс/см²" in by_page[1].text

    # Page 2: 61-tile page-number-only page recovered via high-confidence OCR.
    assert by_page[2].citation_eligible is True
    assert by_page[2].numeric_norms_eligible is True
    assert "135 ± 15 Н·м" in by_page[2].text
    assert by_page[2].text.strip() != "49"

    # Page 3: mixed page combines native header and high-confidence OCR body.
    assert by_page[3].citation_eligible is True
    assert by_page[3].numeric_norms_eligible is True
    assert "Таблица 7" in by_page[3].text and "240 ± 20 Н·м" in by_page[3].text

    # Page 4: low numeric OCR confidence stays citation-eligible for prose but blocks numeric norms.
    assert by_page[4].citation_eligible is True
    assert by_page[4].numeric_norms_eligible is False

    # Retriever returns OCR-recovered page 2 and native page 1.
    retriever = BM25ManualRetriever(store)
    res_torque = retriever.search("ЯМЗ-236М2", "момент затяжки болтов головки блока цилиндров", top_k=4)
    assert any(ch.pdf_page == 2 for ch in res_torque.chunks)
    res_oil = retriever.search("ЯМЗ-236М2", "давление масла в системе смазки", top_k=4)
    assert any(ch.pdf_page == 1 for ch in res_oil.chunks)

    # Trailing standalone page-number block after a table chunk is marked non-citable without affecting the table chunk.
    extracted_native = extract_pdf_document(manual, pdf_path, ocr_backend=NoopOcrBackend(), dpi=260)[0]
    table_plus_pagenum = extracted_native.model_copy(
        update={
            "text": (
                "| Соединение | Момент |\n"
                "| --- | --- |\n"
                "| Болты ГБЦ | 135 ± 15 Н·м |\n\n"
                "49"
            ),
            "extraction_mode": "native",
            "numeric_norms_eligible": True,
        }
    )
    split_chunks = chunk_indexed_page(
        manual,
        table_plus_pagenum,
        document_sha256=actual_sha,
        document_version="G1-YAMZ236M2-REP@test",
        index_version="idx-test",
    )
    assert len(split_chunks) == 2
    assert split_chunks[0]["citation_eligible"] is True
    assert split_chunks[0]["numeric_norms_eligible"] is True
    assert split_chunks[1]["text"] == "49"
    assert split_chunks[1]["citation_eligible"] is False
    assert split_chunks[1]["numeric_norms_eligible"] is False

    # Strict SHA-256 and physical page-count validation reject mismatches.
    bad_sha_manual = manual.model_copy(update={"sha256": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ingest_manuals_to_snapshot(
            [bad_sha_manual],
            pdf_dir,
            tmp_path / "idx_bad_sha",
            ocr_backend=NoopOcrBackend(),
            validate_hashes_and_pages=True,
        )

    bad_pages_manual = manual.model_copy(update={"pages": len(pages_spec) + 1})
    with pytest.raises(ValueError, match="Page count mismatch"):
        ingest_manuals_to_snapshot(
            [bad_pages_manual],
            pdf_dir,
            tmp_path / "idx_bad_pages",
            ocr_backend=NoopOcrBackend(),
            validate_hashes_and_pages=True,
        )


def test_fault_aware_retrieval_prioritizes_unit_checks_and_preserves_unconstrained_refusal() -> None:
    """Fault-aware retrieval ranks unit checks above narrative/TOC chunks and preserves fault_code=None refusal."""
    from contracts.models import EvidenceChunk
    from rag.index_store import IndexStore, compute_chunks_content_sha256
    from rag.retriever import BM25ManualRetriever

    rec_op = next(m for m in OFFICIAL_MANUALS if m.document_id == "G1-YAMZ236M2-OP")
    rec_rep = next(m for m in OFFICIAL_MANUALS if m.document_id == "G1-YAMZ236M2-REP")

    def _mk(rec: ManualRecord, page: int, cid: str, text: str, breadcrumb: str = "Раздел") -> EvidenceChunk:
        return EvidenceChunk(
            chunk_id=cid,
            document_id=rec.document_id,
            manual=rec.manual_citation,
            engine_group=rec.engine_group,
            pdf_page=page,
            document_sha256=rec.sha256,
            document_version=f"{rec.document_id}@test",
            index_version="idx-synth-fault",
            text=text,
            breadcrumb=breadcrumb,
            score=0.0,
            provenance_verified=True,
            citation_eligible=True,
            numeric_norms_eligible=True,
        )

    chunks = [
        _mk(
            rec_op,
            2,
            "G1-YAMZ236M2-OP-P0002-C01",
            "1. Система смазки ......... 12\n2. Давление масла ......... 24\n3. Консервация ......... 58",
            breadcrumb="Содержание",
        ),
        _mk(
            rec_op,
            58,
            "G1-YAMZ236M2-OP-P0058-C01",
            (
                "При длительном хранении двигателя масло в системе смазки подвергается консервации. "
                "Давление масла при консервации, масло для системы смазки и признаки снижения давления масла "
                "описаны в разделе хранения техники без выполнения диагностических операций."
            ),
            breadcrumb="Длительное хранение",
        ),
        _mk(
            rec_op,
            24,
            "G1-YAMZ236M2-OP-P0024-C01",
            "Проверить уровень и давление масла в системе смазки двигателя манометром: норма 4,0–7,0 кгс/см².",
            breadcrumb="Система смазки",
        ),
        _mk(
            rec_rep,
            267,
            "G1-YAMZ236M2-REP-P0267-C01",
            "Проверить герметичность масляного насоса и редукционного клапана системы смазки.",
            breadcrumb="Проверка системы смазки",
        ),
        _mk(
            rec_op,
            71,
            "G1-YAMZ236M2-OP-P0071-C01",
            "Проверить крепление одного защитного кожуха рамы шасси.",
            breadcrumb="Крепление",
        ),
    ]
    manifest = IndexManifest(
        snapshot_id="synth-fault-v1",
        index_version="idx-synth-fault",
        created_at="2026-11-26T00:00:00Z",
        extractor_version="test-v1",
        ocr_backend="noop",
        documents=[rec_op, rec_rep],
        total_pages=5,
        total_chunks=len(chunks),
        citable_chunks=len(chunks),
        chunks_content_sha256=compute_chunks_content_sha256(chunks),
    )
    retriever = BM25ManualRetriever(IndexStore(manifest=manifest, chunks=chunks))

    # Positive: fault-aware search ranks unit inspection procedures ahead of storage narrative and TOC,
    # keeping sibling manual diversity across G1-OP and G1-REP.
    res_f02 = retriever.search(
        "ЯМЗ-236М2",
        "Низкое давление масла Признак снижения давления масла одного узла в системе смазки.",
        fault_code="F02",
        top_k=3,
    )
    top_ids = [ch.chunk_id for ch in res_f02.chunks]
    assert top_ids[0] in {"G1-YAMZ236M2-OP-P0024-C01", "G1-YAMZ236M2-REP-P0267-C01"}
    assert "G1-YAMZ236M2-OP-P0024-C01" in top_ids[:2]
    assert "G1-YAMZ236M2-REP-P0267-C01" in top_ids[:2]
    assert "G1-YAMZ236M2-OP-P0002-C01" not in top_ids[:2]
    assert "G1-YAMZ236M2-OP-P0071-C01" not in top_ids[:2]

    # Negative: unconstrained search (fault_code=None) refuses out-of-corpus topics cleanly.
    res_ooc = retriever.search(
        "ЯМЗ-236М2",
        "электронный блок автоматической трансмиссии телематики",
        fault_code=None,
        top_k=3,
    )
    assert res_ooc.chunks == []
    assert res_ooc.coverage_refusal_reason == "LOW_LEXICAL_COVERAGE"


def test_numeric_conflict_detection_separates_unrelated_units_and_shared_ranges_from_true_conflicts() -> None:
    """Numeric conflict detection ignores unrelated units and shared ranges while catching true contradictions."""
    from rag.text_norm import find_raw_source_conflicts

    # Negative (no false positive): unrelated physical dimensions across sibling manuals do not conflict.
    unrelated = [
        ("G2-YAMZ536-OP", "G2", "Толщина уплотнительной прокладки крышки составляет 4 мм."),
        ("G2-YAMZ536-REP", "G2", "Диаметр стержня впускного клапана составляет 14,8–15,2 мм."),
    ]
    assert find_raw_source_conflicts(unrelated) == []

    # Negative (no false positive): unrelated torque specs for distinct fasteners do not conflict.
    unrelated_torque = [
        ("G1-YAMZ236M2-OP", "G1", "Момент затяжки болтов крепления крышек коренных подшипников 120–150 Н·м."),
        ("G1-YAMZ236M2-REP", "G1", "Момент затяжки гаек выпускного коллектора 62 Н·м."),
    ]
    assert find_raw_source_conflicts(unrelated_torque) == []

    # Negative (no false positive): identical covering tolerance range (0,25–0,30 мм) does not conflict with endpoints.
    shared_range = [
        ("G1-YAMZ236M2-OP", "G1", "Зазор клапанов составляет 0,25–0,30 мм (впуск 0,25 мм)."),
        ("G1-YAMZ236M2-REP", "G1", "Зазор клапанов составляет 0,25–0,30 мм (выпуск 0,30 мм)."),
    ]
    assert find_raw_source_conflicts(shared_range) == []

    # Positive: genuine contradictory numeric norms on the same unit trigger a numeric conflict.
    true_conflict = [
        (
            "G1-YAMZ236M2-OP",
            "G1",
            "Давление масла в системе смазки на номинальной частоте составляет 4,0–7,0 кгс/см².",
        ),
        (
            "G1-YAMZ236M2-REP",
            "G1",
            "Давление масла в системе смазки на номинальной частоте составляет 2,0–3,0 кгс/см².",
        ),
    ]
    conflicts = find_raw_source_conflicts(true_conflict)
    assert len(conflicts) == 1
    assert conflicts[0].conflict_kind == "numeric"

    # Negative (no false polarity conflict): unrelated allow/forbid clauses sharing only generic verb/work stems.
    unrelated_directive = [
        ("G1-YAMZ236M2-OP", "G1", "После длительной работы двигателя допускается потемнение смазки в поддоне."),
        ("G1-YAMZ236M2-REP", "G1", "При работе двигателя на стенде не допускается резкое повышение оборотов."),
    ]
    assert find_raw_source_conflicts(unrelated_directive) == []

    # Positive: genuine allow-vs-forbid contradiction on the same technical operation triggers condition_polarity.
    true_directive = [
        ("G1-YAMZ236M2-OP", "G1", "Повторное использование уплотнительных шайб форсунки допускается после осмотра."),
        ("G1-YAMZ236M2-REP", "G1", "Повторное использование уплотнительных шайб форсунки категорически запрещается."),
    ]
    dir_conflicts = find_raw_source_conflicts(true_directive)
    assert len(dir_conflicts) == 1
    assert dir_conflicts[0].conflict_kind == "condition_polarity"


def test_retriever_conflict_detection_respects_same_manual_pages_submodels_and_ocr_gate() -> None:
    (
        'Retriever detects same-manual multi-page conflicts while enforcing submodel filters '
        'and OCR numeric eligibility.'
    )
    from contracts.models import OFFICIAL_MANUALS, EvidenceChunk
    from rag.retriever import _build_source_conflicts_from_chunks

    doc_rep = OFFICIAL_MANUALS[1]  # G1-YAMZ236M2-REP

    def _mk_chunk(
        pdf_page: int,
        chunk_id: str,
        text: str,
        *,
        numeric_norms_eligible: bool = True,
    ) -> EvidenceChunk:
        return EvidenceChunk(
            chunk_id=chunk_id,
            document_id=doc_rep.document_id,
            manual=doc_rep.manual_citation,
            engine_group=doc_rep.engine_group,
            pdf_page=pdf_page,
            document_sha256=doc_rep.sha256,
            document_version=f"{doc_rep.document_id}@{doc_rep.sha256[:12]}",
            index_version="idx-syn-conflict",
            text=text,
            breadcrumb="Сборка",
            score=10.0,
            provenance_verified=True,
            citation_eligible=True,
            numeric_norms_eligible=numeric_norms_eligible,
        )

    c41 = _mk_chunk(
        41,
        "SYN-P41",
        "Болты крышек коренных подшипников затягивать в два приема моментом 421–461 Н·м (43–47 кгс·м). "
        "Осевой зазор упорного подшипника коленчатого вала 0,101–0,345 мм.",
    )
    c248 = _mk_chunk(
        248,
        "SYN-P248",
        "Болты крышек коренных подшипников затягивать не менее, чем в три приема моментом 421–461 Н·м (42–46 кгс·м). "
        "Осевой зазор упорного подшипника коленчатого вала от 0,08 до 0,31 мм.",
    )
    conflicts = _build_source_conflicts_from_chunks([c41, c248], engine_model="ЯМЗ-236М2")
    assert len(conflicts) == 2
    assert {c.conflict_kind for c in conflicts} == {"numeric"}
    assert all(
        {(c.source_a.pdf_page, c.source_b.pdf_page)} <= {(41, 248), (248, 41)}
        for c in conflicts
    )

    # Foreign submodel clause excluded before conflict comparison.
    c248_foreign = _mk_chunk(
        248,
        "SYN-P248-FOREIGN",
        "Для двигателя ЯМЗ-238М2 осевой зазор упорного подшипника коленчатого вала от 0,08 до 0,31 мм.",
    )
    assert _build_source_conflicts_from_chunks([c41, c248_foreign], engine_model="ЯМЗ-236М2") == []

    # Low OCR numeric confidence suppresses numeric conflict emission.
    c248_low_ocr = _mk_chunk(248, "SYN-P248-LOWOCR", c248.text, numeric_norms_eligible=False)
    assert _build_source_conflicts_from_chunks([c41, c248_low_ocr], engine_model="ЯМЗ-236М2") == []


def test_pua_glyphs_garbled_vertical_table_toc_filtering_and_oov_coverage(tmp_path: Path) -> None:
    """PUA glyphs normalize, garbled sideways tables & real TOC are excluded, storage demoted, OOV refused."""
    from contracts.models import OFFICIAL_MANUALS, EvidenceChunk, IndexManifest
    from rag.index_store import IndexStore, compute_chunks_content_sha256
    from rag.retriever import BM25ManualRetriever
    from rag.table_extractor import _is_garbled_vertical_table_grid
    from rag.text_norm import is_garbled_table_text, is_toc_chunk, normalize_oem_text

    # 1. Symbol PUA glyphs normalize cleanly.
    assert normalize_oem_text("421\uf02d461 Н·м (\uf02b0,05 мм) \uf0b7 проверка") == "421-461 Н·м (+0,05 мм) • проверка"

    # 2. Garbled sideways vertical-text character-fragment tables are rejected while valid tables pass.
    garbled_grid = [
        ["5", "2", "п", "о", "в", "е", "р", "х", "н", "о"],
        ["1", "0", "д", "и", "а", "м", "е", "т", "р", "ы"],
        ["2", "5", "к", "о", "р", "п", "у", "с", "а", "х"],
    ]
    valid_grid = [
        ["Наименование соединения", "Момент затяжки, Н·м (кгс·м)"],
        ["Болты крепления крышек коренных подшипников вертикальные", "430-470 (43-47)"],
        ["Болты крепления крышек коренных подшипников горизонтальные", "100-120 (10-12)"],
    ]
    assert _is_garbled_vertical_table_grid(garbled_grid) is True
    assert _is_garbled_vertical_table_grid(valid_grid) is False

    doc_op = OFFICIAL_MANUALS[0]
    doc_rep = OFFICIAL_MANUALS[1]

    def _ch(doc, page: int, cid: str, text: str, breadcrumb: str) -> EvidenceChunk:
        return EvidenceChunk(
            chunk_id=cid,
            document_id=doc.document_id,
            manual=doc.manual_citation,
            engine_group=doc.engine_group,
            pdf_page=page,
            document_sha256=doc.sha256,
            document_version=f"{doc.document_id}@{doc.sha256[:12]}",
            index_version="idx-syn-quality",
            text=text,
            breadcrumb=breadcrumb,
            score=0.0,
            provenance_verified=True,
            citation_eligible=True,
            numeric_norms_eligible=True,
        )

    garbled_pipe = (
        "| д | а | в | л | е | н | и | е |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| м | а | с | л | а | 4 | 0 | 0 |\n"
        "| к | п | а | н | о | р | м | а |"
    )
    chunks = [
        _ch(
            doc_op,
            170,
            "SYN-TOC-P170",
            "СОДЕРЖАНИЕ\n1 Общие сведения давления масла ........ 7\n2 Смазка ........ 19\n3 Хранение ........ 85",
            "Содержание",
        ),
        _ch(
            doc_rep,
            52,
            "SYN-GARB-P52",
            garbled_pipe,
            "Дефекты блока",
        ),
        _ch(
            doc_op,
            85,
            "SYN-STORAGE-P85",
            "При консервации и длительном хранении двигателя заполнить систему смазки маслом и провернуть вал.",
            "Консервация и хранение",
        ),
        _ch(
            doc_op,
            7,
            "SYN-OIL-P7",
            "Давление масла в системе смазки двигателя на номинальных оборотах составляет 400–700 кПа.",
            "Технические характеристики",
        ),
        _ch(
            doc_op,
            168,
            "SYN-PRECIOUS-P168",
            "Сведения о содержании драгоценных металлов в датчиках давления масла двигателя.",
            "Сведения о содержании драгоценных металлов",
        ),
    ]
    assert is_toc_chunk(chunks[0].text, chunks[0].breadcrumb) is True
    assert is_garbled_table_text(chunks[1].text) is True
    assert is_toc_chunk(chunks[3].text, chunks[3].breadcrumb) is False
    assert is_toc_chunk(chunks[4].text, chunks[4].breadcrumb) is False

    manifest = IndexManifest(
        index_version="idx-syn-quality",
        snapshot_id="syn_quality_v1",
        extractor_version="test-v1",
        ocr_backend="none",
        created_at="2026-11-28T00:00:00Z",
        documents=[doc_op, doc_rep],
        total_pages=230,
        total_chunks=len(chunks),
        citable_chunks=len(chunks),
        chunks_content_sha256=compute_chunks_content_sha256(chunks),
    )
    store = IndexStore(manifest=manifest, chunks=chunks)
    retriever = BM25ManualRetriever(store)

    # 3. TOC and garbled table chunks are excluded; operational oil-pressure page outranks storage/conservation.
    res = retriever.search("ЯМЗ-236М2", "Давление масла в системе смазки двигателя", top_k=5)
    returned_ids = [c.chunk_id for c in res.chunks]
    assert "SYN-TOC-P170" not in returned_ids
    assert "SYN-GARB-P52" not in returned_ids
    assert returned_ids[0] == "SYN-OIL-P7"

    # 4. Out-of-corpus query with 0-DF domain concept triggers LOW_LEXICAL_COVERAGE refusal.
    refusal = retriever.search("ЯМЗ-236М2", "Объем трансмиссионного масла коробки передач", top_k=5)
    assert refusal.chunks == []
    assert refusal.coverage_refusal_reason == "LOW_LEXICAL_COVERAGE"
