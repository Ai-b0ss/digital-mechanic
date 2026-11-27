"""Minimal regression tests for _merge_conflicts dedup and same-manual disclosure text."""

from __future__ import annotations

from agent.orchestrator import _build_conflict_disclosure_text, _merge_conflicts
from contracts.models import SourceConflict, TicketReference


def _ref(doc_id: str, manual: str, page: int) -> TicketReference:
    return TicketReference(
        document_id=doc_id,
        manual=manual,
        pdf_page=page,
        verbatim_quote="Контрольный фрагмент для теста дедупликации конфликтов.",
        chunk_id=f"{doc_id}-p{page}-c1",
        document_sha256="a" * 64,
        document_version="v1",
        index_version="fixture-v1-20261127",
    )


def test_merge_conflicts_preserves_distinct_numeric_conflicts_on_same_page_pair() -> None:
    """Two different numeric conflicts on the same (doc, page) pair must not be collapsed."""
    c_intake = SourceConflict(
        conflict_kind="numeric",
        topic="Тепловой зазор впускных клапанов",
        source_a=_ref("G1-YAMZ236M2-OP", "236-3902150-Б РЭ", 31),
        claim_a="0,25 мм",
        source_b=_ref("G1-YAMZ236M2-REP", "236.01.01 РК", 269),
        claim_b="0,30 мм",
        conservative_guidance="Уточнить допуск по актуальной ревизии.",
    )
    c_exhaust = SourceConflict(
        conflict_kind="numeric",
        topic="Тепловой зазор выпускных клапанов",
        source_a=_ref("G1-YAMZ236M2-OP", "236-3902150-Б РЭ", 31),
        claim_a="0,30 мм",
        source_b=_ref("G1-YAMZ236M2-REP", "236.01.01 РК", 269),
        claim_b="0,35 мм",
        conservative_guidance="Уточнить допуск по актуальной ревизии.",
    )
    # Reversed canonical pair + case/whitespace/ё variant of c_intake -> must deduplicate
    c_intake_dup = SourceConflict(
        conflict_kind="numeric",
        topic="  тепловой  зазор впускных клапанов ",
        source_a=_ref("G1-YAMZ236M2-REP", "236.01.01 РК", 269),
        claim_a="0,30 мм",
        source_b=_ref("G1-YAMZ236M2-OP", "236-3902150-Б РЭ", 31),
        claim_b="0,25 мм",
        conservative_guidance="Уточнить допуск по актуальной ревизии.",
    )

    merged = _merge_conflicts([c_intake], [c_exhaust, c_intake_dup])
    assert len(merged) == 2
    assert {c.topic for c in merged} == {
        "Тепловой зазор впускных клапанов",
        "Тепловой зазор выпускных клапанов",
    }


def test_build_conflict_disclosure_text_distinguishes_same_manual_vs_dual_manual() -> None:
    """Same-document conflict must not claim a conflict between two different manuals."""
    same_doc_conflict = SourceConflict(
        conflict_kind="numeric",
        topic="Момент затяжки болтов ГБЦ",
        source_a=_ref("G4-ZMZ409-COMB", "ЗМЗ-40904.10 и ЗМЗ-40905.10 РЭ/РК", 40),
        claim_a="135 Н·м",
        source_b=_ref("G4-ZMZ409-COMB", "ЗМЗ-40904.10 и ЗМЗ-40905.10 РЭ/РК", 195),
        claim_b="145 Н·м",
        conservative_guidance="Сверить спецификацию по номеру двигателя.",
    )
    dual_doc_conflict = SourceConflict(
        conflict_kind="condition_polarity",
        topic="Время выдержки перед проверкой зазоров клапанов",
        source_a=_ref("G1-YAMZ236M2-OP", "236-3902150-Б РЭ", 31),
        claim_a="менее чем через 15 минут",
        source_b=_ref("G1-YAMZ236M2-REP", "236.01.01 РК", 269),
        claim_b="не ранее, чем через 15 мин",
        conservative_guidance="Ориентироваться на проверку на холодном двигателе.",
    )

    same_txt = _build_conflict_disclosure_text([same_doc_conflict])
    assert "Расхождение внутри руководства" in same_txt
    assert "между руководствами" not in same_txt

    dual_txt = _build_conflict_disclosure_text([dual_doc_conflict])
    assert "Расхождение между руководствами одного двигателя" in dual_txt
