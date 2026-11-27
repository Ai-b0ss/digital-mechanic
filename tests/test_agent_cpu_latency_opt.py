"""Targeted tests for Qwen3.5-4B CPU latency optimizations (A/B candidate PR).

Verifies:
  1. `_pack_evidence_for_prompt` enforces `max_prompt_tokens` for the LLM prompt WITHOUT
     mutating or shrinking source `applicable_chunks` or dual-doc conflict pairs for verifier.
  2. `DIAGNOSTIC_EXPLANATION_PROMPT` explicitly enforces imperative action verbs & conditions.
  3. Verifier failure (`NON_ACTIONABLE_ITEM`, `MISSING_REQUIRED_CONDITION`) triggers surgical
     repair hints when turn budget is sufficient, and cleanly skips `retry_correction` with
     explicit `retry_skipped_low_budget` telemetry in `fallback_execution` when budget is tight.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from agent.orchestrator import DiagnosticOrchestrator
from agent.prompts import DIAGNOSTIC_EXPLANATION_PROMPT, format_evidence_blocks
from backend.api import CatalogStoreHistoryReader
from backend.fleet_catalog import FleetCatalog
from backend.state_store import SQLiteStateStore
from config.settings import Settings
from contracts.models import (
    EvidenceChunk,
    LLMResponse,
    MLDiagnosis,
    RetrievalResult,
    SessionState,
)
from rag.index_store import IndexStore
from rag.manual_registry import ManualRegistry
from rag.retriever import BM25ManualRetriever
from rag.verifier import GroundingVerifier

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_INDEX = REPO_ROOT / "fixtures" / "index"
FIXTURE_VEHICLES = REPO_ROOT / "fixtures" / "vehicles_fixture.json"
FIXTURE_FAULTS = REPO_ROOT / "fixtures" / "fault_types.json"


class _StubML:
    def __init__(self, diag: MLDiagnosis) -> None:
        self._diag = diag

    def diagnose(self, vehicle_id: str, session_id: str, *, cancel_event: Any = None) -> MLDiagnosis:
        return self._diag

    def health_check(self) -> bool:
        return True


class _StubTOiR:
    def __init__(self) -> None:
        self.calls = 0

    def create_ticket(self, payload: dict[str, Any], *, cancel_event: Any = None) -> Any:
        self.calls += 1
        raise AssertionError("TOiR must never be called during diagnose")

    def health_check(self) -> bool:
        return True


class _CaptureLLM:
    def __init__(self, responses: list[tuple[str, float]]) -> None:
        self._responses = list(responses)
        self.messages_seen: list[list[dict[str, Any]]] = []

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_s: float,
        *,
        correlation_id: str,
    ) -> LLMResponse:
        idx = min(len(self.messages_seen), len(self._responses) - 1)
        content, latency_ms = self._responses[idx]
        self.messages_seen.append(list(messages))
        return LLMResponse(
            content=content,
            tool_calls=[],
            provider="openai_compat",
            model="qwen3.5-4b-test",
            prompt_tokens=1800,
            completion_tokens=300,
            usage_source="provider_observed",
            latency_ms=latency_ms,
            finish_reason="stop",
            correlation_id=correlation_id,
        )

    def provider_metadata(self) -> dict[str, Any]:
        return {"provider": "openai_compat", "model": "qwen3.5-4b-test"}


def _build_orchestrator(
    tmp_path: Path,
    *,
    ml: MLDiagnosis,
    llm: _CaptureLLM,
    turn_timeout_s: float = 120.0,
    retriever_override: Any = None,
) -> tuple[DiagnosticOrchestrator, SQLiteStateStore, str]:
    settings = Settings(
        _env_file=None,
        dm_sqlite_path=str(tmp_path / "opt_test.sqlite3"),
        dm_index_dir=str(FIXTURE_INDEX),
        dm_vehicles_path=str(FIXTURE_VEHICLES),
        dm_fault_types_path=str(FIXTURE_FAULTS),
        dm_turn_timeout_seconds=turn_timeout_s,
    )
    store = SQLiteStateStore(tmp_path / "opt_test.sqlite3")
    registry = ManualRegistry()
    index_store = IndexStore.load(FIXTURE_INDEX, verify_integrity=True)
    retriever = retriever_override or BM25ManualRetriever(index_store)
    verifier = GroundingVerifier()
    history_reader = CatalogStoreHistoryReader(FleetCatalog(FIXTURE_VEHICLES, FIXTURE_FAULTS), store)
    orch = DiagnosticOrchestrator(
        settings=settings,
        ml_client=_StubML(ml),
        state_store=store,
        capability_port=registry,
        retriever=retriever,
        verifier=verifier,
        llm_provider=llm,
        history_reader=history_reader,
    )
    sess, _ = store.create_chat_session()
    store.transition_state(
        sess.chat_id,
        SessionState.SELECTED,
        expected_context_version=sess.context_version,
        increment_context=True,
        vehicle_id=ml.vehicle_id,
        session_id=ml.session_id,
        engine_model="ЯМЗ-236М2",
    )
    return orch, store, sess.chat_id


def test_prompt_enforces_actionable_verbs_and_conciseness() -> None:
    sys_prompt = DIAGNOSTIC_EXPLANATION_PROMPT.system_prompt
    assert "Проверить" in sys_prompt and "Измерить" in sys_prompt
    assert "Обязательно включай условие выполнения" in sys_prompt
    assert "1–4" in sys_prompt


def test_pack_evidence_caps_llm_prompt_without_shrinking_source_chunks(tmp_path: Path) -> None:
    ml = MLDiagnosis(
        vehicle_id="SYN-001",
        session_id="SYN-S-0001",
        status="anomaly",
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        anomaly_score=0.78,
        confidence=0.86,
        signal_quality="good",
        description="Признак снижения давления масла в системе смазки.",
        model_version="test-v1",
    )
    llm = _CaptureLLM([("{}", 100.0)])
    orch, store, _ = _build_orchestrator(tmp_path, ml=ml, llm=llm)
    try:
        # 6 large synthetic chunks (~4000+ chars each -> >6000 tokens uncapped)
        big_chunks = [
            EvidenceChunk(
                chunk_id=f"G1-BIG-{i}",
                document_id="G1-YAMZ236M2-OP" if i % 2 == 0 else "G1-YAMZ236M2-REP",
                manual="236-3902150-Б РЭ" if i % 2 == 0 else "236.01.01 РК",
                document_sha256="a" * 64,
                document_version="v1",
                engine_group="G1",
                pdf_page=10 + i,
                breadcrumb="Система смазки",
                text=(
                    f"На прогретом двигателе ЯМЗ-236М2 проверить давление масла (фрагмент {i}). "
                    + ("Подробное описание конструкции масляного насоса и редукционного клапана. " * 45)
                ),
                score=0.9 - i * 0.05,
                numeric_norms_eligible=True,
                index_version="fixture-v1-20261127",
            )
            for i in range(6)
        ]
        orig_lengths = [len(c.text) for c in big_chunks]
        san_map = {c.chunk_id: c.text for c in big_chunks}

        def _render(ev: str) -> list[dict[str, Any]]:
            return [
                {"role": "system", "content": DIAGNOSTIC_EXPLANATION_PROMPT.system_prompt},
                {"role": "user", "content": ev},
            ]

        uncapped = orch._pack_evidence_for_prompt(
            chunks=big_chunks,
            sanitized_map=san_map,
            query_hint="давление масла",
            render_messages=_render,
            max_prompt_tokens=None,
        )
        capped = orch._pack_evidence_for_prompt(
            chunks=big_chunks,
            sanitized_map=san_map,
            query_hint="давление масла",
            render_messages=_render,
            max_prompt_tokens=2200,
        )

        uncapped_chars = sum(len(m["content"]) for m in uncapped)
        capped_chars = sum(len(m["content"]) for m in capped)
        assert capped_chars < uncapped_chars * 0.70, (
            f"Expected capped prompt ({capped_chars}) to be significantly smaller than uncapped ({uncapped_chars})"
        )
        # Every chunk ID (both OP and REP conflict docs) must still be represented in the prompt
        capped_text = capped[1]["content"]
        for c in big_chunks:
            assert c.chunk_id in capped_text
        # Original source chunks passed to verifier must remain completely untouched
        assert [len(c.text) for c in big_chunks] == orig_lengths
        assert format_evidence_blocks(big_chunks)
    finally:
        store.close_all()


def test_budget_aware_retry_skips_second_call_when_turn_budget_is_tight(tmp_path: Path) -> None:
    ml = MLDiagnosis(
        vehicle_id="SYN-001",
        session_id="SYN-S-0001",
        status="anomaly",
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        anomaly_score=0.78,
        confidence=0.86,
        signal_quality="good",
        description="Признак снижения давления масла в системе смазки.",
        model_version="test-v1",
    )
    index_store = IndexStore.load(FIXTURE_INDEX, verify_integrity=True)
    g1_p7 = next(
        c for c in index_store.chunks if c.document_id == "G1-YAMZ236M2-OP" and c.pdf_page == 7
    )
    non_actionable_json = json.dumps(
        {
            "summary": "Снижение давления масла ЯМЗ-236М2.",
            "manual_checks": [
                {
                    "text": "Давление масла в системе смазки составляет 4,0–7 кгс/см².",
                    "chunk_ids": [g1_p7.chunk_id],
                }
            ],
            "manual_repair_actions": [],
            "engineering_hypotheses": [],
            "limitations": [],
            "cited_chunk_ids": [g1_p7.chunk_id],
        },
        ensure_ascii=False,
    )

    # Simulate a slow first LLM call (latency_ms=110000) with only ~12s remaining in a 12s turn budget
    llm = _CaptureLLM([(non_actionable_json, 110000.0)])
    orch, store, chat_id = _build_orchestrator(tmp_path, ml=ml, llm=llm, turn_timeout_s=12.0)
    try:
        outcome = orch.run_diagnosis(
            chat_id,
            vehicle_id=ml.vehicle_id,
            session_id=ml.session_id,
            engine_model="ЯМЗ-236М2",
            correlation_id="corr-budget-skip",
        )
        assert outcome.final_state == SessionState.DIAGNOSED_ANOMALY
        assert outcome.trace.fallback_used is True
        # Second doomed LLM call was skipped!
        assert len(llm.messages_seen) == 1

        attempts = store.list_attempts()
        fb_attempts = [a for a in attempts if a.step_kind == "fallback_execution"]
        assert fb_attempts and fb_attempts[-1].error_code is not None
        assert "retry_skipped_low_budget" in fb_attempts[-1].error_code
        assert not any(a.step_kind == "retry_correction" for a in attempts)
    finally:
        store.close_all()


def test_surgical_repair_prompt_includes_actionable_verb_and_condition_hints(tmp_path: Path) -> None:
    ml = MLDiagnosis(
        vehicle_id="SYN-001",
        session_id="SYN-S-0001",
        status="anomaly",
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        anomaly_score=0.78,
        confidence=0.86,
        signal_quality="good",
        description="Признак снижения давления масла в системе смазки.",
        model_version="test-v1",
    )
    index_store = IndexStore.load(FIXTURE_INDEX, verify_integrity=True)
    g1_p7 = next(
        c for c in index_store.chunks if c.document_id == "G1-YAMZ236M2-OP" and c.pdf_page == 7
    )
    non_actionable = json.dumps(
        {
            "summary": "Снижение давления масла ЯМЗ-236М2.",
            "manual_checks": [
                {
                    "text": "Давление масла составляет 4,0–7 кгс/см².",
                    "chunk_ids": [g1_p7.chunk_id],
                }
            ],
            "manual_repair_actions": [],
            "engineering_hypotheses": [],
            "limitations": [],
            "cited_chunk_ids": [g1_p7.chunk_id],
        },
        ensure_ascii=False,
    )
    fixed_actionable = json.dumps(
        {
            "summary": "Подозрение на снижение давления масла (F02) ЯМЗ-236М2.",
            "manual_checks": [
                {
                    "text": (
                        "На прогретом двигателе ЯМЗ-236М2 проверить давление масла в системе смазки: "
                        "на номинальной частоте вращения давление составляет 4,0–7 кгс/см², "
                        "на минимальной частоте холостого хода не менее 1,0 кгс/см²."
                    ),
                    "chunk_ids": [g1_p7.chunk_id],
                }
            ],
            "manual_repair_actions": [],
            "engineering_hypotheses": [],
            "limitations": [],
            "cited_chunk_ids": [g1_p7.chunk_id],
        },
        ensure_ascii=False,
    )

    llm = _CaptureLLM([(non_actionable, 5000.0), (fixed_actionable, 4000.0)])
    orch, store, chat_id = _build_orchestrator(tmp_path, ml=ml, llm=llm, turn_timeout_s=120.0)
    try:
        outcome = orch.run_diagnosis(
            chat_id,
            vehicle_id=ml.vehicle_id,
            session_id=ml.session_id,
            engine_model="ЯМЗ-236М2",
            correlation_id="corr-surgical-repair",
        )
        assert outcome.final_state == SessionState.DIAGNOSED_ANOMALY
        assert outcome.trace.fallback_used is False
        assert len(llm.messages_seen) == 2
        repair_msg = llm.messages_seen[1][-1]["content"]
        assert "глагола действия" in repair_msg
        assert "условие выполнения" in repair_msg
    finally:
        store.close_all()
        _ = (time.monotonic(), RetrievalResult)


def test_pack_evidence_caps_evidence_even_with_large_tool_schemas(tmp_path: Path) -> None:
    """Verify max_prompt_tokens still trims evidence when base + tool_schemas already exceed target."""
    from agent.prompts import TOOL_LOOP_DECISION_PROMPT
    from agent.tools import ToolName, build_openai_tool_schemas

    ml = MLDiagnosis(
        vehicle_id="SYN-001",
        session_id="SYN-S-0001",
        status="anomaly",
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        anomaly_score=0.78,
        confidence=0.86,
        signal_quality="good",
        description="Признак снижения давления масла.",
        model_version="test-v1",
    )
    llm = _CaptureLLM([("{}", 100.0)])
    orch, store, _ = _build_orchestrator(tmp_path, ml=ml, llm=llm)
    try:
        schemas = build_openai_tool_schemas(authorized_tools=tuple(ToolName))
        big_chunks = [
            EvidenceChunk(
                chunk_id=f"G1-TS-{i}",
                document_id="G1-YAMZ236M2-OP",
                manual="236-3902150-Б РЭ",
                document_sha256="a" * 64,
                document_version="v1",
                engine_group="G1",
                pdf_page=10 + i,
                breadcrumb="Система смазки",
                text=(
                    f"На прогретом двигателе ЯМЗ-236М2 проверить давление масла ({i}). "
                    + ("Описание конструктивных узлов системы смазки двигателя. " * 40)
                ),
                score=0.9 - i * 0.05,
                numeric_norms_eligible=True,
                index_version="fixture-v1-20261127",
            )
            for i in range(6)
        ]
        san_map = {c.chunk_id: c.text for c in big_chunks}

        def _render_tools(ev: str) -> list[dict[str, Any]]:
            return [
                {"role": "system", "content": TOOL_LOOP_DECISION_PROMPT.system_prompt},
                {
                    "role": "user",
                    "content": TOOL_LOOP_DECISION_PROMPT.render_user(
                        chat_id="c1",
                        session_state="DIAGNOSED_ANOMALY",
                        context_version=2,
                        vehicle_id="SYN-001",
                        engine_model="ЯМЗ-236М2",
                        engine_group="G1",
                        session_id="SYN-S-0001",
                        round_index=1,
                        max_rounds=4,
                        tool_catalog="all",
                        history_block="нет",
                        user_message="Какое давление масла?",
                        observations_block=ev or "нет",
                        available_chunk_ids=", ".join(c.chunk_id for c in big_chunks),
                    ),
                },
            ]

        uncapped = orch._pack_evidence_for_prompt(
            chunks=big_chunks,
            sanitized_map=san_map,
            query_hint="давление масла",
            render_messages=_render_tools,
            tools=schemas,
            max_prompt_tokens=None,
        )
        capped = orch._pack_evidence_for_prompt(
            chunks=big_chunks,
            sanitized_map=san_map,
            query_hint="давление масла",
            render_messages=_render_tools,
            tools=schemas,
            max_prompt_tokens=2000,
        )
        uncapped_chars = sum(len(m["content"]) for m in uncapped)
        capped_chars = sum(len(m["content"]) for m in capped)
        assert capped_chars < uncapped_chars * 0.55, (
            f"Expected evidence compression even when base+tool_schemas > cap "
            f"(capped={capped_chars}, uncapped={uncapped_chars})"
        )
        for c in big_chunks:
            assert c.chunk_id in capped[1]["content"]
    finally:
        store.close_all()


def test_pack_evidence_preserves_both_conflict_sides_in_rendered_text(tmp_path: Path) -> None:
    """Verify BOTH sides' conflicting claims (not only chunk IDs) remain in rendered prompt text."""
    ml = MLDiagnosis(
        vehicle_id="SYN-001",
        session_id="SYN-S-0001",
        status="anomaly",
        anomaly_type="F01",
        anomaly_title="Клапанный механизм",
        anomaly_score=0.78,
        confidence=0.86,
        signal_quality="good",
        description="Стук клапанов ГРМ.",
        model_version="test-v1",
    )
    llm = _CaptureLLM([("{}", 100.0)])
    orch, store, _ = _build_orchestrator(tmp_path, ml=ml, llm=llm)
    try:
        filler = "Общие сведения по техническому обслуживанию узлов двигателя ЯМЗ-236М2. " * 30
        chunks = [
            EvidenceChunk(
                chunk_id="G1-CONFLICT-OP",
                document_id="G1-YAMZ236M2-OP",
                manual="236-3902150-Б РЭ",
                document_sha256="a" * 64,
                document_version="v1",
                engine_group="G1",
                pdf_page=31,
                breadcrumb="Клапанный механизм",
                text=(
                    f"{filler} Проверку и регулировку тепловых зазоров клапанов ЯМЗ-236М2 "
                    "проводить менее чем через 15 минут после остановки двигателя."
                ),
                score=0.95,
                numeric_norms_eligible=True,
                index_version="fixture-v1-20261127",
            ),
            EvidenceChunk(
                chunk_id="G1-CONFLICT-REP",
                document_id="G1-YAMZ236M2-REP",
                manual="236.01.01 РК",
                document_sha256="b" * 64,
                document_version="v1",
                engine_group="G1",
                pdf_page=269,
                breadcrumb="Клапанный механизм",
                text=(
                    f"{filler} Проверку тепловых зазоров клапанов ЯМЗ-236М2 проводить "
                    "на холодном двигателе не ранее, чем через 15 мин после остановки двигателя."
                ),
                score=0.94,
                numeric_norms_eligible=True,
                index_version="fixture-v1-20261127",
            ),
            *[
                EvidenceChunk(
                    chunk_id=f"G1-EXTRA-{i}",
                    document_id="G1-YAMZ236M2-OP",
                    manual="236-3902150-Б РЭ",
                    document_sha256="a" * 64,
                    document_version="v1",
                    engine_group="G1",
                    pdf_page=50 + i,
                    breadcrumb="Прочее",
                    text=filler * 2,
                    score=0.5,
                    numeric_norms_eligible=True,
                    index_version="fixture-v1-20261127",
                )
                for i in range(4)
            ],
        ]
        san_map = {c.chunk_id: c.text for c in chunks}

        def _render(ev: str) -> list[dict[str, Any]]:
            return [
                {"role": "system", "content": DIAGNOSTIC_EXPLANATION_PROMPT.system_prompt},
                {"role": "user", "content": ev},
            ]

        from contracts.models import SourceConflict, TicketReference

        conflict = SourceConflict(
            conflict_kind="condition_polarity",
            topic="Время выдержки перед проверкой зазоров клапанов",
            source_a=TicketReference(
                document_id="G1-YAMZ236M2-OP",
                manual="236-3902150-Б РЭ",
                pdf_page=31,
                verbatim_quote="проводить менее чем через 15 минут после остановки двигателя.",
                chunk_id="G1-CONFLICT-OP",
                document_sha256="a" * 64,
                document_version="v1",
                index_version="fixture-v1-20261127",
            ),
            claim_a="менее чем через 15 минут",
            source_b=TicketReference(
                document_id="G1-YAMZ236M2-REP",
                manual="236.01.01 РК",
                pdf_page=269,
                verbatim_quote="на холодном двигателе не ранее, чем через 15 мин после остановки двигателя.",
                chunk_id="G1-CONFLICT-REP",
                document_sha256="b" * 64,
                document_version="v1",
                index_version="fixture-v1-20261127",
            ),
            claim_b="не ранее, чем через 15 мин",
            conservative_guidance="Ориентироваться на проверку на холодном двигателе.",
        )

        packed = orch._pack_evidence_for_prompt(
            chunks=chunks,
            sanitized_map=san_map,
            query_hint="тепловые зазоры клапанов через 15 минут после остановки",
            render_messages=_render,
            max_prompt_tokens=2200,
            conflicts=[conflict],
        )
        rendered_text = packed[1]["content"]
        assert "менее чем через 15 минут" in rendered_text
        assert "не ранее, чем через 15 мин" in rendered_text
    finally:
        store.close_all()
