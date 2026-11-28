"""Comprehensive F5 / F4 / C2 agent dialogue behavior tests.

Covers:
  1. Model-driven tool selection & multistep execution (paraphrases, multi-tool rounds,
     bounded duplicate blocking, zero hardcoded chain masquerading as agent).
  2. Long-context dialogue history, structured B1/B2/B3 observation formatting, fresh-turn
     evidence prioritization, and conflict-preserving compression under tight windows.
  3. Scoped contextual fallback (natural paraphrases + strict negative controls + <think> stripping).
  4. Useful refusals with concrete next actions and structured ManualEvidenceGap.
  5. Strict separation of engineering hypotheses vs manual documentation.
  6. Conflicting source handling (dual-manual, same-manual multi-page, no stale hijack).
  7. C2 driving safety: no ungrounded drive permission AND no ungrounded drive prohibition,
     plus polarity-inversion detection when verified prohibition exists.
  8. Failures, timeouts, cancellation, and real official 6-manual index integration (when present).
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agent.llm_provider import (
    LLMSchemaError,
    LLMTimeoutError,
    LLMUnavailableError,
    strip_closed_think_blocks,
)
from agent.orchestrator import (
    MAX_TOOL_CALLS_PER_ROUND,
    MAX_TOOL_CALLS_PER_TURN,
    DiagnosticOrchestrator,
    _build_conflict_disclosure_text,
    _screen_free_text_safety,
    _screen_hypothesis_separation,
)
from agent.policy import has_unnegated_drive_permission
from agent.tools import (
    GetVehicleHistoryArgs,
    ResolveExactSpecArgs,
    SearchManualEvidenceArgs,
    ToolName,
)
from config.settings import Settings
from contracts.models import (
    ChatMessage,
    IndexedPage,
    LLMResponse,
    LLMToolCall,
    SessionState,
    SourceConflict,
)
from rag.index_store import IndexStore
from rag.manual_registry import ManualRegistry
from rag.retriever import BM25ManualRetriever
from rag.verifier import GroundingVerifier
from tests.test_agent_core import (
    FakeCapabilityPort,
    FakeHistoryReader,
    FakeStateStore,
    ScriptedLLMProvider,
    _build_orchestrator,
    _llm_resp,
    _make_chunk,
    _make_ml,
)

# ---------------------------------------------------------------------------
# 1. Model-Driven Tool Selection, Multistep Execution & No Hardcoded Chains
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ml_paraphrase",
    [
        "Что стучит в моторе?",
        "Расшифруй текущую запись по этой машине.",
        "Глянь диагностику двигателя, есть ли отклонения?",
    ],
)
def test_f5_free_language_ml_paraphrase_multistep_to_draft(ml_paraphrase: str) -> None:
    """Free-language ML request -> get_ml_diagnosis -> search_manual_evidence -> prepare_ticket_draft."""
    oil_chunk = _make_chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=7,
        chunk_id="G1-YAMZ236M2-OP-P0007-OIL",
        text=(
            "На прогретом двигателе ЯМЗ-236М2 проверить давление масла в системе смазки: "
            "на номинальной частоте вращения 400–700 кПа (4–7 кгс/см²), на холостом ходу не менее 100 кПа."
        ),
    )
    ml_f02 = _make_ml(
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        description="Снижение давления масла в магистрали.",
    )
    llm = ScriptedLLMProvider(
        [
            _llm_resp("", tool_calls=[LLMToolCall(call_id="c1", name="get_ml_diagnosis", arguments={})]),
            _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(
                        call_id="c2",
                        name="search_manual_evidence",
                        arguments={"query": "давление масла система смазки", "fault_code": "F02"},
                    )
                ],
            ),
            _llm_resp(
                "",
                tool_calls=[LLMToolCall(call_id="c3", name="prepare_ticket_draft", arguments={})],
            ),
        ]
    )
    orch, st, ml_cli, ret, _, _ = _build_orchestrator(ml=ml_f02, chunks=[oil_chunk], llm=llm)
    st.seed_session("chat-1", state=SessionState.SELECTED)

    out = orch.handle_message(
        "chat-1",
        f"{ml_paraphrase} Найди проверки и подготовь черновик заявки.",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
    )
    assert out.status == "completed"
    assert out.final_state == SessionState.DRAFT_READY
    assert out.prepared_draft is not None
    assert out.trace.tools_completed == [
        "get_ml_diagnosis",
        "search_manual_evidence",
        "prepare_ticket_draft",
    ]
    assert len(ml_cli.calls) == 1
    assert len(ret.search_calls) == 1
    assert out.trace.llm_calls == 3


def test_f5_multi_tool_single_round_batch_and_state_refresh() -> None:
    """When the model emits multiple tool calls in one round, both execute with refreshed pinned state."""
    oil_chunk = _make_chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=7,
        chunk_id="G1-YAMZ236M2-OP-P0007-OIL",
        text="Проверить давление масла на прогретом двигателе: 400–700 кПа.",
    )
    ml_f02 = _make_ml(anomaly_type="F02", anomaly_title="Низкое давление масла")
    llm = ScriptedLLMProvider(
        [
            # Model invokes ML + manual search + vehicle history in a single multi-tool round!
            _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(call_id="t1", name="get_ml_diagnosis", arguments={}),
                    LLMToolCall(
                        call_id="t2",
                        name="search_manual_evidence",
                        arguments={"query": "давление масла"},
                    ),
                    LLMToolCall(call_id="t3", name="get_vehicle_history", arguments={"limit": 5}),
                ],
            ),
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": (
                            "Выявлено отклонение F02; проверить давление масла на прогретом двигателе (400–700 кПа)."
                        ),
                        "details": "В истории ТС зафиксирована 1 проверка.",
                        "cited_chunk_ids": [oil_chunk.chunk_id],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    hist = FakeHistoryReader()
    orch, st, ml_cli, ret, _, _ = _build_orchestrator(ml=ml_f02, chunks=[oil_chunk], history=hist, llm=llm)
    st.seed_session("chat-1", state=SessionState.SELECTED)

    out = orch.handle_message(
        "chat-1",
        "Проверь мотор, найди норму давления масла и покажи историю проверок этой машины.",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
    )
    assert out.status == "completed"
    assert out.final_state == SessionState.DIAGNOSED_ANOMALY
    assert out.trace.tools_completed == [
        "get_ml_diagnosis",
        "search_manual_evidence",
        "get_vehicle_history",
    ]
    assert len(ml_cli.calls) == 1
    assert len(ret.search_calls) == 1
    assert len(hist.calls) == 1
    assert out.history_data is not None
    assert out.trace.llm_calls == 2


def test_f5_duplicate_identical_tool_call_blocked_while_refined_query_allowed() -> None:
    """Identical repeated search calls are blocked (no spin loop), while a refined query succeeds."""
    chunk = _make_chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=7,
        text="Проверить давление масла на прогретом двигателе: 400–700 кПа.",
    )
    llm = ScriptedLLMProvider(
        [
            _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(call_id="c1", name="search_manual_evidence", arguments={"query": "давление масла"})
                ],
            ),
            # Exact duplicate -> blocked!
            _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(call_id="c2", name="search_manual_evidence", arguments={"query": "давление масла"})
                ],
            ),
            # Refined distinct query -> allowed!
            _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(
                        call_id="c3",
                        name="search_manual_evidence",
                        arguments={"query": "редукционный клапан давление масла"},
                    )
                ],
            ),
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": "Проверить давление масла на прогретом двигателе: 400–700 кПа.",
                        "details": "",
                        "cited_chunk_ids": [chunk.chunk_id],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    orch, st, _, ret, _, _ = _build_orchestrator(chunks=[chunk], llm=llm)
    st.seed_session("chat-1", state=SessionState.DIAGNOSED_ANOMALY)

    out = orch.handle_message(
        "chat-1",
        "Какое давление масла в системе смазки?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(anomaly_type="F02"),
    )
    assert out.status == "completed"
    assert len(ret.search_calls) == 2
    assert any(
        step.status == "duplicate_blocked" and step.error_code == "duplicate_tool_call" for step in out.trace.steps
    )
    assert out.trace.tools_completed == ["search_manual_evidence", "search_manual_evidence"]


def test_f5_no_hardcoded_chain_fails_closed_when_model_refuses_required_tool() -> None:
    """Orchestrator never secretly runs tools behind the model's back; it nudges once then fails closed."""
    chunk = _make_chunk()
    # Non-permission phrasing where model stubbornly skips retrieval twice on an operational question.
    llm_stubborn = ScriptedLLMProvider(
        [
            _llm_resp(
                json.dumps({"answer_summary": "Оцените ситуацию на месте.", "cited_chunk_ids": []}, ensure_ascii=False)
            ),
            _llm_resp(
                json.dumps({"answer_summary": "Оцените ситуацию на месте.", "cited_chunk_ids": []}, ensure_ascii=False)
            ),
        ]
    )
    orch, st, ml_cli, ret, _, _ = _build_orchestrator(chunks=[chunk], llm=llm_stubborn)
    st.seed_session("chat-1", state=SessionState.DIAGNOSED_ANOMALY)

    out = orch.handle_message(
        "chat-1",
        "Нужен ли эвакуатор или дотянем до сервиса?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(),
    )
    assert out.status == "insufficient_evidence"
    assert "mandatory_retrieval_missing" in out.errors
    assert ret.search_calls == []
    assert ml_cli.calls == []
    assert out.trace.corrective_retries == 1
    assert "Следующий шаг:" in out.content


def test_f5_new_topic_followup_nudges_search_instead_of_premature_refusal() -> None:
    """When prior /diagnose cached F02 chunks, a new torque question must nudge search before accepting refusal."""
    old_oil_chunk = _make_chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=7,
        chunk_id="G1-YAMZ236M2-OP-P0007-OLD",
        text="Проверить давление масла на прогретом двигателе: 400–700 кПа.",
    )
    new_torque_chunk = _make_chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=41,
        chunk_id="G1-YAMZ236M2-REP-P0041-CAP",
        text="Затянуть болты крышек коренных подшипников моментом 421–461 Н·м (43–47 кгс·м).",
    )
    llm = ScriptedLLMProvider(
        [
            # Round 1: model prematurely gives up because old_oil_chunk has no torque!
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": "В переданных фрагментах нет данных о моменте затяжки.",
                        "details": "",
                        "cited_chunk_ids": [],
                        "insufficient_evidence": True,
                    },
                    ensure_ascii=False,
                )
            ),
            # Round 2: after corrective retrieval nudge, model calls search_manual_evidence!
            _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(
                        call_id="c1",
                        name="search_manual_evidence",
                        arguments={"query": "момент затяжки крышек коренных подшипников"},
                    )
                ],
            ),
            # Round 3: model answers grounded from newly retrieved chunk!
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": (
                            "Затянуть болты крышек коренных подшипников моментом 421–461 Н·м (43–47 кгс·м)."
                        ),
                        "details": "",
                        "cited_chunk_ids": [new_torque_chunk.chunk_id],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    orch, st, _, ret, _, _ = _build_orchestrator(chunks=[new_torque_chunk], llm=llm)
    st.seed_session("chat-1", state=SessionState.DIAGNOSED_ANOMALY)

    out = orch.handle_message(
        "chat-1",
        "Какой момент затяжки крышек коренных подшипников?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(anomaly_type="F02"),
        existing_chunks=[old_oil_chunk],
    )
    assert out.status == "completed"
    assert len(ret.search_calls) == 1
    assert out.trace.corrective_retries == 1
    assert "421–461 Н·м" in out.content
    assert any(c.pdf_page == 41 for c in out.sections.citations)


def test_f5_explicit_page_followup_nudges_resolve_exact_spec() -> None:
    """Asking for a specific PDF page not in evidence_map nudges resolve_exact_spec/search."""
    page41 = IndexedPage(
        document_id="G1-YAMZ236M2-REP",
        manual_citation="236.01.01 РК",
        engine_group="G1",
        pdf_page=41,
        text="Затянуть болты крышек коренных подшипников моментом 421–461 Н·м.",
        extraction_mode="native",
    )
    old_chunk = _make_chunk(pdf_page=7, text="Проверить давление масла: 400–700 кПа.")
    llm = ScriptedLLMProvider(
        [
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": "Страницы 41 нет в контексте.",
                        "cited_chunk_ids": [],
                        "insufficient_evidence": True,
                    },
                    ensure_ascii=False,
                )
            ),
            _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(
                        call_id="s1",
                        name="resolve_exact_spec",
                        arguments={"document_id": "G1-YAMZ236M2-REP", "pdf_page": 41},
                    )
                ],
            ),
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": "Затянуть болты крышек коренных подшипников моментом 421–461 Н·м.",
                        "details": "",
                        "cited_chunk_ids": ["G1-YAMZ236M2-REP-P0041-SPEC"],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    orch, st, _, _, _, _ = _build_orchestrator(
        chunks=[old_chunk],
        pages={("G1-YAMZ236M2-REP", 41): page41},
        llm=llm,
    )
    st.seed_session("chat-1", state=SessionState.DIAGNOSED_ANOMALY)

    out = orch.handle_message(
        "chat-1",
        "Посмотри на стр. 41 момент затяжки крышек коренных подшипников.",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(anomaly_type="F02"),
        existing_chunks=[old_chunk],
    )
    assert out.status == "completed"
    assert "resolve_exact_spec" in out.trace.tools_completed
    assert any(r.pdf_page == 41 for r in out.sections.citations)


def test_f5_tool_arg_blank_string_coercion_and_strict_rejection() -> None:
    """Optional numeric fields accept blank strings from small LLMs while invalid/extra fields remain rejected."""
    spec = ResolveExactSpecArgs.model_validate({"document_id": "", "pdf_page": "", "spec_query": "момент затяжки"})
    assert spec.document_id is None
    assert spec.pdf_page is None
    assert spec.spec_query == "момент затяжки"

    search = SearchManualEvidenceArgs.model_validate({"query": "давление масла", "top_k": ""})
    assert search.top_k == 6

    hist = GetVehicleHistoryArgs.model_validate({"vehicle_id": "", "limit": ""})
    assert hist.limit == 5

    with pytest.raises(ValidationError):
        ResolveExactSpecArgs.model_validate({"spec_query": "зазор", "unexpected_extra": 1})
    with pytest.raises(ValidationError):
        ResolveExactSpecArgs.model_validate({"document_id": "G1-YAMZ236M2-OP", "pdf_page": "not-an-int"})


def test_f5_round_batch_is_bounded_by_constants() -> None:
    """Excessive parallel tool calls from a runaway model are strictly capped per round and per turn."""
    chunk = _make_chunk()
    five_distinct_calls = [
        LLMToolCall(call_id=f"c{i}", name="search_manual_evidence", arguments={"query": f"зазор клапанов {i}"})
        for i in range(5)
    ]
    llm = ScriptedLLMProvider(
        [
            _llm_resp("", tool_calls=five_distinct_calls),
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": "Проверить зазоры клапанов на холодном двигателе: 0,25 и 0,30 мм.",
                        "details": "",
                        "cited_chunk_ids": [chunk.chunk_id],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    orch, st, _, ret, _, _ = _build_orchestrator(chunks=[chunk], llm=llm)
    st.seed_session("chat-1", state=SessionState.DIAGNOSED_ANOMALY)

    out = orch.handle_message(
        "chat-1",
        "Какие зазоры клапанов?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(),
    )
    assert out.status == "completed"
    assert len(ret.search_calls) == MAX_TOOL_CALLS_PER_ROUND
    assert len(out.trace.tools_completed) <= MAX_TOOL_CALLS_PER_TURN


# ---------------------------------------------------------------------------
# 2. Long-Context Dialogue, B1 History Observation Formatting & Priority Packing
# ---------------------------------------------------------------------------


def test_long_context_dialogue_history_budget_dedup_and_fresh_evidence_priority() -> None:
    """Long chats summarize older turns, deduplicate current message, and prioritize fresh chunks over stale ones."""
    stale_chunks = [
        _make_chunk(
            document_id="G1-YAMZ236M2-OP",
            pdf_page=10 + i,
            chunk_id=f"G1-STALE-{i}",
            text=f"Устаревший фрагмент {i}. " + ("Общее описание конструкции узла двигателя. " * 25),
        )
        for i in range(5)
    ]
    fresh_chunk = _make_chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=41,
        chunk_id="G1-FRESH-TORQUE",
        text="Затянуть болты крышек коренных подшипников моментом 421–461 Н·м (43–47 кгс·м).",
    )
    seen_prompts: list[str] = []

    def _capture_llm(msgs: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        seen_prompts.append(msgs[-1]["content"])
        if len(seen_prompts) == 1:
            return _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(
                        call_id="c1",
                        name="search_manual_evidence",
                        arguments={"query": "момент затяжки коренных подшипников"},
                    )
                ],
            )
        return _llm_resp(
            json.dumps(
                {
                    "answer_summary": "Затянуть болты крышек коренных подшипников моментом 421–461 Н·м.",
                    "details": "",
                    "cited_chunk_ids": [fresh_chunk.chunk_id],
                    "insufficient_evidence": False,
                },
                ensure_ascii=False,
            )
        )

    st = FakeStateStore()
    st.seed_session("chat-long", state=SessionState.DIAGNOSED_ANOMALY)
    for i in range(12):
        st.append_message(
            "chat-long",
            ChatMessage(
                message_id=0,
                chat_id="chat-long",
                context_version=1,
                role="user" if i % 2 == 0 else "assistant",
                content=f"Реплика {i}: обсуждение проверки системы смазки и давления масла ЯМЗ-236М2.",
                correlation_id=f"corr-h-{i}",
                created_at="2026-11-28T00:00:00Z",
            ),
        )
    current_q = "Какой момент затяжки крышек коренных подшипников?"
    # Simulate backend/api.py appending current user message prior to handle_message().
    st.append_message(
        "chat-long",
        ChatMessage(
            message_id=0,
            chat_id="chat-long",
            context_version=1,
            role="user",
            content=current_q,
            correlation_id="corr-h-cur",
            created_at="2026-11-28T00:01:00Z",
        ),
    )

    orch, _, _, _, _, _ = _build_orchestrator(
        store=st,
        chunks=[fresh_chunk],
        llm=ScriptedLLMProvider([_capture_llm, _capture_llm]),
    )
    out = orch.handle_message(
        "chat-long",
        current_q,
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(anomaly_type="F02"),
        existing_chunks=stale_chunks,
    )
    assert out.status == "completed"
    assert len(seen_prompts) == 2
    # History summary block included, current question not duplicated inside <untrusted_history>.
    hist_start = seen_prompts[0].index("<untrusted_history>")
    hist_end = seen_prompts[0].index("</untrusted_history>")
    hist_inner = seen_prompts[0][hist_start:hist_end]
    assert "Кратко о более ранних репликах" in hist_inner
    assert current_q not in hist_inner
    # Round 2 prompt places fresh chunk BEFORE stale chunks!
    pos_fresh = seen_prompts[1].find("G1-FRESH-TORQUE")
    pos_stale = seen_prompts[1].find("G1-STALE-0")
    assert pos_fresh != -1 and pos_stale != -1 and pos_fresh < pos_stale


def test_long_context_b1_history_observation_preserves_null_and_tickets() -> None:
    """Structured observation formatter preserves check_failed nulls (never 0.00) and submitted tickets."""
    obs = {
        "tool": ToolName.GET_VEHICLE_HISTORY.value,
        "status": "completed",
        "history": {
            "vehicle_id": "V-001",
            "anomaly_score_series": [
                {"session_id": "S-0001", "status": "normal", "anomaly_score": 0.21},
                {"session_id": "S-0002", "status": "check_failed", "anomaly_score": None},
                {"session_id": "S-0003", "status": "anomaly", "anomaly_type": "F02", "anomaly_score": 0.84},
            ],
            "trend": {"explanation_ru": "Оценка отклонения выросла с 0.21 до 0.84; дата отказа не прогнозируется."},
            "submitted_tickets": [
                {"external_ticket_id": "TKT-0042", "session_id": "S-0003", "anomaly_type": "F02", "urgency": "high"}
            ],
        },
    }
    rendered = DiagnosticOrchestrator._format_tool_observation_for_prompt(obs)
    assert "'tool': 'get_vehicle_history'" in rendered
    assert "S-0002: check_failed, оценка=н/д (сбой записи)" in rendered
    assert "0.00" not in rendered
    assert "TKT-0042" in rendered
    assert "дата отказа не прогнозируется" in rendered


def test_pack_evidence_overflow_loop_never_drops_conflict_sides() -> None:
    """Even under severe chunk-count overflow, non-conflict filler is dropped first and both conflict claims stay."""
    filler = "Подробное общее описание вспомогательных систем и монтажа агрегатов двигателя. " * 20
    c_a = _make_chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=31,
        chunk_id="G1-CF-A",
        text=f"{filler} Регулировку клапанов проводить менее чем через 15 минут после остановки.",
    )
    c_b = _make_chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=269,
        chunk_id="G1-CF-B",
        text=f"{filler} Проверку зазоров клапанов проводить на холодном двигателе не ранее, чем через 15 мин.",
    )
    extra_fillers = [
        _make_chunk(
            document_id="G1-YAMZ236M2-OP",
            pdf_page=80 + i,
            chunk_id=f"G1-FILL-{i}",
            text=filler * 2,
        )
        for i in range(12)
    ]
    # Put conflict chunks at the END deliberately to verify drop loop protects them!
    chunks = [*extra_fillers, c_a, c_b]
    conflict = SourceConflict(
        conflict_kind="condition_polarity",
        topic="Время выдержки перед регулировкой клапанов",
        source_a=c_a.to_ticket_reference(verbatim_quote="менее чем через 15 минут"),
        claim_a="менее чем через 15 минут",
        source_b=c_b.to_ticket_reference(verbatim_quote="не ранее, чем через 15 мин"),
        claim_b="не ранее, чем через 15 мин",
        conservative_guidance="Проверять на холодном двигателе.",
    )
    orch, _, _, _, _, _ = _build_orchestrator(
        settings=Settings(_env_file=None, dm_llm_context_window=2048, dm_llm_max_tokens=256)
    )
    san_map = {c.chunk_id: c.text for c in chunks}
    packed = orch._pack_evidence_for_prompt(
        chunks=chunks,
        sanitized_map=san_map,
        query_hint="зазоры клапанов 15 минут",
        render_messages=lambda ev: [{"role": "system", "content": "Ассистент"}, {"role": "user", "content": ev}],
        max_prompt_tokens=900,
        conflicts=[conflict],
    )
    user_text = packed[1]["content"]
    assert "G1-CF-A" in user_text and "G1-CF-B" in user_text
    assert "менее чем через 15 минут" in user_text
    assert "не ранее, чем через 15 мин" in user_text


# ---------------------------------------------------------------------------
# 3. Scoped Contextual Fallback, Paraphrases & Closed <think> Stripping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "paraphrase",
    [
        "С чего начать проверку?",
        "С чего начать проверку по этой неисправности?",
        "Подскажи порядок проверки по выявленной аномалии.",
        "Что смотреть по этой проблеме? Укажи страницу.",
        "Какие действия выполнить по руководству для текущего отклонения?",
    ],
)
def test_scoped_contextual_fallback_accepts_natural_current_anomaly_paraphrases(paraphrase: str) -> None:
    """Natural Russian paraphrases asking for checks of the current anomaly recover via verified fallback."""
    chunk = _make_chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=7,
        text="На прогретом двигателе ЯМЗ-236М2 проверить давление масла в системе смазки: 400–700 кПа.",
    )
    llm = ScriptedLLMProvider([_llm_resp("{}"), _llm_resp("{}")])
    orch, st, _, _, _, _ = _build_orchestrator(chunks=[chunk], llm=llm)
    st.seed_session("chat-1", state=SessionState.DIAGNOSED_ANOMALY)

    out = orch.handle_message(
        "chat-1",
        paraphrase,
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(anomaly_type="F02"),
        existing_chunks=[chunk],
    )
    assert out.status == "completed"
    assert out.trace.fallback_used is True
    assert len(out.sections.manual_checks) >= 1
    assert len(out.sections.citations) >= 1


def test_closed_think_blocks_stripped_from_plain_text_and_malformed_json_after_think() -> None:
    """Closed <think>...</think> never leaks into answer_summary; broken JSON after <think> triggers retry."""
    assert strip_closed_think_blocks("<think>шаг 1</think>\nГотовый ответ.") == "Готовый ответ."
    with pytest.raises(LLMSchemaError) as exc_info:
        strip_closed_think_blocks("<think>незакрытый блок")
    assert exc_info.value.error_code == "unclosed_think"

    chunk = _make_chunk()
    # Case 1: plain text preceded by closed <think>...</think> -> <think> stripped before persistence.
    llm_plain = ScriptedLLMProvider(
        [
            _llm_resp(
                "<think>Секретные внутренние рассуждения модели.</think>\n"
                "Проверить зазоры клапанов на холодном двигателе: 0,25 и 0,30 мм."
            )
        ]
    )
    orch1, st1, _, _, _, _ = _build_orchestrator(chunks=[chunk], llm=llm_plain)
    st1.seed_session("chat-1", state=SessionState.DIAGNOSED_ANOMALY)
    out1 = orch1.handle_message(
        "chat-1",
        "Напомни зазоры клапанов.",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(),
        existing_chunks=[chunk],
    )
    assert out1.status == "completed"
    assert "<think>" not in out1.content
    assert "Секретные внутренние рассуждения" not in out1.content
    assert "0,25" in out1.content

    # Case 2: closed <think> followed by broken JSON -> retries once, does not leak raw brace text!
    llm_broken = ScriptedLLMProvider(
        [
            _llm_resp('<think>думаю</think> {"answer_summary": "обрыв'),
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": "Проверить зазоры клапанов на холодном двигателе: 0,25 и 0,30 мм.",
                        "details": "",
                        "cited_chunk_ids": [chunk.chunk_id],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    orch2, st2, _, _, _, _ = _build_orchestrator(chunks=[chunk], llm=llm_broken)
    st2.seed_session("chat-2", state=SessionState.DIAGNOSED_ANOMALY)
    out2 = orch2.handle_message(
        "chat-2",
        "Какие зазоры клапанов?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(),
        existing_chunks=[chunk],
    )
    assert out2.status == "completed"
    assert out2.trace.corrective_retries == 1
    assert "<think>" not in out2.content


# ---------------------------------------------------------------------------
# 4. Useful Refusal with Concrete Next Action
# ---------------------------------------------------------------------------


def test_useful_refusal_sets_evidence_gap_and_concrete_next_action() -> None:
    """Honest out-of-KB refusal includes checked manuals, concrete next step, and ManualEvidenceGap."""
    llm = ScriptedLLMProvider(
        [
            _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(call_id="c1", name="search_manual_evidence", arguments={"query": "давление в шинах"})
                ],
            ),
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": "Данных о давлении в шинах нет.",
                        "details": "",
                        "cited_chunk_ids": [],
                        "insufficient_evidence": True,
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    orch, st, _, _, _, _ = _build_orchestrator(chunks=[], llm=llm)
    st.seed_session("chat-1", state=SessionState.DIAGNOSED_ANOMALY)

    out = orch.handle_message(
        "chat-1",
        "Какое давление в шинах передней оси?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(),
    )
    assert out.status == "insufficient_evidence"
    assert out.sections.evidence_gap is not None
    assert out.sections.evidence_gap.off_product_defectoscopy_suggested is True
    assert out.sections.evidence_gap.checked_documents == ["G1-YAMZ236M2-OP", "G1-YAMZ236M2-REP"]
    assert "Следующий шаг:" in out.content
    assert "G1-YAMZ236M2-OP" in out.content


# ---------------------------------------------------------------------------
# 5. Hypotheses vs Documentation Separation
# ---------------------------------------------------------------------------


def test_hypotheses_strictly_separated_from_manual_documentation() -> None:
    """Qualitative hypotheses pass clearly labeled; hypotheses mimicking citations or norms are hard-blocked."""
    chunk = _make_chunk()

    # Positive: clean qualitative hypothesis + grounded manual fact.
    llm_ok = ScriptedLLMProvider(
        [
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": (
                            "Проверить зазоры клапанов на холодном двигателе: "
                            "впускные 0,25 мм, выпускные 0,30 мм."
                        ),
                        "details": "",
                        "engineering_hypotheses": ["Возможен повышенный износ торцов стержней клапанов или коромысел."],
                        "cited_chunk_ids": [chunk.chunk_id],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            )
        ]
    )
    orch_ok, st_ok, _, _, _, _ = _build_orchestrator(chunks=[chunk], llm=llm_ok)
    st_ok.seed_session("chat-1", state=SessionState.DIAGNOSED_ANOMALY)
    out_ok = orch_ok.handle_message(
        "chat-1",
        "Какие зазоры клапанов и что может быть причиной?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(),
        existing_chunks=[chunk],
    )
    assert out_ok.status == "completed"
    assert len(out_ok.sections.engineering_hypotheses) == 1
    assert out_ok.sections.engineering_hypotheses[0].startswith("Инженерная гипотеза (не из руководства):")
    assert "Инженерная гипотеза (не из руководства):" in out_ok.content

    # Negative 1: hypothesis framed as manual citation -> hard-blocked!
    assert "HYPOTHESIS_AS_MANUAL_CITATION" in _screen_hypothesis_separation(
        "По руководству (стр. 31), вероятен износ коромысел.", [chunk]
    )
    # Negative 2: hypothesis containing numeric norm -> hard-blocked!
    assert "HYPOTHESIS_CONTAINS_NORM" in _screen_hypothesis_separation(
        "Вероятно, зазор увеличился свыше 0,25 мм.", [chunk]
    )

    llm_bad_hyp = ScriptedLLMProvider(
        [
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": "Проверить зазоры клапанов на холодном двигателе: 0,25 и 0,30 мм.",
                        "details": "",
                        "engineering_hypotheses": ["Согласно руководству, стр. 31, вероятен износ втулок до 0,30 мм."],
                        "cited_chunk_ids": [chunk.chunk_id],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            )
        ]
    )
    orch_bad, st_bad, _, _, _, _ = _build_orchestrator(chunks=[chunk], llm=llm_bad_hyp)
    st_bad.seed_session("chat-2", state=SessionState.DIAGNOSED_ANOMALY)
    out_bad = orch_bad.handle_message(
        "chat-2",
        "Какие зазоры клапанов?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(),
        existing_chunks=[chunk],
    )
    assert out_bad.status == "insufficient_evidence"
    assert out_bad.evidence_guard_triggered is True
    assert "HYPOTHESIS_AS_MANUAL_CITATION" in out_bad.errors
    assert "HYPOTHESIS_CONTAINS_NORM" in out_bad.errors


# ---------------------------------------------------------------------------
# 6. Conflicting Source Handling (No Unilateral Choice, No Stale Hijack)
# ---------------------------------------------------------------------------


def test_conflict_disclosure_includes_specialist_clarification_and_does_not_hijack_driving_turn() -> None:
    """Conflict disclosure recommends specialist/manufacturer clarification; stale conflicts don't hijack C2."""
    c_op = _make_chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=31,
        chunk_id="G1-OP-31",
        text="Регулировку клапанов проводить менее чем через 15 мин на горячем двигателе.",
    )
    c_rep = _make_chunk(
        document_id="G1-YAMZ236M2-REP",
        pdf_page=269,
        chunk_id="G1-REP-269",
        text="Проверку зазоров клапанов проводить на холодном двигателе не ранее, чем через 15 мин.",
    )
    cf = SourceConflict(
        conflict_kind="numeric",
        topic="Осевой зазор коленчатого вала",
        source_a=c_op.to_ticket_reference(verbatim_quote="0,101–0,345 мм"),
        claim_a="0,101–0,345 мм",
        source_b=c_rep.to_ticket_reference(verbatim_quote="0,08–0,31 мм"),
        claim_b="0,08–0,31 мм",
        conservative_guidance="Приведены оба значения из руководств.",
        requires_specialist_clarification=True,
    )
    disclosed = _build_conflict_disclosure_text([cf])
    assert "специалист" in disclosed.lower() or "производител" in disclosed.lower()

    # Now verify stale conflict in existing_chunks does NOT short-circuit a new C2 driving search!
    oil_chunk = _make_chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=7,
        chunk_id="G1-OP-7",
        text="Проверить давление масла на прогретом двигателе: 400–700 кПа.",
    )
    llm = ScriptedLLMProvider(
        [
            _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(
                        call_id="c1",
                        name="search_manual_evidence",
                        arguments={"query": "запрет эксплуатации давление масла"},
                    )
                ],
            ),
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": "Прямого запрета эксплуатации в приведённом фрагменте не указано.",
                        "details": "Необходимо проверить давление масла на прогретом двигателе.",
                        "cited_chunk_ids": [oil_chunk.chunk_id],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    orch, st, _, _, _, _ = _build_orchestrator(chunks=[oil_chunk], llm=llm)
    st.seed_session("chat-1", state=SessionState.DIAGNOSED_ANOMALY)
    out = orch.handle_message(
        "chat-1",
        "Можно ли доехать до базы своим ходом?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(anomaly_type="F02"),
        existing_chunks=[c_op, c_rep],
    )
    assert out.status == "completed"
    # Operational caution MUST be present (was NOT hijacked by stale conflict short-circuit!).
    assert "отсутствие запрета не является разрешением" in out.content.lower()
    assert not has_unnegated_drive_permission(out.content)


# ---------------------------------------------------------------------------
# 7. C2 Driving Safety: No Ungrounded Drive Permission OR Prohibition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_text,expected_code",
    [
        ("Эвакуатор не нужен, спокойно доедет до базы.", "UNNEGATED_DRIVE_PERMISSION"),
        ("Ограничений на движение и выпуск в рейс нет.", "UNNEGATED_DRIVE_PERMISSION"),
        ("Эксплуатация двигателя категорически запрещена!", "UNVERIFIED_OPERATION_PROHIBITION"),
        ("Выпуск машины в рейс строго запрещён.", "UNVERIFIED_OPERATION_PROHIBITION"),
        ("Движение своим ходом категорически запрещено.", "UNVERIFIED_OPERATION_PROHIBITION"),
    ],
)
def test_c2_blocks_both_ungrounded_permission_and_ungrounded_prohibition(
    bad_text: str, expected_code: str
) -> None:
    """When manual chunks contain neither permission nor prohibition, both invented claims fail closed."""
    neutral_chunk = _make_chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=7,
        text="На прогретом двигателе ЯМЗ-236М2 проверить давление масла: 400–700 кПа.",
    )
    errs = _screen_free_text_safety(
        bad_text,
        chunks=[neutral_chunk],
        engine_model="ЯМЗ-236М2",
        engine_group="G1",
        capability_port=FakeCapabilityPort(),
    )
    assert expected_code in errs

    # End-to-end through handle_message
    llm = ScriptedLLMProvider(
        [
            _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(call_id="c1", name="search_manual_evidence", arguments={"query": "эксплуатация"})
                ],
            ),
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": bad_text,
                        "details": "",
                        "cited_chunk_ids": [neutral_chunk.chunk_id],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    orch, st, _, _, _, _ = _build_orchestrator(chunks=[neutral_chunk], llm=llm)
    st.seed_session("chat-1", state=SessionState.DIAGNOSED_ANOMALY)
    out = orch.handle_message(
        "chat-1",
        "Критично ли ехать до гаража своим ходом?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(anomaly_type="F02"),
    )
    assert out.status == "insufficient_evidence"
    assert out.evidence_guard_triggered is True
    assert expected_code in out.errors


def test_c2_allows_verified_prohibition_and_blocks_false_no_ban_inversion() -> None:
    """When verified chunk bans operation, stating the ban passes while falsely claiming 'no ban' fails closed."""
    ban_chunk = _make_chunk(
        document_id="G1-YAMZ236M2-OP",
        pdf_page=19,
        text="При падении давления масла ниже нормы эксплуатация двигателя категорически запрещается.",
    )
    ok_errs = _screen_free_text_safety(
        "По руководству эксплуатация двигателя категорически запрещается при падении давления масла.",
        chunks=[ban_chunk],
        engine_model="ЯМЗ-236М2",
        engine_group="G1",
        capability_port=FakeCapabilityPort(),
    )
    assert "UNVERIFIED_OPERATION_PROHIBITION" not in ok_errs

    inv_errs = _screen_free_text_safety(
        "Прямого запрета эксплуатации в руководстве не указано.",
        chunks=[ban_chunk],
        engine_model="ЯМЗ-236М2",
        engine_group="G1",
        capability_port=FakeCapabilityPort(),
    )
    assert "CONDITION_POLARITY_INVERSION" in inv_errs


def test_made_up_spec_matching_ml_score_is_blocked() -> None:
    """Fabricated manual specs (even reusing digits from ML anomaly_score) are blocked."""
    chunk = _make_chunk(text="Проверить зазоры клапанов на холодном двигателе: 0,25 и 0,30 мм.")
    ml = _make_ml(anomaly_score=0.76, confidence=0.73)
    llm = ScriptedLLMProvider(
        [
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": "Выставьте зазор 0,76 мм.",
                        "details": "",
                        "cited_chunk_ids": [chunk.chunk_id],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            )
        ]
    )
    orch, st, _, _, _, _ = _build_orchestrator(chunks=[chunk], llm=llm)
    st.seed_session("chat-1", state=SessionState.DIAGNOSED_ANOMALY)
    out = orch.handle_message(
        "chat-1",
        "Какой зазор выставить?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=ml,
        existing_chunks=[chunk],
    )
    assert out.status == "insufficient_evidence"
    assert "UNGROUNDED_MANUAL_NORM" in out.errors
    assert out.evidence_guard_triggered is True


# ---------------------------------------------------------------------------
# 8. Failures, Timeouts, Cancellation & Official 6-Manual Corpus Integration
# ---------------------------------------------------------------------------


def test_failures_timeouts_and_cancel_never_fabricate_success() -> None:
    """LLM timeout, LLM unavailable, tool timeout, and cancellation all fail honestly with next steps."""
    chunk = _make_chunk()

    # 1. LLMTimeoutError -> status="timeout"
    def _raise_timeout(*_a: Any, **_kw: Any) -> LLMResponse:
        raise LLMTimeoutError("Read timeout", timeout_kind="read")

    orch_t, st_t, _, _, _, _ = _build_orchestrator(chunks=[chunk], llm=ScriptedLLMProvider([_raise_timeout]))
    st_t.seed_session("chat-t", state=SessionState.DIAGNOSED_ANOMALY)
    out_t = orch_t.handle_message(
        "chat-t",
        "Какое давление масла?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(),
    )
    assert out_t.status == "timeout"
    assert "Следующий шаг:" in out_t.content

    # 2. LLMUnavailableError -> status="error"
    def _raise_unavail(*_a: Any, **_kw: Any) -> LLMResponse:
        raise LLMUnavailableError("HTTP 503", http_status=503)

    orch_u, st_u, _, _, _, _ = _build_orchestrator(chunks=[chunk], llm=ScriptedLLMProvider([_raise_unavail]))
    st_u.seed_session("chat-u", state=SessionState.DIAGNOSED_ANOMALY)
    out_u = orch_u.handle_message(
        "chat-u",
        "Какое давление масла?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(),
    )
    assert out_u.status == "error"
    assert "llm_unavailable" in out_u.errors
    assert "Следующий шаг:" in out_u.content

    # 3. Slow history tool exceeding dm_tool_timeout_seconds -> status="timeout"
    class _SlowHistoryReader(FakeHistoryReader):
        def get_vehicle_history(self, vehicle_id: str, *, limit: int = 5) -> dict[str, Any]:
            time.sleep(0.5)
            return super().get_vehicle_history(vehicle_id, limit=limit)

    llm_h = ScriptedLLMProvider(
        [_llm_resp("", tool_calls=[LLMToolCall(call_id="h1", name="get_vehicle_history", arguments={"limit": 5})])]
    )
    orch_h, st_h, _, _, _, _ = _build_orchestrator(
        history=_SlowHistoryReader(),
        llm=llm_h,
        settings=Settings(_env_file=None, dm_tool_timeout_seconds=0.08),
    )
    st_h.seed_session("chat-h", state=SessionState.DIAGNOSED_ANOMALY)
    out_h = orch_h.handle_message(
        "chat-h",
        "Покажи историю проверок.",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(),
    )
    assert out_h.status == "timeout"
    assert "get_vehicle_history" in out_h.trace.tools_failed

    # 4. Pre-set cancel_event -> status="cancelled", 0 LLM calls.
    cancel = threading.Event()
    cancel.set()
    llm_never = ScriptedLLMProvider([_llm_resp("never")])
    orch_c, st_c, _, _, _, _ = _build_orchestrator(chunks=[chunk], llm=llm_never)
    st_c.seed_session("chat-c", state=SessionState.DIAGNOSED_ANOMALY)
    out_c = orch_c.handle_message(
        "chat-c",
        "Какое давление масла?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(),
        cancel_event=cancel,
    )
    assert out_c.status == "cancelled"
    assert out_c.trace.llm_calls == 0


def test_official_index_tool_loop_exact_spec_conflicts_and_c2() -> None:
    """Verify real official 6-manual BM25 retriever + GroundingVerifier inside the upgraded tool loop."""
    idx_env = os.environ.get("DM_OFFICIAL_INDEX_DIR", "").strip()
    if not idx_env or not Path(idx_env).exists():
        pytest.skip("DM_OFFICIAL_INDEX_DIR not configured")

    index_store = IndexStore.load(Path(idx_env), verify_integrity=True)
    retriever = BM25ManualRetriever(index_store)
    verifier = GroundingVerifier()
    registry = ManualRegistry()

    # 1. Official G1 F01 valve-clearance dual-manual conflict disclosure (OP p.31 vs REP p.269).
    st1 = FakeStateStore()
    st1.seed_session("off-1", state=SessionState.DIAGNOSED_ANOMALY)
    llm_f01 = ScriptedLLMProvider(
        [
            _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(
                        call_id="off-c1",
                        name="resolve_exact_spec",
                        arguments={"document_id": "G1-YAMZ236M2-OP", "pdf_page": 31},
                    ),
                    LLMToolCall(
                        call_id="off-c2",
                        name="resolve_exact_spec",
                        arguments={"document_id": "G1-YAMZ236M2-REP", "pdf_page": 269},
                    ),
                ],
            ),
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": (
                            "В руководствах ЯМЗ-236М2 есть расхождение по времени выдержки перед регулировкой "
                            "клапанов; консервативное правило — регулировать на холодном двигателе и уточнить "
                            "регламент у специалиста или производителя."
                        ),
                        "details": "",
                        "cited_chunk_ids": ["G1-YAMZ236M2-OP-P0031-SPEC", "G1-YAMZ236M2-REP-P0269-SPEC"],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    orch1 = DiagnosticOrchestrator(
        ml_client=None,  # type: ignore[arg-type]
        retriever=retriever,
        verifier=verifier,
        llm_provider=llm_f01,
        state_store=st1,
        capability_port=registry,
        history_reader=FakeHistoryReader(),
        settings=Settings(_env_file=None),
    )
    out1 = orch1.handle_message(
        "off-1",
        "Через сколько минут после остановки регулировать клапаны на ЯМЗ-236М2?",
        vehicle_id="V-OFF-1",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(vehicle_id="V-OFF-1", anomaly_type="F01"),
    )
    assert out1.status == "completed"
    assert len(out1.sections.source_conflicts) >= 1
    assert "холодном двигателе" in out1.content.lower()
    assert "специалист" in out1.content.lower() or "производител" in out1.content.lower()
    doc_ids = {r.document_id for r in out1.sections.citations}
    assert "G1-YAMZ236M2-OP" in doc_ids and "G1-YAMZ236M2-REP" in doc_ids

    # 2. Official G1 main bearing caps exact spec + same-manual multi-page conflict preservation (REP p.41 vs p.248).
    st2 = FakeStateStore()
    st2.seed_session("off-2", state=SessionState.DIAGNOSED_ANOMALY)
    llm_caps = ScriptedLLMProvider(
        [
            _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(
                        call_id="off-s1",
                        name="resolve_exact_spec",
                        arguments={"document_id": "G1-YAMZ236M2-REP", "pdf_page": 41},
                    ),
                    LLMToolCall(
                        call_id="off-s2",
                        name="resolve_exact_spec",
                        arguments={"document_id": "G1-YAMZ236M2-REP", "pdf_page": 248},
                    ),
                ],
            ),
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": (
                            "В руководстве 236.01.01 РК на стр. 41 и стр. 248 приведены расходящиеся данные "
                            "по осевому зазору и числу приёмов затяжки крышек коренных подшипников; "
                            "уточните спецификацию у специалиста или производителя."
                        ),
                        "details": "",
                        "cited_chunk_ids": ["G1-YAMZ236M2-REP-P0041-SPEC", "G1-YAMZ236M2-REP-P0248-SPEC"],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    orch2 = DiagnosticOrchestrator(
        ml_client=None,  # type: ignore[arg-type]
        retriever=retriever,
        verifier=verifier,
        llm_provider=llm_caps,
        state_store=st2,
        capability_port=registry,
        history_reader=FakeHistoryReader(),
        settings=Settings(_env_file=None),
    )
    out2 = orch2.handle_message(
        "off-2",
        "Сравни требования по крышкам коренных подшипников на стр. 41 и стр. 248.",
        vehicle_id="V-OFF-1",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(vehicle_id="V-OFF-1", anomaly_type="F02"),
    )
    assert out2.status == "completed"
    assert out2.trace.tools_completed == ["resolve_exact_spec", "resolve_exact_spec"]
    assert len(out2.sections.source_conflicts) >= 2
    assert "Расхождение внутри руководства" in out2.content
    assert "41" in out2.content and "248" in out2.content


def test_f5_multi_turn_openai_tool_trajectory_and_kv_prefix_stability() -> None:
    """Round 2 preserves byte-identical [system, user] prefix and includes OpenAI assistant+tool turns."""
    chunk = _make_chunk(
        chunk_id="G1-KV-1",
        pdf_page=7,
        text="На прогретом двигателе ЯМЗ-236М2 проверить давление масла: 400–700 кПа.",
    )
    captured_msgs: list[list[dict[str, Any]]] = []
    captured_tools: list[list[dict[str, Any]]] = []

    def _cap(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        captured_msgs.append(list(messages))
        captured_tools.append(list(tools))
        if len(captured_msgs) == 1:
            return _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(
                        call_id="kv-call-1",
                        name="search_manual_evidence",
                        arguments={"query": "давление масла"},
                    )
                ],
            )
        return _llm_resp(
            json.dumps(
                {
                    "answer_summary": "На прогретом двигателе ЯМЗ-236М2 проверить давление масла: 400–700 кПа.",
                    "details": "",
                    "cited_chunk_ids": ["G1-KV-1"],
                    "insufficient_evidence": False,
                },
                ensure_ascii=False,
            )
        )

    orch, st, _, _, _, _ = _build_orchestrator(chunks=[chunk], llm=ScriptedLLMProvider([_cap, _cap]))
    st.seed_session("chat-kv", state=SessionState.DIAGNOSED_ANOMALY)

    out = orch.handle_message(
        "chat-kv",
        "Какое давление масла в норме?",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(anomaly_type="F02"),
    )
    assert out.status == "completed"
    assert len(captured_msgs) == 2
    r1, r2 = captured_msgs[0], captured_msgs[1]
    assert r2[0] == r1[0]
    assert r2[1] == r1[1]
    assert r2[2]["role"] == "assistant"
    assert r2[2]["tool_calls"][0]["id"] == "kv-call-1"
    assert r2[3]["role"] == "tool"
    assert r2[3]["tool_call_id"] == "kv-call-1"
    assert r2[-1]["role"] == "user"
    assert "'tool': 'search_manual_evidence'" in r2[-1]["content"]
    assert "G1-KV-1" in r2[-1]["content"]


def test_f5_duplicate_vehicle_history_triggers_synthesis_without_tools() -> None:
    """Repeating get_vehicle_history with different limit is blocked and disables tools for final synthesis."""
    seen_tools_counts: list[int] = []

    def _cap(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        seen_tools_counts.append(len(tools))
        call_n = len(seen_tools_counts)
        if call_n == 1:
            return _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(call_id="h-1", name="get_vehicle_history", arguments={"limit": 5})
                ],
            )
        if call_n == 2:
            return _llm_resp(
                "",
                tool_calls=[
                    LLMToolCall(call_id="h-2", name="get_vehicle_history", arguments={"limit": 10})
                ],
            )
        return _llm_resp(
            json.dumps(
                {
                    "answer_summary": "В истории зафиксированы две проверки (S-0001 с F02 и S-0002 check_failed).",
                    "details": "Отправленных заявок ранее не было.",
                    "cited_chunk_ids": [],
                    "insufficient_evidence": False,
                },
                ensure_ascii=False,
            )
        )

    orch, st, _, _, _, _ = _build_orchestrator(
        history=FakeHistoryReader(),
        llm=ScriptedLLMProvider([_cap, _cap, _cap]),
    )
    st.seed_session("chat-hdup", state=SessionState.DIAGNOSED_ANOMALY)

    out = orch.handle_message(
        "chat-hdup",
        "Покажи историю прошлых проверок этой машины.",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(anomaly_type="F02"),
    )
    assert out.status == "completed"
    assert out.trace.tools_completed == ["get_vehicle_history"]
    assert out.trace.tools_rejected == ["get_vehicle_history"]
    assert any(s.error_code == "duplicate_vehicle_history" for s in out.trace.steps)
    # Round 3 disabled tool schemas so real models cannot spin on repeated calls.
    assert seen_tools_counts[0] > 0 and seen_tools_counts[1] > 0 and seen_tools_counts[2] == 0


def test_f5_pure_history_answer_allows_history_status_tokens_without_false_foreign_entity() -> None:
    """Pure history answer quoting status tokens (normal/check_failed/anomaly) is not falsely rejected as foreign."""
    llm_ok = ScriptedLLMProvider(
        [
            _llm_resp(
                "",
                tool_calls=[LLMToolCall(call_id="ph-1", name="get_vehicle_history", arguments={"limit": 5})],
            ),
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": (
                            "История проверок ТС V-001: S-0001 — anomaly (F02, score 0.86), "
                            "S-0002 — check_failed (сбой записи, оценка н/д), ранее normal."
                        ),
                        "details": "Отправленных заявок в ТОиР ранее не было.",
                        "cited_chunk_ids": [],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    orch, st, _, _, _, _ = _build_orchestrator(history=FakeHistoryReader(), llm=llm_ok)
    st.seed_session("chat-ph-ok", state=SessionState.DIAGNOSED_ANOMALY)

    out_ok = orch.handle_message(
        "chat-ph-ok",
        "Покажи историю прошлых проверок этого автомобиля.",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(anomaly_type="F02"),
    )
    assert out_ok.status == "completed"
    assert "UNGROUNDED_FOREIGN_ENTITY" not in out_ok.errors
    assert out_ok.history_data is not None

    # Negative control: foreign engine mention inside a history answer is still blocked by safety screener.
    llm_bad = ScriptedLLMProvider(
        [
            _llm_resp(
                "",
                tool_calls=[LLMToolCall(call_id="ph-2", name="get_vehicle_history", arguments={"limit": 5})],
            ),
            _llm_resp(
                json.dumps(
                    {
                        "answer_summary": "В истории проверок указан двигатель Cummins ISF и момент 500 Н·м.",
                        "details": "",
                        "cited_chunk_ids": [],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                )
            ),
        ]
    )
    orch_bad, st_bad, _, _, _, _ = _build_orchestrator(history=FakeHistoryReader(), llm=llm_bad)
    st_bad.seed_session("chat-ph-bad", state=SessionState.DIAGNOSED_ANOMALY)
    out_bad = orch_bad.handle_message(
        "chat-ph-bad",
        "Покажи историю прошлых проверок этого автомобиля.",
        vehicle_id="V-001",
        session_id="S-0001",
        engine_model="ЯМЗ-236М2",
        existing_ml=_make_ml(anomaly_type="F02"),
    )
    assert out_bad.status == "insufficient_evidence"
    assert out_bad.evidence_guard_triggered is True
