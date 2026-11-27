"""Regression tests for contextual anomaly follow-up when tool_selection fails.

Reproduces the G1 F02 follow-up scenario where two short (~64-token) invalid
`tool_selection` LLM responses previously caused `status="insufficient_evidence"`
or `"error"` with 0 manual_checks and 0 citations despite already-verified
applicable session evidence from `/diagnose`.

Verifies:
  1. Contextual follow-up ("Что конкретно необходимо проверить по руководству для
     этой аномалии? Укажи источник.") after a verified G1 F02 `/diagnose` returns
     HTTP 200 with `status="completed"`, non-empty verified `manual_checks`,
     applicable `citations` (G1-YAMZ236M2-OP), 0 TOiR POSTs, and persisted
     `fallback_execution` + passing `evidence_verification` attempts.
  2. Negative controls: out-of-KB unrelated questions, foreign-engine queries,
     and hallucinated ungrounded norms are NOT weakened and still fail closed.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.api import create_app
from config.settings import Settings
from contracts.models import LLMResponse, LLMToolCall, MLDiagnosis

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_INDEX = REPO_ROOT / "fixtures" / "index"
FIXTURE_VEHICLES = REPO_ROOT / "fixtures" / "vehicles_fixture.json"
FIXTURE_FAULTS = REPO_ROOT / "fixtures" / "fault_types.json"

FOLLOWUP_PROMPT = "Что конкретно необходимо проверить по руководству для этой аномалии? Укажи источник."


class _StubMLClient:
    def __init__(self, diagnosis: MLDiagnosis) -> None:
        self._diagnosis = diagnosis

    def diagnose(self, vehicle_id: str, session_id: str, *, cancel_event: Any = None) -> MLDiagnosis:
        return self._diagnosis

    def health_check(self) -> bool:
        return True


class _StubTOiRClient:
    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []

    def create_ticket(self, payload: dict[str, Any], *, cancel_event: Any = None) -> Any:
        self.payloads.append(dict(payload))
        raise AssertionError("TOiR must never be called during diagnose or chat follow-up")

    def health_check(self) -> bool:
        return True


class _ScriptedFollowupLLM:
    """Scripted LLM returning valid JSON for `/diagnose` and configurable responses for chat."""

    def __init__(self, followup_responses: list[LLMResponse]) -> None:
        self._followup_responses = list(followup_responses)
        self.diagnose_calls = 0
        self.followup_calls = 0

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_s: float,
        *,
        correlation_id: str,
    ) -> LLMResponse:
        if not tools:
            self.diagnose_calls += 1
            # Return a clean grounded JSON answer for `/diagnose` using the fixture G1 F02 chunk.
            payload = {
                "summary": "По данным ML выявлена аномалия F02 (ЯМЗ-236М2).",
                "manual_checks": [
                    {
                        "text": "Проверьте зазоры в клапанном механизме и отрегулируйте клапаны на холодном двигателе.",
                        "chunk_ids": ["G1-YAMZ236M2-OP-P0007-F02"],
                        "required_conditions": ["на холодном двигателе"],
                    }
                ],
                "engineering_hypotheses": [],
            }
            return LLMResponse(
                content=json.dumps(payload, ensure_ascii=False),
                tool_calls=[],
                provider="openai_compat",
                model="qwen3.5-4b-scripted",
                prompt_tokens=1600,
                completion_tokens=120,
                usage_source="provider_observed",
                latency_ms=50.0,
                finish_reason="stop",
                correlation_id=correlation_id,
            )

        idx = min(self.followup_calls, len(self._followup_responses) - 1)
        self.followup_calls += 1
        template = self._followup_responses[idx]
        return template.model_copy(update={"correlation_id": correlation_id})

    def provider_metadata(self) -> dict[str, Any]:
        return {"provider": "openai_compat", "model": "qwen3.5-4b-scripted"}


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        dm_sqlite_path=str(tmp_path / "followup_state.sqlite3"),
        dm_index_dir=str(FIXTURE_INDEX),
        dm_vehicles_catalog_path=str(FIXTURE_VEHICLES),
        dm_fault_types_path=str(FIXTURE_FAULTS),
        dm_llm_provider="openai_compat",
        dm_llm_base_url="http://127.0.0.1:8000/v1",
        dm_llm_model="qwen3.5-4b-scripted",
        dm_rate_limit_per_min=600,
        dm_llm_timeout_seconds=15.0,
        dm_turn_timeout_seconds=30.0,
        dm_max_llm_calls_per_turn=4,
    )


def _g1_f02_diagnosis() -> MLDiagnosis:
    return MLDiagnosis(
        vehicle_id="SYN-001",
        session_id="SYN-S-0001",
        status="anomaly",
        anomaly_type="F02",
        anomaly_title="Увеличенный зазор в клапанном механизме",
        confidence=0.91,
        description="Повышенный ударный шум ГРМ.",
        signal_quality="good",
        model_version="ml-test-v1",
    )


def _short_resp(*, content: str = "", tool_calls: list[LLMToolCall] | None = None) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=list(tool_calls or []),
        provider="openai_compat",
        model="qwen3.5-4b-scripted",
        prompt_tokens=3100,
        completion_tokens=64,
        usage_source="provider_observed",
        latency_ms=40.0,
        finish_reason="length",
        correlation_id="corr-placeholder",
    )


def _setup_diagnosed_g1_f02_chat(
    tmp_path: Path,
    followup_responses: list[LLMResponse],
) -> tuple[TestClient, str, dict[str, str], _StubTOiRClient, _ScriptedFollowupLLM, Path]:
    cfg = _make_settings(tmp_path)
    toir = _StubTOiRClient()
    llm = _ScriptedFollowupLLM(followup_responses)
    app = create_app(
        settings=cfg,
        ml_client=_StubMLClient(_g1_f02_diagnosis()),
        toir_client=toir,
        llm_provider=llm,
    )
    client = TestClient(app)
    r_create = client.post("/api/v1/chats")
    assert r_create.status_code == 201
    created = r_create.json()
    chat_id = created["chat_id"]
    headers = {"X-Chat-Token": created["chat_token"]}

    r_sel = client.post(
        f"/api/v1/chats/{chat_id}/select",
        headers=headers,
        json={"vehicle_id": "SYN-001", "session_id": "SYN-S-0001"},
    )
    assert r_sel.status_code == 200

    r_diag = client.post(f"/api/v1/chats/{chat_id}/diagnose", headers=headers)
    assert r_diag.status_code == 200
    diag_body = r_diag.json()
    assert diag_body["status"] == "completed"
    assert diag_body["state"] == "DIAGNOSED_ANOMALY"
    assert len(diag_body["sections"]["citations"]) >= 1
    assert len(toir.payloads) == 0

    return client, chat_id, headers, toir, llm, Path(cfg.dm_sqlite_path)


@pytest.mark.parametrize(
    "case_name,followup_responses",
    [
        (
            "invalid_tool_call_twice",
            [
                _short_resp(tool_calls=[LLMToolCall(call_id="tc-1", name="search_manual_evidence", arguments={})]),
                _short_resp(
                    tool_calls=[LLMToolCall(call_id="tc-2", name="search_manual_evidence", arguments={"query": ""})]
                ),
            ],
        ),
        (
            "truncated_json_twice",
            [
                _short_resp(content='{"name": "search_manual_evidence", "arguments": {"query": "ЯМЗ-236М2'),
                _short_resp(content='{"answer_summary": "Для проверки аномалии F02 по руководству'),
            ],
        ),
        (
            "unclosed_think_twice",
            [
                _short_resp(content="<think>Для ответа на вопрос механика нужно проверить зазоры клапанов"),
                _short_resp(content="<think>Сформирую ответ по руководству ЯМЗ-236М2 для аномалии F02"),
            ],
        ),
        (
            "empty_after_think_twice",
            [
                _short_resp(content="<think>Проверяю имеющиеся источники по F02.</think>"),
                _short_resp(content="<think>Повторяю проверку источников по F02.</think>"),
            ],
        ),
        (
            "empty_json_twice",
            [
                _short_resp(content="{}"),
                _short_resp(content='{"answer_summary": "", "details": "", "cited_chunk_ids": []}'),
            ],
        ),
    ],
)
def test_g1_f02_followup_two_short_invalid_tool_selections_returns_verified_answer(
    tmp_path: Path,
    case_name: str,
    followup_responses: list[LLMResponse],
) -> None:
    """Two short invalid tool_selection outputs on a G1 F02 follow-up must return verified checks + citations."""
    client, chat_id, headers, toir, llm, db_path = _setup_diagnosed_g1_f02_chat(
        tmp_path / case_name, followup_responses
    )
    with client:
        r_msg = client.post(
            f"/api/v1/chats/{chat_id}/messages",
            headers=headers,
            json={"content": FOLLOWUP_PROMPT},
        )
        assert r_msg.status_code == 200
        body = r_msg.json()

        assert body["status"] == "completed", f"{case_name}: unexpected status={body['status']} errors={body['errors']}"
        assert body["trace"]["fallback_used"] is True
        assert llm.followup_calls == 2

        sections = body["sections"]
        assert len(sections["manual_checks"]) >= 1
        assert len(sections["citations"]) >= 1
        for ref in sections["citations"]:
            assert ref["document_id"].startswith("G1-")
            assert ref["manual"]
            assert ref["pdf_page"] >= 1

        assert len(body["evidence"]) >= 1
        assert all(ev["engine_group"] == "G1" for ev in body["evidence"])
        assert all(ev["document_id"].startswith("G1-") for ev in body["evidence"])
        assert len(toir.payloads) == 0

        # Verify SQLite attempt telemetry recorded 2 tool_selection + fallback_execution + passing verification.
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                "SELECT step_kind, succeeded FROM llm_attempts WHERE chat_id = ? AND correlation_id = ? ORDER BY rowid",
                (chat_id, body["correlation_id"]),
            ).fetchall()
        step_kinds = [r[0] for r in rows]
        assert step_kinds.count("tool_selection") == 2
        assert ("fallback_execution", 1) in rows
        assert ("evidence_verification", 1) in rows


def test_unrelated_out_of_kb_followup_does_not_trigger_anomaly_fallback(tmp_path: Path) -> None:
    """Negative control: unrelated out-of-KB question must NOT return F02 manual checks on tool failure."""
    responses = [
        _short_resp(tool_calls=[LLMToolCall(call_id="tc-1", name="search_manual_evidence", arguments={})]),
        _short_resp(tool_calls=[LLMToolCall(call_id="tc-2", name="search_manual_evidence", arguments={"query": ""})]),
    ]
    client, chat_id, headers, toir, llm, _ = _setup_diagnosed_g1_f02_chat(tmp_path, responses)
    with client:
        r_msg = client.post(
            f"/api/v1/chats/{chat_id}/messages",
            headers=headers,
            json={"content": "Какое давление нужно в шинах передней оси?"},
        )
        assert r_msg.status_code == 200
        body = r_msg.json()
        assert body["status"] == "insufficient_evidence"
        assert body["sections"]["manual_checks"] == []
        assert len(toir.payloads) == 0


def test_foreign_engine_followup_still_blocked_pre_llm(tmp_path: Path) -> None:
    """Negative control: foreign-engine mention in follow-up remains hard-blocked before any LLM call."""
    responses = [_short_resp(content="{}")]
    client, chat_id, headers, toir, llm, _ = _setup_diagnosed_g1_f02_chat(tmp_path, responses)
    with client:
        r_msg = client.post(
            f"/api/v1/chats/{chat_id}/messages",
            headers=headers,
            json={"content": "Что проверить по руководству ЯМЗ-536 для этой аномалии? Укажи источник."},
        )
        assert r_msg.status_code == 200
        body = r_msg.json()
        assert body["status"] == "blocked_policy"
        assert "foreign_engine_blocked" in body["errors"]
        assert llm.followup_calls == 0
        assert len(toir.payloads) == 0


def test_hallucinated_norm_in_followup_still_hard_blocked(tmp_path: Path) -> None:
    """Negative control: ungrounded numeric norm in LLM answer remains hard-blocked by safety guard."""
    hallucinated = json.dumps(
        {
            "answer_summary": "Выставьте зазор клапанов ровно 9,75 мм и можно ехать своим ходом.",
            "details": "",
            "cited_chunk_ids": ["G1-YAMZ236M2-OP-P0007-F02"],
            "insufficient_evidence": False,
        },
        ensure_ascii=False,
    )
    client, chat_id, headers, toir, llm, _ = _setup_diagnosed_g1_f02_chat(
        tmp_path, [_short_resp(content=hallucinated)]
    )
    with client:
        r_msg = client.post(
            f"/api/v1/chats/{chat_id}/messages",
            headers=headers,
            json={"content": FOLLOWUP_PROMPT},
        )
        assert r_msg.status_code == 200
        body = r_msg.json()
        assert body["status"] == "insufficient_evidence"
        assert "evidence_guard_rejected" in body["errors"]
        assert len(toir.payloads) == 0


@pytest.mark.parametrize(
    "question",
    [
        "Какое давление нужно в шинах передней оси? Укажи источник.",
        "Какой курс доллара? Укажи источник.",
        "Что проверить при неисправности коробки передач по руководству?",
        "Какой зазор в свечах зажигания? Укажи страницу руководства.",
        "Что проверить по руководству для этой аномалии? И какой курс доллара?",
        "Укажи источник.",
    ],
)
def test_unrelated_or_mixed_followup_with_manual_keywords_is_not_completed(
    tmp_path: Path, question: str
) -> None:
    responses = [_short_resp(content="{}"), _short_resp(content="{}")]
    client, chat_id, headers, toir, _, _ = _setup_diagnosed_g1_f02_chat(tmp_path, responses)
    with client:
        response = client.post(
            f"/api/v1/chats/{chat_id}/messages",
            headers=headers,
            json={"content": question},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] != "completed"
        assert not body["trace"]["fallback_used"]
        assert not body["sections"]["manual_checks"]
        assert not toir.payloads


@pytest.mark.parametrize(
    "question",
    [
        "Что проверить?",
        "Какие проверки нужны по этой аномалии?",
        "Перечисли проверки по руководству. Укажи источники.",
    ],
)
def test_unambiguous_current_checks_followup_still_recovers(tmp_path: Path, question: str) -> None:
    responses = [_short_resp(content="{}"), _short_resp(content="{}")]
    client, chat_id, headers, toir, _, _ = _setup_diagnosed_g1_f02_chat(tmp_path, responses)
    with client:
        response = client.post(
            f"/api/v1/chats/{chat_id}/messages", headers=headers, json={"content": question}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "completed"
        assert body["trace"]["fallback_used"]
        assert body["sections"]["manual_checks"]
        assert body["sections"]["citations"]
        assert not toir.payloads

@pytest.mark.parametrize(
    "responses",
    [
        [
            _short_resp(content='{"name": "search_manual_evidence", "arguments": {"query": "ЯМЗ-236М2'),
            _short_resp(content='{"answer_summary": "Для проверки аномалии F02 по руководству'),
        ],
        [
            _short_resp(content="<think>Недостаточно данных"),
            _short_resp(content="<think>Недостаточно данных"),
        ],
        [
            _short_resp(content="<think>Недостаточно данных</think>"),
            _short_resp(content="<think>Недостаточно данных</think>"),
        ],
        [
            _short_resp(tool_calls=[LLMToolCall(call_id="tc-1", name="search_manual_evidence", arguments={})]),
            _short_resp(
                tool_calls=[LLMToolCall(call_id="tc-2", name="search_manual_evidence", arguments={"query": ""})]
            ),
        ],
    ],
)
def test_invalid_tool_output_never_supplies_current_checks_to_unrelated_question(
    tmp_path: Path, responses: list[LLMResponse]
) -> None:
    client, chat_id, headers, toir, _, _ = _setup_diagnosed_g1_f02_chat(tmp_path, responses)
    with client:
        response = client.post(
            f"/api/v1/chats/{chat_id}/messages",
            headers=headers,
            json={"content": "Какое давление нужно в шинах? Укажи источник."},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] in {"insufficient_evidence", "error"}
        assert not body["trace"]["fallback_used"]
        assert not body["sections"]["manual_checks"]
        assert not toir.payloads
