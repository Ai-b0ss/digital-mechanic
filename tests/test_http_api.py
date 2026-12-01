"""HTTP API endpoints, security headers, ACK policy, CAS concurrency, cancel/timeout, and smoke tests."""

from __future__ import annotations

import http.server
import json
import logging
import socket
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from agent.llm_provider import LLMTimeoutError
from agent.orchestrator import DiagnosticOrchestrator, TurnOutcome, TurnTraceSummary
from backend.api import CatalogStoreHistoryReader, create_app
from backend.fleet_catalog import FleetCatalog
from backend.state_store import SQLiteStateStore
from backend.toir_client import TOiRClient
from config.settings import Settings
from contracts.models import (
    TOIR_WIRE_ALLOWED_KEYS,
    URGENCY_OPERATIONAL_MEANINGS,
    ChatMessage,
    EvidenceChunk,
    GroundedItem,
    LLMResponse,
    LLMToolCall,
    MLDiagnosis,
    PriorityRationale,
    SessionState,
    StructuredDiagnosticSections,
    TicketDraft,
    TOiRTicketResponse,
    compute_ml_fact_hash,
)
from scripts import smoke as smoke_script

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_VEHICLES = REPO_ROOT / "fixtures" / "vehicles_fixture.json"
FIXTURE_FAULTS = REPO_ROOT / "fixtures" / "fault_types.json"
FIXTURE_INDEX = REPO_ROOT / "fixtures" / "index"


# ---------------------------------------------------------------------------
# Deterministic Test Doubles & Loopback Fault Servers
# ---------------------------------------------------------------------------


class _StubMLClient:
    def __init__(
        self,
        responses: dict[tuple[str, str], MLDiagnosis | Exception] | None = None,
        *,
        healthy: bool = True,
        on_diagnose: Callable[[str, str], MLDiagnosis] | None = None,
    ) -> None:
        self.responses = dict(responses or {})
        self.healthy = healthy
        self.on_diagnose = on_diagnose
        self.calls: list[tuple[str, str]] = []

    def diagnose(self, vehicle_id: str, session_id: str) -> MLDiagnosis:
        self.calls.append((vehicle_id, session_id))
        if self.on_diagnose is not None:
            return self.on_diagnose(vehicle_id, session_id)
        result = self.responses.get((vehicle_id, session_id))
        if isinstance(result, Exception):
            raise result
        if result is not None:
            return result
        return MLDiagnosis(
            vehicle_id=vehicle_id,
            session_id=session_id,
            status="anomaly",
            anomaly_type="F02",
            anomaly_title="Низкое давление масла",
            anomaly_score=0.72,
            confidence=0.81,
            signal_quality="good",
            description="Признак снижения давления масла в системе смазки двигателя.",
            model_version="test-ml-v1",
        )

    def health_check(self) -> bool:
        return self.healthy


class _StubTOiRClient:
    def __init__(
        self,
        *,
        healthy: bool = True,
        on_create: Callable[[dict[str, Any]], TOiRTicketResponse] | None = None,
    ) -> None:
        self.healthy = healthy
        self.on_create = on_create
        self.payloads: list[dict[str, Any]] = []
        self._counter = 0
        self._lock = threading.Lock()

    def create_ticket(self, payload: dict[str, Any]) -> TOiRTicketResponse:
        with self._lock:
            self.payloads.append(dict(payload))
            self._counter += 1
            seq = self._counter
        if self.on_create is not None:
            return self.on_create(payload)
        return TOiRTicketResponse(ticket_id=f"TKT-{seq:04d}", status="created")

    def health_check(self) -> bool:
        return self.healthy


class _ScriptedLLMProvider:
    def __init__(
        self,
        handler: Callable[[list[dict[str, Any]], list[dict[str, Any]], float], LLMResponse] | None = None,
    ) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_s: float,
        *,
        correlation_id: str,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "timeout_s": timeout_s,
                "correlation_id": correlation_id,
            }
        )
        if self._handler is not None:
            return self._handler(messages, tools, timeout_s)
        user_blob = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
        if tools:
            if "'tool': 'search_manual_evidence'" not in user_blob:
                query = "давление масла система смазки"
                if "536" in user_blob or "головк" in user_blob.lower() or "затяжк" in user_blob.lower():
                    query = "момент затяжки болтов головки блока цилиндров"
                elif "зазор" in user_blob.lower() or "клапан" in user_blob.lower():
                    query = "тепловые зазоры клапанов"
                elif "своим ходом" in user_blob.lower():
                    query = "давление масла эксплуатация"
                return LLMResponse(
                    content="",
                    tool_calls=[
                        LLMToolCall(
                            call_id="call-search-1",
                            name="search_manual_evidence",
                            arguments={"query": query, "top_k": 6},
                        )
                    ],
                    provider="stub_llm",
                    model="stub-model",
                    prompt_tokens=100,
                    completion_tokens=20,
                    usage_source="provider_observed",
                    latency_ms=5,
                    finish_reason="tool_calls",
                    correlation_id=correlation_id,
                )
            return LLMResponse(
                content=json.dumps(
                    {
                        "answer_summary": (
                            "Прямого запрета эксплуатации в приведённых фрагментах нет; "
                            "отсутствие запрета не является разрешением на движение."
                        ),
                        "details": "Необходима очная проверка механиком по руководству двигателя.",
                        "cited_chunk_ids": [],
                        "engineering_hypotheses": [],
                        "insufficient_evidence": False,
                    },
                    ensure_ascii=False,
                ),
                tool_calls=[],
                provider="stub_llm",
                model="stub-model",
                prompt_tokens=110,
                completion_tokens=40,
                usage_source="provider_observed",
                latency_ms=6,
                finish_reason="stop",
                correlation_id=correlation_id,
            )
        return LLMResponse(
            content=json.dumps(
                {
                    "summary": "Обнаружено отклонение по данным ML; требуется проверка по руководству.",
                    "engineering_hypotheses": ["Возможен износ проверяемого узла."],
                    "manual_checks": [],
                    "manual_repair_actions": [],
                    "cited_chunk_ids": [],
                    "limitations": ["Необходима очная дефектовка."],
                },
                ensure_ascii=False,
            ),
            tool_calls=[],
            provider="stub_llm",
            model="stub-model",
            prompt_tokens=90,
            completion_tokens=35,
            usage_source="provider_observed",
            latency_ms=5,
            finish_reason="stop",
            correlation_id=correlation_id,
        )

    def provider_metadata(self) -> dict[str, Any]:
        return {"provider": "stub_llm", "model": "stub-model"}


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    params: dict[str, Any] = {
        "_env_file": None,
        "dm_vehicles_path": str(FIXTURE_VEHICLES),
        "dm_fault_types_path": str(FIXTURE_FAULTS),
        "dm_index_dir": str(FIXTURE_INDEX),
        "dm_sqlite_path": str(tmp_path / "state.sqlite3"),
        "dm_token_secret": "test-hmac-secret-key",
        "dm_rate_limit_per_min": 500,
    }
    params.update(overrides)
    return Settings(**params)


def _build_test_app(
    tmp_path: Path,
    *,
    ml_client: Any | None = None,
    toir_client: Any | None = None,
    llm_provider: Any | None = None,
    retriever: Any | None = None,
    verifier: Any | None = None,
    orchestrator: Any | None = None,
    settings_overrides: dict[str, Any] | None = None,
) -> tuple[Any, _StubMLClient | Any, _StubTOiRClient | Any, _ScriptedLLMProvider | Any, Settings]:
    cfg = _make_settings(tmp_path, **(settings_overrides or {}))
    ml = ml_client if ml_client is not None else _StubMLClient()
    toir = toir_client if toir_client is not None else _StubTOiRClient()
    llm = llm_provider if llm_provider is not None else _ScriptedLLMProvider()
    app = create_app(
        settings=cfg,
        ml_client=ml,
        toir_client=toir,
        llm_provider=llm,
        retriever=retriever,
        verifier=verifier,
        orchestrator=orchestrator,
    )
    return app, ml, toir, llm, cfg


def _create_and_select(
    client: TestClient,
    vehicle_id: str = "SYN-001",
    session_id: str = "SYN-S-0004",
) -> tuple[str, dict[str, str]]:
    created = client.post("/api/v1/chats")
    assert created.status_code == 201
    body = created.json()
    chat_id = body["chat_id"]
    headers = {"X-Chat-Token": body["chat_token"]}
    sel = client.post(
        f"/api/v1/chats/{chat_id}/select",
        json={"vehicle_id": vehicle_id, "session_id": session_id},
        headers=headers,
    )
    assert sel.status_code == 200, sel.text
    return chat_id, headers


def _create_diagnosed_draft(
    client: TestClient,
    vehicle_id: str = "SYN-001",
    session_id: str = "SYN-S-0004",
) -> tuple[str, dict[str, str], dict[str, Any]]:
    chat_id, headers = _create_and_select(client, vehicle_id=vehicle_id, session_id=session_id)
    diag = client.post(f"/api/v1/chats/{chat_id}/diagnose", headers=headers)
    assert diag.status_code == 200, diag.text
    draft_resp = client.post(f"/api/v1/chats/{chat_id}/ticket-drafts", headers=headers)
    assert draft_resp.status_code == 200, draft_resp.text
    draft_body = draft_resp.json()
    assert draft_body["can_submit"] is True and draft_body["draft"] is not None, draft_body
    return chat_id, headers, draft_body["draft"]


@contextmanager
def _loopback_toir_server(
    handler_cls: type[http.server.BaseHTTPRequestHandler],
) -> Iterator[str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def _loopback_tcp_drop_server(request_counter: dict[str, int]) -> Iterator[str]:
    """Raw TCP loopback server that accepts one HTTP POST and immediately closes the socket."""
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(5)
    srv_sock.settimeout(0.2)
    stop_event = threading.Event()
    port = int(srv_sock.getsockname()[1])

    def _serve() -> None:
        while not stop_event.is_set():
            try:
                conn, _ = srv_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(2.0)
                try:
                    data = conn.recv(65536)
                except OSError:
                    data = b""
                if b"POST /tickets" in data:
                    request_counter["posts"] += 1
                    # Write truncated partial HTTP response and drop connection immediately.
                    try:
                        conn.sendall(b"HTTP/1.1 201 Created\r\nContent-Length: 99\r\n\r\n{\"ticket_id\":")
                    except OSError:
                        pass
                else:
                    try:
                        body = b'{"status":"ok"}'
                        conn.sendall(
                            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                            + f"Content-Length: {len(body)}\r\n\r\n".encode()
                            + body
                        )
                    except OSError:
                        pass

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        stop_event.set()
        srv_sock.close()
        thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# T-API-01: Health Capabilities, Voice Flag, Confidence Policy, CSP & Robots
# ---------------------------------------------------------------------------


def test_t_api_01_health_capabilities_voice_toggle_csp_and_robots(tmp_path: Path) -> None:
    app, ml, toir, _, _ = _build_test_app(tmp_path)
    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        data = health.json()
        assert data["status"] == "ok"
        assert data["index_version"]
        assert data["ml_ok"] is True
        assert data["toir_ok"] is True
        assert data["capabilities"] == {
            "history_enabled": True,
            "b3_fleet_enabled": True,
            "voice_enabled": True,
            "async_turns": True,
        }
        assert data["confidence_policy"]["warning_threshold"] == 0.65
        assert data["confidence_policy"]["min_ticket_confidence"] == 0.0
        assert "X-Correlation-ID" in health.headers
        assert "noindex" in health.headers["X-Robots-Tag"].lower()

        ml.healthy = False
        degraded = client.get("/api/v1/health")
        assert degraded.status_code == 200
        assert degraded.json()["status"] == "degraded"
        assert degraded.json()["ml_ok"] is False

        root = client.get("/")
        assert root.status_code == 200
        assert "text/html" in root.headers["content-type"]
        assert "script-src 'self'" in root.headers["Content-Security-Policy"]
        assert "noindex, nofollow" in root.headers["X-Robots-Tag"]
        assert root.headers["X-Content-Type-Options"] == "nosniff"
        # Only the local ES module is allowed; inline and remote scripts remain forbidden.
        from html.parser import HTMLParser

        class ScriptAudit(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.scripts: list[dict[str, str | None]] = []
                self.inline_code: list[str] = []
                self.in_script = False

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                if tag == "script":
                    self.scripts.append(dict(attrs))
                    self.in_script = True

            def handle_endtag(self, tag: str) -> None:
                if tag == "script":
                    self.in_script = False

            def handle_data(self, data: str) -> None:
                if self.in_script and data.strip():
                    self.inline_code.append(data)

        audit = ScriptAudit()
        audit.feed(root.text)
        assert len(audit.scripts) == 1 and audit.scripts[0]["type"] == "module"
        script_src = audit.scripts[0]["src"]
        assert script_src is not None
        script_url = urlsplit(script_src)
        assert not script_url.scheme and not script_url.netloc
        assert script_url.path == "/static/js/main.js"
        assert not audit.inline_code
        directives = {
            directive.strip() for directive in root.headers["Content-Security-Policy"].split(";")
        }
        assert "script-src 'self'" in directives
        module = client.get(script_src)
        assert module.status_code == 200
        assert "javascript" in module.headers["content-type"]

        robots = client.get("/robots.txt")
        assert robots.status_code == 200
        assert "User-agent: *" in robots.text
        assert "Disallow: /" in robots.text

    # Verify voice_enabled reflects DM_ENABLE_VOICE_INPUT=False.
    app_no_voice, _, _, _, _ = _build_test_app(
        tmp_path / "no_voice",
        settings_overrides={"dm_enable_voice_input": False},
    )
    with TestClient(app_no_voice) as client_nv:
        nv_health = client_nv.get("/api/v1/health")
        assert nv_health.status_code == 200
        assert nv_health.json()["capabilities"]["voice_enabled"] is False


# ---------------------------------------------------------------------------
# T-API-02: Vehicle & Session Catalog, Chat Auth, Selection & History Reader
# ---------------------------------------------------------------------------


def test_t_api_02_catalog_sessions_chat_auth_and_context_switch(tmp_path: Path) -> None:
    app, _, _, _, cfg = _build_test_app(tmp_path)
    with TestClient(app) as client:
        veh_resp = client.get("/api/v1/vehicles")
        assert veh_resp.status_code == 200
        vehicles = veh_resp.json()["vehicles"]
        assert len(vehicles) == 50
        assert sum(1 for v in vehicles if v["model"] is None) == 12

        sess_resp = client.get("/api/v1/vehicles/SYN-001/sessions")
        assert sess_resp.status_code == 200
        sessions = sess_resp.json()["sessions"]
        assert len(sessions) >= 2
        recorded_times = [s["recorded_at"] for s in sessions]
        assert recorded_times == sorted(recorded_times)

        missing_veh = client.get("/api/v1/vehicles/UNKNOWN-999/sessions")
        assert missing_veh.status_code == 404
        assert missing_veh.json()["code"] == "NOT_FOUND"
        assert missing_veh.json()["correlation_id"] == missing_veh.headers["X-Correlation-ID"]

        faults_resp = client.get("/api/v1/fault-types")
        assert faults_resp.status_code == 200
        assert faults_resp.json()["total"] == 14

        c1 = client.post("/api/v1/chats")
        c2 = client.post("/api/v1/chats")
        assert c1.status_code == 201 and c2.status_code == 201
        c1_id, c1_tok = c1.json()["chat_id"], c1.json()["chat_token"]
        c2_tok = c2.json()["chat_token"]
        assert c1.json()["state"] == "IDLE"
        assert c1.json()["context_version"] == 1

        # Missing token -> 401; bad token -> 401; other chat's token -> 403.
        assert client.get(f"/api/v1/chats/{c1_id}").status_code == 401
        assert client.get(f"/api/v1/chats/{c1_id}", headers={"X-Chat-Token": "invalid-tok"}).status_code == 401
        wrong_owner = client.get(f"/api/v1/chats/{c1_id}", headers={"X-Chat-Token": c2_tok})
        assert wrong_owner.status_code == 403
        assert wrong_owner.json()["code"] == "FORBIDDEN"

        # Unknown vehicle/session on select -> 404.
        bad_veh_sel = client.post(
            f"/api/v1/chats/{c1_id}/select",
            json={"vehicle_id": "NO-SUCH-VEH", "session_id": "SYN-S-0001"},
            headers={"X-Chat-Token": c1_tok},
        )
        assert bad_veh_sel.status_code == 404
        bad_sess_sel = client.post(
            f"/api/v1/chats/{c1_id}/select",
            json={"vehicle_id": "SYN-001", "session_id": "NO-SUCH-SESS"},
            headers={"X-Chat-Token": c1_tok},
        )
        assert bad_sess_sel.status_code == 404

        ok_sel = client.post(
            f"/api/v1/chats/{c1_id}/select",
            json={"vehicle_id": "SYN-001", "session_id": "SYN-S-0004"},
            headers={"X-Chat-Token": c1_tok},
        )
        assert ok_sel.status_code == 200
        assert ok_sel.json()["state"] == "SELECTED"
        assert ok_sel.json()["context_version"] == 2
        assert ok_sel.json()["active_draft_id"] is None

        # Verify CatalogStoreHistoryReader default implementation directly.
        reader = CatalogStoreHistoryReader(
            FleetCatalog(cfg.dm_vehicles_path, cfg.dm_fault_types_path),
            app.state.container.state_store,
        )
        hist = reader.get_vehicle_history("SYN-001", limit=3)
        assert hist["found"] is True
        assert len(hist["sessions"]) == 3
        fleet_sum = reader.get_fleet_summary()
        assert fleet_sum["total_vehicles"] == 50


# ---------------------------------------------------------------------------
# T-API-03: Diagnose, Messages, Correlation ID, Canonical Doc ID & Rate Limit
# ---------------------------------------------------------------------------


def test_workspace_rejects_stale_context_before_running_actions(tmp_path: Path) -> None:
    app, ml, toir, llm, _ = _build_test_app(tmp_path)
    with TestClient(app) as client:
        chat_id, headers = _create_and_select(client)
        chat_url = f"/api/v1/chats/{chat_id}"
        stale_version = client.get(chat_url, headers=headers).json()["context_version"]
        selected = client.post(
            f"{chat_url}/select",
            json={"vehicle_id": "SYN-002", "session_id": "SYN-S-0005"},
            headers=headers,
        )
        assert selected.status_code == 200, selected.text
        current_version = selected.json()["context_version"]
        assert current_version > stale_version
        for route, payload in [
            ("diagnose", {}),
            ("messages", {"content": "Что с предыдущей машиной?"}),
            ("ticket-drafts", {}),
            ("cancel", {}),
        ]:
            stale = client.post(
                f"{chat_url}/{route}",
                json=payload,
                headers={**headers, "X-Context-Version": str(stale_version)},
            )
            assert stale.status_code == 409, stale.text
            assert stale.json()["code"] == "CONTEXT_VERSION_CONFLICT"
        assert ml.calls == llm.calls == toir.payloads == []
        snapshot = client.get(chat_url, headers=headers).json()
        assert snapshot["state"] == "SELECTED" and snapshot["messages"] == []
        assert (snapshot["vehicle_id"], snapshot["session_id"]) == ("SYN-002", "SYN-S-0005")
        outcome = client.post(
            f"{chat_url}/diagnose", headers={**headers, "X-Context-Version": str(current_version)}
        )
        assert outcome.status_code == 200, outcome.text
        assert ml.calls == [("SYN-002", "SYN-S-0005")]


def test_workspace_rechecks_context_at_diagnosis_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_diagnosis = DiagnosticOrchestrator.run_diagnosis

    def _switch_before_worker_turn(self: DiagnosticOrchestrator, chat_id: str, **kwargs: Any) -> TurnOutcome:
        selected = self.state_store.get_chat_session(chat_id)
        assert selected is not None
        self.state_store.select_vehicle_context(
            chat_id,
            vehicle_id="SYN-002",
            session_id="SYN-S-0005",
            engine_model="ЯМЗ-536",
            expected_context_version=selected.context_version,
        )
        return run_diagnosis(self, chat_id, **kwargs)

    monkeypatch.setattr(DiagnosticOrchestrator, "run_diagnosis", _switch_before_worker_turn)
    app, ml, _, _, _ = _build_test_app(tmp_path)
    with TestClient(app) as client:
        chat_id, headers = _create_and_select(client)
        chat_url = f"/api/v1/chats/{chat_id}"
        version = client.get(chat_url, headers=headers).json()["context_version"]
        diagnosis = client.post(f"{chat_url}/diagnose", headers={**headers, "X-Context-Version": str(version)})
        assert diagnosis.status_code == 409, diagnosis.text
        assert diagnosis.json()["code"] == "CONTEXT_VERSION_CONFLICT"
        snapshot = client.get(chat_url, headers=headers).json()
        assert (snapshot["vehicle_id"], snapshot["session_id"]) == ("SYN-002", "SYN-S-0005")
        assert snapshot["state"] == "SELECTED"
        assert ml.calls == []


def test_t_api_03_diagnose_messages_correlation_doc_id_parity_and_rate_limit(tmp_path: Path) -> None:
    # Locate a ЯМЗ-536 (G2) vehicle and a check_failed / normal session in the catalog.
    catalog = FleetCatalog(FIXTURE_VEHICLES, FIXTURE_FAULTS)
    g2_veh = next(v for v in catalog.list_vehicles() if v.engine_group == "G2")
    g2_sess = catalog.list_sessions(g2_veh.vehicle_id)[-1]

    ml_responses = {
        ("SYN-001", "SYN-S-0001"): MLDiagnosis(
            vehicle_id="SYN-001",
            session_id="SYN-S-0001",
            status="normal",
            anomaly_type=None,
            anomaly_title=None,
            anomaly_score=0.38,
            confidence=0.81,
            signal_quality="good",
            description="Штатная работа двигателя",
            model_version="test-ml-v1",
        ),
        ("SYN-001", "SYN-S-0002"): MLDiagnosis(
            vehicle_id="SYN-001",
            session_id="SYN-S-0002",
            status="check_failed",
            anomaly_type=None,
            anomaly_title=None,
            anomaly_score=None,
            confidence=None,
            signal_quality="bad",
            description="Перегрузка микрофона при записи",
            model_version="test-ml-v1",
        ),
    }

    app, _, _, llm, _ = _build_test_app(
        tmp_path,
        ml_client=_StubMLClient(ml_responses),
    )

    with TestClient(app) as client:
        # Correlation ID sanitization & echo.
        chat_id, headers = _create_and_select(client, g2_veh.vehicle_id, g2_sess.session_id)
        msg_resp = client.post(
            f"/api/v1/chats/{chat_id}/messages",
            json={"content": "Какой момент затяжки болтов головки блока цилиндров ЯМЗ-536?"},
            headers={**headers, "X-Correlation-ID": "corr-abc_123\r\nX-Injected: bad"},
        )
        assert msg_resp.status_code == 200, msg_resp.text
        corr_echo = msg_resp.headers["X-Correlation-ID"]
        assert "\r" not in corr_echo and "\n" not in corr_echo and " " not in corr_echo
        assert msg_resp.json()["correlation_id"] == corr_echo

        # Canonical document_id parity: G2-YAMZ536-REP p. 262 returned in evidence/citations opens cleanly.
        ev_refs = msg_resp.json()["evidence"]
        assert any(r["document_id"] == "G2-YAMZ536-REP" and r["pdf_page"] == 262 for r in ev_refs), ev_refs
        page_resp = client.get("/api/v1/manuals/G2-YAMZ536-REP/pages/262", headers=headers)
        assert page_resp.status_code == 200, page_resp.text
        assert page_resp.json()["document_id"] == "G2-YAMZ536-REP"
        assert page_resp.json()["manual"] == "536.01.02 РК"
        assert page_resp.json()["has_visual_diagram"] is True
        assert "Рис. 45" in page_resp.json()["diagram_labels"]

        # C3 check_failed -> RECORDING_FAILURE with 0 LLM calls.
        llm_before_c3 = len(llm.calls)
        c3_chat, c3_headers = _create_and_select(client, "SYN-001", "SYN-S-0002")
        c3_diag = client.post(f"/api/v1/chats/{c3_chat}/diagnose", headers=c3_headers)
        assert c3_diag.status_code == 200
        assert c3_diag.json()["state"] == "RECORDING_FAILURE"
        assert len(llm.calls) == llm_before_c3
        assert client.post(f"/api/v1/chats/{c3_chat}/ticket-drafts", headers=c3_headers).status_code == 409

        # Cutoff-free NORMAL -> 0 LLM calls, no draft.
        norm_chat, norm_headers = _create_and_select(client, "SYN-001", "SYN-S-0001")
        norm_diag = client.post(f"/api/v1/chats/{norm_chat}/diagnose", headers=norm_headers)
        assert norm_diag.status_code == 200
        assert norm_diag.json()["state"] == "NORMAL"
        assert len(llm.calls) == llm_before_c3

        # Dual-source conflict retention on ЯМЗ-236М2 valve timing.
        g1_chat, g1_headers = _create_and_select(client, "SYN-001", "SYN-S-0004")
        conflict_resp = client.post(
            f"/api/v1/chats/{g1_chat}/messages",
            json={"content": "Через сколько минут после остановки проверять тепловые зазоры клапанов?"},
            headers=g1_headers,
        )
        assert conflict_resp.status_code == 200, conflict_resp.text
        c_data = conflict_resp.json()
        ev_docs = {item["document_id"] for item in c_data["evidence"]}
        assert {"G1-YAMZ236M2-OP", "G1-YAMZ236M2-REP"}.issubset(ev_docs)
        assert len(c_data["sections"]["source_conflicts"]) >= 1

    # Chat get_ml_diagnosis + prepare_ticket_draft unified builder parity.
    f5_round = {"n": 0}

    def _f5_handler(messages: list[dict[str, Any]], tools: list[dict[str, Any]], timeout_s: float) -> LLMResponse:
        f5_round["n"] += 1
        if f5_round["n"] == 1:
            return LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        call_id="c-ml",
                        name="get_ml_diagnosis",
                        arguments={"vehicle_id": "SYN-001", "session_id": "SYN-S-0004"},
                    )
                ],
                provider="stub",
                model="stub",
                prompt_tokens=80,
                completion_tokens=15,
                usage_source="provider_observed",
                latency_ms=4,
                finish_reason="tool_calls",
                correlation_id="f5-test",
            )
        return LLMResponse(
            content="",
            tool_calls=[
                LLMToolCall(
                    call_id="c-draft",
                    name="prepare_ticket_draft",
                    arguments={"reason": "Подготовить черновик по давлению масла."},
                )
            ],
            provider="stub",
            model="stub",
            prompt_tokens=95,
            completion_tokens=20,
            usage_source="provider_observed",
            latency_ms=4,
            finish_reason="tool_calls",
            correlation_id="f5-test",
        )

    app_f5, _, _, _, _ = _build_test_app(tmp_path / "f5", llm_provider=_ScriptedLLMProvider(_f5_handler))
    with TestClient(app_f5) as client_f5:
        f5_chat, f5_headers = _create_and_select(client_f5, "SYN-001", "SYN-S-0004")
        f5_resp = client_f5.post(
            f"/api/v1/chats/{f5_chat}/messages",
            json={"content": "Проверь двигатель и подготовь черновик заявки."},
            headers=f5_headers,
        )
        assert f5_resp.status_code == 200, f5_resp.text
        f5_body = f5_resp.json()
        assert f5_body["status"] == "completed"
        assert f5_body["state"] == "DRAFT_READY"
        assert f5_body["prepared_draft"] is not None
        assert f5_body["prepared_draft"]["can_submit"] is True
        assert "get_ml_diagnosis" in f5_body["trace"]["tools_completed"]
        assert "prepare_ticket_draft" in f5_body["trace"]["tools_completed"]

    # Rate limit enforcement (429 RATE_LIMITED with ApiErrorEnvelope + Retry-After).
    app_rl, _, _, _, _ = _build_test_app(
        tmp_path / "rl",
        settings_overrides={"dm_rate_limit_per_min": 3},
    )
    with TestClient(app_rl) as client_rl:
        for _ in range(3):
            assert client_rl.get("/api/v1/fault-types").status_code == 200
        limited = client_rl.get("/api/v1/fault-types")
        assert limited.status_code == 429
        assert limited.json()["code"] == "RATE_LIMITED"
        assert "Retry-After" in limited.headers
        assert client_rl.get("/api/v1/health").status_code == 200


# ---------------------------------------------------------------------------
# T-API-04: Six-Case HTTP ACK Policy Matrix & Exact 8-Field Wire Payload
# ---------------------------------------------------------------------------


def test_t_api_04_confirm_six_case_ack_policy_matrix(tmp_path: Path) -> None:
    catalog = FleetCatalog(FIXTURE_VEHICLES, FIXTURE_FAULTS)
    g3_veh = next(v for v in catalog.list_vehicles() if v.engine_group == "G3")
    g3_sess = catalog.list_sessions(g3_veh.vehicle_id)[-1]

    cases_ml = {
        # Case 1: good + high confidence -> DRAFT_READY -> 201 (1 POST)
        ("SYN-001", "SYN-S-0001"): MLDiagnosis(
            vehicle_id="SYN-001",
            session_id="SYN-S-0001",
            status="anomaly",
            anomaly_type="F02",
            anomaly_title="Низкое давление масла",
            anomaly_score=0.78,
            confidence=0.84,
            signal_quality="good",
            description="Признак снижения давления масла в системе смазки.",
            model_version="test-v1",
        ),
        # Case 2: signal_quality=warning -> NEEDS_ACK -> 409 (0 POSTs) -> ack -> 201 (1 POST)
        ("SYN-001", "SYN-S-0002"): MLDiagnosis(
            vehicle_id="SYN-001",
            session_id="SYN-S-0002",
            status="anomaly",
            anomaly_type="F02",
            anomaly_title="Низкое давление масла",
            anomaly_score=0.74,
            confidence=0.79,
            signal_quality="warning",
            description="Фоновый шум, признак снижения давления масла.",
            model_version="test-v1",
        ),
        # Case 3: low confidence 0.56 < 0.65 -> NEEDS_ACK -> 409 (0 POSTs) -> warning_acknowledged alias -> 201
        ("SYN-001", "SYN-S-0003"): MLDiagnosis(
            vehicle_id="SYN-001",
            session_id="SYN-S-0003",
            status="anomaly",
            anomaly_type="F02",
            anomaly_title="Низкое давление масла",
            anomaly_score=0.71,
            confidence=0.56,
            signal_quality="good",
            description="Признак снижения давления масла при умеренной уверенности.",
            model_version="test-v1",
        ),
        # Case 4: softened low anomaly_score < 0.50 -> NEEDS_ACK -> 409 (0 POSTs) -> ack -> 201
        ("SYN-001", "SYN-S-0004"): MLDiagnosis(
            vehicle_id="SYN-001",
            session_id="SYN-S-0004",
            status="anomaly",
            anomaly_type="F02",
            anomaly_title="Низкое давление масла",
            anomaly_score=0.42,
            confidence=0.75,
            signal_quality="good",
            description="Пограничный признак снижения давления масла.",
            model_version="test-v1",
        ),
        # Case 5: check_failed / bad -> RECORDING_FAILURE -> 0 POSTs
        ("SYN-002", "SYN-S-0005"): MLDiagnosis(
            vehicle_id="SYN-002",
            session_id="SYN-S-0005",
            status="check_failed",
            anomaly_type=None,
            anomaly_title=None,
            anomaly_score=None,
            confidence=None,
            signal_quality="bad",
            description="Запись отбракована: перегрузка микрофона",
            model_version="test-v1",
        ),
        # Case 6a: PHYSICALLY_IMPOSSIBLE (G1 ЯМЗ-236М2 + F11 EGR) -> INSUFFICIENT_EVIDENCE -> 0 POSTs
        ("SYN-002", "SYN-S-0006"): MLDiagnosis(
            vehicle_id="SYN-002",
            session_id="SYN-S-0006",
            status="anomaly",
            anomaly_type="F11",
            anomaly_title="Рециркуляция отработавших газов",
            anomaly_score=0.81,
            confidence=0.78,
            signal_quality="good",
            description="Отклонение клапана рециркуляции отработавших газов.",
            model_version="test-v1",
        ),
        # Case 6b: NOT_COVERED_IN_ENGINE_MANUAL (G3 ЗМЗ-5234.10 + F10) -> INSUFFICIENT_EVIDENCE -> 0 POSTs
        (g3_veh.vehicle_id, g3_sess.session_id): MLDiagnosis(
            vehicle_id=g3_veh.vehicle_id,
            session_id=g3_sess.session_id,
            status="anomaly",
            anomaly_type="F10",
            anomaly_title="Компрессор пневмотормозов, насос ГУР",
            anomaly_score=0.77,
            confidence=0.80,
            signal_quality="good",
            description="Шум компрессора пневмотормозов.",
            model_version="test-v1",
        ),
    }

    app, _, toir, _, _ = _build_test_app(tmp_path, ml_client=_StubMLClient(cases_ml))
    with TestClient(app) as client:
        # Case 1: good + high confidence -> direct 201 SUBMITTED, exact 8-field TOiR payload.
        c1_id, h1, d1 = _create_diagnosed_draft(client, "SYN-001", "SYN-S-0001")
        assert d1["requires_ack"] is False
        r1 = client.post(
            f"/api/v1/chats/{c1_id}/ticket-drafts/{d1['draft_id']}/confirm",
            json={"draft_version": d1["draft_version"], "version_hash": d1["version_hash"]},
            headers=h1,
        )
        assert r1.status_code == 201, r1.text
        assert r1.json()["status"] == "SUBMITTED"
        assert len(toir.payloads) == 1
        assert set(toir.payloads[0].keys()) == TOIR_WIRE_ALLOWED_KEYS
        assert all(set(ref.keys()) == {"manual", "pdf_page"} for ref in toir.payloads[0]["references"])

        # Case 2: warning -> unacked 409 WARNING_ACK_REQUIRED (0 new POSTs) -> acked 201 (+1 POST).
        c2_id, h2, d2 = _create_diagnosed_draft(client, "SYN-001", "SYN-S-0002")
        assert d2["requires_ack"] is True
        r2_unacked = client.post(
            f"/api/v1/chats/{c2_id}/ticket-drafts/{d2['draft_id']}/confirm",
            json={"draft_version": d2["draft_version"], "version_hash": d2["version_hash"]},
            headers=h2,
        )
        assert r2_unacked.status_code == 409
        assert r2_unacked.json()["code"] == "WARNING_ACK_REQUIRED"
        assert len(toir.payloads) == 1

        # Dual-key conflicting ack aliases -> 422 VALIDATION_ERROR (0 new POSTs).
        r2_conflict_alias = client.post(
            f"/api/v1/chats/{c2_id}/ticket-drafts/{d2['draft_id']}/confirm",
            json={
                "draft_version": d2["draft_version"],
                "version_hash": d2["version_hash"],
                "inspection_acknowledged": True,
                "warning_acknowledged": False,
            },
            headers=h2,
        )
        assert r2_conflict_alias.status_code == 422
        assert len(toir.payloads) == 1

        r2_acked = client.post(
            f"/api/v1/chats/{c2_id}/ticket-drafts/{d2['draft_id']}/confirm",
            json={
                "draft_version": d2["draft_version"],
                "version_hash": d2["version_hash"],
                "inspection_acknowledged": True,
            },
            headers=h2,
        )
        assert r2_acked.status_code == 201
        assert len(toir.payloads) == 2

        # Case 3: low confidence 0.56 -> 409 WARNING_ACK_REQUIRED -> warning_acknowledged=True alias -> 201.
        c3_id, h3, d3 = _create_diagnosed_draft(client, "SYN-001", "SYN-S-0003")
        assert d3["requires_ack"] is True
        r3_unacked = client.post(
            f"/api/v1/chats/{c3_id}/ticket-drafts/{d3['draft_id']}/confirm",
            json={"draft_version": d3["draft_version"], "version_hash": d3["version_hash"]},
            headers=h3,
        )
        assert r3_unacked.status_code == 409 and r3_unacked.json()["code"] == "WARNING_ACK_REQUIRED"
        assert len(toir.payloads) == 2
        r3_acked = client.post(
            f"/api/v1/chats/{c3_id}/ticket-drafts/{d3['draft_id']}/confirm",
            json={
                "draft_version": d3["draft_version"],
                "version_hash": d3["version_hash"],
                "warning_acknowledged": True,
            },
            headers=h3,
        )
        assert r3_acked.status_code == 201
        assert len(toir.payloads) == 3

        # Case 4: softened low anomaly_score 0.42 -> 409 WARNING_ACK_REQUIRED -> acked -> 201.
        c4_id, h4, d4 = _create_diagnosed_draft(client, "SYN-001", "SYN-S-0004")
        assert d4["requires_ack"] is True
        r4_unacked = client.post(
            f"/api/v1/chats/{c4_id}/ticket-drafts/{d4['draft_id']}/confirm",
            json={"draft_version": d4["draft_version"], "version_hash": d4["version_hash"]},
            headers=h4,
        )
        assert r4_unacked.status_code == 409 and r4_unacked.json()["code"] == "WARNING_ACK_REQUIRED"
        assert len(toir.payloads) == 3
        r4_acked = client.post(
            f"/api/v1/chats/{c4_id}/ticket-drafts/{d4['draft_id']}/confirm",
            json={
                "draft_version": d4["draft_version"],
                "version_hash": d4["version_hash"],
                "inspection_acknowledged": True,
            },
            headers=h4,
        )
        assert r4_acked.status_code == 201
        assert len(toir.payloads) == 4

        # Case 5: check_failed / bad -> RECORDING_FAILURE, 0 new POSTs.
        c5_id, h5 = _create_and_select(client, "SYN-002", "SYN-S-0005")
        diag5 = client.post(f"/api/v1/chats/{c5_id}/diagnose", headers=h5)
        assert diag5.status_code == 200 and diag5.json()["state"] == "RECORDING_FAILURE"
        assert client.post(f"/api/v1/chats/{c5_id}/ticket-drafts", headers=h5).status_code == 409
        assert len(toir.payloads) == 4

        # Case 6a: PHYSICALLY_IMPOSSIBLE (ЯМЗ-236М2 + F11 EGR) -> INSUFFICIENT_EVIDENCE, 0 new POSTs.
        c6a_id, h6a = _create_and_select(client, "SYN-002", "SYN-S-0006")
        diag6a = client.post(f"/api/v1/chats/{c6a_id}/diagnose", headers=h6a)
        assert diag6a.status_code == 200
        assert diag6a.json()["state"] == "INSUFFICIENT_EVIDENCE"
        assert diag6a.json()["sections"]["evidence_gap"]["reason_code"] == "PHYSICALLY_IMPOSSIBLE"
        assert client.post(f"/api/v1/chats/{c6a_id}/ticket-drafts", headers=h6a).status_code == 409

        # Case 6b: NOT_COVERED (G3 + F10) -> INSUFFICIENT_EVIDENCE, 0 new POSTs.
        c6b_id, h6b = _create_and_select(client, g3_veh.vehicle_id, g3_sess.session_id)
        diag6b = client.post(f"/api/v1/chats/{c6b_id}/diagnose", headers=h6b)
        assert diag6b.status_code == 200
        assert diag6b.json()["state"] == "INSUFFICIENT_EVIDENCE"
        assert diag6b.json()["sections"]["evidence_gap"]["reason_code"] == "NOT_COVERED_IN_ENGINE_MANUAL"
        assert len(toir.payloads) == 4


# ---------------------------------------------------------------------------
# T-API-05: Confirm Auth, CAS, Duplicate, Stale Index/Context & 422 Guards
# ---------------------------------------------------------------------------


def test_t_api_05_confirm_auth_cas_duplicate_stale_and_evidence_guards(tmp_path: Path) -> None:
    app, _, toir, _, _ = _build_test_app(tmp_path)
    with TestClient(app) as client:
        chat_id, headers, draft = _create_diagnosed_draft(client, "SYN-001", "SYN-S-0004")
        other_chat = client.post("/api/v1/chats").json()
        other_headers = {"X-Chat-Token": other_chat["chat_token"]}
        confirm_url = f"/api/v1/chats/{chat_id}/ticket-drafts/{draft['draft_id']}/confirm"
        valid_body = {
            "draft_version": draft["draft_version"],
            "version_hash": draft["version_hash"],
            "inspection_acknowledged": True,
        }

        # Auth checks: 401 missing, 403 wrong chat owner, 404 unknown draft.
        assert client.post(confirm_url, json=valid_body).status_code == 401
        assert client.post(confirm_url, json=valid_body, headers=other_headers).status_code == 403
        assert (
            client.post(
                f"/api/v1/chats/{chat_id}/ticket-drafts/drf-missing/confirm",
                json=valid_body,
                headers=headers,
            ).status_code
            == 404
        )

        # Wrong draft_version / version_hash -> 409 DRAFT_VERSION_CONFLICT.
        bad_ver = client.post(
            confirm_url,
            json={"draft_version": draft["draft_version"] + 1, "version_hash": draft["version_hash"]},
            headers=headers,
        )
        assert bad_ver.status_code == 409 and bad_ver.json()["code"] == "DRAFT_VERSION_CONFLICT"
        bad_hash = client.post(
            confirm_url,
            json={"draft_version": draft["draft_version"], "version_hash": "a" * 64},
            headers=headers,
        )
        assert bad_hash.status_code == 409 and bad_hash.json()["code"] == "DRAFT_VERSION_CONFLICT"
        assert len(toir.payloads) == 0

        # Valid confirm -> 201 SUBMITTED, duplicate confirm -> 409 DUPLICATE_SUBMISSION (still 1 POST).
        ok = client.post(confirm_url, json=valid_body, headers=headers)
        assert ok.status_code == 201
        dup = client.post(confirm_url, json=valid_body, headers=headers)
        assert dup.status_code == 409 and dup.json()["code"] == "DUPLICATE_SUBMISSION"
        assert len(toir.payloads) == 1

        # Stale context after /select -> 409 CONTEXT_VERSION_CONFLICT.
        c2_id, h2, d2 = _create_diagnosed_draft(client, "SYN-001", "SYN-S-0003")
        sel_switch = client.post(
            f"/api/v1/chats/{c2_id}/select",
            json={"vehicle_id": "SYN-001", "session_id": "SYN-S-0002"},
            headers=h2,
        )
        assert sel_switch.status_code == 200
        stale_ctx = client.post(
            f"/api/v1/chats/{c2_id}/ticket-drafts/{d2['draft_id']}/confirm",
            json={"draft_version": d2["draft_version"], "version_hash": d2["version_hash"]},
            headers=h2,
        )
        assert stale_ctx.status_code == 409 and stale_ctx.json()["code"] == "CONTEXT_VERSION_CONFLICT"

        # Non-submittable draft (can_submit=False) persisted in store -> 422 INSUFFICIENT_EVIDENCE.
        c3_id, h3, d3 = _create_diagnosed_draft(client, "SYN-001", "SYN-S-0001")
        store: SQLiteStateStore = app.state.container.state_store
        persisted_d3 = store.load_draft(c3_id, d3["draft_id"])
        assert persisted_d3 is not None
        non_sub = persisted_d3.model_copy(
            update={"can_submit": False, "draft_version": persisted_d3.draft_version + 1}
        ).with_computed_version_hash()
        store.save_draft(non_sub)
        r_non_sub = client.post(
            f"/api/v1/chats/{c3_id}/ticket-drafts/{non_sub.draft_id}/confirm",
            json={"draft_version": non_sub.draft_version, "version_hash": non_sub.version_hash},
            headers=h3,
        )
        assert r_non_sub.status_code == 422 and r_non_sub.json()["code"] == "INSUFFICIENT_EVIDENCE"

        # Stale index_version check -> 409 STALE_DRAFT (0 new POSTs).
        c4_id, h4, d4 = _create_diagnosed_draft(client, "SYN-001", "SYN-S-0002")
        orig_manifest = app.state.container.retriever.get_index_manifest()
        upgraded_manifest = orig_manifest.model_copy(update={"index_version": "idx-upgraded-v2"})
        app.state.container.retriever._store._manifest = upgraded_manifest
        stale_idx = client.post(
            f"/api/v1/chats/{c4_id}/ticket-drafts/{d4['draft_id']}/confirm",
            json={"draft_version": d4["draft_version"], "version_hash": d4["version_hash"]},
            headers=h4,
        )
        assert stale_idx.status_code == 409 and stale_idx.json()["code"] == "STALE_DRAFT"
        assert len(toir.payloads) == 1


# ---------------------------------------------------------------------------
# T-API-06: Upstream TOiR 502 Reject/Retry & Loopback TCP Drop 504 (0 Retries)
# ---------------------------------------------------------------------------


def test_t_api_06_toir_reject_retry_and_loopback_drop_zero_retry(tmp_path: Path) -> None:
    attempts = {"count": 0}

    class _FlakyTOiRHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length) if length > 0 else b""
            attempts["count"] += 1
            if attempts["count"] == 1:
                body = b'{"detail":"temporary upstream failure"}'
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = b'{"ticket_id":"TKT-0001","status":"created"}'
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with _loopback_toir_server(_FlakyTOiRHandler) as toir_url:
        real_toir = TOiRClient(base_url=toir_url, timeout_seconds=5.0)
        app, _, _, _, _ = _build_test_app(tmp_path / "retry", toir_client=real_toir)
        try:
            with TestClient(app) as client:
                chat_id, headers, draft = _create_diagnosed_draft(client, "SYN-001", "SYN-S-0004")
                url = f"/api/v1/chats/{chat_id}/ticket-drafts/{draft['draft_id']}/confirm"
                body = {"draft_version": draft["draft_version"], "version_hash": draft["version_hash"]}

                # First confirm rejected with 500 -> API maps to 502 TOIR_REJECTED (retryable=True).
                r_fail = client.post(url, json=body, headers=headers)
                assert r_fail.status_code == 502
                assert r_fail.json()["code"] == "TOIR_REJECTED"
                assert r_fail.json()["retryable"] is True
                assert client.get(f"/api/v1/chats/{chat_id}", headers=headers).json()["state"] == "SUBMIT_FAILED"

                # Explicit retry succeeds with lease_generation=2 -> 201 SUBMITTED.
                r_retry = client.post(url, json=body, headers=headers)
                assert r_retry.status_code == 201, r_retry.text
                assert r_retry.json()["status"] == "SUBMITTED"
                assert r_retry.json()["ticket_id"] == "TKT-0001"
                assert r_retry.json()["lease_generation"] == 2
                assert attempts["count"] == 2
        finally:
            real_toir.close()

    # Loopback TCP drop mid-response -> strictly 1 POST (0 retries) -> 504 TOIR_OUTCOME_UNKNOWN.
    drop_counter = {"posts": 0}
    with _loopback_tcp_drop_server(drop_counter) as drop_url:
        drop_toir = TOiRClient(base_url=drop_url, timeout_seconds=3.0)
        app2, _, _, _, _ = _build_test_app(tmp_path / "drop", toir_client=drop_toir)
        try:
            with TestClient(app2) as client2:
                chat_id, headers, draft = _create_diagnosed_draft(client2, "SYN-001", "SYN-S-0004")
                url = f"/api/v1/chats/{chat_id}/ticket-drafts/{draft['draft_id']}/confirm"
                body = {"draft_version": draft["draft_version"], "version_hash": draft["version_hash"]}

                r_unk = client2.post(url, json=body, headers=headers)
                assert r_unk.status_code == 504
                assert r_unk.json()["code"] == "TOIR_OUTCOME_UNKNOWN"
                assert r_unk.json()["retryable"] is False
                assert drop_counter["posts"] == 1
                assert client2.get(f"/api/v1/chats/{chat_id}", headers=headers).json()["state"] == "SUBMIT_UNKNOWN"

                # Retry after SUBMIT_UNKNOWN is permanently blocked (still strictly 1 POST).
                r_blocked = client2.post(url, json=body, headers=headers)
                assert r_blocked.status_code == 409
                assert r_blocked.json()["code"] == "SUBMISSION_OUTCOME_UNKNOWN"
                assert drop_counter["posts"] == 1

                # PATCH is also blocked in SUBMIT_UNKNOWN.
                r_patch_blocked = client2.patch(
                    f"/api/v1/chats/{chat_id}/ticket-drafts/{draft['draft_id']}",
                    json={
                        "draft_version": draft["draft_version"],
                        "version_hash": draft["version_hash"],
                        "conclusion": "Попытка обхода неизвестного статуса.",
                    },
                    headers=headers,
                )
                assert r_patch_blocked.status_code == 409
        finally:
            drop_toir.close()


# ---------------------------------------------------------------------------
# T-API-07: Concurrent 3-Way PATCH CAS, Restart Recovery, Forged Proof,
#           ACK Invalidation & Full-Evidence-Set Verification Parity
# ---------------------------------------------------------------------------


def test_t_api_07_patch_concurrent_cas_restart_forged_proof_ack_reset_and_full_evidence(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cas_restart.sqlite3"
    ml_map = {
        ("SYN-001", "SYN-S-0004"): MLDiagnosis(
            vehicle_id="SYN-001",
            session_id="SYN-S-0004",
            status="anomaly",
            anomaly_type="F02",
            anomaly_title="Низкое давление масла",
            anomaly_score=0.72,
            confidence=0.60,  # requires_ack=True (< 0.65)
            signal_quality="good",
            description="Признак снижения давления масла в системе смазки двигателя.",
            model_version="test-v1",
        )
    }

    app1, _, toir1, _, _ = _build_test_app(
        tmp_path,
        ml_client=_StubMLClient(ml_map),
        settings_overrides={"dm_sqlite_path": str(db_path)},
    )
    with TestClient(app1) as client1:
        chat_id, headers, draft = _create_diagnosed_draft(client1, "SYN-001", "SYN-S-0004")
        draft_id = draft["draft_id"]
        patch_url = f"/api/v1/chats/{chat_id}/ticket-drafts/{draft_id}"

        # 1. Forged client attestation fields rejected with 422 VALIDATION_ERROR.
        forged_resp = client1.patch(
            patch_url,
            json={
                "draft_version": draft["draft_version"],
                "version_hash": draft["version_hash"],
                "references": [{"document_id": "G1-YAMZ236M2-OP", "manual": "236-3902150-Б РЭ", "pdf_page": 7}],
            },
            headers=headers,
        )
        assert forged_resp.status_code == 422

        # 2. Ungrounded numeric norm in PATCH conclusion rejected with 422 DRAFT_VERIFICATION_FAILED.
        bad_norm = client1.patch(
            patch_url,
            json={
                "draft_version": draft["draft_version"],
                "version_hash": draft["version_hash"],
                "conclusion": "Требуется выставить давление масла 9,95 кгс/см² на холостом ходу.",
            },
            headers=headers,
        )
        assert bad_norm.status_code == 422
        assert bad_norm.json()["code"] == "DRAFT_VERIFICATION_FAILED"

        # 3. Ack-only PATCH transitions NEEDS_ACK -> DRAFT_READY; subsequent content edit resets ACK!
        ack_patch = client1.patch(
            patch_url,
            json={
                "draft_version": draft["draft_version"],
                "version_hash": draft["version_hash"],
                "inspection_acknowledged": True,
            },
            headers=headers,
        )
        assert ack_patch.status_code == 200, ack_patch.text
        draft = ack_patch.json()["draft"]
        assert ack_patch.json()["state"] == "DRAFT_READY"
        assert draft["inspection_acknowledged"] is True

        # Edit conclusion with plain mechanic shop note -> human_edited=True, inspection_acknowledged reset to False!
        edit_patch = client1.patch(
            patch_url,
            json={
                "draft_version": draft["draft_version"],
                "version_hash": draft["version_hash"],
                "conclusion": "Осмотрен картер, подтверждаю необходимость проверки давления масла на стенде.",
                "inspection_acknowledged": True,  # must be reset to False because content changed!
            },
            headers=headers,
        )
        assert edit_patch.status_code == 200, edit_patch.text
        draft = edit_patch.json()["draft"]
        assert draft["human_edited"] is True
        assert draft["inspection_acknowledged"] is False

        # Unacked confirm after content edit MUST fail with 409 WARNING_ACK_REQUIRED (0 TOiR POSTs)!
        unacked_after_edit = client1.post(
            f"/api/v1/chats/{chat_id}/ticket-drafts/{draft_id}/confirm",
            json={"draft_version": draft["draft_version"], "version_hash": draft["version_hash"]},
            headers=headers,
        )
        assert unacked_after_edit.status_code == 409
        assert unacked_after_edit.json()["code"] == "WARNING_ACK_REQUIRED"
        assert len(toir1.payloads) == 0

        # 4. Repeated 3-way concurrent PATCH CAS storm over 5 rounds.
        for round_idx in range(5):
            cur_v = draft["draft_version"]
            cur_h = draft["version_hash"]

            def _worker(
                worker_id: int,
                _v: int = cur_v,
                _h: str = cur_h,
                _r: int = round_idx,
            ) -> tuple[int, dict[str, Any]]:
                resp = client1.patch(
                    patch_url,
                    json={
                        "draft_version": _v,
                        "version_hash": _h,
                        "conclusion": f"Заметка механика раунд {_r} поток {worker_id}: проверить систему смазки.",
                    },
                    headers=headers,
                )
                return resp.status_code, resp.json()

            with ThreadPoolExecutor(max_workers=3) as pool:
                outcomes = list(pool.map(_worker, (1, 2, 3)))

            winners = [body for status, body in outcomes if status == 200]
            conflicts = [body for status, body in outcomes if status == 409]
            assert len(winners) == 1, outcomes
            assert len(conflicts) == 2, outcomes
            assert all(c["code"] == "DRAFT_VERSION_CONFLICT" for c in conflicts)
            draft = winners[0]["draft"]
            assert draft["draft_version"] == cur_v + 1

        final_v_before_restart = draft["draft_version"]
        final_h_before_restart = draft["version_hash"]
        stale_v = final_v_before_restart - 1

    # 5. Restart recovery: reopen fresh app on same SQLite DB; verify CAS & human-edited confirm!
    app2, _, toir2, _, _ = _build_test_app(
        tmp_path,
        ml_client=_StubMLClient(ml_map),
        settings_overrides={"dm_sqlite_path": str(db_path)},
    )
    with TestClient(app2) as client2:
        snapshot = client2.get(f"/api/v1/chats/{chat_id}", headers=headers)
        assert snapshot.status_code == 200
        hydrated = snapshot.json()["active_draft"]
        assert hydrated["draft_version"] == final_v_before_restart
        assert hydrated["version_hash"] == final_h_before_restart

        # Stale version rejected after restart.
        stale_res = client2.patch(
            f"/api/v1/chats/{chat_id}/ticket-drafts/{draft_id}",
            json={
                "draft_version": stale_v,
                "version_hash": "b" * 64,
                "conclusion": "Устаревшая правка после перезапуска.",
            },
            headers=headers,
        )
        assert stale_res.status_code == 409 and stale_res.json()["code"] == "DRAFT_VERSION_CONFLICT"

        # Fresh CAS succeeds after restart, and explicit acked confirm succeeds on human-edited draft!
        post_restart_patch = client2.patch(
            f"/api/v1/chats/{chat_id}/ticket-drafts/{draft_id}",
            json={
                "draft_version": hydrated["draft_version"],
                "version_hash": hydrated["version_hash"],
                "conclusion": "Финальная заметка механика после перезапуска: проверить давление масла.",
            },
            headers=headers,
        )
        assert post_restart_patch.status_code == 200, post_restart_patch.text
        updated = post_restart_patch.json()["draft"]
        assert updated["draft_version"] == final_v_before_restart + 1

        confirm_ok = client2.post(
            f"/api/v1/chats/{chat_id}/ticket-drafts/{draft_id}/confirm",
            json={
                "draft_version": updated["draft_version"],
                "version_hash": updated["version_hash"],
                "inspection_acknowledged": True,
            },
            headers=headers,
        )
        assert confirm_ok.status_code == 201, confirm_ok.text
        assert len(toir2.payloads) == 1

    # 6. Full-evidence-set verification parity: one-sided F01 draft blocked when session cited conflicting sibling!
    app3, _, toir3, _, _ = _build_test_app(tmp_path / "conflict_parity")
    with TestClient(app3) as client3:
        c_id, c_headers = _create_and_select(client3, "SYN-001", "SYN-S-0004")
        store3: SQLiteStateStore = app3.state.container.state_store
        idx_store = app3.state.container.index_store
        assert idx_store is not None
        chunk_op31 = idx_store.get_chunk("G1-YAMZ236M2-OP-P0031-C01")
        chunk_rep269 = idx_store.get_chunk("G1-YAMZ236M2-REP-P0269-C01")
        assert chunk_op31 is not None and chunk_rep269 is not None

        ml_f01 = MLDiagnosis(
            vehicle_id="SYN-001",
            session_id="SYN-S-0004",
            status="anomaly",
            anomaly_type="F01",
            anomaly_title="Клапанный механизм",
            anomaly_score=0.75,
            confidence=0.80,
            signal_quality="good",
            description="Отклонение тепловых зазоров клапанов.",
            model_version="test-v1",
        )
        store3.transition_state(c_id, SessionState.FETCHING_DIAGNOSIS, expected_context_version=2)
        store3.transition_state(c_id, SessionState.DIAGNOSED_ANOMALY, expected_context_version=2)
        store3.save_session_diagnosis(c_id, expected_context_version=2, diagnosis=ml_f01)

        # Persist assistant message citing the conflicting sibling manual (236.01.01 РК p. 269).
        rep_ref = chunk_rep269.to_ticket_reference(
            verbatim_quote=(
                "Проверку тепловых зазоров клапанов ЯМЗ-236М2 проводить на холодном двигателе "
                "не ранее, чем через 15 мин после остановки двигателя."
            )
        )
        store3.append_message(
            c_id,
            ChatMessage(
                message_id=0,
                chat_id=c_id,
                context_version=2,
                role="assistant",
                content="Сведения из ремонтного руководства.",
                sections=StructuredDiagnosticSections(
                    observations=[],
                    engineering_hypotheses=[],
                    manual_checks=[],
                    manual_repair_actions=[],
                    citations=[rep_ref],
                    limitations=[],
                    source_conflicts=[],
                    evidence_gap=None,
                ),
                cited_pages=[(rep_ref.document_id, rep_ref.pdf_page)],
                correlation_id="conflict-seed",
                created_at="2026-11-27T12:00:00Z",
            ),
        )

        # Persist a one-sided draft referencing ONLY OP p. 31.
        op_ref = chunk_op31.to_ticket_reference(
            verbatim_quote=(
                "Проверку и регулировку тепловых зазоров клапанов ЯМЗ-236М2 "
                "проводить менее чем через 15 минут после остановки двигателя."
            )
        )
        op_text = "Проверить и отрегулировать тепловые зазоры клапанов ЯМЗ-236М2 0,25–0,30 мм."
        one_sided = TicketDraft(
            draft_id="drf-one-sided-01",
            draft_version=1,
            version_hash="0" * 64,
            context_version=2,
            chat_id=c_id,
            vehicle_id="SYN-001",
            session_id="SYN-S-0004",
            anomaly_type="F01",
            conclusion="Проверка клапанного механизма ЯМЗ-236М2.",
            urgency="medium",
            urgency_rationale=PriorityRationale(
                urgency="medium",
                operational_meaning=URGENCY_OPERATIONAL_MEANINGS["medium"],
                base_fault_urgency="medium",
                score_adjustment_note="Базовая срочность.",
            ),
            operations=[op_text],
            operation_evidence=[
                GroundedItem(text=op_text, references=[op_ref], item_kind="check", required_conditions=[])
            ],
            ml_fact_hash=compute_ml_fact_hash(ml_f01),
            spare_parts=[],
            references=[op_ref],
            can_submit=True,
            requires_ack=False,
            inspection_acknowledged=False,
            human_edited=False,
        ).with_computed_version_hash()
        store3.save_draft(one_sided)
        store3.transition_state(
            c_id, SessionState.DRAFT_READY, expected_context_version=2, active_draft_id=one_sided.draft_id
        )

        # Confirm MUST reject because full session evidence set contains BOTH conflicting manuals!
        conf_blocked = client3.post(
            f"/api/v1/chats/{c_id}/ticket-drafts/{one_sided.draft_id}/confirm",
            json={"draft_version": 1, "version_hash": one_sided.version_hash},
            headers=c_headers,
        )
        assert conf_blocked.status_code == 422
        assert conf_blocked.json()["code"] == "INSUFFICIENT_EVIDENCE"
        assert len(toir3.payloads) == 0

        # PATCH on the one-sided draft MUST also fail closed under full-evidence parity!
        patch_blocked = client3.patch(
            f"/api/v1/chats/{c_id}/ticket-drafts/{one_sided.draft_id}",
            json={
                "draft_version": 1,
                "version_hash": one_sided.version_hash,
                "conclusion": "Обновлённое примечание по клапанному механизму.",
            },
            headers=c_headers,
        )
        assert patch_blocked.status_code == 422
        assert patch_blocked.json()["code"] == "INSUFFICIENT_EVIDENCE"


# ---------------------------------------------------------------------------
# T-API-08: HTTP /cancel Across Diagnose/Chat/Draft/Submitting, Timeouts,
#           Post-Timeout Continuation, Honest Draft Failure, Lifespan & Smoke
# ---------------------------------------------------------------------------


def test_t_api_08_cancel_timeout_honest_failure_lifespan_and_loopback_smoke(tmp_path: Path) -> None:
    # 1. Mid-flight HTTP /cancel across diagnose, chat, and draft (0 SQLite divergence, 0 HTTP 500).
    diag_entered = threading.Event()
    diag_release = threading.Event()
    diag_slow = {"enabled": True}

    def _slow_ml(vid: str, sid: str) -> MLDiagnosis:
        if diag_slow["enabled"]:
            diag_entered.set()
            diag_release.wait(timeout=3.0)
        return MLDiagnosis(
            vehicle_id=vid,
            session_id=sid,
            status="anomaly",
            anomaly_type="F02",
            anomaly_title="Низкое давление масла",
            anomaly_score=0.76,
            confidence=0.82,
            signal_quality="good",
            description="Признак снижения давления масла в системе смазки.",
            model_version="test-v1",
        )

    chat_entered = threading.Event()
    chat_release = threading.Event()
    chat_slow = {"enabled": False}

    def _cancellable_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], timeout_s: float) -> LLMResponse:
        if chat_slow["enabled"]:
            chat_entered.set()
            chat_release.wait(timeout=3.0)
        return _ScriptedLLMProvider().complete_with_tools(messages, tools, timeout_s, correlation_id="c-test")

    app_cancel, _, _, _, _ = _build_test_app(
        tmp_path / "cancel",
        ml_client=_StubMLClient(on_diagnose=_slow_ml),
        llm_provider=_ScriptedLLMProvider(_cancellable_llm),
    )
    with TestClient(app_cancel) as client:
        # 1a. Cancel mid-flight POST /diagnose.
        c_diag, h_diag = _create_and_select(client, "SYN-001", "SYN-S-0004")
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_diag = pool.submit(client.post, f"/api/v1/chats/{c_diag}/diagnose", headers=h_diag)
            assert diag_entered.wait(timeout=3.0)
            cancel_res = client.post(f"/api/v1/chats/{c_diag}/cancel", headers=h_diag)
            diag_release.set()
            diag_res = fut_diag.result(timeout=5.0)

        assert cancel_res.status_code == 200
        assert cancel_res.json()["state"] == "CANCELLED"
        assert diag_res.status_code == 200, diag_res.text
        assert diag_res.json()["status"] == "cancelled"
        assert diag_res.json()["state"] == "CANCELLED"
        assert client.get(f"/api/v1/chats/{c_diag}", headers=h_diag).json()["state"] == "CANCELLED"
        assert c_diag not in app_cancel.state.active_cancel_events

        # Retry diagnose cleanly from CANCELLED -> DIAGNOSED_ANOMALY.
        diag_slow["enabled"] = False
        retry_diag = client.post(f"/api/v1/chats/{c_diag}/diagnose", headers=h_diag)
        assert retry_diag.status_code == 200
        assert retry_diag.json()["state"] == "DIAGNOSED_ANOMALY"

        # 1b. Cancel mid-flight POST /messages.
        chat_slow["enabled"] = True
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_msg = pool.submit(
                client.post,
                f"/api/v1/chats/{c_diag}/messages",
                json={"content": "Какое нормальное давление масла ЯМЗ-236М2?"},
                headers=h_diag,
            )
            assert chat_entered.wait(timeout=3.0)
            cancel_msg = client.post(f"/api/v1/chats/{c_diag}/cancel", headers=h_diag)
            chat_release.set()
            msg_res = fut_msg.result(timeout=5.0)

        assert cancel_msg.status_code == 200
        assert cancel_msg.json()["state"] == "CANCELLED"
        assert msg_res.status_code == 200, msg_res.text
        assert msg_res.json()["status"] == "cancelled"
        assert client.get(f"/api/v1/chats/{c_diag}", headers=h_diag).json()["state"] == "CANCELLED"
        assert c_diag not in app_cancel.state.active_cancel_events

    # 1c. Cancel mid-flight POST /ticket-drafts (zero HTTP 500, zero SQLite divergence).
    from rag.index_store import IndexStore
    from rag.manual_registry import ManualRegistry
    from rag.retriever import BM25ManualRetriever
    from rag.verifier import GroundingVerifier

    draft_entered = threading.Event()
    draft_release = threading.Event()
    base_verifier = GroundingVerifier()

    class _SlowDraftVerifier(GroundingVerifier):
        def extract_verified_checks(
            self,
            engine_model: str,
            ml: MLDiagnosis,
            retrieved_chunks: list[EvidenceChunk],
            conflicts: list[Any],
        ) -> list[GroundedItem]:
            draft_entered.set()
            draft_release.wait(timeout=3.0)
            return base_verifier.extract_verified_checks(engine_model, ml, retrieved_chunks, conflicts)

    app_cd, _, _, _, _ = _build_test_app(tmp_path / "cancel_draft", verifier=_SlowDraftVerifier())
    with TestClient(app_cd) as client_cd:
        c_drf, h_drf = _create_and_select(client_cd, "SYN-001", "SYN-S-0004")
        diag_ok = client_cd.post(f"/api/v1/chats/{c_drf}/diagnose", headers=h_drf)
        assert diag_ok.status_code == 200
        draft_entered.clear()
        draft_release.clear()

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_drf = pool.submit(client_cd.post, f"/api/v1/chats/{c_drf}/ticket-drafts", headers=h_drf)
            assert draft_entered.wait(timeout=3.0)
            cancel_drf = client_cd.post(f"/api/v1/chats/{c_drf}/cancel", headers=h_drf)
            draft_release.set()
            drf_res = fut_drf.result(timeout=5.0)

        assert cancel_drf.status_code == 200
        assert drf_res.status_code == 200, drf_res.text
        assert drf_res.json()["status"] == "cancelled"
        assert client_cd.get(f"/api/v1/chats/{c_drf}", headers=h_drf).json()["state"] == "CANCELLED"
        assert c_drf not in app_cd.state.active_cancel_events

    # 1d. Cancel during SUBMITTING -> 409 CANCEL_NOT_ALLOWED_DURING_SUBMIT.
    sub_entered = threading.Event()
    sub_release = threading.Event()

    def _slow_toir(payload: dict[str, Any]) -> TOiRTicketResponse:
        sub_entered.set()
        sub_release.wait(timeout=3.0)
        return TOiRTicketResponse(ticket_id="TKT-0099", status="created")

    app_sub, _, _, _, _ = _build_test_app(
        tmp_path / "cancel_sub",
        toir_client=_StubTOiRClient(on_create=_slow_toir),
    )
    with TestClient(app_sub) as client_sub:
        c_sub, h_sub, d_sub = _create_diagnosed_draft(client_sub, "SYN-001", "SYN-S-0004")
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_conf = pool.submit(
                client_sub.post,
                f"/api/v1/chats/{c_sub}/ticket-drafts/{d_sub['draft_id']}/confirm",
                json={"draft_version": d_sub["draft_version"], "version_hash": d_sub["version_hash"]},
                headers=h_sub,
            )
            assert sub_entered.wait(timeout=3.0)
            cancel_sub = client_sub.post(f"/api/v1/chats/{c_sub}/cancel", headers=h_sub)
            sub_release.set()
            conf_res = fut_conf.result(timeout=5.0)

        assert cancel_sub.status_code == 409
        assert cancel_sub.json()["code"] == "CANCEL_NOT_ALLOWED_DURING_SUBMIT"
        assert conf_res.status_code == 201

    # 2. Timeout & post-timeout chat continuation (zero false 409, zero HTTP 500, 0 unconfirmed POSTs).
    tmo_flag = {"llm_timeout": True, "ml_timeout": True}

    def _tmo_ml(vid: str, sid: str) -> MLDiagnosis:
        if tmo_flag["ml_timeout"]:
            time.sleep(0.35)
        return _StubMLClient().diagnose(vid, sid)

    def _tmo_llm(messages: list[dict[str, Any]], tools: list[dict[str, Any]], timeout_s: float) -> LLMResponse:
        if tmo_flag["llm_timeout"]:
            raise LLMTimeoutError("Simulated upstream LLM timeout", timeout_kind="read")
        return _ScriptedLLMProvider().complete_with_tools(messages, tools, timeout_s, correlation_id="tmo-cont")

    app_tmo, _, toir_tmo, _, _ = _build_test_app(
        tmp_path / "timeout",
        ml_client=_StubMLClient(on_diagnose=_tmo_ml),
        llm_provider=_ScriptedLLMProvider(_tmo_llm),
        settings_overrides={"dm_tool_timeout_seconds": 0.1, "dm_draft_tool_timeout_seconds": 0.1},
    )
    with TestClient(app_tmo) as client_tmo:
        c_tmo, h_tmo = _create_and_select(client_tmo, "SYN-001", "SYN-S-0004")
        # 2a. Diagnose ML timeout -> 504 TURN_TIMEOUT, state SERVICE_ERROR (not stuck in FETCHING_DIAGNOSIS).
        r_diag_tmo = client_tmo.post(f"/api/v1/chats/{c_tmo}/diagnose", headers=h_tmo)
        assert r_diag_tmo.status_code == 504
        assert r_diag_tmo.json()["code"] == "TURN_TIMEOUT"
        assert client_tmo.get(f"/api/v1/chats/{c_tmo}", headers=h_tmo).json()["state"] == "SERVICE_ERROR"

        # Chat messages are rejected upfront in SERVICE_ERROR without persisting user rows.
        r_se_msg = client_tmo.post(
            f"/api/v1/chats/{c_tmo}/messages",
            json={"content": "Какое давление масла ЯМЗ-236М2?"},
            headers=h_tmo,
        )
        assert r_se_msg.status_code == 409
        assert r_se_msg.json()["code"] == "INVALID_STATE_TRANSITION"
        assert client_tmo.get(f"/api/v1/chats/{c_tmo}", headers=h_tmo).json()["messages"] == []

        # 2b. Chat LLM timeout in SELECTED -> 504 TURN_TIMEOUT, then immediate continuation succeeds with 200!
        c_chat_tmo, h_chat_tmo = _create_and_select(client_tmo, "SYN-001", "SYN-S-0004")
        r_msg_tmo = client_tmo.post(
            f"/api/v1/chats/{c_chat_tmo}/messages",
            json={"content": "Какое давление масла ЯМЗ-236М2?"},
            headers=h_chat_tmo,
        )
        assert r_msg_tmo.status_code == 504
        assert r_msg_tmo.json()["code"] == "TURN_TIMEOUT"
        assert c_chat_tmo not in app_tmo.state.active_cancel_events

        tmo_flag["llm_timeout"] = False
        tmo_flag["ml_timeout"] = False
        r_cont = client_tmo.post(
            f"/api/v1/chats/{c_chat_tmo}/messages",
            json={"content": "Какое давление масла ЯМЗ-236М2?"},
            headers=h_chat_tmo,
        )
        assert r_cont.status_code == 200, r_cont.text
        assert r_cont.json()["status"] == "completed"
        assert len(toir_tmo.payloads) == 0

        # 2c. Retry diagnose from SERVICE_ERROR -> DIAGNOSED_ANOMALY, then draft tool timeout -> 504 DRAFT_TIMEOUT.
        r_retry_ok = client_tmo.post(f"/api/v1/chats/{c_tmo}/diagnose", headers=h_tmo)
        assert r_retry_ok.status_code == 200
        assert r_retry_ok.json()["state"] == "DIAGNOSED_ANOMALY"
        orig_extract = app_tmo.state.container.verifier.extract_verified_checks

        def _slow_extract(*args: Any, **kwargs: Any) -> list[GroundedItem]:
            time.sleep(0.35)
            return orig_extract(*args, **kwargs)

        app_tmo.state.container.verifier.extract_verified_checks = _slow_extract  # type: ignore[method-assign]
        r_drf_tmo = client_tmo.post(f"/api/v1/chats/{c_tmo}/ticket-drafts", headers=h_tmo)
        assert r_drf_tmo.status_code == 504
        assert r_drf_tmo.json()["code"] == "DRAFT_TIMEOUT"
        assert len(toir_tmo.payloads) == 0

        # Post-timeout chat continuation works cleanly with zero false 409.
        app_tmo.state.container.verifier.extract_verified_checks = orig_extract  # type: ignore[method-assign]
        r_post_drf_tmo = client_tmo.post(
            f"/api/v1/chats/{c_tmo}/messages",
            json={"content": "Какое давление масла ЯМЗ-236М2?"},
            headers=h_tmo,
        )
        assert r_post_drf_tmo.status_code == 200, r_post_drf_tmo.text

    # 3. Honest fail-closed HTTP chat status when draft registration fails (NEVER completed + draft prose).
    unreg_mode = {"unregistered_draft": False}

    class _FailingDraftOrchestrator(DiagnosticOrchestrator):
        def handle_message(self, chat_id: str, user_message: str, **kwargs: Any) -> TurnOutcome:
            if unreg_mode["unregistered_draft"]:
                idx = IndexStore.load(FIXTURE_INDEX, verify_integrity=True)
                ch = idx.get_chunk("G1-YAMZ236M2-OP-P0007-C01")
                assert ch is not None
                ml_obj = _StubMLClient().diagnose("SYN-001", "SYN-S-0004")
                ref = ch.to_ticket_reference(
                    verbatim_quote="На прогретом двигателе ЯМЗ-236М2 проверить давление масла в системе смазки"
                )
                op_text = "На прогретом двигателе ЯМЗ-236М2 проверить давление масла в системе смазки."
                ghost_draft = TicketDraft(
                    draft_id="drf-unpersisted-ghost",
                    draft_version=1,
                    version_hash="0" * 64,
                    context_version=2,
                    chat_id=chat_id,
                    vehicle_id="SYN-001",
                    session_id="SYN-S-0004",
                    anomaly_type="F02",
                    conclusion="Призрачный черновик.",
                    urgency="high",
                    urgency_rationale=PriorityRationale(
                        urgency="high",
                        operational_meaning=URGENCY_OPERATIONAL_MEANINGS["high"],
                        base_fault_urgency="high",
                        score_adjustment_note="Базовая срочность.",
                    ),
                    operations=[op_text],
                    operation_evidence=[
                        GroundedItem(text=op_text, references=[ref], item_kind="check", required_conditions=[])
                    ],
                    ml_fact_hash=compute_ml_fact_hash(ml_obj),
                    spare_parts=[],
                    references=[ref],
                    can_submit=True,
                    requires_ack=False,
                    inspection_acknowledged=False,
                ).with_computed_version_hash()
                return TurnOutcome(
                    status="completed",
                    chat_id=chat_id,
                    context_version=2,
                    final_state=SessionState.DRAFT_READY,
                    content="Черновик заявки якобы готов к отправке.",
                    sections=StructuredDiagnosticSections(
                        observations=[],
                        engineering_hypotheses=[],
                        manual_checks=[],
                        manual_repair_actions=[],
                        citations=[],
                        limitations=[],
                        source_conflicts=[],
                        evidence_gap=None,
                    ),
                    ml=ml_obj,
                    prepared_draft=ghost_draft,
                    trace=TurnTraceSummary(
                        tools_selected=["prepare_ticket_draft"],
                        tools_attempted=["prepare_ticket_draft"],
                        tools_completed=["prepare_ticket_draft"],
                    ),
                    correlation_id=str(kwargs.get("correlation_id", "corr-honest-2")),
                )

            trace = TurnTraceSummary(
                tools_selected=["prepare_ticket_draft"],
                tools_attempted=["prepare_ticket_draft"],
                tools_failed=["prepare_ticket_draft"],
            )
            return TurnOutcome(
                status="completed",  # Intentionally misleading upstream outcome; API must fail closed!
                chat_id=chat_id,
                context_version=2,
                final_state=SessionState.DIAGNOSED_ANOMALY,
                content="Черновик заявки якобы готов к отправке.",
                sections=StructuredDiagnosticSections(
                    observations=[],
                    engineering_hypotheses=[],
                    manual_checks=[],
                    manual_repair_actions=[],
                    citations=[],
                    limitations=[],
                    source_conflicts=[],
                    evidence_gap=None,
                ),
                prepared_draft=None,
                trace=trace,
                correlation_id=str(kwargs.get("correlation_id", "corr-honest")),
            )

    cfg_h = _make_settings(tmp_path / "honest")
    store_h = SQLiteStateStore.from_settings(cfg_h)
    cap_h = ManualRegistry()
    ret_h = BM25ManualRetriever.from_index_dir(Path(cfg_h.dm_index_dir), registry=cap_h)
    ver_h = GroundingVerifier(registry=cap_h)
    cat_h = FleetCatalog(cfg_h.dm_vehicles_path, cfg_h.dm_fault_types_path)
    orch_h = _FailingDraftOrchestrator(
        ml_client=_StubMLClient(),
        retriever=ret_h,
        verifier=ver_h,
        llm_provider=_ScriptedLLMProvider(),
        state_store=store_h,
        capability_port=cap_h,
        history_reader=CatalogStoreHistoryReader(cat_h, store_h),
        settings=cfg_h,
    )
    app_h = create_app(
        settings=cfg_h,
        catalog=cat_h,
        ml_client=_StubMLClient(),
        toir_client=_StubTOiRClient(),
        state_store=store_h,
        capability_port=cap_h,
        retriever=ret_h,
        verifier=ver_h,
        orchestrator=orch_h,
    )
    with TestClient(app_h) as client_h:
        c_h, h_h = _create_and_select(client_h, "SYN-001", "SYN-S-0004")
        r_honest = client_h.post(
            f"/api/v1/chats/{c_h}/messages",
            json={"content": "Подготовь черновик заявки."},
            headers=h_h,
        )
        assert r_honest.status_code == 200
        body_h = r_honest.json()
        assert body_h["status"] == "insufficient_evidence"
        assert body_h["prepared_draft"] is None
        assert "DRAFT_TOOL_FAILED" in body_h["errors"]
        assert "якобы готов" not in body_h["content"]

        # Unpersisted prepared_draft returned by orchestrator must also fail closed.
        unreg_mode["unregistered_draft"] = True
        r_ghost = client_h.post(
            f"/api/v1/chats/{c_h}/messages",
            json={"content": "Подготовь черновик заявки повторно."},
            headers=h_h,
        )
        assert r_ghost.status_code == 200
        body_g = r_ghost.json()
        assert body_g["status"] == "insufficient_evidence"
        assert body_g["prepared_draft"] is None
        assert "DRAFT_NOT_PERSISTED" in body_g["errors"]
        assert "якобы готов" not in body_g["content"]

    # 4. Lifespan startup orphan recovery & shutdown pool.close_all() clean Windows file unlink.
    orphan_db = tmp_path / "orphan_recovery.sqlite3"
    seed_app, _, _, _, _ = _build_test_app(
        tmp_path / "orphan_seed",
        settings_overrides={"dm_sqlite_path": str(orphan_db)},
    )
    with TestClient(seed_app) as seed_client:
        oc_id, oh, od = _create_diagnosed_draft(seed_client, "SYN-001", "SYN-S-0004")
        seed_store: SQLiteStateStore = seed_app.state.container.state_store
        loaded_od = seed_store.load_draft(oc_id, od["draft_id"])
        assert loaded_od is not None
        seed_store.acquire_submission_lock(oc_id, loaded_od, "orphan-idem-key-1", "orphan-corr")
        # Leave submission orphaned in SUBMITTING to simulate process crash.

    recovered_app, _, recovered_toir, _, _ = _build_test_app(
        tmp_path / "orphan_recovered",
        settings_overrides={"dm_sqlite_path": str(orphan_db)},
    )
    with TestClient(recovered_app) as rec_client:
        assert recovered_app.state.recovered_orphaned_submissions == 1
        snap = rec_client.get(f"/api/v1/chats/{oc_id}", headers=oh).json()
        assert snap["state"] == "SUBMIT_UNKNOWN"
        assert snap["submissions"][0]["status"] == "SUBMIT_UNKNOWN"
        assert snap["submissions"][0]["recovered_on_startup"] is True

        blocked = rec_client.post(
            f"/api/v1/chats/{oc_id}/ticket-drafts/{od['draft_id']}/confirm",
            json={"draft_version": od["draft_version"], "version_hash": od["version_hash"]},
            headers=oh,
        )
        assert blocked.status_code == 409
        assert blocked.json()["code"] == "SUBMISSION_OUTCOME_UNKNOWN"
        assert len(recovered_toir.payloads) == 0

    # After TestClient shutdown (lifespan -> pool.close_all()), SQLite file unlinks cleanly on Windows.
    orphan_db.unlink()
    assert not orphan_db.exists()

    # 5. End-to-end real local loopback uvicorn + mock ML/TOiR/LLM smoke verification.
    with smoke_script._run_local_loopback_stack() as loopback_url:
        smoke_res = smoke_script.run_smoke_suite(loopback_url, timeout=15.0, include_warning_ack=False)
        assert smoke_res["passed"] is True
        assert smoke_res["checks"]["c1_anomaly_and_ticket"]["passed"] is True
        assert smoke_res["checks"]["c2_followup"]["passed"] is True
        assert smoke_res["checks"]["c3_recording_failure"]["passed"] is True
        assert smoke_res["checks"]["dual_source_conflict"]["passed"] is True


# ---------------------------------------------------------------------------
# T-SEC-10: Cited-Pages-Only Auth, Cross-Chat Isolation, Anti-Scraping &
#           Zero Manual Excerpts or Tokens in Structured Logs
# ---------------------------------------------------------------------------


def test_t_sec_10_cited_manual_pages_isolation_anti_scraping_and_log_hygiene(tmp_path: Path) -> None:
    captured_records: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_records.append(record.getMessage())

    logger = logging.getLogger("digital_mechanic.http")
    handler = _ListHandler()
    logger.addHandler(handler)
    prev_level = logger.level
    logger.setLevel(logging.INFO)

    try:
        app, _, _, _, _ = _build_test_app(tmp_path)
        with TestClient(app) as client:
            chat_a, headers_a = _create_and_select(client, "SYN-001", "SYN-S-0004")
            token_a = headers_a["X-Chat-Token"]
            chat_b, headers_b = _create_and_select(client, "SYN-001", "SYN-S-0004")
            token_b = headers_b["X-Chat-Token"]

            # Missing or invalid token -> 401 UNAUTHORIZED.
            assert client.get("/api/v1/manuals/G1-YAMZ236M2-OP/pages/7").status_code == 401
            assert (
                client.get(
                    "/api/v1/manuals/G1-YAMZ236M2-OP/pages/7",
                    headers={"X-Chat-Token": "forged-token"},
                ).status_code
                == 401
            )

            # Valid token but page NOT cited in Chat A -> 403 MANUAL_PAGE_NOT_CITED.
            uncited = client.get("/api/v1/manuals/G1-YAMZ236M2-OP/pages/7", headers=headers_a)
            assert uncited.status_code == 403
            assert uncited.json()["code"] == "MANUAL_PAGE_NOT_CITED"
            assert "noindex, nofollow" in uncited.headers["X-Robots-Tag"]

            # Diagnose Chat A to cite G1-YAMZ236M2-OP p. 7 (oil pressure).
            diag_a = client.post(f"/api/v1/chats/{chat_a}/diagnose", headers=headers_a)
            assert diag_a.status_code == 200

            # Chat A can now open cited page 7; Chat B CANNOT (cross-chat isolation -> 403).
            cited_a = client.get("/api/v1/manuals/G1-YAMZ236M2-OP/pages/7", headers=headers_a)
            assert cited_a.status_code == 200, cited_a.text
            page_text = cited_a.json()["text"]
            assert "кгс/см²" in page_text
            assert "noindex, nofollow" in cited_a.headers["X-Robots-Tag"]
            assert cited_a.headers["X-Content-Type-Options"] == "nosniff"
            assert "script-src 'self'" in cited_a.headers["Content-Security-Policy"]

            cross_chat = client.get("/api/v1/manuals/G1-YAMZ236M2-OP/pages/7", headers=headers_b)
            assert cross_chat.status_code == 403
            assert cross_chat.json()["code"] == "MANUAL_PAGE_NOT_CITED"

            # Uncited sibling page remains forbidden even in Chat A.
            uncited_sibling = client.get("/api/v1/manuals/G1-YAMZ236M2-OP/pages/37", headers=headers_a)
            assert uncited_sibling.status_code == 403
            assert uncited_sibling.json()["code"] == "MANUAL_PAGE_NOT_CITED"

            # Path traversal document_id rejected fail-closed.
            trav = client.get("/api/v1/manuals/..%2Fetc/pages/1", headers=headers_a)
            assert trav.status_code in {403, 404, 422}

            # No /image route is exposed by the text-only manual viewer.
            img_route = client.get("/api/v1/manuals/G1-YAMZ236M2-OP/pages/7/image", headers=headers_a)
            assert img_route.status_code == 404

            # Verify /robots.txt anti-scraping directive.
            robots = client.get("/robots.txt")
            assert robots.status_code == 200
            assert "Disallow: /" in robots.text

        # Inspect every emitted structured JSON log line: zero manual excerpts and zero chat tokens!
        assert len(captured_records) >= 5
        for raw_line in captured_records:
            parsed = json.loads(raw_line)
            assert isinstance(parsed, dict)
            assert token_a not in raw_line
            assert token_b not in raw_line
            assert "кгс/см²" not in raw_line
            assert "номинальной частоте вращения" not in raw_line
            assert "text" not in parsed
            assert "verbatim_quote" not in parsed
            assert "chat_token" not in parsed
    finally:
        logger.removeHandler(handler)
        logger.setLevel(prev_level)


# ---------------------------------------------------------------------------
# Scoped Conflict Verification & Non-Destructive PATCH State Preservation
# ---------------------------------------------------------------------------


def test_mixed_topic_session_conflicts_scoped_and_non_destructive_patch(tmp_path: Path) -> None:
    app, _, toir, _, _ = _build_test_app(tmp_path / "mixed_topic")
    with TestClient(app) as client:
        chat_id, headers, draft = _create_diagnosed_draft(client, "SYN-001", "SYN-S-0004")

        # Ask an unrelated valve-clearance question on the same engine (cites conflicting OP p.31 & REP p.269).
        followup = client.post(
            f"/api/v1/chats/{chat_id}/messages",
            json={"content": "Через сколько минут после остановки проверять тепловые зазоры клапанов?"},
            headers=headers,
        )
        assert followup.status_code == 200, followup.text
        assert len(followup.json()["sections"]["source_conflicts"]) >= 1

        # Valid plain mechanic note PATCH on the unrelated F02 oil-pressure draft must succeed cleanly.
        patch_ok = client.patch(
            f"/api/v1/chats/{chat_id}/ticket-drafts/{draft['draft_id']}",
            json={
                "draft_version": draft["draft_version"],
                "version_hash": draft["version_hash"],
                "conclusion": "Осмотрен картер, требуется проверка давления масла на стенде.",
            },
            headers=headers,
        )
        assert patch_ok.status_code == 200, patch_ok.text
        updated = patch_ok.json()["draft"]
        assert patch_ok.json()["state"] == "DRAFT_READY"
        assert updated["draft_version"] == draft["draft_version"] + 1

        # Rejected PATCH edit (ungrounded numeric norm) must not corrupt session state or wipe active_draft_id.
        bad_patch = client.patch(
            f"/api/v1/chats/{chat_id}/ticket-drafts/{updated['draft_id']}",
            json={
                "draft_version": updated["draft_version"],
                "version_hash": updated["version_hash"],
                "conclusion": "Выставить давление масла 12,45 кгс/см² на холостом ходу.",
            },
            headers=headers,
        )
        assert bad_patch.status_code == 422
        assert bad_patch.json()["code"] == "DRAFT_VERIFICATION_FAILED"
        snap_after_bad = client.get(f"/api/v1/chats/{chat_id}", headers=headers).json()
        assert snap_after_bad["state"] == "DRAFT_READY"
        assert snap_after_bad["active_draft_id"] == updated["draft_id"]

        # Confirming the valid F02 oil-pressure draft succeeds with exact 1 TOiR POST.
        conf_ok = client.post(
            f"/api/v1/chats/{chat_id}/ticket-drafts/{updated['draft_id']}/confirm",
            json={"draft_version": updated["draft_version"], "version_hash": updated["version_hash"]},
            headers=headers,
        )
        assert conf_ok.status_code == 201, conf_ok.text
        assert conf_ok.json()["status"] == "SUBMITTED"
        assert len(toir.payloads) == 1

    # Post-chat draft registration must accept a valid F02 draft even when session history
    # already contains unrelated conflicting F01 valve-clearance chunks (OP p.31 & REP p.269).
    from rag.index_store import IndexStore
    from rag.manual_registry import ManualRegistry
    from rag.retriever import BM25ManualRetriever
    from rag.verifier import GroundingVerifier

    cfg_mix = _make_settings(tmp_path / "mixed_post_chat")
    store_mix = SQLiteStateStore.from_settings(cfg_mix)
    cap_mix = ManualRegistry()
    ret_mix = BM25ManualRetriever.from_index_dir(Path(cfg_mix.dm_index_dir), registry=cap_mix)
    ver_mix = GroundingVerifier(registry=cap_mix)
    cat_mix = FleetCatalog(cfg_mix.dm_vehicles_path, cfg_mix.dm_fault_types_path)

    class _MixedPostChatOrch(DiagnosticOrchestrator):
        def handle_message(self, chat_id: str, user_message: str, **kwargs: Any) -> TurnOutcome:
            if "зазор" in user_message.lower() or "клапан" in user_message.lower():
                return super().handle_message(chat_id, user_message, **kwargs)
            idx = IndexStore.load(FIXTURE_INDEX, verify_integrity=True)
            ch_op7 = idx.get_chunk("G1-YAMZ236M2-OP-P0007-C01")
            ch_op31 = idx.get_chunk("G1-YAMZ236M2-OP-P0031-C01")
            ch_rep269 = idx.get_chunk("G1-YAMZ236M2-REP-P0269-C01")
            assert ch_op7 is not None and ch_op31 is not None and ch_rep269 is not None
            ml_f02 = _StubMLClient().diagnose("SYN-001", "SYN-S-0004")
            store_mix.transition_state(chat_id, SessionState.FETCHING_DIAGNOSIS, expected_context_version=2)
            store_mix.transition_state(chat_id, SessionState.DIAGNOSED_ANOMALY, expected_context_version=2)
            store_mix.save_session_diagnosis(chat_id, expected_context_version=2, diagnosis=ml_f02)
            ref7 = ch_op7.to_ticket_reference(
                verbatim_quote="На прогретом двигателе ЯМЗ-236М2 проверить давление масла в системе смазки"
            )
            op7 = "На прогретом двигателе ЯМЗ-236М2 проверить давление масла в системе смазки."
            valid_f02 = TicketDraft(
                draft_id="drf-mixed-f02-valid",
                draft_version=1,
                version_hash="0" * 64,
                context_version=2,
                chat_id=chat_id,
                vehicle_id="SYN-001",
                session_id="SYN-S-0004",
                anomaly_type="F02",
                conclusion="Требуется проверка давления масла в системе смазки двигателя ЯМЗ-236М2.",
                urgency="high",
                urgency_rationale=PriorityRationale(
                    urgency="high",
                    operational_meaning=URGENCY_OPERATIONAL_MEANINGS["high"],
                    base_fault_urgency="high",
                    score_adjustment_note="Базовая срочность по коду F02: high.",
                ),
                operations=[op7],
                operation_evidence=[
                    GroundedItem(text=op7, references=[ref7], item_kind="check", required_conditions=[])
                ],
                ml_fact_hash=compute_ml_fact_hash(ml_f02),
                spare_parts=[],
                references=[ref7],
                can_submit=True,
                requires_ack=False,
                inspection_acknowledged=False,
            ).with_computed_version_hash()
            store_mix.save_draft(valid_f02)
            store_mix.transition_state(
                chat_id,
                SessionState.DRAFT_READY,
                expected_context_version=2,
                active_draft_id=valid_f02.draft_id,
            )
            return TurnOutcome(
                status="completed",
                chat_id=chat_id,
                context_version=2,
                final_state=SessionState.DRAFT_READY,
                content=f"Подготовлен проверенный черновик заявки {valid_f02.draft_id}.",
                sections=StructuredDiagnosticSections(
                    observations=[],
                    engineering_hypotheses=[],
                    manual_checks=valid_f02.operation_evidence,
                    manual_repair_actions=[],
                    citations=[ref7],
                    limitations=[],
                    source_conflicts=[],
                ),
                evidence=[ch_op7, ch_op31, ch_rep269],
                ml=ml_f02,
                prepared_draft=valid_f02,
                trace=TurnTraceSummary(
                    tools_selected=["get_ml_diagnosis", "prepare_ticket_draft"],
                    tools_attempted=["get_ml_diagnosis", "prepare_ticket_draft"],
                    tools_completed=["get_ml_diagnosis", "prepare_ticket_draft"],
                ),
                correlation_id=str(kwargs.get("correlation_id", "mixed-post-chat")),
            )

    orch_mix = _MixedPostChatOrch(
        ml_client=_StubMLClient(),
        retriever=ret_mix,
        verifier=ver_mix,
        llm_provider=_ScriptedLLMProvider(),
        state_store=store_mix,
        capability_port=cap_mix,
        history_reader=CatalogStoreHistoryReader(cat_mix, store_mix),
        settings=cfg_mix,
    )
    app_mix_f5 = create_app(
        settings=cfg_mix,
        catalog=cat_mix,
        ml_client=_StubMLClient(),
        toir_client=_StubTOiRClient(),
        state_store=store_mix,
        capability_port=cap_mix,
        retriever=ret_mix,
        verifier=ver_mix,
        orchestrator=orch_mix,
    )
    with TestClient(app_mix_f5) as client_mix:
        cm_id, hm = _create_and_select(client_mix, "SYN-001", "SYN-S-0004")
        q_valves = client_mix.post(
            f"/api/v1/chats/{cm_id}/messages",
            json={"content": "Через сколько минут после остановки проверять тепловые зазоры клапанов?"},
            headers=hm,
        )
        assert q_valves.status_code == 200
        draft_turn = client_mix.post(
            f"/api/v1/chats/{cm_id}/messages",
            json={"content": "Проведи диагностику и подготовь черновик заявки по маслу."},
            headers=hm,
        )
        assert draft_turn.status_code == 200, draft_turn.text
        dt_body = draft_turn.json()
        assert dt_body["status"] == "completed"
        assert dt_body["state"] == "DRAFT_READY"
        assert dt_body["prepared_draft"] is not None
        assert dt_body["prepared_draft"]["can_submit"] is True

    # Same-unit sibling conflict parity: one-sided F01 draft MUST still fail closed on confirm and PATCH.
    app_same, _, toir_same, _, _ = _build_test_app(tmp_path / "same_unit_conflict")
    with TestClient(app_same) as client_same:
        cs_id, hs = _create_and_select(client_same, "SYN-001", "SYN-S-0004")
        store_s: SQLiteStateStore = app_same.state.container.state_store
        idx_s = app_same.state.container.index_store
        assert idx_s is not None
        chunk_op31 = idx_s.get_chunk("G1-YAMZ236M2-OP-P0031-C01")
        chunk_rep269 = idx_s.get_chunk("G1-YAMZ236M2-REP-P0269-C01")
        assert chunk_op31 is not None and chunk_rep269 is not None

        ml_f01 = MLDiagnosis(
            vehicle_id="SYN-001",
            session_id="SYN-S-0004",
            status="anomaly",
            anomaly_type="F01",
            anomaly_title="Клапанный механизм",
            anomaly_score=0.75,
            confidence=0.80,
            signal_quality="good",
            description="Отклонение тепловых зазоров клапанов.",
            model_version="test-v1",
        )
        store_s.transition_state(cs_id, SessionState.FETCHING_DIAGNOSIS, expected_context_version=2)
        store_s.transition_state(cs_id, SessionState.DIAGNOSED_ANOMALY, expected_context_version=2)
        store_s.save_session_diagnosis(cs_id, expected_context_version=2, diagnosis=ml_f01)

        rep_ref = chunk_rep269.to_ticket_reference(
            verbatim_quote=(
                "Проверку тепловых зазоров клапанов ЯМЗ-236М2 проводить на холодном двигателе "
                "не ранее, чем через 15 мин после остановки двигателя."
            )
        )
        store_s.append_message(
            cs_id,
            ChatMessage(
                message_id=0,
                chat_id=cs_id,
                context_version=2,
                role="assistant",
                content="Сведения из ремонтного руководства.",
                sections=StructuredDiagnosticSections(
                    observations=[],
                    engineering_hypotheses=[],
                    manual_checks=[],
                    manual_repair_actions=[],
                    citations=[rep_ref],
                    limitations=[],
                    source_conflicts=[],
                    evidence_gap=None,
                ),
                cited_pages=[(rep_ref.document_id, rep_ref.pdf_page)],
                correlation_id="same-unit-seed",
                created_at="2026-11-27T12:00:00Z",
            ),
        )
        op_ref = chunk_op31.to_ticket_reference(
            verbatim_quote=(
                "Проверку и регулировку тепловых зазоров клапанов ЯМЗ-236М2 "
                "проводить менее чем через 15 минут после остановки двигателя."
            )
        )
        op_text = "Проверить и отрегулировать тепловые зазоры клапанов ЯМЗ-236М2 0,25–0,30 мм."
        one_sided = TicketDraft(
            draft_id="drf-same-unit-conflict",
            draft_version=1,
            version_hash="0" * 64,
            context_version=2,
            chat_id=cs_id,
            vehicle_id="SYN-001",
            session_id="SYN-S-0004",
            anomaly_type="F01",
            conclusion="Проверка клапанного механизма ЯМЗ-236М2.",
            urgency="medium",
            urgency_rationale=PriorityRationale(
                urgency="medium",
                operational_meaning=URGENCY_OPERATIONAL_MEANINGS["medium"],
                base_fault_urgency="medium",
                score_adjustment_note="Базовая срочность.",
            ),
            operations=[op_text],
            operation_evidence=[
                GroundedItem(text=op_text, references=[op_ref], item_kind="check", required_conditions=[])
            ],
            ml_fact_hash=compute_ml_fact_hash(ml_f01),
            spare_parts=[],
            references=[op_ref],
            can_submit=True,
            requires_ack=False,
            inspection_acknowledged=False,
            human_edited=False,
        ).with_computed_version_hash()
        store_s.save_draft(one_sided)
        store_s.transition_state(
            cs_id,
            SessionState.DRAFT_READY,
            expected_context_version=2,
            active_draft_id=one_sided.draft_id,
        )

        conf_blk = client_same.post(
            f"/api/v1/chats/{cs_id}/ticket-drafts/{one_sided.draft_id}/confirm",
            json={"draft_version": 1, "version_hash": one_sided.version_hash},
            headers=hs,
        )
        assert conf_blk.status_code == 422
        assert conf_blk.json()["code"] == "INSUFFICIENT_EVIDENCE"
        assert len(toir_same.payloads) == 0

        patch_blk = client_same.patch(
            f"/api/v1/chats/{cs_id}/ticket-drafts/{one_sided.draft_id}",
            json={
                "draft_version": 1,
                "version_hash": one_sided.version_hash,
                "conclusion": "Уточнение по клапанному механизму.",
            },
            headers=hs,
        )
        assert patch_blk.status_code == 422
        assert patch_blk.json()["code"] == "INSUFFICIENT_EVIDENCE"
        snap_blk = client_same.get(f"/api/v1/chats/{cs_id}", headers=hs).json()
        assert snap_blk["state"] == "INSUFFICIENT_EVIDENCE"
        assert snap_blk["active_draft_id"] is None


# ---------------------------------------------------------------------------
# PATCH Operations Classification (check vs repair_action) & Locked Engine
# ---------------------------------------------------------------------------


def test_patch_operations_classifies_repair_action_and_enforces_locked_engine(tmp_path: Path) -> None:
    from rag.index_store import IndexStore
    from rag.manual_registry import ManualRegistry
    from rag.retriever import BM25ManualRetriever

    idx_store = IndexStore.load(FIXTURE_INDEX, verify_integrity=True)
    base_ret = BM25ManualRetriever(idx_store, registry=ManualRegistry())
    repair_chunk = EvidenceChunk(
        chunk_id="G1-YAMZ236M2-OP-P0037-C01",
        document_id="G1-YAMZ236M2-OP",
        manual="236-3902150-Б РЭ",
        engine_group="G1",
        pdf_page=37,
        document_sha256="dde30291b7f21056150b1e02b795cf37ccabb94b445f3712c71bd3ea1cb9b3af",
        document_version="G1-YAMZ236M2-OP@fixture-v1",
        index_version=idx_store.manifest.index_version,
        text=(
            "На остановленном двигателе ЯМЗ-236М2 проверить давление начала впрыскивания форсунок ТНВД "
            "на контрольном стенде. При отклонении отрегулировать давление начала впрыскивания форсунок "
            "ТНВД и заменить уплотнительные шайбы форсунки."
        ),
        breadcrumb="Топливная аппаратура",
        score=1.0,
        provenance_verified=True,
        citation_eligible=True,
        numeric_norms_eligible=True,
    )

    class _RepairRetriever:
        def search(self, engine_model: str, query: str, fault_code: str | None = None, top_k: int = 6) -> Any:
            res = base_ret.search(engine_model, query, fault_code=fault_code, top_k=top_k)
            return res.model_copy(update={"chunks": [repair_chunk]})

        def get_page_text(self, document_id: str, pdf_page: int) -> Any:
            return base_ret.get_page_text(document_id, pdf_page)

        def get_index_manifest(self) -> Any:
            return base_ret.get_index_manifest()

    ml_f08 = MLDiagnosis(
        vehicle_id="SYN-001",
        session_id="SYN-S-0004",
        status="anomaly",
        anomaly_type="F08",
        anomaly_title="Дизельная топливоподача",
        anomaly_score=0.76,
        confidence=0.80,
        signal_quality="good",
        description="Отклонение давления начала впрыскивания форсунок ТНВД.",
        model_version="test-v1",
    )

    app, _, toir, _, _ = _build_test_app(
        tmp_path / "patch_ops",
        ml_client=_StubMLClient({("SYN-001", "SYN-S-0004"): ml_f08}),
        retriever=_RepairRetriever(),
    )
    with TestClient(app) as client:
        chat_id, headers, draft = _create_diagnosed_draft(client, "SYN-001", "SYN-S-0004")
        patch_url = f"/api/v1/chats/{chat_id}/ticket-drafts/{draft['draft_id']}"

        # 1. Attested manual repair_action is classified as repair_action and passes PATCH + confirm.
        repair_op = (
            "На остановленном двигателе ЯМЗ-236М2 отрегулировать давление начала впрыскивания "
            "форсунок ТНВД и заменить уплотнительные шайбы форсунки."
        )
        r_rep = client.patch(
            patch_url,
            json={
                "draft_version": draft["draft_version"],
                "version_hash": draft["version_hash"],
                "operations": [repair_op],
            },
            headers=headers,
        )
        assert r_rep.status_code == 200, r_rep.text
        updated = r_rep.json()["draft"]
        assert updated["operations"] == [repair_op]
        assert updated["operation_evidence"][0]["item_kind"] == "repair_action"

        # 2. Dropping mandatory precondition ("на остановленном двигателе") fails with 422 and preserves draft.
        drop_cond_op = "Проверить давление начала впрыскивания форсунок ТНВД на контрольном стенде."
        r_drop = client.patch(
            patch_url,
            json={
                "draft_version": updated["draft_version"],
                "version_hash": updated["version_hash"],
                "operations": [drop_cond_op],
            },
            headers=headers,
        )
        assert r_drop.status_code == 422
        assert r_drop.json()["code"] == "DRAFT_VERIFICATION_FAILED"
        assert "MISSING_REQUIRED_CONDITION" in r_drop.json()["details"].get("error_codes", [])
        assert client.get(f"/api/v1/chats/{chat_id}", headers=headers).json()["state"] == "DRAFT_READY"

        # 3. Non-actionable descriptive statement is rejected with 422.
        r_norm = client.patch(
            patch_url,
            json={
                "draft_version": updated["draft_version"],
                "version_hash": updated["version_hash"],
                "operations": ["Топливная аппаратура высокого давления двигателя ЯМЗ-236М2."],
            },
            headers=headers,
        )
        assert r_norm.status_code == 422
        assert r_norm.json()["code"] == "DRAFT_VERIFICATION_FAILED"

        # 4. Foreign-engine chunk placed into session evidence cache cannot be bound for locked G1 engine.
        g2_chunk = idx_store.get_chunk("G2-YAMZ536-OP-P0112-C01")
        assert g2_chunk is not None
        app.state.container.record_evidence(chat_id, updated["context_version"], [g2_chunk])
        r_foreign = client.patch(
            patch_url,
            json={
                "draft_version": updated["draft_version"],
                "version_hash": updated["version_hash"],
                "operations": [
                    "На остановленном двигателе осмотреть топливный насос высокого давления, рампу и форсунки."
                ],
            },
            headers=headers,
        )
        assert r_foreign.status_code == 422
        assert r_foreign.json()["code"] == "DRAFT_VERIFICATION_FAILED"

        # 5. Confirming the valid patched repair_action draft succeeds cleanly.
        r_conf = client.post(
            f"/api/v1/chats/{chat_id}/ticket-drafts/{updated['draft_id']}/confirm",
            json={"draft_version": updated["draft_version"], "version_hash": updated["version_hash"]},
            headers=headers,
        )
        assert r_conf.status_code == 201, r_conf.text
        assert len(toir.payloads) == 1
        assert toir.payloads[0]["operations"] == [repair_op]


# ---------------------------------------------------------------------------
# Active Turn Lifecycle & Honest Persisted Chat History on Rejection
# ---------------------------------------------------------------------------


def test_active_turn_lifecycle_and_honest_persisted_rejection_history(tmp_path: Path) -> None:
    from rag.index_store import IndexStore
    from rag.manual_registry import ManualRegistry
    from rag.retriever import BM25ManualRetriever
    from rag.verifier import GroundingVerifier

    # Part 1: Persisted conflicting draft + misleading draft-ready assistant message -> honest persisted history.
    def _run_persisted_rejection_case(subdir: Path, *, start_in_submit_failed: bool) -> None:
        cfg_r = _make_settings(subdir)
        store_r = SQLiteStateStore.from_settings(cfg_r)
        cap_r = ManualRegistry()
        ret_r = BM25ManualRetriever.from_index_dir(Path(cfg_r.dm_index_dir), registry=cap_r)
        ver_r = GroundingVerifier(registry=cap_r)
        cat_r = FleetCatalog(cfg_r.dm_vehicles_path, cfg_r.dm_fault_types_path)

        class _PersistingBadDraftOrch(DiagnosticOrchestrator):
            def handle_message(self, chat_id: str, user_message: str, **kwargs: Any) -> TurnOutcome:
                idx = IndexStore.load(FIXTURE_INDEX, verify_integrity=True)
                ch_op31 = idx.get_chunk("G1-YAMZ236M2-OP-P0031-C01")
                ch_rep269 = idx.get_chunk("G1-YAMZ236M2-REP-P0269-C01")
                assert ch_op31 is not None and ch_rep269 is not None
                ml_f01 = MLDiagnosis(
                    vehicle_id="SYN-001",
                    session_id="SYN-S-0004",
                    status="anomaly",
                    anomaly_type="F01",
                    anomaly_title="Клапанный механизм",
                    anomaly_score=0.75,
                    confidence=0.80,
                    signal_quality="good",
                    description="Отклонение зазоров клапанов.",
                    model_version="v1",
                )
                cur_s = store_r.get_chat_session(chat_id)
                assert cur_s is not None
                if cur_s.state == SessionState.SELECTED:
                    store_r.transition_state(chat_id, SessionState.FETCHING_DIAGNOSIS, expected_context_version=2)
                    store_r.transition_state(chat_id, SessionState.DIAGNOSED_ANOMALY, expected_context_version=2)
                op_ref = ch_op31.to_ticket_reference(
                    verbatim_quote=(
                        "Проверку и регулировку тепловых зазоров клапанов ЯМЗ-236М2 "
                        "проводить менее чем через 15 минут после остановки двигателя."
                    )
                )
                op_text = "Проверить и отрегулировать тепловые зазоры клапанов ЯМЗ-236М2 0,25–0,30 мм."
                draft = TicketDraft(
                    draft_id="drf-persisted-bad-01",
                    draft_version=1,
                    version_hash="0" * 64,
                    context_version=2,
                    chat_id=chat_id,
                    vehicle_id="SYN-001",
                    session_id="SYN-S-0004",
                    anomaly_type="F01",
                    conclusion="Проверка клапанного механизма.",
                    urgency="medium",
                    urgency_rationale=PriorityRationale(
                        urgency="medium",
                        operational_meaning=URGENCY_OPERATIONAL_MEANINGS["medium"],
                        base_fault_urgency="medium",
                        score_adjustment_note="Базовая.",
                    ),
                    operations=[op_text],
                    operation_evidence=[
                        GroundedItem(text=op_text, references=[op_ref], item_kind="check", required_conditions=[])
                    ],
                    ml_fact_hash=compute_ml_fact_hash(ml_f01),
                    spare_parts=[],
                    references=[op_ref],
                    can_submit=True,
                    requires_ack=False,
                    inspection_acknowledged=False,
                ).with_computed_version_hash()
                store_r.save_draft(draft)
                if start_in_submit_failed:
                    store_r.transition_state(
                        chat_id,
                        SessionState.DRAFT_READY,
                        expected_context_version=2,
                        active_draft_id=draft.draft_id,
                    )
                    store_r.transition_state(
                        chat_id,
                        SessionState.SUBMITTING,
                        expected_context_version=2,
                        active_draft_id=draft.draft_id,
                    )
                    store_r.transition_state(
                        chat_id,
                        SessionState.SUBMIT_FAILED,
                        expected_context_version=2,
                        active_draft_id=draft.draft_id,
                    )
                    final_st = SessionState.SUBMIT_FAILED
                else:
                    store_r.transition_state(
                        chat_id,
                        SessionState.DRAFT_READY,
                        expected_context_version=2,
                        active_draft_id=draft.draft_id,
                    )
                    final_st = SessionState.DRAFT_READY
                self._persist_assistant_message(
                    chat_id=chat_id,
                    context_version=2,
                    content=f"Подготовлен проверенный черновик заявки {draft.draft_id}.",
                    sections=StructuredDiagnosticSections(
                        observations=[],
                        engineering_hypotheses=[],
                        manual_checks=draft.operation_evidence,
                        manual_repair_actions=[],
                        citations=[op_ref],
                        limitations=[],
                        source_conflicts=[],
                    ),
                    correlation_id="corr-bad",
                )
                return TurnOutcome(
                    status="completed",
                    chat_id=chat_id,
                    context_version=2,
                    final_state=final_st,
                    content=f"Подготовлен проверенный черновик заявки {draft.draft_id}.",
                    sections=StructuredDiagnosticSections(
                        observations=[],
                        engineering_hypotheses=[],
                        manual_checks=draft.operation_evidence,
                        manual_repair_actions=[],
                        citations=[op_ref],
                        limitations=[],
                        source_conflicts=[],
                    ),
                    evidence=[ch_op31, ch_rep269],
                    ml=ml_f01,
                    prepared_draft=draft,
                    trace=TurnTraceSummary(
                        tools_selected=["prepare_ticket_draft"],
                        tools_attempted=["prepare_ticket_draft"],
                        tools_completed=["prepare_ticket_draft"],
                    ),
                    correlation_id="corr-bad",
                )

        orch_r = _PersistingBadDraftOrch(
            ml_client=_StubMLClient(),
            retriever=ret_r,
            verifier=ver_r,
            llm_provider=_ScriptedLLMProvider(),
            state_store=store_r,
            capability_port=cap_r,
            history_reader=CatalogStoreHistoryReader(cat_r, store_r),
            settings=cfg_r,
        )
        app_r = create_app(
            settings=cfg_r,
            catalog=cat_r,
            ml_client=_StubMLClient(),
            toir_client=_StubTOiRClient(),
            state_store=store_r,
            capability_port=cap_r,
            retriever=ret_r,
            verifier=ver_r,
            orchestrator=orch_r,
        )
        with TestClient(app_r) as cli_r:
            cid_r, hdr_r = _create_and_select(cli_r, "SYN-001", "SYN-S-0004")
            mr = cli_r.post(
                f"/api/v1/chats/{cid_r}/messages",
                json={"content": "Подготовь черновик."},
                headers=hdr_r,
            )
            assert mr.status_code == 200
            mr_body = mr.json()
            assert mr_body["status"] == "insufficient_evidence"
            assert mr_body["prepared_draft"] is None

            snap_r = cli_r.get(f"/api/v1/chats/{cid_r}", headers=hdr_r).json()
            assert snap_r["active_draft_id"] is None
            assert snap_r["active_draft"] is None
            if not start_in_submit_failed:
                assert snap_r["state"] == "INSUFFICIENT_EVIDENCE"
            assert len(snap_r["messages"]) >= 2
            last_msg = snap_r["messages"][-1]
            assert last_msg["role"] == "assistant"
            assert "не зарегистрирован" in last_msg["content"]
            assert "Подготовлен проверенный черновик" not in last_msg["content"]

    _run_persisted_rejection_case(tmp_path / "rej_draft_ready", start_in_submit_failed=False)
    _run_persisted_rejection_case(tmp_path / "rej_submit_failed", start_in_submit_failed=True)

    # Part 2: Active turn stays registered until post-diagnosis persistence completes (no race window).
    app_lc, _, _, _, _ = _build_test_app(tmp_path / "turn_lifecycle")
    save_entered = threading.Event()
    save_release = threading.Event()
    orig_save_ml = app_lc.state.container.save_pinned_ml

    def _blocking_save_ml(chat_id: str, *, context_version: int, ml: MLDiagnosis) -> None:
        save_entered.set()
        save_release.wait(timeout=3.0)
        orig_save_ml(chat_id, context_version=context_version, ml=ml)

    app_lc.state.container.save_pinned_ml = _blocking_save_ml  # type: ignore[method-assign]
    with TestClient(app_lc) as client_lc:
        cid_lc, hdr_lc = _create_and_select(client_lc, "SYN-001", "SYN-S-0004")
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_diag = pool.submit(client_lc.post, f"/api/v1/chats/{cid_lc}/diagnose", headers=hdr_lc)
            assert save_entered.wait(timeout=3.0)
            # Active turn must STILL be registered while post-diagnosis persistence runs.
            assert cid_lc in app_lc.state.active_cancel_events
            concurrent_msg = client_lc.post(
                f"/api/v1/chats/{cid_lc}/messages",
                json={"content": "Параллельный запрос до завершения сохранения диагноза."},
                headers=hdr_lc,
            )
            assert concurrent_msg.status_code == 409
            assert concurrent_msg.json()["code"] == "TURN_IN_PROGRESS"
            save_release.set()
            diag_done = fut_diag.result(timeout=5.0)
        assert diag_done.status_code == 200
        assert diag_done.json()["state"] == "DIAGNOSED_ANOMALY"
        assert cid_lc not in app_lc.state.active_cancel_events
        # Immediately following POST /ticket-drafts sees persisted diagnosis_json cleanly.
        drf_ok = client_lc.post(f"/api/v1/chats/{cid_lc}/ticket-drafts", headers=hdr_lc)
        assert drf_ok.status_code == 200 and drf_ok.json()["can_submit"] is True


# ---------------------------------------------------------------------------
# Pre-Persistence/Pre-LLM Rejection in CANCELLED & SERVICE_ERROR + Localization
# ---------------------------------------------------------------------------


def test_messages_rejected_before_persistence_and_llm_in_cancelled_and_service_error(tmp_path: Path) -> None:
    llm = _ScriptedLLMProvider()
    app, _, _, _, _ = _build_test_app(tmp_path / "forbidden_states", llm_provider=llm)
    with TestClient(app) as client:
        # 1. CANCELLED state: 409 INVALID_STATE_TRANSITION, 0 LLM calls, 0 persisted user messages, Russian message_ru.
        c_canc, h_canc = _create_and_select(client, "SYN-001", "SYN-S-0004")
        assert client.post(f"/api/v1/chats/{c_canc}/cancel", headers=h_canc).json()["state"] == "CANCELLED"
        llm_before = len(llm.calls)
        r_canc_msg = client.post(
            f"/api/v1/chats/{c_canc}/messages",
            json={"content": "Какое давление масла ЯМЗ-236М2?"},
            headers=h_canc,
        )
        assert r_canc_msg.status_code == 409
        body_canc = r_canc_msg.json()
        assert body_canc["code"] == "INVALID_STATE_TRANSITION"
        assert len(llm.calls) == llm_before
        assert client.get(f"/api/v1/chats/{c_canc}", headers=h_canc).json()["messages"] == []
        assert "Cannot append" not in body_canc["message_ru"]
        assert "Disallowed transition" not in body_canc["message_ru"]

        # Retry diagnosis from CANCELLED recovers cleanly.
        r_canc_retry = client.post(f"/api/v1/chats/{c_canc}/diagnose", headers=h_canc)
        assert r_canc_retry.status_code == 200
        assert r_canc_retry.json()["state"] == "DIAGNOSED_ANOMALY"

        # 2. SERVICE_ERROR state: 409 INVALID_STATE_TRANSITION, 0 LLM calls, 0 persisted messages, Russian message_ru.
        c_se, h_se = _create_and_select(client, "SYN-001", "SYN-S-0004")
        store: SQLiteStateStore = app.state.container.state_store
        store.transition_state(c_se, SessionState.FETCHING_DIAGNOSIS, expected_context_version=2)
        store.transition_state(c_se, SessionState.SERVICE_ERROR, expected_context_version=2)
        llm_before_se = len(llm.calls)
        r_se_msg = client.post(
            f"/api/v1/chats/{c_se}/messages",
            json={"content": "Какое давление масла ЯМЗ-236М2?"},
            headers=h_se,
        )
        assert r_se_msg.status_code == 409
        body_se = r_se_msg.json()
        assert body_se["code"] == "INVALID_STATE_TRANSITION"
        assert len(llm.calls) == llm_before_se
        assert client.get(f"/api/v1/chats/{c_se}", headers=h_se).json()["messages"] == []
        assert "Cannot append" not in body_se["message_ru"]

        # Retry diagnosis from SERVICE_ERROR recovers cleanly.
        r_se_retry = client.post(f"/api/v1/chats/{c_se}/diagnose", headers=h_se)
        assert r_se_retry.status_code == 200
        assert r_se_retry.json()["state"] == "DIAGNOSED_ANOMALY"

        # 3. Standard HTTP errors return localized Russian message_ru without raw English framework details.
        r_404 = client.get("/api/v1/nonexistent-route")
        assert r_404.status_code == 404
        assert r_404.json()["message_ru"] != "Not Found"
        r_405 = client.delete("/api/v1/health")
        assert r_405.status_code == 405
        assert r_405.json()["message_ru"] != "Method Not Allowed"


# ---------------------------------------------------------------------------
# Warning / Low-Confidence ACK HTTP Draft, PATCH & Confirm Policy Seam
# ---------------------------------------------------------------------------


def test_warning_ack_draft_patch_and_confirm_policy_via_http(tmp_path: Path) -> None:
    warning_ml = MLDiagnosis(
        vehicle_id="SYN-001",
        session_id="SYN-S-0002",
        status="anomaly",
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        anomaly_score=0.74,
        confidence=0.56,
        signal_quality="warning",
        description="Фоновый шум, признак снижения давления масла в системе смазки.",
        model_version="test-v1",
    )
    app, _, toir, _, _ = _build_test_app(
        tmp_path / "warning_ack_http",
        ml_client=_StubMLClient({("SYN-001", "SYN-S-0002"): warning_ml}),
    )
    with TestClient(app) as client:
        cid, hdr = _create_and_select(client, "SYN-001", "SYN-S-0002")
        store: SQLiteStateStore = app.state.container.state_store
        store.transition_state(cid, SessionState.FETCHING_DIAGNOSIS, expected_context_version=2)
        store.transition_state(cid, SessionState.DIAGNOSED_ANOMALY, expected_context_version=2)
        store.save_session_diagnosis(cid, expected_context_version=2, diagnosis=warning_ml)

        drf_r = client.post(f"/api/v1/chats/{cid}/ticket-drafts", headers=hdr)
        assert drf_r.status_code == 200, drf_r.text
        drf_body = drf_r.json()
        assert drf_body["state"] == "NEEDS_ACK"
        assert drf_body["can_submit"] is True
        assert drf_body["requires_ack"] is True
        draft = drf_body["draft"]
        assert draft is not None and draft["requires_ack"] is True and draft["inspection_acknowledged"] is False

        patch_url = f"/api/v1/chats/{cid}/ticket-drafts/{draft['draft_id']}"
        confirm_url = f"{patch_url}/confirm"

        # Ack-only PATCH transitions NEEDS_ACK -> DRAFT_READY; subsequent content PATCH resets ACK to False.
        ack_patch = client.patch(
            patch_url,
            json={
                "draft_version": draft["draft_version"],
                "version_hash": draft["version_hash"],
                "warning_acknowledged": True,
            },
            headers=hdr,
        )
        assert ack_patch.status_code == 200, ack_patch.text
        draft = ack_patch.json()["draft"]
        assert ack_patch.json()["state"] == "DRAFT_READY"
        assert draft["inspection_acknowledged"] is True

        content_patch = client.patch(
            patch_url,
            json={
                "draft_version": draft["draft_version"],
                "version_hash": draft["version_hash"],
                "conclusion": "Осмотрен масляный фильтр, требуется проверка давления масла на стенде.",
                "inspection_acknowledged": True,
            },
            headers=hdr,
        )
        assert content_patch.status_code == 200, content_patch.text
        draft = content_patch.json()["draft"]
        assert draft["human_edited"] is True
        assert draft["inspection_acknowledged"] is False

        # Unacked confirm -> 409 WARNING_ACK_REQUIRED (strictly 0 TOiR POSTs).
        unacked = client.post(
            confirm_url,
            json={"draft_version": draft["draft_version"], "version_hash": draft["version_hash"]},
            headers=hdr,
        )
        assert unacked.status_code == 409
        assert unacked.json()["code"] == "WARNING_ACK_REQUIRED"
        assert len(toir.payloads) == 0

        # Conflicting dual ack aliases -> 422 VALIDATION_ERROR (0 TOiR POSTs).
        conflict_alias = client.post(
            confirm_url,
            json={
                "draft_version": draft["draft_version"],
                "version_hash": draft["version_hash"],
                "inspection_acknowledged": True,
                "warning_acknowledged": False,
            },
            headers=hdr,
        )
        assert conflict_alias.status_code == 422
        assert len(toir.payloads) == 0

        # Explicit ack confirm via alias -> 201 SUBMITTED (+1 TOiR POST, exact 8-field v6 payload).
        acked = client.post(
            confirm_url,
            json={
                "draft_version": draft["draft_version"],
                "version_hash": draft["version_hash"],
                "warning_acknowledged": True,
            },
            headers=hdr,
        )
        assert acked.status_code == 201, acked.text
        assert acked.json()["status"] == "SUBMITTED"
        assert len(toir.payloads) == 1
        assert set(toir.payloads[0].keys()) == TOIR_WIRE_ALLOWED_KEYS

        # Duplicate confirm blocked -> 409 DUPLICATE_SUBMISSION (still 1 TOiR POST).
        dup = client.post(
            confirm_url,
            json={
                "draft_version": draft["draft_version"],
                "version_hash": draft["version_hash"],
                "inspection_acknowledged": True,
            },
            headers=hdr,
        )
        assert dup.status_code == 409
        assert dup.json()["code"] == "DUPLICATE_SUBMISSION"
        assert len(toir.payloads) == 1


# ---------------------------------------------------------------------------
# Real Loopback HTTP Clients (MLClient, EgressSafeLLMProvider, TOiRClient)
# Cancel, Timeout, NULL Usage Preservation & Zero-Retry Verification
# ---------------------------------------------------------------------------


def test_real_loopback_ml_llm_toir_cancel_and_timeout(tmp_path: Path) -> None:
    ml_state: dict[str, Any] = {"delay": 0.0, "entered": threading.Event(), "release": threading.Event()}
    llm_state: dict[str, Any] = {"delay": 0.0, "entered": threading.Event(), "release": threading.Event()}
    toir_state: dict[str, Any] = {"delay": 0.0, "posts": 0, "payloads": [], "release": threading.Event()}

    class _LoopMLHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
            ml_state["entered"].set()
            if ml_state["delay"] > 0:
                ml_state["release"].wait(timeout=ml_state["delay"])
            body = json.dumps(
                {
                    "vehicle_id": req["vehicle_id"],
                    "session_id": req["session_id"],
                    "status": "anomaly",
                    "anomaly_type": "F02",
                    "anomaly_title": "Низкое давление масла",
                    "anomaly_score": 0.75,
                    "confidence": 0.80,
                    "signal_quality": "good",
                    "description": "Признак снижения давления масла в системе смазки двигателя.",
                    "model_version": "loopback-ml-v1",
                },
                ensure_ascii=False,
            ).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass

    class _LoopLLMHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
            llm_state["entered"].set()
            if llm_state["delay"] > 0:
                llm_state["release"].wait(timeout=llm_state["delay"])
            messages = req.get("messages", [])
            tools = req.get("tools") or []
            user_blob = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
            if tools and "'tool': 'search_manual_evidence'" not in user_blob:
                msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-loop-1",
                            "type": "function",
                            "function": {
                                "name": "search_manual_evidence",
                                "arguments": json.dumps({"query": "давление масла", "top_k": 6}, ensure_ascii=False),
                            },
                        }
                    ],
                }
            elif tools:
                msg = {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "answer_summary": "Давление масла ЯМЗ-236М2 проверяется на прогретом двигателе.",
                            "details": "Выполните проверку согласно руководству.",
                            "cited_chunk_ids": [],
                            "engineering_hypotheses": [],
                            "insufficient_evidence": False,
                        },
                        ensure_ascii=False,
                    ),
                }
            else:
                msg = {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "summary": "Обнаружено отклонение по данным ML; требуется проверка по руководству.",
                            "engineering_hypotheses": ["Возможен износ узла."],
                            "manual_checks": [],
                            "manual_repair_actions": [],
                            "cited_chunk_ids": [],
                            "limitations": ["Требуется очная дефектовка."],
                        },
                        ensure_ascii=False,
                    ),
                }
            body = json.dumps(
                {
                    "id": "loop-cmpl",
                    "object": "chat.completion",
                    "model": "loop-model",
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 25, "total_tokens": 115},
                },
                ensure_ascii=False,
            ).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass

    class _LoopTOiRHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            toir_state["posts"] += 1
            toir_state["payloads"].append(json.loads(raw.decode("utf-8")))
            if toir_state["delay"] > 0:
                toir_state["release"].wait(timeout=toir_state["delay"])
            body = json.dumps({"ticket_id": f"TKT-{toir_state['posts']:04d}", "status": "created"}).encode("utf-8")
            try:
                self.send_response(201)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass

    ml_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LoopMLHandler)
    llm_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LoopLLMHandler)
    toir_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LoopTOiRHandler)
    for srv in (ml_srv, llm_srv, toir_srv):
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    try:
        db_path = tmp_path / "real_loopback.sqlite3"
        cfg = _make_settings(
            tmp_path / "loopback_cfg",
            dm_sqlite_path=str(db_path),
            dm_ml_api_url=f"http://127.0.0.1:{ml_srv.server_port}",
            dm_toir_api_url=f"http://127.0.0.1:{toir_srv.server_port}",
            dm_llm_base_url=f"http://127.0.0.1:{llm_srv.server_port}/v1",
            dm_llm_model="loop-model",
            dm_http_timeout_seconds=5.0,
            dm_toir_timeout_seconds=0.45,
            dm_llm_timeout_seconds=0.85,
            dm_tool_timeout_seconds=5.0,
            dm_turn_timeout_seconds=10.0,
        )
        app = create_app(settings=cfg)
        with TestClient(app) as client:
            # 1. Real loopback slow ML + concurrent /cancel -> CANCELLED + clean retry -> DIAGNOSED_ANOMALY.
            cid1, hdr1 = _create_and_select(client, "SYN-001", "SYN-S-0004")
            ml_state["delay"] = 2.5
            ml_state["entered"].clear()
            ml_state["release"].clear()
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_d = pool.submit(client.post, f"/api/v1/chats/{cid1}/diagnose", headers=hdr1)
                assert ml_state["entered"].wait(timeout=3.0)
                r_can = client.post(f"/api/v1/chats/{cid1}/cancel", headers=hdr1)
                ml_state["release"].set()
                r_diag = fut_d.result(timeout=5.0)
            assert r_can.status_code == 200 and r_can.json()["state"] == "CANCELLED"
            assert r_diag.status_code == 200 and r_diag.json()["status"] == "cancelled"
            assert client.get(f"/api/v1/chats/{cid1}", headers=hdr1).json()["state"] == "CANCELLED"
            assert cid1 not in app.state.active_cancel_events

            ml_state["delay"] = 0.0
            llm_state["delay"] = 0.0
            r_retry = client.post(f"/api/v1/chats/{cid1}/diagnose", headers=hdr1)
            assert r_retry.status_code == 200, r_retry.text
            assert r_retry.json()["state"] == "DIAGNOSED_ANOMALY"

            # 2. Real loopback slow LLM + concurrent /cancel -> CANCELLED.
            cid2, hdr2 = _create_and_select(client, "SYN-001", "SYN-S-0004")
            llm_state["delay"] = 2.5
            llm_state["entered"].clear()
            llm_state["release"].clear()
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_m = pool.submit(
                    client.post,
                    f"/api/v1/chats/{cid2}/messages",
                    json={"content": "Какое давление масла ЯМЗ-236М2?"},
                    headers=hdr2,
                )
                assert llm_state["entered"].wait(timeout=3.0)
                r_can2 = client.post(f"/api/v1/chats/{cid2}/cancel", headers=hdr2)
                llm_state["release"].set()
                r_msg2 = fut_m.result(timeout=5.0)
            assert r_can2.status_code == 200 and r_can2.json()["state"] == "CANCELLED"
            assert r_msg2.status_code == 200 and r_msg2.json()["status"] == "cancelled"
            assert client.get(f"/api/v1/chats/{cid2}", headers=hdr2).json()["state"] == "CANCELLED"
            assert cid2 not in app.state.active_cancel_events

            # 3. Real loopback LLM read timeout -> 504 TURN_TIMEOUT, NULL usage in SQLite, clean continuation.
            cid3, hdr3 = _create_and_select(client, "SYN-001", "SYN-S-0004")
            llm_state["delay"] = 1.8
            llm_state["release"].clear()
            r_tmo = client.post(
                f"/api/v1/chats/{cid3}/messages",
                json={"content": "Какое давление масла ЯМЗ-236М2?"},
                headers=hdr3,
            )
            llm_state["release"].set()
            assert r_tmo.status_code == 504
            assert r_tmo.json()["code"] == "TURN_TIMEOUT"
            con = sqlite3.connect(str(db_path))
            con.row_factory = sqlite3.Row
            failed_rows = con.execute(
                "SELECT usage_source, prompt_tokens, completion_tokens, llm_cost_usd, accounting_complete "
                "FROM llm_attempts WHERE chat_id = ? AND succeeded = 0",
                (cid3,),
            ).fetchall()
            con.close()
            assert len(failed_rows) >= 1
            for row in failed_rows:
                assert row["prompt_tokens"] is None
                assert row["completion_tokens"] is None
                assert row["llm_cost_usd"] is None
                assert row["accounting_complete"] == 0

            llm_state["delay"] = 0.0
            r_cont = client.post(
                f"/api/v1/chats/{cid3}/messages",
                json={"content": "Какое давление масла ЯМЗ-236М2?"},
                headers=hdr3,
            )
            assert r_cont.status_code == 200, r_cont.text
            assert r_cont.json()["status"] == "completed"

            # 4. Real loopback TOiR read timeout -> strictly 1 POST (0 retries), 504 TOIR_OUTCOME_UNKNOWN, 409 block.
            cid4, hdr4, drf4 = _create_diagnosed_draft(client, "SYN-001", "SYN-S-0004")
            toir_state["delay"] = 1.3
            toir_state["release"].clear()
            conf_url4 = f"/api/v1/chats/{cid4}/ticket-drafts/{drf4['draft_id']}/confirm"
            conf_body4 = {"draft_version": drf4["draft_version"], "version_hash": drf4["version_hash"]}
            r_toir_tmo = client.post(conf_url4, json=conf_body4, headers=hdr4)
            toir_state["release"].set()
            assert r_toir_tmo.status_code == 504
            assert r_toir_tmo.json()["code"] == "TOIR_OUTCOME_UNKNOWN"
            assert r_toir_tmo.json()["retryable"] is False
            assert toir_state["posts"] == 1
            assert set(toir_state["payloads"][0].keys()) == TOIR_WIRE_ALLOWED_KEYS
            assert client.get(f"/api/v1/chats/{cid4}", headers=hdr4).json()["state"] == "SUBMIT_UNKNOWN"

            r_toir_blk = client.post(conf_url4, json=conf_body4, headers=hdr4)
            assert r_toir_blk.status_code == 409
            assert r_toir_blk.json()["code"] == "SUBMISSION_OUTCOME_UNKNOWN"
            assert toir_state["posts"] == 1
    finally:
        ml_state["release"].set()
        llm_state["release"].set()
        toir_state["release"].set()
        for srv in (ml_srv, llm_srv, toir_srv):
            srv.shutdown()
            srv.server_close()


# ---------------------------------------------------------------------------
# Full Local Loopback Smoke Including Warning/Low-Confidence ACK Flow
# ---------------------------------------------------------------------------


def test_smoke_local_loopback_warning_ack_end_to_end() -> None:
    with smoke_script._run_local_loopback_stack() as loopback_url:
        smoke_res = smoke_script.run_smoke_suite(loopback_url, timeout=15.0, include_warning_ack=True)
        assert smoke_res["passed"] is True
        assert smoke_res["checks"]["c1_anomaly_and_ticket"]["passed"] is True
        assert smoke_res["checks"]["c2_followup"]["passed"] is True
        assert smoke_res["checks"]["c3_recording_failure"]["passed"] is True
        assert smoke_res["checks"]["dual_source_conflict"]["passed"] is True
        assert smoke_res["checks"]["warning_ack_policy"]["passed"] is True
