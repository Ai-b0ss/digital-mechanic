"""Comprehensive F6 tests: LLM readiness, restricted docs, access auth, support events, downloader, gate, economics."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import threading
import xml.etree.ElementTree as ET
import zipfile
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from agent.llm_provider import EgressSafeLLMProvider
from backend.api import create_app
from backend.state_store import SQLiteStateStore
from backend.support_events import SUPPORT_EVENT_SCHEMA_VERSION, build_support_escalation_event
from config.settings import Settings
from contracts.models import (
    AttemptRecord,
    LLMResponse,
    LLMToolCall,
    ManualEvidenceGap,
    MLDiagnosis,
    SourceConflict,
    TicketReference,
    TOiRTicketResponse,
)
from scripts import economics as economics_cli
from scripts import fetch_external_materials as fetcher
from scripts import license_gate

REPO_ROOT = Path(__file__).resolve().parent.parent


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "dm_vehicles_path": str(REPO_ROOT / "fixtures" / "vehicles_fixture.json"),
        "dm_fault_types_path": str(REPO_ROOT / "fixtures" / "fault_types.json"),
        "dm_index_dir": str(REPO_ROOT / "fixtures" / "index"),
        "dm_sqlite_path": str(tmp_path / "f6_test.sqlite3"),
        "dm_token_secret": "test-strong-secret-0123456789abcdef0123456789",
        "dm_rate_limit_per_min": 600,
    }
    base.update(overrides)
    return Settings(**base)


class _StubMLClient:
    def __init__(self, *, healthy: bool = True, impossible_pair: bool = False) -> None:
        self.healthy = healthy
        self.impossible_pair = impossible_pair

    def diagnose(self, vehicle_id: str, session_id: str) -> MLDiagnosis:
        if self.impossible_pair:
            return MLDiagnosis(
                vehicle_id=vehicle_id,
                session_id=session_id,
                status="anomaly",
                anomaly_type="F11",
                anomaly_title="Рециркуляция отработавших газов",
                anomaly_score=0.81,
                confidence=0.85,
                signal_quality="good",
                description="Симуляция физически невозможного кода F11 для ЯМЗ-236М2.",
                model_version="f6-stub-v1",
            )
        return MLDiagnosis(
            vehicle_id=vehicle_id,
            session_id=session_id,
            status="anomaly",
            anomaly_type="F02",
            anomaly_title="Низкое давление масла",
            anomaly_score=0.82,
            confidence=0.88,
            signal_quality="good",
            description="Признак снижения давления масла.",
            model_version="f6-stub-v1",
        )

    def health_check(self) -> bool:
        return self.healthy


class _StubTOiRClient:
    def __init__(self, *, healthy: bool = True) -> None:
        self.healthy = healthy

    def create_ticket(self, payload: dict[str, Any]) -> TOiRTicketResponse:
        return TOiRTicketResponse(ticket_id="TKT-F6-001", status="created")

    def health_check(self) -> bool:
        return self.healthy


class _StubLLMProvider:
    def __init__(self, *, ready: bool = True, reason: str = "models_ok") -> None:
        self.ready = ready
        self.reason = reason

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_s: float = 30.0,
        *,
        correlation_id: str = "corr-stub",
    ) -> LLMResponse:
        user_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
        has_search_obs = "'tool': 'search_manual_evidence'" in user_text
        if tools and not has_search_obs:
            return LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        call_id="call-f6-1",
                        name="search_manual_evidence",
                        arguments={"query": "тепловые зазоры клапанов проверка регулировка", "top_k": 6},
                    )
                ],
                provider="openai_compat",
                model="f6-stub-model",
                prompt_tokens=80,
                completion_tokens=20,
                usage_source="provider_observed",
                latency_ms=12,
                finish_reason="tool_calls",
                correlation_id=correlation_id,
            )
        return LLMResponse(
            content=json.dumps(
                {
                    "answer_summary": "Выполните проверку по руководству.",
                    "details": "Проверьте показания согласно документации двигателя.",
                    "cited_chunk_ids": [],
                    "engineering_hypotheses": [],
                    "insufficient_evidence": False,
                },
                ensure_ascii=False,
            ),
            tool_calls=[],
            provider="openai_compat",
            model="f6-stub-model",
            prompt_tokens=80,
            completion_tokens=30,
            usage_source="provider_observed",
            latency_ms=15,
            finish_reason="stop",
            correlation_id=correlation_id,
        )

    def provider_metadata(self) -> dict[str, Any]:
        return {"provider": "openai_compat", "model": "f6-stub-model"}

    def readiness_status(self, *, timeout_s: float = 2.0) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "status": "ok" if self.ready else "degraded",
            "reason": self.reason if self.ready else "http_503",
            "probe": "models",
            "provider": "openai_compat",
            "model": "f6-stub-model",
            "endpoint_host": "127.0.0.1",
            "is_external": False,
            "egress_allowed": True,
            "circuit_state": "closed",
            "budget_ok": True,
            "daily_budget_usd": 10.0,
            "daily_budget_committed_usd": 0.0,
            "daily_budget_remaining_usd": 10.0,
        }


# ---------------------------------------------------------------------------
# 1. Actual LLM Readiness + Degraded Status & Restricted Docs
# ---------------------------------------------------------------------------


def test_f6_llm_readiness_models_health_fallback_and_failure_modes(tmp_path: Path) -> None:
    """Verify zero-token LLM readiness probes (/models + /health fallback) and degraded failure reasons."""
    secret_key = "sk-top-secret-llm-api-key-98765432109876543210"
    settings = _make_settings(
        tmp_path,
        dm_llm_base_url="http://127.0.0.1:11434/v1",
        dm_llm_api_key=secret_key,
    )

    # Case A: GET /v1/models -> 200 OK
    def _models_ok(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/v1/models"
        assert request.headers.get("Authorization") == f"Bearer {secret_key}"
        return httpx.Response(200, json={"object": "list", "data": [{"id": "qwen2.5:14b"}]})

    provider_ok = EgressSafeLLMProvider(settings, transport=httpx.MockTransport(_models_ok))
    status_ok = provider_ok.readiness_status()
    assert status_ok["ready"] is True
    assert status_ok["status"] == "ok"
    assert status_ok["probe"] == "models"
    assert provider_ok.health_check() is True
    assert secret_key not in json.dumps(status_ok)

    # Case B: GET /v1/models -> 404, fallback GET /health -> 200 ok
    seen_paths: list[str] = []

    def _health_fallback(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/v1/models":
            return httpx.Response(404)
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(404)

    provider_fb = EgressSafeLLMProvider(settings, transport=httpx.MockTransport(_health_fallback))
    status_fb = provider_fb.readiness_status()
    assert status_fb["ready"] is True
    assert status_fb["probe"] == "health"
    assert seen_paths == ["/v1/models", "/health"]

    # Case C: /health returns unhealthy loading state
    def _health_unhealthy(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(405)
        return httpx.Response(200, json={"status": "loading_model"})

    provider_unhealthy = EgressSafeLLMProvider(settings, transport=httpx.MockTransport(_health_unhealthy))
    status_unhealthy = provider_unhealthy.readiness_status()
    assert status_unhealthy["ready"] is False
    assert status_unhealthy["status"] == "degraded"
    assert status_unhealthy["reason"] == "unhealthy_loading_model"

    # Case D: /v1/models -> 503
    provider_503 = EgressSafeLLMProvider(
        settings,
        transport=httpx.MockTransport(lambda req: httpx.Response(503)),
    )
    status_503 = provider_503.readiness_status()
    assert status_503["ready"] is False
    assert status_503["reason"] == "http_503"

    # Case E: Redirect disallowed
    provider_redir = EgressSafeLLMProvider(
        settings,
        transport=httpx.MockTransport(lambda req: httpx.Response(302, headers={"Location": "https://evil.example"})),
    )
    status_redir = provider_redir.readiness_status()
    assert status_redir["ready"] is False
    assert status_redir["reason"] == "redirect_blocked"

    # Case F: Timeout
    def _raise_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    provider_to = EgressSafeLLMProvider(settings, transport=httpx.MockTransport(_raise_timeout))
    status_to = provider_to.readiness_status()
    assert status_to["ready"] is False
    assert status_to["reason"] == "timeout"


def test_f6_llm_readiness_egress_circuit_and_budget_pre_socket_gates(tmp_path: Path) -> None:
    """Verify egress, unsafe IP, circuit breaker, and daily budget exhaustion degrade with 0 calls."""
    calls = {"count": 0}

    def _fail_if_called(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(200, json={"data": []})

    transport = httpx.MockTransport(_fail_if_called)

    # External host blocked by default DM_ALLOW_EXTERNAL_MANUAL_EGRESS=0
    ext_settings = _make_settings(
        tmp_path,
        dm_llm_base_url="https://api.external-llm.example/v1",
        dm_allow_external_manual_egress=False,
    )
    ext_res = EgressSafeLLMProvider(ext_settings, transport=transport).readiness_status()
    assert ext_res["ready"] is False
    assert ext_res["reason"] == "egress_blocked"
    assert ext_res["egress_allowed"] is False

    # Unsafe link-local IP rejected pre-socket
    unsafe_settings = _make_settings(
        tmp_path,
        dm_llm_base_url="http://169.254.169.254/v1",
        dm_allow_external_manual_egress=True,
    )
    unsafe_res = EgressSafeLLMProvider(unsafe_settings, transport=transport).readiness_status()
    assert unsafe_res["ready"] is False
    assert unsafe_res["reason"] == "egress_unsafe_ip"

    # Open circuit breaker
    local_settings = _make_settings(tmp_path, dm_llm_base_url="http://127.0.0.1:11434/v1")
    cb_provider = EgressSafeLLMProvider(local_settings, transport=transport)
    for _ in range(cb_provider._circuit_breaker.failure_threshold):
        cb_provider._circuit_breaker.record_upstream_failure()
    cb_res = cb_provider.readiness_status()
    assert cb_res["ready"] is False
    assert cb_res["reason"] == "circuit_breaker_open"
    assert cb_res["circuit_state"] == "open"

    # Daily USD budget exhausted
    budget_settings = _make_settings(
        tmp_path,
        dm_llm_base_url="http://127.0.0.1:11434/v1",
        dm_llm_daily_budget_usd=1.0,
    )
    budget_provider = EgressSafeLLMProvider(budget_settings, transport=transport)
    budget_provider._daily_committed_usd = 1.0
    budget_res = budget_provider.readiness_status()
    assert budget_res["ready"] is False
    assert budget_res["reason"] == "daily_budget_exhausted"
    assert budget_res["budget_ok"] is False

    assert calls["count"] == 0, "Pre-socket policy gates must make zero network calls"


def test_f6_health_strict_mode_restricted_docs_and_default_secret_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify /api/v1/health reports llm_ok, ?strict=true returns 503 on degradation, and /docs is 404 by default."""
    llm_stub = _StubLLMProvider(ready=True)
    settings = _make_settings(tmp_path, dm_token_secret="dev-only-change-me")

    app = create_app(
        settings=settings,
        ml_client=_StubMLClient(healthy=True),
        toir_client=_StubTOiRClient(healthy=True),
        llm_provider=llm_stub,  # type: ignore[arg-type]
    )

    with caplog.at_level(logging.WARNING, logger="digital_mechanic"):
        with TestClient(app) as client:
            assert any("insecure_default_token_secret" in rec.getMessage() for rec in caplog.records)
            assert not any("dev-only-change-me" in rec.getMessage() for rec in caplog.records)

            # Healthy checks
            h_ok = client.get("/api/v1/health")
            assert h_ok.status_code == 200
            h_data = h_ok.json()
            assert h_data["status"] == "ok"
            assert h_data["ml_ok"] is True
            assert h_data["toir_ok"] is True
            assert h_data["llm_ok"] is True
            assert h_data["degraded_reasons"] == []
            assert h_data["llm"]["ready"] is True

            assert client.get("/api/v1/health?strict=true").status_code == 200

            # Restricted docs by default (404), while Python app.openapi() remains available
            for doc_path in ("/docs", "/redoc", "/openapi.json"):
                assert client.get(doc_path).status_code == 404, f"{doc_path} must be disabled by default"
            assert "/api/v1/health" in app.openapi().get("paths", {})

            # Degraded LLM check: normal /health stays 200 (UI compatible), ?strict=true returns 503
            llm_stub.ready = False
            h_deg = client.get("/api/v1/health")
            assert h_deg.status_code == 200
            deg_data = h_deg.json()
            assert deg_data["status"] == "degraded"
            assert deg_data["llm_ok"] is False
            assert "llm_http_503" in deg_data["degraded_reasons"]

            h_strict = client.get("/api/v1/health?strict=true")
            assert h_strict.status_code == 503
            assert h_strict.json()["status"] == "degraded"
            assert h_strict.json()["llm_ok"] is False

    # Opt-in debug docs toggle
    app_docs = create_app(
        settings=_make_settings(tmp_path / "docs_on"),
        ml_client=_StubMLClient(healthy=True),
        toir_client=_StubTOiRClient(healthy=True),
        llm_provider=_StubLLMProvider(ready=True),  # type: ignore[arg-type]
        enable_api_docs=True,
    )
    with TestClient(app_docs) as client_docs:
        assert client_docs.get("/docs").status_code == 200
        assert client_docs.get("/openapi.json").status_code == 200


# ---------------------------------------------------------------------------
# 2. Optional Authenticated Access (Basic + Bearer / X-Access-Token)
# ---------------------------------------------------------------------------


def test_f6_optional_app_authenticated_access_and_log_secret_hygiene(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify optional standalone Basic Auth and Bearer/X-Access-Token protection without leaking credentials."""
    basic_pwd = "JudgeStandPass-2026-Secret!"
    access_tok = "dm-stand-access-token-secret-2026"
    app = create_app(
        settings=_make_settings(tmp_path),
        ml_client=_StubMLClient(healthy=True),
        toir_client=_StubTOiRClient(healthy=True),
        llm_provider=_StubLLMProvider(ready=True),  # type: ignore[arg-type]
        access_basic_user="judge",
        access_basic_password=basic_pwd,
        access_token=access_tok,
    )

    with caplog.at_level(logging.INFO, logger="digital_mechanic"):
        with TestClient(app) as client:
            # Exempt health & robots routes stay reachable without auth
            assert client.get("/api/v1/health").status_code == 200
            assert client.get("/robots.txt").status_code == 200

            # Unauthenticated access is rejected with 401 and WWW-Authenticate challenge
            unauth = client.get("/api/v1/vehicles")
            assert unauth.status_code == 401
            assert unauth.json()["code"] == "ACCESS_AUTH_REQUIRED"
            assert "Basic" in unauth.headers.get("WWW-Authenticate", "")

            # Wrong Basic password rejected
            bad_basic = base64.b64encode(b"judge:wrong-password").decode("ascii")
            assert client.get("/api/v1/vehicles", headers={"Authorization": f"Basic {bad_basic}"}).status_code == 401

            # Valid Basic credentials accepted
            good_basic = base64.b64encode(f"judge:{basic_pwd}".encode()).decode("ascii")
            assert client.get("/api/v1/vehicles", headers={"Authorization": f"Basic {good_basic}"}).status_code == 200

            # Valid Bearer token accepted
            assert client.get("/api/v1/vehicles", headers={"Authorization": f"Bearer {access_tok}"}).status_code == 200

            # Valid X-Access-Token accepted
            assert client.get("/api/v1/vehicles", headers={"X-Access-Token": access_tok}).status_code == 200

    all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert basic_pwd not in all_logs
    assert access_tok not in all_logs
    assert good_basic not in all_logs


# ---------------------------------------------------------------------------
# 3. Structured Unresolved-Question & Source-Conflict Support Escalation Events
# ---------------------------------------------------------------------------


def test_f6_support_escalation_event_unit_and_http_strict_sanitization(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify dm.support_event.v1 logs metadata only — zero source text, quotes, claim prose, prompts, or secrets."""
    secret_prompt = "Проверьте зазор клапанов! Authorization: Bearer sk-live-secret-123456789012345678901234"
    secret_quote_a = "СЕКРЕТНАЯ ЦИТАТА ИЗ РУКОВОДСТВА А: зазор 0.25 мм через 15 минут"
    secret_quote_b = "СЕКРЕТНАЯ ЦИТАТА ИЗ РУКОВОДСТВА Б: зазор 0.30 мм через 30 минут"
    secret_gap_step = "Уникальный текст рекомендации, который не должен попадать в лог"

    gap = ManualEvidenceGap(
        engine_model="ЯМЗ-236М2",
        fault_code="F11",
        reason_code="PHYSICALLY_IMPOSSIBLE",
        checked_documents=["G1-YAMZ236M2-OP", "G1-YAMZ236M2-REP"],
        recommendation_text=secret_gap_step,
    )
    conflict = SourceConflict(
        topic="Тепловой зазор клапанов (уникальная тема)",
        conflict_kind="numeric",
        source_a=TicketReference(
            document_id="G1-YAMZ236M2-OP",
            manual="236-3902150-Б РЭ",
            pdf_page=71,
            verbatim_quote=secret_quote_a,
            chunk_id="chunk-a",
            document_sha256="a" * 64,
            document_version="v1",
            index_version="idx-v1",
        ),
        claim_a=secret_quote_a,
        source_b=TicketReference(
            document_id="G1-YAMZ236M2-REP",
            manual="236.01.01 РК",
            pdf_page=112,
            verbatim_quote=secret_quote_b,
            chunk_id="chunk-b",
            document_sha256="b" * 64,
            document_version="v1",
            index_version="idx-v1",
        ),
        claim_b=secret_quote_b,
        conservative_guidance="Уточните процедуру у инженера-технолога перед регулировкой.",
        requires_specialist_clarification=True,
    )

    event = build_support_escalation_event(
        correlation_id="corr-f6-unit",
        route="/api/v1/chats/test/messages",
        chat_id="chat-f6-1",
        context_version=2,
        vehicle_id="SYN-001",
        session_id="SYN-S-0001",
        engine_model="ЯМЗ-236М2",
        engine_group="G1",
        session_state="INSUFFICIENT_EVIDENCE",
        anomaly_type="F11",
        evidence_gap=gap,
        source_conflicts=[conflict],
        cited_pages=[("G1-YAMZ236M2-OP", 71), ("G1-YAMZ236M2-REP", 112)],
        question_text=secret_prompt,
        error_codes=["PHYSICALLY_IMPOSSIBLE"],
    )

    assert event["event"] == "support_escalation"
    assert event["schema_version"] == SUPPORT_EVENT_SCHEMA_VERSION
    assert event["escalation_kind"] == "unresolved_and_conflict"
    assert event["question_sha256"] and len(event["question_sha256"]) == 16
    assert event["question_char_len"] == len(secret_prompt.strip())
    assert event["evidence_gap"]["reason_code"] == "PHYSICALLY_IMPOSSIBLE"
    assert len(event["conflicts"]) == 1
    assert event["conflicts"][0]["source_a_doc"] == "G1-YAMZ236M2-OP"
    assert event["conflicts"][0]["source_b_doc"] == "G1-YAMZ236M2-REP"

    serialized = json.dumps(event, ensure_ascii=False)
    for forbidden_text in (
        secret_prompt,
        "sk-live-secret",
        secret_quote_a,
        secret_quote_b,
        secret_gap_step,
        "уникальная тема",
    ):
        assert forbidden_text not in serialized, f"Leaked forbidden content into support event: {forbidden_text!r}"

    # Live HTTP emission on impossible pair (/diagnose) and dual-source conflict (/messages)
    app = create_app(
        settings=_make_settings(tmp_path),
        ml_client=_StubMLClient(healthy=True, impossible_pair=True),
        toir_client=_StubTOiRClient(healthy=True),
        llm_provider=_StubLLMProvider(ready=True),  # type: ignore[arg-type]
    )

    with caplog.at_level(logging.WARNING, logger="digital_mechanic.support"):
        with TestClient(app) as client:
            chat = client.post("/api/v1/chats").json()
            cid = chat["chat_id"]
            token = chat["chat_token"]
            hdr = {"X-Chat-Token": token}

            assert client.post(
                f"/api/v1/chats/{cid}/select",
                json={"vehicle_id": "SYN-001", "session_id": "SYN-S-0001"},
                headers=hdr,
            ).status_code == 200

            diag = client.post(f"/api/v1/chats/{cid}/diagnose", headers=hdr)
            assert diag.status_code == 200
            assert diag.json()["state"] == "INSUFFICIENT_EVIDENCE"

            # Separate clean SELECTED chat triggers pure dual-source ЯМЗ-236 valve clearance conflict
            chat2 = client.post("/api/v1/chats").json()
            cid2 = chat2["chat_id"]
            token2 = chat2["chat_token"]
            hdr2 = {"X-Chat-Token": token2}
            assert client.post(
                f"/api/v1/chats/{cid2}/select",
                json={"vehicle_id": "SYN-001", "session_id": "SYN-S-0001"},
                headers=hdr2,
            ).status_code == 200

            raw_question = (
                "Через сколько минут после остановки проверять тепловые зазоры клапанов ЯМЗ-236М2? "
                "TOKEN=sk-leakcheck-123456789012345678901234"
            )
            msg = client.post(
                f"/api/v1/chats/{cid2}/messages",
                json={"content": raw_question},
                headers=hdr2,
            )
            assert msg.status_code == 200
            assert len(msg.json()["sections"]["source_conflicts"]) >= 1

    events = list(app.state.support_events)
    assert len(events) >= 2
    kinds = {e["escalation_kind"] for e in events}
    assert "unresolved_question" in kinds
    assert "source_conflict" in kinds

    conflict_ev = [e for e in events if e["escalation_kind"] == "source_conflict"][-1]
    assert {"G1-YAMZ236M2-OP", "G1-YAMZ236M2-REP"}.issubset(set(conflict_ev["checked_document_ids"]))
    assert conflict_ev["question_sha256"] and len(conflict_ev["question_sha256"]) == 16

    support_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "support_escalation" in support_logs
    for leak in (token, token2, "sk-leakcheck", "Через сколько минут", "claim_a", "claim_b"):
        assert leak not in support_logs
        assert leak not in json.dumps(events, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 4. Private Verified External Materials Downloader
# ---------------------------------------------------------------------------


def _build_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, content in entries.items():
            zf.writestr(arcname, content)
    return buf.getvalue()


def test_f6_external_materials_downloader_positive_and_negative_controls(tmp_path: Path) -> None:
    """Verify private authenticated downloads, SHA-256 checks, safe extraction, --verify-only, and attacks."""
    secret_token = "private-materials-bearer-token-99999"

    mock_zip_bytes = _build_zip_bytes(
        {
            "customer_mock_root/mock_ml/app.py": b"app = object()\n",
            "customer_mock_root/mock_toir/app.py": b"app = object()\n",
            "customer_mock_root/data/vehicles.json": b'{"vehicles": []}\n',
            "customer_mock_root/data/fault_types.json": b'{"fault_types": []}\n',
        }
    )
    mock_zip_sha = hashlib.sha256(mock_zip_bytes).hexdigest()

    # Package the repo's synthetic fixture index so IndexStore.load(verify_integrity=True) verifies real integrity
    fixture_index_dir = REPO_ROOT / "fixtures" / "index"
    index_entries: dict[str, bytes] = {}
    for p in sorted(fixture_index_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(fixture_index_dir).as_posix()
            index_entries[f"index_pkg/{rel}"] = p.read_bytes()
    index_zip_bytes = _build_zip_bytes(index_entries)
    index_zip_sha = hashlib.sha256(index_zip_bytes).hexdigest()

    server_port_box: dict[str, int] = {}

    class _PrivateMaterialHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.headers.get("Authorization") != f"Bearer {secret_token}":
                self.send_response(401)
                self.end_headers()
                return
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/mock.zip")
                self.end_headers()
                return
            if self.path == "/manifest.json":
                port = server_port_box["port"]
                payload = json.dumps(
                    {
                        "mock_archive": {
                            "url": f"http://127.0.0.1:{port}/mock.zip",
                            "sha256": mock_zip_sha,
                        },
                        "index_archive": {
                            "url": f"http://127.0.0.1:{port}/index.zip",
                            "sha256": index_zip_sha,
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/mock.zip":
                self.send_response(200)
                self.send_header("Content-Length", str(len(mock_zip_bytes)))
                self.end_headers()
                self.wfile.write(mock_zip_bytes)
                return
            if self.path == "/index.zip":
                self.send_response(200)
                self.send_header("Content-Length", str(len(index_zip_bytes)))
                self.end_headers()
                self.wfile.write(index_zip_bytes)
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _PrivateMaterialHandler)
    server_port_box["port"] = srv.server_port
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        auth_headers = fetcher.build_auth_headers_from_env({"DM_EXTERNAL_MATERIALS_TOKEN": secret_token})
        assert auth_headers["Authorization"] == f"Bearer {secret_token}"

        # Also check Basic Auth env alias support
        basic_hdrs = fetcher.build_auth_headers_from_env(
            {"DM_EXTERNAL_MATERIALS_BASIC_USER": "u", "DM_EXTERNAL_MATERIALS_BASIC_PASSWORD": "p"}
        )
        assert basic_hdrs["Authorization"].startswith("Basic ")

        manuals_dir = tmp_path / "manuals_unused"
        mock_dir = tmp_path / "mock"
        index_dir = tmp_path / "index"

        # Positive: fetch via private manifest, verify SHA-256, extract, verify IndexStore integrity
        res = fetcher.run_fetch_and_verify(
            manuals_dir=manuals_dir,
            mock_dir=mock_dir,
            index_dir=index_dir,
            manifest_url=f"{base}/manifest.json",
            headers=auth_headers,
        )
        assert res["ok"] is True
        assert (mock_dir / "mock_ml" / "app.py").is_file()
        assert (mock_dir / "data" / "vehicles.json").is_file()
        assert res["index_archive"]["integrity"]["ok"] is True
        assert secret_token not in json.dumps(res)

        # Positive: offline --verify-only passes without network
        verify_res = fetcher.run_fetch_and_verify(
            manuals_dir=manuals_dir,
            mock_dir=mock_dir,
            index_dir=index_dir,
            verify_only=True,
        )
        assert verify_res["ok"] is True
        assert verify_res["mock_archive"]["ok"] is True
        assert verify_res["index_archive"]["ok"] is True

        # Positive: re-downloading an already-verified file returns already_verified
        cached_path = tmp_path / "cached_mock.zip"
        dl1 = fetcher.download_verified_file(
            f"{base}/mock.zip", cached_path, expected_sha256=mock_zip_sha, headers=auth_headers
        )
        assert dl1["status"] == "downloaded_verified"
        dl2 = fetcher.download_verified_file(
            f"{base}/mock.zip", cached_path, expected_sha256=mock_zip_sha, headers=auth_headers
        )
        assert dl2["status"] == "already_verified"

        # Negative: missing auth -> 401
        with pytest.raises(fetcher.ExternalMaterialError, match="HTTP 401"):
            fetcher.fetch_json_manifest(f"{base}/manifest.json", headers={})

        # Negative: SHA-256 mismatch deletes staging temp file and never creates target
        bad_dest = tmp_path / "bad_sha.zip"
        with pytest.raises(fetcher.ExternalMaterialError, match="SHA-256 mismatch"):
            fetcher.download_verified_file(
                f"{base}/mock.zip",
                bad_dest,
                expected_sha256="0" * 64,
                headers=auth_headers,
            )
        assert not bad_dest.exists()
        assert not list(tmp_path.glob("*.download.tmp"))

        # Negative: redirects disabled
        with pytest.raises(fetcher.ExternalMaterialError, match="Redirects are disabled"):
            fetcher.download_verified_file(
                f"{base}/redirect",
                tmp_path / "redir.zip",
                expected_sha256=mock_zip_sha,
                headers=auth_headers,
            )
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)

    # Negative: non-loopback plaintext HTTP rejected
    with pytest.raises(fetcher.ExternalMaterialError, match="Plaintext HTTP is disallowed"):
        fetcher.validate_material_url("http://files.private.example/manual.pdf")

    # Negative: link-local SSRF range rejected
    with pytest.raises(fetcher.ExternalMaterialError, match="disallowed network range"):
        fetcher.validate_material_url("https://169.254.169.254/latest/meta-data")

    # Negative: Zip-Slip traversal rejected
    slip_zip = tmp_path / "slip.zip"
    slip_zip.write_bytes(_build_zip_bytes({"../escape.txt": b"pwned"}))
    with pytest.raises(fetcher.ExternalMaterialError, match="Path traversal"):
        fetcher.safe_extract_zip(slip_zip, tmp_path / "extract_slip")

    # Negative: Symlink entry in ZIP rejected
    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("link_to_etc")
        zi.external_attr = (0o120777 << 16)
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(fetcher.ExternalMaterialError, match="Symlink archive entry rejected"):
        fetcher.safe_extract_zip(sym_zip, tmp_path / "extract_sym")


# ---------------------------------------------------------------------------
# 5. Expanded License, Customer Mock, Secret & Full Git History Gate
# ---------------------------------------------------------------------------


def test_f6_license_gate_blocks_mocks_copyleft_node_secrets_and_passes_clean_repo() -> None:
    """Verify expanded license_gate catches mock hashes/paths, copyleft Node deps, secrets, and Yandex URLs."""
    # Exact mock SHA-256 detection
    fake_mock = b"official-customer-mock-simulation"
    fake_sha = hashlib.sha256(fake_mock).hexdigest()
    f_mock_sha = license_gate.check_blob(
        "misc/blob.bin",
        fake_mock,
        source="test",
        banned_mock_sha256s={fake_sha: "official_mock/data/vehicles.json"},
    )
    assert any(f.rule == "CUSTOMER_MOCK_SHA256" for f in f_mock_sha)

    # Customer mock path & forbidden archive/office doc
    f_mock_path = license_gate.check_blob("data/mock/mock_ml/app.py", b"x=1\n", source="test")
    assert any(f.rule == "CUSTOMER_MOCK_OR_DATA_PATH" for f in f_mock_path)

    for ext in ("pack.zip", "spec.docx", "sheet.xlsx"):
        f_ext = license_gate.check_blob(f"docs/{ext}", b"PK\x03\x04", source="test")
        assert any(f.rule == "FORBIDDEN_ARCHIVE_OR_OFFICE_DOC" for f in f_ext)

    # Copyleft Node package-lock.json detection
    bad_lock = json.dumps({"packages": {"node_modules/badpkg": {"license": "AGPL-3.0-only"}}}).encode("utf-8")
    f_node = license_gate.check_blob("package-lock.json", bad_lock, source="test")
    assert any(f.rule == "COPYLEFT_NODE_DEPENDENCY" for f in f_node)

    # Secret & hardcoded customer Yandex Disk URL detection
    for sample_payload in (
        b"AWS_KEY=AKIAIOSFODNN7EXAMPLE\n",
        b"GOOGLE_KEY=AIzaSyDummyKeyValue12345678901234567890\n",
        b"YANDEX_TOKEN=y0_AgAAAABdummyTokenValue12345678901234\n",
        b"LINK=https://disk.yandex.ru/d/AbCdEfGh123456\n",
    ):
        f_sec = license_gate.check_blob("docs/leaked.txt", sample_payload, source="test")
        assert any(f.rule == "POTENTIAL_SECRET" for f in f_sec), f"Missed secret in {sample_payload!r}"

    # Positive full-history scan on current repo
    report = license_gate.build_gate_report(REPO_ROOT, check_git_history_flag=True)
    assert report["passed"] is True, report["findings"]
    assert report["findings_count"] == 0
    assert report["protected_manual_hashes_checked"] == 6
    assert report["protected_customer_mock_hashes_checked"] == 7
    assert (report["git_commits_scanned"] or 0) >= 1


# ---------------------------------------------------------------------------
# 6. Economics Full-Scenario Audit, Failed vs Succeeded, 50/26/2-3 Annual & XLSX
# ---------------------------------------------------------------------------


def test_f6_economics_lexical_zero_fix_failed_vs_succeeded_annual_and_xlsx(tmp_path: Path) -> None:
    """Verify lexical_zero draft/fallback bugfix, failed vs succeeded accounting, 50/26/2-3 annual, and 4-sheet XLSX."""
    db_path = tmp_path / "f6_econ.sqlite3"
    store = SQLiteStateStore(db_path, token_secret="econ-f6-secret")
    now = _utc_now()
    try:
        chat, _ = store.create_chat_session()
        attempts = [
            # Scenario A: complete scenario including server_draft_builder & extractive_fallback (lexical_zero)
            AttemptRecord(
                attempt_id="f6-a-ml",
                chat_id=chat.chat_id,
                scenario_id="scen-complete-with-draft",
                correlation_id="corr-a",
                step_kind="ml_diagnosis",
                provider="mock_ml",
                model="mock-v1",
                prompt_tokens=None,
                completion_tokens=None,
                embedding_tokens=None,
                llm_cost_usd=0.0,
                embedding_cost_usd=0.0,
                usage_source="provider_observed",
                accounting_complete=True,
                latency_ms=12,
                succeeded=True,
                created_at=now,
            ),
            AttemptRecord(
                attempt_id="f6-a-emb",
                chat_id=chat.chat_id,
                scenario_id="scen-complete-with-draft",
                correlation_id="corr-a",
                step_kind="query_embedding",
                provider="local_lexical_rag",
                model="bm25_plus",
                prompt_tokens=None,
                completion_tokens=None,
                embedding_tokens=0,
                llm_cost_usd=0.0,
                embedding_cost_usd=0.0,
                usage_source="lexical_zero",
                accounting_complete=True,
                latency_ms=3,
                succeeded=True,
                created_at=now,
            ),
            AttemptRecord(
                attempt_id="f6-a-ans",
                chat_id=chat.chat_id,
                scenario_id="scen-complete-with-draft",
                correlation_id="corr-a",
                step_kind="answer_generation",
                provider="parametric_api_economy",
                model="parametric-mini",
                prompt_tokens=1000,
                completion_tokens=200,
                embedding_tokens=None,
                llm_cost_usd=None,
                embedding_cost_usd=None,
                usage_source="provider_observed",
                accounting_complete=True,
                latency_ms=540,
                succeeded=True,
                created_at=now,
            ),
            AttemptRecord(
                attempt_id="f6-a-draft",
                chat_id=chat.chat_id,
                scenario_id="scen-complete-with-draft",
                correlation_id="corr-a",
                step_kind="ticket_drafting",
                provider="server_draft_builder",
                model="deterministic_v1",
                prompt_tokens=None,
                completion_tokens=None,
                embedding_tokens=None,
                llm_cost_usd=0.0,
                embedding_cost_usd=0.0,
                usage_source="lexical_zero",
                accounting_complete=True,
                latency_ms=8,
                succeeded=True,
                created_at=now,
            ),
            AttemptRecord(
                attempt_id="f6-a-fb",
                chat_id=chat.chat_id,
                scenario_id="scen-complete-with-draft",
                correlation_id="corr-a",
                step_kind="fallback_execution",
                provider="extractive_fallback",
                model="deterministic_v1",
                prompt_tokens=None,
                completion_tokens=None,
                embedding_tokens=None,
                llm_cost_usd=0.0,
                embedding_cost_usd=0.0,
                usage_source="lexical_zero",
                accounting_complete=True,
                latency_ms=5,
                succeeded=True,
                created_at=now,
            ),
            # Scenario B: mixed succeeded + failed priced + failed unknown (must preserve NULL != 0)
            AttemptRecord(
                attempt_id="f6-b-ok",
                chat_id=chat.chat_id,
                scenario_id="scen-mixed-fail-unknown",
                correlation_id="corr-b",
                step_kind="tool_selection",
                provider="parametric_api_economy",
                model="parametric-mini",
                prompt_tokens=500,
                completion_tokens=100,
                embedding_tokens=None,
                llm_cost_usd=None,
                embedding_cost_usd=None,
                usage_source="provider_observed",
                accounting_complete=True,
                latency_ms=220,
                succeeded=True,
                created_at=now,
            ),
            AttemptRecord(
                attempt_id="f6-b-fail-priced",
                chat_id=chat.chat_id,
                scenario_id="scen-mixed-fail-unknown",
                correlation_id="corr-b",
                step_kind="retry_correction",
                provider="parametric_api_economy",
                model="parametric-mini",
                prompt_tokens=400,
                completion_tokens=50,
                embedding_tokens=None,
                llm_cost_usd=0.0005,
                embedding_cost_usd=0.0,
                usage_source="provider_observed",
                accounting_complete=True,
                latency_ms=310,
                succeeded=False,
                error_code="VERIFIER_RETRY",
                created_at=now,
            ),
            AttemptRecord(
                attempt_id="f6-b-fail-unk",
                chat_id=chat.chat_id,
                scenario_id="scen-mixed-fail-unknown",
                correlation_id="corr-b",
                step_kind="answer_generation",
                provider="openai_compat",
                model="qwen2.5:14b",
                prompt_tokens=None,
                completion_tokens=None,
                embedding_tokens=None,
                llm_cost_usd=None,
                embedding_cost_usd=None,
                usage_source="unknown_missing",
                accounting_complete=False,
                latency_ms=1200,
                succeeded=False,
                error_code="TURN_TIMEOUT",
                created_at=now,
            ),
        ]
        for att in attempts:
            store.record_attempt(att)
    finally:
        store.close_all()

    out_xlsx = tmp_path / "out" / "economics_f6.xlsx"
    rc = economics_cli.main(
        [
            "--db",
            str(db_path),
            "--output-xlsx",
            str(out_xlsx),
            "--stdout-format",
            "json",
        ]
    )
    assert rc == 0
    assert out_xlsx.is_file()

    report = economics_cli.build_economics_report(db_path=db_path)
    scenarios = {s["scenario_id"]: s for s in report["table_1_full_scenario_cost"]["recorded_scenarios"]}

    # Bugfix check: lexical_zero ticket_drafting & fallback_execution do NOT falsely poison Scenario A
    sc_a = scenarios["scen-complete-with-draft"]
    assert sc_a["accounting_complete"] is True
    assert sc_a["scenario_path_status"] == "succeeded"
    assert sc_a["llm_calls_count"] == 1
    assert sc_a["succeeded_llm_calls_count"] == 1
    assert sc_a["failed_llm_calls_count"] == 0
    assert sc_a["total_actual_cost_usd"] == pytest.approx(0.00054, abs=1e-8)

    # Failed vs succeeded & NULL != 0 preservation in Scenario B
    sc_b = scenarios["scen-mixed-fail-unknown"]
    assert sc_b["accounting_complete"] is False
    assert sc_b["scenario_path_status"] == "succeeded_with_retries_or_failures"
    assert sc_b["succeeded_llm_calls_count"] == 1
    assert sc_b["failed_llm_calls_count"] == 2
    assert sc_b["failed_unknown_accounting_attempts"] == 1
    assert sc_b["known_succeeded_cost_usd"] > 0.0
    assert sc_b["known_failed_cost_usd"] == pytest.approx(0.0005, abs=1e-8)
    assert sc_b["total_actual_cost_usd"] is None

    # Annual 50 / 26 / 2-3 fleet metrics
    t4 = report["table_4_fleet_extrapolation"]
    assert t4["assumptions"]["vehicles_count"] == 50
    assert t4["assumptions"]["nominal_checks_per_vehicle_per_year"] == 26
    assert t4["assumptions"]["nominal_annual_checks_fleet"] == 1300
    first_tariff = t4["recurring_fleet_costs_by_tariff"][0]
    assert len(first_tariff["range_summary"]["annual_fleet_usd"]) == 3
    assert len(first_tariff["range_summary"]["annual_fleet_rub"]) == 3

    # Inspect pure-stdlib OpenXML 4-sheet XLSX workbook
    with zipfile.ZipFile(out_xlsx, "r") as zf:
        names = set(zf.namelist())
        expected_entries = {
            "[Content_Types].xml",
            "xl/workbook.xml",
            "xl/worksheets/sheet1.xml",
            "xl/worksheets/sheet4.xml",
        }
        assert expected_entries <= names
        wb_xml = ET.fromstring(zf.read("xl/workbook.xml"))
        sheet_names = [el.attrib["name"] for el in wb_xml.iter() if el.tag.endswith("}sheet")]
        assert sheet_names == [
            "1_Full_Scenario",
            "2_Per_Step",
            "3_One_Time_Indexing",
            "4_Fleet_50_Annual",
        ]
        sheet1_text = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
        assert "scen-complete-with-draft" in sheet1_text
        assert "scen-mixed-fail-unknown" in sheet1_text
        assert "UNKNOWN" in sheet1_text
        sheet4_text = zf.read("xl/worksheets/sheet4.xml").decode("utf-8")
        assert "1300" in sheet4_text
        assert "26" in sheet4_text


# ---------------------------------------------------------------------------
# 7. Auth Deploy Overlay & Release Checklist Hygiene
# ---------------------------------------------------------------------------


def test_f6_auth_deploy_overlay_and_release_checklist() -> None:
    """Verify deploy/Caddyfile.auth, deploy/compose.auth.yaml (LF + Compose merge), and docs/RELEASE_CHECKLIST.md."""
    caddy_auth = REPO_ROOT / "deploy" / "Caddyfile.auth"
    compose_auth = REPO_ROOT / "deploy" / "compose.auth.yaml"
    checklist = REPO_ROOT / "docs" / "RELEASE_CHECKLIST.md"

    for p in (caddy_auth, compose_auth):
        assert p.is_file()
        rel_posix = p.relative_to(REPO_ROOT).as_posix()
        git_blob = subprocess.run(
            ["git", "cat-file", "-p", f"HEAD:{rel_posix}"],
            cwd=REPO_ROOT,
            capture_output=True,
            check=False,
        )
        if git_blob.returncode == 0:
            assert b"\r" not in git_blob.stdout, f"Committed Git blob for {rel_posix} must use LF line endings"
        if os.name != "nt":
            assert b"\r" not in p.read_bytes(), f"{p.name} must use LF line endings"

    caddy_text = caddy_auth.read_text(encoding="utf-8")
    assert caddy_text.count("{") == caddy_text.count("}")
    assert "\n        basic_auth {" in caddy_text
    assert "{$DM_BASIC_AUTH_USER} {$DM_BASIC_AUTH_HASH}" in caddy_text
    assert "header_up -Authorization" in caddy_text
    assert "respond @blocked 404" in caddy_text

    checklist_text = checklist.read_text(encoding="utf-8")
    for token in (
        "scripts/license_gate.py",
        "scripts/fetch_external_materials.py",
        "deploy/compose.auth.yaml",
        "dm.support_event.v1",
        "180",
        "03.12 23:59",
    ):
        assert token in checklist_text

    docker_bin = shutil.which("docker")
    if docker_bin:
        env = os.environ.copy()
        env["DM_BASIC_AUTH_USER"] = "judge"
        env["DM_BASIC_AUTH_HASH"] = "$$2a$$14$$examplehashvalue000000000000000000000000000000"
        proc = subprocess.run(
            [
                docker_bin,
                "compose",
                "-f",
                str(REPO_ROOT / "deploy" / "compose.yaml"),
                "-f",
                str(REPO_ROOT / "deploy" / "compose.prod.yaml"),
                "-f",
                str(compose_auth),
                "config",
                "--format",
                "json",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=45,
        )
        assert proc.returncode == 0, proc.stderr
        cfg = json.loads(proc.stdout)
        caddy_vols = {v["target"]: v for v in cfg["services"]["caddy"]["volumes"]}
        assert Path(caddy_vols["/etc/caddy/Caddyfile"]["source"]).resolve() == caddy_auth.resolve()
        assert caddy_vols["/etc/caddy/Caddyfile"].get("read_only") is True
