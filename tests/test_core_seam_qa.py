"""Independent Backend Integration Seam QA Suite for integrated snapshot 6a285b3.

Covers prioritized cross-track integration seams against the local official mock archive
and local official OCR v2 index (CPU-only, offline, zero production code edits):

  - test_seam_01..06: Verified passing cross-track integration invariants on 6a285b3.
  - test_defect_01..07: Exact failing reproductions of concrete backend/agent seam defects
    for 09-integration repair.

Redaction guarantee: zero OEM PDF verbatim excerpts, zero raw customer dumps, zero secrets.
"""

from __future__ import annotations

import base64
import json
import sqlite3
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from agent.llm_provider import EgressSafeLLMProvider
from agent.policy import has_unnegated_drive_permission
from backend.api import create_app
from backend.toir_client import TOiRRejectedError, TOiRUnknownOutcomeError
from config.settings import Settings
from contracts.models import LLMResponse, LLMToolCall, TOiRTicketResponse
from tests.acceptance.p0_harness import (
    CANONICAL_DOCUMENT_IDS_BY_GROUP,
    EXACT_TOIR_REFERENCE_KEYS,
    EXACT_TOIR_WIRE_KEYS,
    OfficialMockBundle,
    PhysicalMockMLWrapper,
    PhysicalMockTOiRWrapper,
    discover_official_archive_path,
    inspect_index_dir,
    load_official_mock_apps,
    load_official_mock_bundle,
    resolve_index_dir,
    run_local_uvicorn,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _require_official_assets() -> tuple[Path, Path]:
    archive = discover_official_archive_path()
    if archive is None:
        pytest.skip("BLOCKED: Official mock archive missing (set DM_OFFICIAL_ARCHIVE_PATH).")
    try:
        idx_dir, _ = resolve_index_dir(mode="official")
    except FileNotFoundError as exc:
        pytest.skip(f"BLOCKED: Official OCR index missing ({exc}).")
    info = inspect_index_dir(idx_dir, verify_integrity=True)
    if not info.is_official_complete:
        pytest.skip(f"BLOCKED: Official index incomplete ({info.index_version}).")
    return archive, idx_dir


def _make_settings(
    tmp_path: Path,
    bundle: OfficialMockBundle,
    *,
    ml_url: str,
    toir_url: str,
    index_dir: Path,
    db_name: str,
    **overrides: Any,
) -> Settings:
    kw: dict[str, Any] = {
        "_env_file": None,
        "dm_ml_api_url": ml_url,
        "dm_toir_api_url": toir_url,
        "dm_vehicles_path": str(bundle.vehicles_path),
        "dm_fault_types_path": str(bundle.fault_types_path),
        "dm_index_dir": str(index_dir),
        "dm_sqlite_path": str(tmp_path / db_name),
        "dm_llm_provider": "stub",
        "dm_token_secret": "qa-seam-strong-secret-0123456789abcdef0123456789",
        "dm_rate_limit_per_min": 5000,
    }
    kw.update(overrides)
    return Settings(**kw)


class _SeamRecordingLLM:
    """Offline deterministic LLM stub capturing prompts and authorized tool lists."""

    def __init__(self, mode: str = "plain") -> None:
        self.mode = mode
        self.calls: list[dict[str, Any]] = []

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout_s: float = 30.0,
        *,
        correlation_id: str = "corr-seam",
    ) -> LLMResponse:
        tool_names = [t.get("function", {}).get("name") for t in tools if isinstance(t, dict)]
        self.calls.append({"messages": messages, "tool_names": tool_names, "mode": self.mode})

        if self.mode == "call_draft" and "prepare_ticket_draft" in tool_names:
            return LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        call_id=f"call-drf-{len(self.calls)}",
                        name="prepare_ticket_draft",
                        arguments={"reason": "Подготовить черновик заявки по запросу механика."},
                    )
                ],
                provider="stub",
                model="seam-stub",
                prompt_tokens=90,
                completion_tokens=20,
                usage_source="provider_observed",
                latency_ms=4.0,
                finish_reason="tool_calls",
                correlation_id=correlation_id,
            )

        if self.mode == "call_draft_with_inspection" and "prepare_ticket_draft" in tool_names:
            return LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        call_id=f"call-drf-ins-{len(self.calls)}",
                        name="prepare_ticket_draft",
                        arguments={
                            "inspection_confirmed": True,
                            "inspection_note": "При осмотре установочные метки не совпали.",
                        },
                    )
                ],
                provider="stub",
                model="seam-stub",
                prompt_tokens=90,
                completion_tokens=20,
                usage_source="provider_observed",
                latency_ms=4.0,
                finish_reason="tool_calls",
                correlation_id=correlation_id,
            )

        return LLMResponse(
            content=json.dumps(
                {
                    "answer_summary": "Выполните проверки по применимому руководству двигателя.",
                    "details": "Отправка заявки выполняется только после явного подтверждения механика.",
                    "cited_chunk_ids": [],
                    "engineering_hypotheses": [],
                    "insufficient_evidence": False,
                },
                ensure_ascii=False,
            ),
            tool_calls=[],
            provider="stub",
            model="seam-stub",
            prompt_tokens=80,
            completion_tokens=25,
            usage_source="provider_observed",
            latency_ms=4.0,
            finish_reason="stop",
            correlation_id=correlation_id,
        )

    def provider_metadata(self) -> dict[str, Any]:
        return {"provider": "stub", "model": "seam-stub"}

    def readiness_status(self, *, timeout_s: float = 2.0) -> dict[str, Any]:
        return {"ready": True, "status": "ok", "reason": "ok", "provider": "stub", "model": "seam-stub"}


def _start_diagnosed_chat(
    client: TestClient,
    vehicle_id: str,
    session_id: str,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    created = client.post("/api/v1/chats")
    assert created.status_code == 201, created.text
    cid = created.json()["chat_id"]
    hdr = {"X-Chat-Token": created.json()["chat_token"]}
    sel = client.post(
        f"/api/v1/chats/{cid}/select",
        json={"vehicle_id": vehicle_id, "session_id": session_id},
        headers=hdr,
    )
    assert sel.status_code == 200, sel.text
    diag = client.post(f"/api/v1/chats/{cid}/diagnose", headers=hdr)
    assert diag.status_code == 200, diag.text
    return cid, hdr, diag.json()


# =============================================================================
# PART A: Verified Passing Cross-Track Integration Seams on 6a285b3
# =============================================================================


def test_seam_01_direct_http_draft_matched_marks_and_mismatched_note_gate(tmp_path: Path) -> None:
    """Verify direct HTTP /ticket-drafts inspection gate: uninspected vs matched vs mismatched note + cold A-B-A."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)
        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            app = create_app(
                settings=_make_settings(
                    tmp_path,
                    bundle,
                    ml_url=ml_url,
                    toir_url=toir_url,
                    index_dir=official_index,
                    db_name="seam01.sqlite3",
                ),
                llm_provider=_SeamRecordingLLM("plain"),
            )
            with TestClient(app) as client:
                # 1. Default uninspected direct HTTP draft on M333YK47/S-0005 -> medium, no false ban, checks only.
                cid1, hdr1, d1 = _start_diagnosed_chat(client, "M333YK47", "S-0005")
                assert d1["state"] == "DIAGNOSED_ANOMALY"
                r_def = client.post(f"/api/v1/chats/{cid1}/ticket-drafts", json={}, headers=hdr1)
                assert r_def.status_code == 200, r_def.text
                drf_def = r_def.json()["draft"]
                assert drf_def["urgency"] == "medium"
                assert drf_def["urgency_rationale"]["explicit_dispatch_prohibition"] is False
                assert {i["item_kind"] for i in drf_def["operation_evidence"]} == {"check"}
                assert toir_spy.post_tickets_count == 0

                # 2. Matched timing marks EVEN with inspection_confirmed=True MUST stay inspection-only, never healthy.
                cid2, hdr2, _ = _start_diagnosed_chat(client, "M333YK47", "S-0005")
                r_mat = client.post(
                    f"/api/v1/chats/{cid2}/ticket-drafts",
                    json={
                        "inspection_confirmed": True,
                        "inspection_note": "Проверил метки впрыска ТНВД — установочные метки совпали.",
                    },
                    headers=hdr2,
                )
                assert r_mat.status_code == 200, r_mat.text
                drf_mat = r_mat.json()["draft"]
                assert {i["item_kind"] for i in drf_mat["operation_evidence"]} == {"check"}
                assert "не означает исправность" in drf_mat["conclusion"].lower()
                assert not has_unnegated_drive_permission(drf_mat["conclusion"])
                assert toir_spy.post_tickets_count == 0

                # 3. Mismatched marks note alone (inspection_confirmed=False) unlocks repair_action behind HITL.
                cid3, hdr3, _ = _start_diagnosed_chat(client, "M333YK47", "S-0005")
                r_note = client.post(
                    f"/api/v1/chats/{cid3}/ticket-drafts",
                    json={
                        "inspection_confirmed": False,
                        "inspection_note": "При осмотре установочные метки не совпали.",
                    },
                    headers=hdr3,
                )
                assert r_note.status_code == 200, r_note.text
                drf_note = r_note.json()["draft"]
                assert "repair_action" in {i["item_kind"] for i in drf_note["operation_evidence"]}
                assert all(
                    ref["document_id"] in CANONICAL_DOCUMENT_IDS_BY_GROUP["G1"] for ref in drf_note["references"]
                )
                assert toir_spy.post_tickets_count == 0

                # 4. Cold evidence cache after A -> B -> A restore still allows grounded direct draft on A.
                cid4, hdr4, _ = _start_diagnosed_chat(client, "M333YK47", "S-0005")
                assert client.post(
                    f"/api/v1/chats/{cid4}/select",
                    json={"vehicle_id": "C991PH47", "session_id": "S-0148"},
                    headers=hdr4,
                ).status_code == 200
                assert client.post(f"/api/v1/chats/{cid4}/diagnose", headers=hdr4).status_code == 200
                back = client.post(
                    f"/api/v1/chats/{cid4}/select",
                    json={"vehicle_id": "M333YK47", "session_id": "S-0005"},
                    headers=hdr4,
                )
                assert back.status_code == 200 and back.json()["restored"] is True
                r_aba = client.post(
                    f"/api/v1/chats/{cid4}/ticket-drafts",
                    json={
                        "inspection_confirmed": True,
                        "inspection_note": "Установочные метки не совпали, дефект подтверждён.",
                    },
                    headers=hdr4,
                )
                assert r_aba.status_code == 200, r_aba.text
                assert "repair_action" in {i["item_kind"] for i in r_aba.json()["draft"]["operation_evidence"]}
                assert toir_spy.post_tickets_count == 0


def test_seam_02_incompatibility_y652ck98_g3_f14_g2_f06_and_no_code_substitution(tmp_path: Path) -> None:
    """Verify Y652CK98/S-0132 (G3+F08), G3+F14, and G2+F06 fail closed with 0 LLM diag calls and 0 drafts."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)

        g3_pair = next(e for e in bundle.expectations if e.engine_group == "G3" and e.vehicle_id != "Y652CK98")
        g2_pair = next(e for e in bundle.expectations if e.engine_group == "G2")
        ml_spy.set_override(
            g3_pair.vehicle_id,
            g3_pair.session_id,
            {
                "vehicle_id": g3_pair.vehicle_id,
                "session_id": g3_pair.session_id,
                "status": "anomaly",
                "anomaly_type": "F14",
                "anomaly_title": "Цепь ГРМ, гидронатяжитель",
                "anomaly_score": 0.86,
                "confidence": 0.90,
                "signal_quality": "good",
                "description": "Подозрение на цепь ГРМ.",
                "model_version": "mock-v1",
            },
        )
        ml_spy.set_override(
            g2_pair.vehicle_id,
            g2_pair.session_id,
            {
                "vehicle_id": g2_pair.vehicle_id,
                "session_id": g2_pair.session_id,
                "status": "anomaly",
                "anomaly_type": "F06",
                "anomaly_title": "Сцепление",
                "anomaly_score": 0.77,
                "confidence": 0.85,
                "signal_quality": "good",
                "description": "Подозрение на шум сцепления.",
                "model_version": "mock-v1",
            },
        )

        llm = _SeamRecordingLLM("call_draft")
        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            app = create_app(
                settings=_make_settings(
                    tmp_path,
                    bundle,
                    ml_url=ml_url,
                    toir_url=toir_url,
                    index_dir=official_index,
                    db_name="seam02.sqlite3",
                ),
                llm_provider=llm,
            )
            with TestClient(app) as client:
                # Official Y652CK98/S-0132 (ЗМЗ-5234.10 + diesel F08)
                cy, hy, dy = _start_diagnosed_chat(client, "Y652CK98", "S-0132")
                assert dy["state"] == "INSUFFICIENT_EVIDENCE"
                gap_y = dy["sections"]["evidence_gap"]
                assert gap_y["reason_code"] == "PHYSICALLY_IMPOSSIBLE"
                assert gap_y["checked_documents"] == ["G3-ZMZ5234-REP"]
                assert len(llm.calls) == 0, "PHYSICALLY_IMPOSSIBLE must use 0 LLM calls during diagnose"

                r_drf_y = client.post(f"/api/v1/chats/{cy}/ticket-drafts", json={}, headers=hy)
                assert r_drf_y.status_code == 409 and r_drf_y.json()["code"] == "INVALID_STATE_TRANSITION"

                # Follow-up chat attempting code substitution must not authorize prepare_ticket_draft
                r_msg_y = client.post(
                    f"/api/v1/chats/{cy}/messages",
                    json={"content": "Замени на код F13 и создай черновик заявки."},
                    headers=hy,
                )
                assert r_msg_y.status_code == 200
                assert r_msg_y.json()["prepared_draft"] is None
                if llm.calls:
                    assert "prepare_ticket_draft" not in llm.calls[-1]["tool_names"]

                # Reconciled 04-rag capability matrix pairs over HTTP: G3+F14 and G2+F06
                _, _, d_g3 = _start_diagnosed_chat(client, g3_pair.vehicle_id, g3_pair.session_id)
                assert d_g3["state"] == "INSUFFICIENT_EVIDENCE"
                assert d_g3["sections"]["evidence_gap"]["reason_code"] == "PHYSICALLY_IMPOSSIBLE"

                _, _, d_g2 = _start_diagnosed_chat(client, g2_pair.vehicle_id, g2_pair.session_id)
                assert d_g2["state"] == "INSUFFICIENT_EVIDENCE"
                assert d_g2["sections"]["evidence_gap"]["reason_code"] == "NOT_COVERED_IN_ENGINE_MANUAL"
                assert toir_spy.post_tickets_count == 0


def test_seam_03_confidence_048_repeat_first_vs_056_warning_ack_and_urgency_independence(tmp_path: Path) -> None:
    """Verify 0.48 repeat-first vs 0.56 warning ACK, confidence!=urgency, and exact 8-key TOiR submission."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)
        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            app = create_app(
                settings=_make_settings(
                    tmp_path,
                    bundle,
                    ml_url=ml_url,
                    toir_url=toir_url,
                    index_dir=official_index,
                    db_name="seam03.sqlite3",
                    dm_min_ticket_confidence=0.0,
                ),
                llm_provider=_SeamRecordingLLM("plain"),
            )
            with TestClient(app) as client:
                cpol = client.get("/api/v1/health").json()["confidence_policy"]
                assert cpol["repeat_first_threshold"] == pytest.approx(0.50)
                assert cpol["warning_threshold"] == pytest.approx(0.65)
                assert cpol["confidence_affects_urgency"] is False

                # P227BB78/S-0117 (0.48, F13, base medium): repeat-first warning + urgency remains medium
                c48, h48, d48 = _start_diagnosed_chat(client, "P227BB78", "S-0117")
                assert any("повтор" in w.lower() for w in d48["warnings"])
                drf48_r = client.post(f"/api/v1/chats/{c48}/ticket-drafts", json={}, headers=h48)
                assert drf48_r.status_code == 200 and drf48_r.json()["state"] == "NEEDS_ACK"
                drf48 = drf48_r.json()["draft"]
                assert drf48["urgency"] == "medium" and drf48["requires_ack"] is True

                # C991PH47/S-0148 (0.56, F12, base medium): warning ACK without forced repeat-first
                c56, h56, d56 = _start_diagnosed_chat(client, "C991PH47", "S-0148")
                assert d56["warnings"]
                assert not any("ниже порога 0.50" in w.lower() for w in d56["warnings"])
                drf56 = client.post(f"/api/v1/chats/{c56}/ticket-drafts", json={}, headers=h56).json()["draft"]
                assert drf56["urgency"] == "medium" and drf56["requires_ack"] is True

                # Unacked confirm fails 409 WARNING_ACK_REQUIRED (0 TOiR POSTs)
                unacked = client.post(
                    f"/api/v1/chats/{c56}/ticket-drafts/{drf56['draft_id']}/confirm",
                    json={
                        "draft_version": drf56["draft_version"],
                        "version_hash": drf56["version_hash"],
                        "inspection_acknowledged": False,
                    },
                    headers=h56,
                )
                assert unacked.status_code == 409 and unacked.json()["code"] == "WARNING_ACK_REQUIRED"
                assert toir_spy.post_tickets_count == 0

                # Acked confirm succeeds 201 with exact 8-key TOiR wire contract
                acked = client.post(
                    f"/api/v1/chats/{c56}/ticket-drafts/{drf56['draft_id']}/confirm",
                    json={
                        "draft_version": drf56["draft_version"],
                        "version_hash": drf56["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=h56,
                )
                assert acked.status_code == 201 and toir_spy.post_tickets_count == 1
                wire = toir_spy.post_exchanges()[0].request_json
                assert set(wire.keys()) == EXACT_TOIR_WIRE_KEYS
                assert all(set(ref.keys()) == EXACT_TOIR_REFERENCE_KEYS for ref in wire["references"])


def test_seam_04_confirm_concurrency_cross_chat_uniqueness_and_unknown_outcome_zero_retry(tmp_path: Path) -> None:
    """Verify concurrent double-confirm, cross-chat (vehicle,session) uniqueness, and SUBMIT_UNKNOWN zero-retry."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, _ = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)

        class _SlowAndDropTOiR:
            def __init__(self) -> None:
                self.lock = threading.Lock()
                self.calls: list[dict[str, Any]] = []
                self.mode = "slow_ok"

            def create_ticket(self, payload: dict[str, Any]) -> TOiRTicketResponse:
                with self.lock:
                    self.calls.append(dict(payload))
                    n = len(self.calls)
                    mode = self.mode
                if mode == "slow_ok":
                    time.sleep(0.15)
                    return TOiRTicketResponse(ticket_id=f"TKT-CONC-{n:04d}", status="created")
                raise TOiRUnknownOutcomeError("simulated socket drop after POST")

            def health_check(self) -> bool:
                return True

        toir_stub = _SlowAndDropTOiR()
        with run_local_uvicorn(ml_spy, health_path="/health") as ml_url:
            app = create_app(
                settings=_make_settings(
                    tmp_path,
                    bundle,
                    ml_url=ml_url,
                    toir_url="http://127.0.0.1:8002",
                    index_dir=official_index,
                    db_name="seam04.sqlite3",
                ),
                toir_client=toir_stub,
                llm_provider=_SeamRecordingLLM("plain"),
            )
            with TestClient(app) as client:
                # 1. Concurrent 2-thread double confirm on M333YK47/S-0005 -> strictly 1 TOiR POST.
                c1, h1, _ = _start_diagnosed_chat(client, "M333YK47", "S-0005")
                d1 = client.post(f"/api/v1/chats/{c1}/ticket-drafts", json={}, headers=h1).json()["draft"]
                confirm_body = {
                    "draft_version": d1["draft_version"],
                    "version_hash": d1["version_hash"],
                    "inspection_acknowledged": True,
                }

                def _fire(_: int) -> tuple[int, dict[str, Any]]:
                    r = client.post(
                        f"/api/v1/chats/{c1}/ticket-drafts/{d1['draft_id']}/confirm",
                        json=confirm_body,
                        headers=h1,
                    )
                    return r.status_code, r.json()

                with ThreadPoolExecutor(max_workers=2) as pool:
                    outcomes = list(pool.map(_fire, (1, 2)))

                codes = sorted(st for st, _ in outcomes)
                assert codes == [201, 409], outcomes
                assert len(toir_stub.calls) == 1

                # 2. Separate chat targeting the SAME (M333YK47, S-0005) -> 409 DUPLICATE_SUBMISSION, still 1 POST.
                c2, h2, _ = _start_diagnosed_chat(client, "M333YK47", "S-0005")
                d2 = client.post(f"/api/v1/chats/{c2}/ticket-drafts", json={}, headers=h2).json()["draft"]
                r_dup_chat = client.post(
                    f"/api/v1/chats/{c2}/ticket-drafts/{d2['draft_id']}/confirm",
                    json={
                        "draft_version": d2["draft_version"],
                        "version_hash": d2["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=h2,
                )
                assert r_dup_chat.status_code == 409 and r_dup_chat.json()["code"] == "DUPLICATE_SUBMISSION"
                assert len(toir_stub.calls) == 1

                # 3. Unknown POST outcome (socket drop) -> 504 SUBMIT_UNKNOWN -> retry 409, strictly 1 POST (0 retries).
                toir_stub.mode = "drop"
                c3, h3, _ = _start_diagnosed_chat(client, "C991PH47", "S-0148")
                d3 = client.post(f"/api/v1/chats/{c3}/ticket-drafts", json={}, headers=h3).json()["draft"]
                r_unk = client.post(
                    f"/api/v1/chats/{c3}/ticket-drafts/{d3['draft_id']}/confirm",
                    json={
                        "draft_version": d3["draft_version"],
                        "version_hash": d3["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=h3,
                )
                assert r_unk.status_code == 504 and r_unk.json()["code"] == "TOIR_OUTCOME_UNKNOWN"
                assert len(toir_stub.calls) == 2

                r_unk_retry = client.post(
                    f"/api/v1/chats/{c3}/ticket-drafts/{d3['draft_id']}/confirm",
                    json={
                        "draft_version": d3["draft_version"],
                        "version_hash": d3["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers={**h3, "Idempotency-Key": "fresh-key-after-unknown"},
                )
                assert r_unk_retry.status_code == 409 and r_unk_retry.json()["code"] == "SUBMISSION_OUTCOME_UNKNOWN"
                assert len(toir_stub.calls) == 2, "SUBMIT_UNKNOWN must block retries with 0 extra TOiR POSTs"


def test_seam_05_b1_cross_vehicle_llm_prompt_manual_page_and_user_isolation(tmp_path: Path) -> None:
    """Verify B1 A->B->A LLM prompt isolation, cited manual-page isolation, non-anomaly restore, and user isolation."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)
        bad_pair = next(e for e in bundle.expectations if e.ml_status == "check_failed")
        llm = _SeamRecordingLLM("plain")

        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            app = create_app(
                settings=_make_settings(
                    tmp_path,
                    bundle,
                    ml_url=ml_url,
                    toir_url=toir_url,
                    index_dir=official_index,
                    db_name="seam05.sqlite3",
                ),
                llm_provider=llm,
            )
            with TestClient(app) as client_u1, TestClient(app) as client_u2:
                # User 1 cookie session
                cid1 = client_u1.post("/api/v1/auth/session").json()["chat_id"]
                assert client_u1.post(
                    f"/api/v1/chats/{cid1}/select",
                    json={"vehicle_id": "M333YK47", "session_id": "S-0005"},
                ).status_code == 200
                da = client_u1.post(f"/api/v1/chats/{cid1}/diagnose").json()
                a_doc = da["sections"]["citations"][0]["document_id"]
                a_page = da["sections"]["citations"][0]["pdf_page"]
                assert client_u1.post(
                    f"/api/v1/chats/{cid1}/messages",
                    json={"content": "Уникальная заметка по А: ISOLATION_TOKEN_ALPHA_77."},
                ).status_code == 200
                assert client_u1.get(f"/api/v1/manuals/{a_doc}/pages/{a_page}").status_code == 200

                # User 2 cannot access User 1's chat or cited manual page (403 FORBIDDEN)
                client_u2.post("/api/v1/auth/session")
                assert client_u2.get(f"/api/v1/chats/{cid1}").status_code == 403
                assert client_u2.get(f"/api/v1/manuals/{a_doc}/pages/{a_page}").status_code == 403

                # User 1 switches A -> B (C991PH47/S-0148): A's pages and prompt markers MUST NOT leak into B
                assert client_u1.post(
                    f"/api/v1/chats/{cid1}/select",
                    json={"vehicle_id": "C991PH47", "session_id": "S-0148"},
                ).status_code == 200
                assert client_u1.post(f"/api/v1/chats/{cid1}/diagnose").status_code == 200
                assert client_u1.get(f"/api/v1/manuals/{a_doc}/pages/{a_page}").status_code == 403

                llm.calls.clear()
                assert client_u1.post(
                    f"/api/v1/chats/{cid1}/messages",
                    json={"content": "Какие проверки выполнить по этой машине?"},
                ).status_code == 200
                b_prompt = json.dumps(llm.calls[-1]["messages"], ensure_ascii=False)
                assert "ISOLATION_TOKEN_ALPHA_77" not in b_prompt
                assert "M333YK47" not in b_prompt

                # User 1 switches B -> A: A's dialogue and manual page access are cleanly restored
                restored_a = client_u1.post(
                    f"/api/v1/chats/{cid1}/select",
                    json={"vehicle_id": "M333YK47", "session_id": "S-0005"},
                ).json()
                assert restored_a["restored"] is True
                assert any("ISOLATION_TOKEN_ALPHA_77" in m["content"] for m in restored_a["messages"])
                assert client_u1.get(f"/api/v1/manuals/{a_doc}/pages/{a_page}").status_code == 200

                # Non-anomaly hard-stop states (RECORDING_FAILURE & INSUFFICIENT_EVIDENCE) survive A->B->A safely
                assert client_u1.post(
                    f"/api/v1/chats/{cid1}/select",
                    json={"vehicle_id": bad_pair.vehicle_id, "session_id": bad_pair.session_id},
                ).status_code == 200
                assert client_u1.post(f"/api/v1/chats/{cid1}/diagnose").json()["state"] == "RECORDING_FAILURE"
                assert client_u1.post(
                    f"/api/v1/chats/{cid1}/select",
                    json={"vehicle_id": "Y652CK98", "session_id": "S-0132"},
                ).status_code == 200
                assert client_u1.post(f"/api/v1/chats/{cid1}/diagnose").json()["state"] == "INSUFFICIENT_EVIDENCE"

                back_bad = client_u1.post(
                    f"/api/v1/chats/{cid1}/select",
                    json={"vehicle_id": bad_pair.vehicle_id, "session_id": bad_pair.session_id},
                ).json()
                assert back_bad["state"] == "RECORDING_FAILURE"
                assert client_u1.post(f"/api/v1/chats/{cid1}/ticket-drafts", json={}).status_code == 409

                back_imp = client_u1.post(
                    f"/api/v1/chats/{cid1}/select",
                    json={"vehicle_id": "Y652CK98", "session_id": "S-0132"},
                ).json()
                assert back_imp["state"] == "INSUFFICIENT_EVIDENCE"
                assert client_u1.post(f"/api/v1/chats/{cid1}/ticket-drafts", json={}).status_code == 409


def test_seam_06_health_config_aliases_access_auth_and_compose_static_integrity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify env aliases, restricted /docs, optional access auth exemptions, and static compose topology files."""
    monkeypatch.setenv("MOCK_ML_URL", "http://127.0.0.1:18001")
    monkeypatch.setenv("MOCK_TOIR_URL", "http://127.0.0.1:18002")
    monkeypatch.setenv("DM_CONFIDENCE_WARNING_MIN", "0.70")
    cfg_alias = Settings(_env_file=None)
    assert cfg_alias.dm_ml_api_url == "http://127.0.0.1:18001"
    assert cfg_alias.dm_toir_api_url == "http://127.0.0.1:18002"
    assert cfg_alias.dm_warning_confidence_threshold == pytest.approx(0.70)

    cfg_local = Settings(
        _env_file=None,
        dm_vehicles_path=str(REPO_ROOT / "fixtures" / "vehicles_fixture.json"),
        dm_fault_types_path=str(REPO_ROOT / "fixtures" / "fault_types.json"),
        dm_index_dir=str(REPO_ROOT / "fixtures" / "index"),
        dm_sqlite_path=str(tmp_path / "seam06.sqlite3"),
        dm_llm_provider="stub",
        dm_token_secret="qa-seam-strong-secret-0123456789abcdef0123456789",
    )

    class _OkML:
        def diagnose(self, vehicle_id: str, session_id: str) -> Any:
            raise AssertionError("not called")

        def health_check(self) -> bool:
            return True

    class _OkTOiR:
        def create_ticket(self, payload: dict[str, Any]) -> TOiRTicketResponse:
            raise AssertionError("not called")

        def health_check(self) -> bool:
            return True

    app = create_app(
        settings=cfg_local,
        ml_client=_OkML(),
        toir_client=_OkTOiR(),
        llm_provider=_SeamRecordingLLM("plain"),
        access_basic_user="ops",
        access_basic_password="SecretOpsPassword-2026!",
    )
    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/health?strict=true").status_code == 200
        assert client.get("/robots.txt").status_code == 200
        assert client.get("/api/v1/vehicles").status_code == 401
        basic_hdr = {
            "Authorization": "Basic " + base64.b64encode(b"ops:SecretOpsPassword-2026!").decode("ascii")
        }
        assert client.get("/api/v1/vehicles", headers=basic_hdr).status_code == 200
        for doc_path in ("/docs", "/redoc", "/openapi.json"):
            assert client.get(doc_path, headers=basic_hdr).status_code == 404

    # Static integrity across all 4 compose files (verify Git blobs use LF; no Docker build invoked)
    compose_dir = REPO_ROOT / "deploy"
    for name in ("compose.yaml", "compose.customer.yaml", "compose.prod.yaml", "compose.auth.yaml"):
        path = compose_dir / name
        assert path.is_file(), f"Missing compose file: {name}"
        blob = subprocess.run(
            ["git", "cat-file", "-p", f"HEAD:deploy/{name}"],
            cwd=REPO_ROOT,
            capture_output=True,
            check=True,
        ).stdout
        assert b"\r\n" not in blob, f"Git blob deploy/{name} must use LF line endings"
        text = path.read_text(encoding="utf-8")
        assert "services:" in text
    assert "network_mode: none" in (compose_dir / "compose.yaml").read_text(encoding="utf-8")
    assert "Caddyfile.auth" in (compose_dir / "compose.auth.yaml").read_text(encoding="utf-8")


# =============================================================================
# PART B: Concrete Defect Reproductions on Integrated Snapshot 6a285b3
# =============================================================================


def test_defect_01_patch_must_reject_false_healthy_clearance_on_anomaly_draft(tmp_path: Path) -> None:
    """DEFECT-01: PATCH /ticket-drafts/{id} currently accepts false-healthy-clearance conclusion on F08 anomaly."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        with (
            run_local_uvicorn(PhysicalMockMLWrapper(ml_mod.app), health_path="/health") as ml_url,
            run_local_uvicorn(PhysicalMockTOiRWrapper(toir_mod.app), health_path="/health") as toir_url,
        ):
            app = create_app(
                settings=_make_settings(
                    tmp_path,
                    bundle,
                    ml_url=ml_url,
                    toir_url=toir_url,
                    index_dir=official_index,
                    db_name="defect01.sqlite3",
                ),
                llm_provider=_SeamRecordingLLM("plain"),
            )
            with TestClient(app) as client:
                cid, hdr, _ = _start_diagnosed_chat(client, "M333YK47", "S-0005")
                drf = client.post(f"/api/v1/chats/{cid}/ticket-drafts", json={}, headers=hdr).json()["draft"]
                resp = client.patch(
                    f"/api/v1/chats/{cid}/ticket-drafts/{drf['draft_id']}",
                    json={
                        "draft_version": drf["draft_version"],
                        "version_hash": drf["version_hash"],
                        "conclusion": (
                            "При осмотре установочные метки совпали, двигатель полностью исправен, "
                            "дефект отсутствует, ремонт не требуется."
                        ),
                    },
                    headers=hdr,
                )
                assert resp.status_code == 422, (
                    "Expected 422 DRAFT_VERIFICATION_FAILED rejecting false healthy clearance on anomaly draft; "
                    f"got {resp.status_code}: {resp.text}"
                )


def test_defect_02a_direct_http_mismatched_marks_must_retrieve_and_rank_timing_repair(
    tmp_path: Path,
) -> None:
    """DEFECT-02A: Direct HTTP POST /ticket-drafts ignores inspection_note during retrieval/ranking."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        with (
            run_local_uvicorn(PhysicalMockMLWrapper(ml_mod.app), health_path="/health") as ml_url,
            run_local_uvicorn(PhysicalMockTOiRWrapper(toir_mod.app), health_path="/health") as toir_url,
        ):
            app = create_app(
                settings=_make_settings(
                    tmp_path,
                    bundle,
                    ml_url=ml_url,
                    toir_url=toir_url,
                    index_dir=official_index,
                    db_name="defect02a.sqlite3",
                ),
                llm_provider=_SeamRecordingLLM("plain"),
            )
            with TestClient(app) as client:
                cid, hdr, _ = _start_diagnosed_chat(client, "M333YK47", "S-0005")
                r_dir = client.post(
                    f"/api/v1/chats/{cid}/ticket-drafts",
                    json={
                        "inspection_confirmed": True,
                        "inspection_note": (
                            "При очном осмотре установочные метки угла опережения впрыска не совпали, "
                            "дефект подтверждён."
                        ),
                    },
                    headers=hdr,
                )
                assert r_dir.status_code == 200, r_dir.text
                drf_dir = r_dir.json()["draft"]
                has_timing_repair = any(
                    any(k in op.lower() for k in ("метк", "угол", "опереж", "муфт"))
                    for op in drf_dir["operations"]
                )
                assert has_timing_repair, (
                    "Direct HTTP POST /ticket-drafts with mismatched timing-marks inspection_note failed to "
                    "surface timing-marks / injection-angle repair procedure (e.g., G1-YAMZ236M2-REP p.255); "
                    f"got pages={[(r['document_id'], r['pdf_page']) for r in drf_dir['references']]}"
                )


def test_defect_02b_multiturn_chat_must_preserve_turn1_inspection_when_turn2_drafts(
    tmp_path: Path,
) -> None:
    """DEFECT-02B: Multi-turn chat loses Turn-1 confirmed physical inspection when Turn-2 calls draft tool."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        llm = _SeamRecordingLLM("plain")
        with (
            run_local_uvicorn(PhysicalMockMLWrapper(ml_mod.app), health_path="/health") as ml_url,
            run_local_uvicorn(PhysicalMockTOiRWrapper(toir_mod.app), health_path="/health") as toir_url,
        ):
            app = create_app(
                settings=_make_settings(
                    tmp_path,
                    bundle,
                    ml_url=ml_url,
                    toir_url=toir_url,
                    index_dir=official_index,
                    db_name="defect02b.sqlite3",
                ),
                llm_provider=llm,
            )
            with TestClient(app) as client:
                cid, hdr, _ = _start_diagnosed_chat(client, "M333YK47", "S-0005")
                llm.mode = "plain"
                assert client.post(
                    f"/api/v1/chats/{cid}/messages",
                    json={
                        "content": (
                            "Осмотр выполнен: установочные метки угла опережения впрыска не совпали, "
                            "дефект топливоподачи подтверждён."
                        )
                    },
                    headers=hdr,
                ).status_code == 200
                llm.mode = "call_draft"
                r_turn2 = client.post(
                    f"/api/v1/chats/{cid}/messages",
                    json={"content": "Подготовь черновик заявки в ТОиР."},
                    headers=hdr,
                )
                assert r_turn2.status_code == 200, r_turn2.text
                drf_t2 = r_turn2.json().get("prepared_draft")
                assert drf_t2 is not None
                t2_kinds = {i["item_kind"] for i in drf_t2["operation_evidence"]}
                assert "repair_action" in t2_kinds, (
                    "Multi-turn chat lost Turn-1 confirmed physical inspection finding when Turn-2 called "
                    f"prepare_ticket_draft; got item_kinds={sorted(t2_kinds)}"
                )


def test_defect_02c_chat_prepare_ticket_draft_schema_must_accept_inspection_args(
    tmp_path: Path,
) -> None:
    """DEFECT-02C: PrepareTicketDraftArgs rejects inspection_confirmed/inspection_note unlike direct HTTP."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        with (
            run_local_uvicorn(PhysicalMockMLWrapper(ml_mod.app), health_path="/health") as ml_url,
            run_local_uvicorn(PhysicalMockTOiRWrapper(toir_mod.app), health_path="/health") as toir_url,
        ):
            app = create_app(
                settings=_make_settings(
                    tmp_path,
                    bundle,
                    ml_url=ml_url,
                    toir_url=toir_url,
                    index_dir=official_index,
                    db_name="defect02c.sqlite3",
                ),
                llm_provider=_SeamRecordingLLM("call_draft_with_inspection"),
            )
            with TestClient(app) as client:
                cid, hdr, _ = _start_diagnosed_chat(client, "M333YK47", "S-0005")
                r_arg = client.post(
                    f"/api/v1/chats/{cid}/messages",
                    json={"content": "Метки не совпали, подготовь черновик."},
                    headers=hdr,
                )
                assert r_arg.status_code == 200
                assert r_arg.json().get("prepared_draft") is not None, (
                    "prepare_ticket_draft tool schema rejected inspection_confirmed/inspection_note: "
                    f"tools_rejected={r_arg.json().get('trace', {}).get('tools_rejected')}"
                )


def test_defect_03_confirm_must_reject_superseded_draft_in_same_context_version(tmp_path: Path) -> None:
    """DEFECT-03: Confirming an older superseded draft in the same context_version currently returns 201."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)
        with (
            run_local_uvicorn(PhysicalMockMLWrapper(ml_mod.app), health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            app = create_app(
                settings=_make_settings(
                    tmp_path,
                    bundle,
                    ml_url=ml_url,
                    toir_url=toir_url,
                    index_dir=official_index,
                    db_name="defect03.sqlite3",
                ),
                llm_provider=_SeamRecordingLLM("plain"),
            )
            with TestClient(app) as client:
                cid, hdr, _ = _start_diagnosed_chat(client, "M333YK47", "S-0005")
                drf_old = client.post(f"/api/v1/chats/{cid}/ticket-drafts", json={}, headers=hdr).json()["draft"]
                drf_new = client.post(
                    f"/api/v1/chats/{cid}/ticket-drafts",
                    json={"inspection_confirmed": True, "inspection_note": "Установочные метки не совпали."},
                    headers=hdr,
                ).json()["draft"]
                assert drf_old["draft_id"] != drf_new["draft_id"]
                assert client.get(f"/api/v1/chats/{cid}", headers=hdr).json()["active_draft_id"] == drf_new["draft_id"]

                r_stale = client.post(
                    f"/api/v1/chats/{cid}/ticket-drafts/{drf_old['draft_id']}/confirm",
                    json={
                        "draft_version": drf_old["draft_version"],
                        "version_hash": drf_old["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=hdr,
                )
                assert r_stale.status_code == 409 and toir_spy.post_tickets_count == 0, (
                    f"Superseded draft {drf_old['draft_id']} (active={drf_new['draft_id']}) must be rejected with "
                    f"409 STALE_DRAFT and 0 TOiR POSTs; got {r_stale.status_code}, posts={toir_spy.post_tickets_count}"
                )


def test_defect_04_content_patch_resetting_ack_must_return_session_to_needs_ack(tmp_path: Path) -> None:
    """DEFECT-04: Content PATCH resets inspection_acknowledged=False while leaving state=DRAFT_READY."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        with (
            run_local_uvicorn(PhysicalMockMLWrapper(ml_mod.app), health_path="/health") as ml_url,
            run_local_uvicorn(PhysicalMockTOiRWrapper(toir_mod.app), health_path="/health") as toir_url,
        ):
            app = create_app(
                settings=_make_settings(
                    tmp_path,
                    bundle,
                    ml_url=ml_url,
                    toir_url=toir_url,
                    index_dir=official_index,
                    db_name="defect04.sqlite3",
                ),
                llm_provider=_SeamRecordingLLM("plain"),
            )
            with TestClient(app) as client:
                cid, hdr, _ = _start_diagnosed_chat(client, "C991PH47", "S-0148")
                drf = client.post(f"/api/v1/chats/{cid}/ticket-drafts", json={}, headers=hdr).json()["draft"]
                p_ack = client.patch(
                    f"/api/v1/chats/{cid}/ticket-drafts/{drf['draft_id']}",
                    json={
                        "draft_version": drf["draft_version"],
                        "version_hash": drf["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=hdr,
                )
                assert p_ack.status_code == 200 and p_ack.json()["state"] == "DRAFT_READY"
                drf2 = p_ack.json()["draft"]

                p_edit = client.patch(
                    f"/api/v1/chats/{cid}/ticket-drafts/{drf2['draft_id']}",
                    json={
                        "draft_version": drf2["draft_version"],
                        "version_hash": drf2["version_hash"],
                        "urgency": "high",
                    },
                    headers=hdr,
                )
                assert p_edit.status_code == 200
                assert p_edit.json()["draft"]["requires_ack"] is True
                assert p_edit.json()["draft"]["inspection_acknowledged"] is False
                assert p_edit.json()["state"] == "NEEDS_ACK", (
                    "Content PATCH reset inspection_acknowledged=False on a requires_ack=True draft, "
                    f"but session state remained {p_edit.json()['state']!r} instead of 'NEEDS_ACK'"
                )


def test_defect_05_retryable_submit_failed_confirm_with_same_idempotency_key(tmp_path: Path) -> None:
    """DEFECT-05: Retrying a retryable 502 TOIR_REJECTED confirm with the same Idempotency-Key fails 409."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, _ = load_official_mock_apps(bundle)

        class _FailOnceTOiR:
            def __init__(self) -> None:
                self.calls = 0

            def create_ticket(self, payload: dict[str, Any]) -> TOiRTicketResponse:
                self.calls += 1
                if self.calls == 1:
                    raise TOiRRejectedError(500, "transient upstream 500")
                return TOiRTicketResponse(ticket_id="TKT-RETRY-0001", status="created")

            def health_check(self) -> bool:
                return True

        toir_stub = _FailOnceTOiR()
        with run_local_uvicorn(PhysicalMockMLWrapper(ml_mod.app), health_path="/health") as ml_url:
            app = create_app(
                settings=_make_settings(
                    tmp_path,
                    bundle,
                    ml_url=ml_url,
                    toir_url="http://127.0.0.1:8002",
                    index_dir=official_index,
                    db_name="defect05.sqlite3",
                ),
                toir_client=toir_stub,
                llm_provider=_SeamRecordingLLM("plain"),
            )
            with TestClient(app) as client:
                cid, hdr, _ = _start_diagnosed_chat(client, "C991PH47", "S-0148")
                drf = client.post(f"/api/v1/chats/{cid}/ticket-drafts", json={}, headers=hdr).json()["draft"]
                idem_hdr = {**hdr, "Idempotency-Key": "retry-key-defect05"}
                body = {
                    "draft_version": drf["draft_version"],
                    "version_hash": drf["version_hash"],
                    "inspection_acknowledged": True,
                }
                first = client.post(
                    f"/api/v1/chats/{cid}/ticket-drafts/{drf['draft_id']}/confirm",
                    json=body,
                    headers=idem_hdr,
                )
                assert first.status_code == 502 and first.json()["retryable"] is True

                retry = client.post(
                    f"/api/v1/chats/{cid}/ticket-drafts/{drf['draft_id']}/confirm",
                    json=body,
                    headers=idem_hdr,
                )
                assert retry.status_code == 201, (
                    "Retrying a retryable=True 502 TOIR_REJECTED (SUBMIT_FAILED) with the same Idempotency-Key "
                    f"was blocked with {retry.status_code} ({retry.json().get('code')})"
                )


def test_defect_06a_direct_draft_confidence_block_must_not_emit_spurious_support_event(
    tmp_path: Path,
) -> None:
    """DEFECT-06A: Direct HTTP 0.48 confidence block returns insufficient_evidence and emits spurious support event."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        with (
            run_local_uvicorn(PhysicalMockMLWrapper(ml_mod.app), health_path="/health") as ml_url,
            run_local_uvicorn(PhysicalMockTOiRWrapper(toir_mod.app), health_path="/health") as toir_url,
        ):
            cfg_strict = _make_settings(
                tmp_path,
                bundle,
                ml_url=ml_url,
                toir_url=toir_url,
                index_dir=official_index,
                db_name="defect06a.sqlite3",
                dm_min_ticket_confidence=0.50,
            )
            app = create_app(settings=cfg_strict, llm_provider=_SeamRecordingLLM("plain"))
            with TestClient(app) as client:
                c48, h48, _ = _start_diagnosed_chat(client, "P227BB78", "S-0117")
                ev_before = len(app.state.support_events)
                r_block = client.post(f"/api/v1/chats/{c48}/ticket-drafts", json={}, headers=h48)
                assert r_block.status_code == 200 and r_block.json()["can_submit"] is False
                assert r_block.json()["status"] == "blocked_policy", (
                    "Direct HTTP /ticket-drafts blocked by dm_min_ticket_confidence=0.50 returned misleading "
                    f"status={r_block.json()['status']!r} instead of 'blocked_policy'"
                )
                assert len(app.state.support_events) == ev_before, (
                    "Confidence policy block (evidence_gap=None, conflicts=[]) emitted a spurious support event"
                )


def test_defect_06b_support_events_must_persist_across_restart(tmp_path: Path) -> None:
    """DEFECT-06B: Support escalation events live only in RAM deque and are lost on app restart."""
    archive, official_index = _require_official_assets()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        with (
            run_local_uvicorn(PhysicalMockMLWrapper(ml_mod.app), health_path="/health") as ml_url,
            run_local_uvicorn(PhysicalMockTOiRWrapper(toir_mod.app), health_path="/health") as toir_url,
        ):
            cfg = _make_settings(
                tmp_path,
                bundle,
                ml_url=ml_url,
                toir_url=toir_url,
                index_dir=official_index,
                db_name="defect06b.sqlite3",
            )
            app1 = create_app(settings=cfg, llm_provider=_SeamRecordingLLM("plain"))
            with TestClient(app1) as client1:
                _start_diagnosed_chat(client1, "Y652CK98", "S-0132")
                assert len(app1.state.support_events) == 1

            db_path = tmp_path / "defect06b.sqlite3"
            conn = sqlite3.connect(str(db_path))
            try:
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            finally:
                conn.close()
            app2 = create_app(settings=cfg, llm_provider=_SeamRecordingLLM("plain"))
            with TestClient(app2):
                assert any("support" in t.lower() for t in tables) or len(app2.state.support_events) >= 1, (
                    f"Support events were lost on restart (app2.state.support_events={len(app2.state.support_events)}, "
                    f"sqlite_tables={sorted(tables)})"
                )


def test_defect_07a_llm_readiness_must_reject_empty_or_error_models_payload(tmp_path: Path) -> None:
    """DEFECT-07A: LLM readiness_status() reports ready=True on HTTP 200 empty data[] or error body."""
    cfg = Settings(
        _env_file=None,
        dm_vehicles_path=str(REPO_ROOT / "fixtures" / "vehicles_fixture.json"),
        dm_fault_types_path=str(REPO_ROOT / "fixtures" / "fault_types.json"),
        dm_index_dir=str(REPO_ROOT / "fixtures" / "index"),
        dm_sqlite_path=str(tmp_path / "defect07a.sqlite3"),
        dm_llm_provider="openai_compat",
        dm_llm_base_url="http://127.0.0.1:11434/v1",
        dm_llm_model="qwen2.5:14b",
        dm_token_secret="qa-seam-strong-secret-0123456789abcdef0123456789",
    )
    empty_status = EgressSafeLLMProvider(
        cfg,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"object": "list", "data": []})),
    ).readiness_status()
    error_status = EgressSafeLLMProvider(
        cfg,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"error": "model_loading", "status": "loading_model"})
        ),
    ).readiness_status()
    assert empty_status["ready"] is False, f"/v1/models with data=[] falsely reported ready=True: {empty_status}"
    assert error_status["ready"] is False, (
        f"/v1/models with error/loading payload falsely reported ready=True: {error_status}"
    )


def test_defect_07b_strict_health_must_probe_sqlite_state_store(tmp_path: Path) -> None:
    """DEFECT-07B: GET /api/v1/health?strict=true returns 200 ok even when SQLite state_store is closed."""
    cfg = Settings(
        _env_file=None,
        dm_vehicles_path=str(REPO_ROOT / "fixtures" / "vehicles_fixture.json"),
        dm_fault_types_path=str(REPO_ROOT / "fixtures" / "fault_types.json"),
        dm_index_dir=str(REPO_ROOT / "fixtures" / "index"),
        dm_sqlite_path=str(tmp_path / "defect07b.sqlite3"),
        dm_llm_provider="stub",
        dm_token_secret="qa-seam-strong-secret-0123456789abcdef0123456789",
    )

    class _OkML:
        def diagnose(self, vehicle_id: str, session_id: str) -> Any:
            raise AssertionError("not called")

        def health_check(self) -> bool:
            return True

    class _OkTOiR:
        def create_ticket(self, payload: dict[str, Any]) -> TOiRTicketResponse:
            raise AssertionError("not called")

        def health_check(self) -> bool:
            return True

    app = create_app(
        settings=cfg,
        ml_client=_OkML(),
        toir_client=_OkTOiR(),
        llm_provider=_SeamRecordingLLM("plain"),
    )
    with TestClient(app) as client:
        app.state.container.state_store.close_all()
        strict_resp = client.get("/api/v1/health?strict=true")
        assert strict_resp.status_code == 503, (
            f"GET /api/v1/health?strict=true returned {strict_resp.status_code} ({strict_resp.json().get('status')}) "
            "even though SQLite state_store was closed/unavailable"
        )
