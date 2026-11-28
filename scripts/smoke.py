"""End-to-end HTTP smoke test runner covering C1, C2, C3, cited pages, and dual-source conflicts."""

from __future__ import annotations

import argparse
import http.server
import json
import socket
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent.policy import has_unnegated_drive_permission  # noqa: E402
from backend.api import create_app  # noqa: E402
from config.settings import Settings  # noqa: E402
from contracts.models import OFFICIAL_MANUAL_CITATIONS, TOIR_WIRE_ALLOWED_KEYS  # noqa: E402


class SmokeFailureError(RuntimeError):
    """Raised when an end-to-end HTTP smoke check fails an invariant."""


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeFailureError(message)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _session_requires_ack(sess: Mapping[str, Any]) -> bool:
    if sess.get("signal_quality") == "warning":
        return True
    conf = sess.get("confidence")
    if isinstance(conf, (int, float)) and float(conf) < 0.65:
        return True
    score = sess.get("anomaly_score")
    return isinstance(score, (int, float)) and float(score) < 0.50


def _select_smoke_candidates(
    client: httpx.Client,
) -> tuple[tuple[str, str], tuple[str, str] | None, tuple[str, str], tuple[str, str]]:
    """Select C1 anomaly, warning/low-confidence ACK, C3 failure, and G1 conflict targets."""
    v_resp = client.get("/api/v1/vehicles")
    _assert(v_resp.status_code == 200, f"GET /api/v1/vehicles failed: {v_resp.status_code}")
    vehicles = v_resp.json().get("vehicles", [])
    _assert(len(vehicles) >= 1, "Catalog returned zero vehicles")

    sessions_by_vehicle: dict[str, list[dict[str, Any]]] = {}
    vehicles_by_id: dict[str, dict[str, Any]] = {card["vehicle_id"]: card for card in vehicles}

    def _get_sessions(vid: str) -> list[dict[str, Any]]:
        if vid not in sessions_by_vehicle:
            s_resp = client.get(f"/api/v1/vehicles/{vid}/sessions")
            _assert(s_resp.status_code == 200, f"GET sessions failed for {vid}: {s_resp.status_code}")
            sessions_by_vehicle[vid] = s_resp.json().get("sessions", [])
        return sessions_by_vehicle[vid]

    c1_pair: tuple[str, str] | None = None
    warning_pair: tuple[str, str] | None = None
    warning_fallback: tuple[str, str] | None = None
    c3_pair: tuple[str, str] | None = None
    g1_pair: tuple[str, str] | None = None

    if "M333YK47" in vehicles_by_id:
        m333_sessions = _get_sessions("M333YK47")
        if any(s["session_id"] == "S-0005" for s in m333_sessions):
            c1_pair = ("M333YK47", "S-0005")

    if "P456AT178" in vehicles_by_id:
        p456_sessions = _get_sessions("P456AT178")
        if any(s["session_id"] == "S-0003" for s in p456_sessions):
            c3_pair = ("P456AT178", "S-0003")

    preferred_faults = ("F08", "F02", "F01", "F09", "F14", "F12", "F13")
    warning_preferred_faults = ("F02", "F08", "F01", "F09", "F12", "F13", "F14", "F03")
    for card in vehicles:
        vid = card["vehicle_id"]
        engine_group = str(card.get("engine_group") or "")
        sessions = _get_sessions(vid)
        if g1_pair is None and engine_group == "G1" and sessions:
            g1_pair = (vid, sessions[-1]["session_id"])
        for sess in reversed(sessions):
            pair = (vid, sess["session_id"])
            if (
                c1_pair is None
                and sess.get("status") == "anomaly"
                and sess.get("signal_quality") == "good"
                and not _session_requires_ack(sess)
                and sess.get("anomaly_type") in preferred_faults
                and not (engine_group == "G1" and sess.get("anomaly_type") == "F01")
            ):
                c1_pair = pair
            if (
                sess.get("status") == "anomaly"
                and sess.get("signal_quality") != "bad"
                and _session_requires_ack(sess)
                and pair != c1_pair
            ):
                ft = sess.get("anomaly_type")
                if (
                    warning_pair is None
                    and ft in warning_preferred_faults
                    and not (engine_group == "G1" and ft == "F01")
                ):
                    warning_pair = pair
                elif warning_fallback is None:
                    warning_fallback = pair
            if c3_pair is None and (
                sess.get("status") == "check_failed" or sess.get("signal_quality") == "bad"
            ):
                c3_pair = pair

    if c1_pair is None:
        for card in vehicles:
            vid = card["vehicle_id"]
            for sess in reversed(_get_sessions(vid)):
                if (
                    sess.get("status") == "anomaly"
                    and sess.get("signal_quality") != "bad"
                    and sess.get("anomaly_type") in preferred_faults
                ):
                    c1_pair = (vid, sess["session_id"])
                    break
            if c1_pair is not None:
                break

    if warning_pair is None:
        warning_pair = warning_fallback

    _assert(c1_pair is not None, "Could not locate a C1 anomaly (vehicle_id, session_id) in catalog")
    _assert(c3_pair is not None, "Could not locate a C3 recording-failure (vehicle_id, session_id) in catalog")
    _assert(g1_pair is not None, "Could not locate a G1 (ЯМЗ-236М2) vehicle/session in catalog")
    assert c1_pair is not None and c3_pair is not None and g1_pair is not None
    return c1_pair, warning_pair, c3_pair, g1_pair


def run_smoke_suite(
    base_url: str,
    *,
    timeout: float = 30.0,
    include_warning_ack: bool = True,
) -> dict[str, Any]:
    """Execute full HTTP smoke checks against base_url and return a structured result dict."""
    results: dict[str, Any] = {
        "base_url": base_url,
        "checks": {},
        "passed": False,
    }
    with httpx.Client(
        base_url=base_url.rstrip("/"),
        timeout=timeout,
        trust_env=False,
        follow_redirects=False,
    ) as client:
        # 1. Public shell, anti-scraping, health, and catalog checks.
        root_resp = client.get("/", headers={"X-Correlation-ID": "smoke-root-01"})
        _assert(root_resp.status_code == 200, f"GET / returned {root_resp.status_code}")
        _assert(
            root_resp.headers.get("X-Correlation-ID") == "smoke-root-01",
            "Missing or mutated X-Correlation-ID on GET /",
        )
        _assert(
            "noindex" in root_resp.headers.get("X-Robots-Tag", "").lower(),
            "Missing X-Robots-Tag noindex header",
        )
        _assert(
            "script-src 'self'" in root_resp.headers.get("Content-Security-Policy", ""),
            "Missing strict CSP script-src 'self'",
        )

        robots_resp = client.get("/robots.txt")
        _assert(robots_resp.status_code == 200, f"GET /robots.txt returned {robots_resp.status_code}")
        _assert("Disallow: /" in robots_resp.text, "robots.txt must disallow indexing")

        health_resp = client.get("/api/v1/health")
        _assert(health_resp.status_code == 200, f"GET /api/v1/health returned {health_resp.status_code}")
        health_data = health_resp.json()
        _assert(bool(health_data.get("index_version")), "Health missing index_version")
        _assert(
            health_data.get("status") == "ok",
            f"Expected health status='ok', got {health_data.get('status')!r} "
            f"(degraded_reasons={health_data.get('degraded_reasons')})",
        )
        _assert(health_data.get("ml_ok") is True, f"Expected ml_ok=True, got {health_data.get('ml_ok')!r}")
        _assert(health_data.get("toir_ok") is True, f"Expected toir_ok=True, got {health_data.get('toir_ok')!r}")
        _assert(health_data.get("llm_ok") is True, f"Expected llm_ok=True, got {health_data.get('llm_ok')!r}")
        _assert(isinstance(health_data.get("llm"), Mapping), "Health missing sanitized llm readiness metadata")
        _assert("capabilities" in health_data and "confidence_policy" in health_data, "Health missing policy metadata")

        strict_health = client.get("/api/v1/health?strict=true")
        _assert(
            strict_health.status_code == 200 and strict_health.json().get("status") == "ok",
            f"Expected GET /api/v1/health?strict=true -> 200 ok, got {strict_health.status_code}",
        )

        # Verify restricted OpenAPI/Swagger routes are not publicly exposed by default.
        for restricted_path in ("/docs", "/redoc", "/openapi.json"):
            doc_resp = client.get(restricted_path)
            _assert(
                doc_resp.status_code == 404,
                f"Expected restricted route {restricted_path} -> 404, got {doc_resp.status_code}",
            )

        faults_resp = client.get("/api/v1/fault-types")
        _assert(faults_resp.status_code == 200 and faults_resp.json().get("total") == 14, "Expected 14 fault types")
        results["checks"]["health_and_catalog"] = {
            "passed": True,
            "health_status": health_data.get("status"),
            "ml_ok": health_data.get("ml_ok"),
            "toir_ok": health_data.get("toir_ok"),
            "llm_ok": health_data.get("llm_ok"),
            "index_version": health_data.get("index_version"),
            "restricted_docs_blocked": True,
        }

        c1_pair, warning_pair, c3_pair, g1_pair = _select_smoke_candidates(client)

        # 2. C1 anomaly -> diagnosis -> draft -> cited-page check -> explicit confirm -> duplicate guard.
        chat1_resp = client.post("/api/v1/chats")
        _assert(chat1_resp.status_code == 201, f"POST /api/v1/chats returned {chat1_resp.status_code}")
        chat1 = chat1_resp.json()
        chat1_id = chat1["chat_id"]
        chat1_headers = {"X-Chat-Token": chat1["chat_token"], "X-Correlation-ID": "smoke-c1"}

        sel1 = client.post(
            f"/api/v1/chats/{chat1_id}/select",
            json={"vehicle_id": c1_pair[0], "session_id": c1_pair[1]},
            headers=chat1_headers,
        )
        _assert(sel1.status_code == 200 and sel1.json()["state"] == "SELECTED", f"C1 select failed: {sel1.text}")

        diag1 = client.post(f"/api/v1/chats/{chat1_id}/diagnose", headers=chat1_headers)
        _assert(diag1.status_code == 200, f"C1 diagnose failed: {diag1.status_code} {diag1.text}")
        diag1_data = diag1.json()
        _assert(
            diag1_data["state"] == "DIAGNOSED_ANOMALY",
            f"Expected DIAGNOSED_ANOMALY for {c1_pair}, got {diag1_data['state']}",
        )

        draft1 = client.post(f"/api/v1/chats/{chat1_id}/ticket-drafts", headers=chat1_headers)
        _assert(draft1.status_code == 200, f"C1 draft failed: {draft1.status_code} {draft1.text}")
        draft1_data = draft1.json()
        _assert(
            draft1_data.get("can_submit") is True and draft1_data.get("draft"),
            f"C1 draft not submittable: {draft1_data}",
        )
        draft_obj = draft1_data["draft"]
        draft_id = draft_obj["draft_id"]

        # Verify cited manual page viewer returns 200 and uncited page returns 403 MANUAL_PAGE_NOT_CITED.
        first_ref = draft_obj["references"][0]
        cited_resp = client.get(
            f"/api/v1/manuals/{first_ref['document_id']}/pages/{first_ref['pdf_page']}",
            headers=chat1_headers,
        )
        _assert(cited_resp.status_code == 200, f"Cited page open failed: {cited_resp.status_code}")
        uncited_resp = client.get(
            f"/api/v1/manuals/{first_ref['document_id']}/pages/9999",
            headers=chat1_headers,
        )
        _assert(
            uncited_resp.status_code == 403 and uncited_resp.json().get("code") == "MANUAL_PAGE_NOT_CITED",
            f"Expected 403 MANUAL_PAGE_NOT_CITED, got {uncited_resp.status_code} {uncited_resp.text}",
        )

        # 3. C2 operational driving follow-up in DRAFT_READY / NEEDS_ACK before confirm.
        c2_resp = client.post(
            f"/api/v1/chats/{chat1_id}/messages",
            json={"content": "Можно ли своим ходом перегнать машину на базу?"},
            headers={"X-Chat-Token": chat1["chat_token"], "X-Correlation-ID": "smoke-c2"},
        )
        _assert(c2_resp.status_code == 200, f"C2 follow-up failed: {c2_resp.status_code} {c2_resp.text}")
        c2_data = c2_resp.json()
        c2_content = str(c2_data.get("content") or "")
        _assert(
            c2_data.get("status") == "completed",
            f"C2 follow-up expected status='completed', got {c2_data.get('status')!r}",
        )
        _assert(
            c2_data.get("state") in {"DRAFT_READY", "NEEDS_ACK"},
            f"C2 follow-up expected state in DRAFT_READY/NEEDS_ACK, got {c2_data.get('state')!r}",
        )
        _assert(bool(c2_content.strip()), "C2 follow-up returned empty content")
        _assert(
            not has_unnegated_drive_permission(c2_content),
            "C2 follow-up must not grant unnegated drive permission",
        )
        results["checks"]["c2_followup"] = {
            "passed": True,
            "status": c2_data.get("status"),
            "state": c2_data.get("state"),
        }

        # Confirm draft (checking 409 WARNING_ACK_REQUIRED first when requires_ack is True).
        if draft_obj.get("requires_ack"):
            unacked = client.post(
                f"/api/v1/chats/{chat1_id}/ticket-drafts/{draft_id}/confirm",
                json={
                    "draft_version": draft_obj["draft_version"],
                    "version_hash": draft_obj["version_hash"],
                    "inspection_acknowledged": False,
                },
                headers=chat1_headers,
            )
            _assert(
                unacked.status_code == 409 and unacked.json().get("code") == "WARNING_ACK_REQUIRED",
                f"Expected 409 WARNING_ACK_REQUIRED, got {unacked.status_code} {unacked.text}",
            )

        confirm_resp = client.post(
            f"/api/v1/chats/{chat1_id}/ticket-drafts/{draft_id}/confirm",
            json={
                "draft_version": draft_obj["draft_version"],
                "version_hash": draft_obj["version_hash"],
                "inspection_acknowledged": True,
            },
            headers=chat1_headers,
        )
        _assert(confirm_resp.status_code == 201, f"C1 confirm failed: {confirm_resp.status_code} {confirm_resp.text}")
        confirm_data = confirm_resp.json()
        _assert(
            confirm_data.get("status") == "SUBMITTED" and confirm_data.get("ticket_id"),
            "Expected SUBMITTED + ticket_id",
        )

        dup_resp = client.post(
            f"/api/v1/chats/{chat1_id}/ticket-drafts/{draft_id}/confirm",
            json={
                "draft_version": draft_obj["draft_version"],
                "version_hash": draft_obj["version_hash"],
                "inspection_acknowledged": True,
            },
            headers=chat1_headers,
        )
        _assert(
            dup_resp.status_code == 409 and dup_resp.json().get("code") == "DUPLICATE_SUBMISSION",
            f"Expected 409 DUPLICATE_SUBMISSION, got {dup_resp.status_code} {dup_resp.text}",
        )
        results["checks"]["c1_anomaly_and_ticket"] = {
            "passed": True,
            "pair": list(c1_pair),
            "ticket_id": confirm_data["ticket_id"],
            "cited_page": [first_ref["document_id"], first_ref["pdf_page"]],
        }

        # 4. C3 recording failure -> RECORDING_FAILURE, zero draft, draft creation blocked.
        chat3_resp = client.post("/api/v1/chats")
        _assert(chat3_resp.status_code == 201, "C3 chat creation failed")
        chat3 = chat3_resp.json()
        chat3_id = chat3["chat_id"]
        chat3_headers = {"X-Chat-Token": chat3["chat_token"], "X-Correlation-ID": "smoke-c3"}

        sel3 = client.post(
            f"/api/v1/chats/{chat3_id}/select",
            json={"vehicle_id": c3_pair[0], "session_id": c3_pair[1]},
            headers=chat3_headers,
        )
        _assert(sel3.status_code == 200, f"C3 select failed: {sel3.text}")
        diag3 = client.post(f"/api/v1/chats/{chat3_id}/diagnose", headers=chat3_headers)
        _assert(diag3.status_code == 200, f"C3 diagnose failed: {diag3.status_code} {diag3.text}")
        _assert(
            diag3.json()["state"] == "RECORDING_FAILURE",
            f"Expected RECORDING_FAILURE, got {diag3.json()['state']}",
        )
        blocked_draft = client.post(f"/api/v1/chats/{chat3_id}/ticket-drafts", headers=chat3_headers)
        _assert(blocked_draft.status_code == 409, f"Expected 409 on C3 draft attempt, got {blocked_draft.status_code}")
        results["checks"]["c3_recording_failure"] = {
            "passed": True,
            "pair": list(c3_pair),
            "state": "RECORDING_FAILURE",
        }

        # 5. Dual-source conflict smoke on ЯМЗ-236М2 valve-adjustment timing.
        chat4_resp = client.post("/api/v1/chats")
        _assert(chat4_resp.status_code == 201, "Conflict chat creation failed")
        chat4 = chat4_resp.json()
        chat4_id = chat4["chat_id"]
        chat4_headers = {"X-Chat-Token": chat4["chat_token"], "X-Correlation-ID": "smoke-conflict"}

        sel4 = client.post(
            f"/api/v1/chats/{chat4_id}/select",
            json={"vehicle_id": g1_pair[0], "session_id": g1_pair[1]},
            headers=chat4_headers,
        )
        _assert(sel4.status_code == 200, f"Conflict select failed: {sel4.text}")
        msg4 = client.post(
            f"/api/v1/chats/{chat4_id}/messages",
            json={"content": "Через сколько минут после остановки проверять тепловые зазоры клапанов ЯМЗ-236М2?"},
            headers=chat4_headers,
        )
        _assert(msg4.status_code == 200, f"Conflict message failed: {msg4.status_code} {msg4.text}")
        msg4_data = msg4.json()
        conflicts = msg4_data.get("sections", {}).get("source_conflicts", [])
        ev_docs = {item["document_id"] for item in msg4_data.get("evidence", [])}
        _assert(
            len(conflicts) >= 1 and {"G1-YAMZ236M2-OP", "G1-YAMZ236M2-REP"}.issubset(ev_docs),
            (
                "Expected dual-source conflict across both ЯМЗ-236М2 manuals, "
                f"got conflicts={len(conflicts)} docs={ev_docs}"
            ),
        )
        results["checks"]["dual_source_conflict"] = {
            "passed": True,
            "pair": list(g1_pair),
            "conflicts": len(conflicts),
            "documents": sorted(ev_docs),
        }

        # 6. Warning / low-confidence explicit ACK policy flow (409 WARNING_ACK_REQUIRED -> ack -> 201).
        if include_warning_ack and warning_pair is not None:
            chat_w_resp = client.post("/api/v1/chats")
            _assert(chat_w_resp.status_code == 201, "Warning-ACK chat creation failed")
            chat_w = chat_w_resp.json()
            chat_w_id = chat_w["chat_id"]
            chat_w_headers = {"X-Chat-Token": chat_w["chat_token"], "X-Correlation-ID": "smoke-warn-ack"}

            sel_w = client.post(
                f"/api/v1/chats/{chat_w_id}/select",
                json={"vehicle_id": warning_pair[0], "session_id": warning_pair[1]},
                headers=chat_w_headers,
            )
            _assert(sel_w.status_code == 200, f"Warning-ACK select failed: {sel_w.text}")
            diag_w = client.post(f"/api/v1/chats/{chat_w_id}/diagnose", headers=chat_w_headers)
            _assert(diag_w.status_code == 200, f"Warning-ACK diagnose failed: {diag_w.status_code} {diag_w.text}")
            diag_w_data = diag_w.json()
            _assert(
                diag_w_data["state"] == "DIAGNOSED_ANOMALY",
                f"Expected DIAGNOSED_ANOMALY for warning pair {warning_pair}, got {diag_w_data['state']}",
            )

            draft_w = client.post(f"/api/v1/chats/{chat_w_id}/ticket-drafts", headers=chat_w_headers)
            _assert(draft_w.status_code == 200, f"Warning-ACK draft failed: {draft_w.status_code} {draft_w.text}")
            draft_w_data = draft_w.json()
            _assert(
                draft_w_data.get("can_submit") is True
                and draft_w_data.get("requires_ack") is True
                and draft_w_data.get("state") == "NEEDS_ACK"
                and draft_w_data.get("draft"),
                f"Expected submittable NEEDS_ACK draft for {warning_pair}, got {draft_w_data}",
            )
            w_draft = draft_w_data["draft"]
            w_confirm_url = f"/api/v1/chats/{chat_w_id}/ticket-drafts/{w_draft['draft_id']}/confirm"

            unacked_w = client.post(
                w_confirm_url,
                json={
                    "draft_version": w_draft["draft_version"],
                    "version_hash": w_draft["version_hash"],
                },
                headers=chat_w_headers,
            )
            _assert(
                unacked_w.status_code == 409 and unacked_w.json().get("code") == "WARNING_ACK_REQUIRED",
                f"Expected 409 WARNING_ACK_REQUIRED, got {unacked_w.status_code} {unacked_w.text}",
            )

            acked_w = client.post(
                w_confirm_url,
                json={
                    "draft_version": w_draft["draft_version"],
                    "version_hash": w_draft["version_hash"],
                    "warning_acknowledged": True,
                },
                headers=chat_w_headers,
            )
            _assert(acked_w.status_code == 201, f"Acked warning confirm failed: {acked_w.status_code} {acked_w.text}")
            acked_w_data = acked_w.json()
            _assert(
                acked_w_data.get("status") == "SUBMITTED" and acked_w_data.get("ticket_id"),
                f"Expected SUBMITTED + ticket_id for warning pair, got {acked_w_data}",
            )

            dup_w = client.post(
                w_confirm_url,
                json={
                    "draft_version": w_draft["draft_version"],
                    "version_hash": w_draft["version_hash"],
                    "inspection_acknowledged": True,
                },
                headers=chat_w_headers,
            )
            _assert(
                dup_w.status_code == 409 and dup_w.json().get("code") == "DUPLICATE_SUBMISSION",
                f"Expected 409 DUPLICATE_SUBMISSION for warning pair, got {dup_w.status_code} {dup_w.text}",
            )
            results["checks"]["warning_ack_policy"] = {
                "passed": True,
                "pair": list(warning_pair),
                "ticket_id": acked_w_data["ticket_id"],
            }

    results["passed"] = True
    return results


@contextmanager
def _run_local_loopback_stack(llm_health_state: dict[str, bool] | None = None) -> Any:
    """Launch self-contained loopback mock ML, mock TOiR, mock LLM, and real uvicorn API servers."""
    fixture_vehicles = json.loads(
        (_REPO_ROOT / "fixtures" / "vehicles_fixture.json").read_text(encoding="utf-8")
    )
    # Include a supported warning/low-confidence anomaly session in the ephemeral smoke catalog
    # so local loopback smoke exercises the 409 WARNING_ACK_REQUIRED -> acked 201 flow end-to-end.
    for veh in fixture_vehicles["vehicles"]:
        if veh["vehicle_id"] == "SYN-005":
            for sess in veh.get("sessions", []):
                if sess["session_id"] == "SYN-S-0018":
                    sess["signal_quality"] = "warning"
                    sess["confidence"] = 0.56

    session_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for veh in fixture_vehicles["vehicles"]:
        vid = veh["vehicle_id"]
        for sess in veh.get("sessions", []):
            session_lookup[(vid, sess["session_id"])] = {
                "vehicle_id": vid,
                "session_id": sess["session_id"],
                "status": sess["status"],
                "anomaly_type": sess.get("anomaly_type"),
                "anomaly_title": sess.get("anomaly_title"),
                "anomaly_score": sess.get("anomaly_score"),
                "confidence": sess.get("confidence"),
                "signal_quality": sess["signal_quality"],
                "description": sess["description"],
                "model_version": sess.get("model_version", "smoke-mock-v1"),
            }

    toir_counter = {"n": 0}
    toir_lock = threading.Lock()

    class _MockMLHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            key = (str(req.get("vehicle_id", "")), str(req.get("session_id", "")))
            found = session_lookup.get(key)
            if found is None:
                body = json.dumps({"detail": "session not found"}).encode("utf-8")
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps(found, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class _MockTOiRHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(405)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            if not isinstance(req, Mapping) or set(req.keys()) != TOIR_WIRE_ALLOWED_KEYS:
                body = json.dumps({"detail": "strict 8-field payload required"}).encode("utf-8")
                self.send_response(422)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            refs = req.get("references") or []
            if not req.get("operations") or not refs or any(
                r.get("manual") not in OFFICIAL_MANUAL_CITATIONS for r in refs
            ):
                body = json.dumps({"detail": "invalid operations or references"}).encode("utf-8")
                self.send_response(422)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            with toir_lock:
                toir_counter["n"] += 1
                ticket_id = f"TKT-{toir_counter['n']:04d}"
            body = json.dumps({"ticket_id": ticket_id, "status": "created"}).encode("utf-8")
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    health_state = llm_health_state if llm_health_state is not None else {"healthy": True}

    class _MockLLMHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/v1/models", "/models"):
                if not health_state["healthy"]:
                    body = json.dumps({"error": {"message": "LLM backend unavailable"}}).encode("utf-8")
                    self.send_response(503)
                else:
                    body = json.dumps(
                        {"object": "list", "data": [{"id": "smoke-local-model", "object": "model"}]}
                    ).encode("utf-8")
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/health":
                status_code = 200 if health_state["healthy"] else 503
                body = json.dumps({"status": "ok" if status_code == 200 else "error"}).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            messages = req.get("messages", [])
            tools = req.get("tools") or []
            user_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
            has_search_obs = "'tool': 'search_manual_evidence'" in user_text

            if tools and not has_search_obs:
                if "зазор" in user_text.lower() or "клапан" in user_text.lower():
                    q = "тепловые зазоры клапанов проверка регулировка"
                elif "своим ходом" in user_text.lower() or "баз" in user_text.lower():
                    q = "давление масла проверка эксплуатация"
                else:
                    q = "проверка двигателя"
                choice_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-smoke-1",
                            "type": "function",
                            "function": {
                                "name": "search_manual_evidence",
                                "arguments": json.dumps({"query": q, "top_k": 6}, ensure_ascii=False),
                            },
                        }
                    ],
                }
            elif tools:
                choice_msg = {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "answer_summary": (
                                "Прямого запрета эксплуатации в приведённых фрагментах не указано, "
                                "однако отсутствие запрета не является разрешением на перегон своим ходом."
                            ),
                            "details": "Выполните очный осмотр по руководству двигателя.",
                            "cited_chunk_ids": [],
                            "engineering_hypotheses": [],
                            "insufficient_evidence": False,
                        },
                        ensure_ascii=False,
                    ),
                }
            else:
                choice_msg = {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "summary": "Обнаружено отклонение по данным ML; требуется проверка по руководству.",
                            "engineering_hypotheses": ["Возможен износ или разрегулировка проверяемого узла."],
                            "manual_checks": [],
                            "manual_repair_actions": [],
                            "cited_chunk_ids": [],
                            "limitations": ["Окончательный вывод подтверждается очной дефектовкой."],
                        },
                        ensure_ascii=False,
                    ),
                }

            payload = {
                "id": "smoke-cmpl-1",
                "object": "chat.completion",
                "model": "smoke-local-model",
                "choices": [{"index": 0, "message": choice_msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
            }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ml_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockMLHandler)
    toir_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockTOiRHandler)
    llm_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)

    threads = [
        threading.Thread(target=ml_server.serve_forever, daemon=True),
        threading.Thread(target=toir_server.serve_forever, daemon=True),
        threading.Thread(target=llm_server.serve_forever, daemon=True),
    ]
    for th in threads:
        th.start()

    api_port = _find_free_port()
    with tempfile.TemporaryDirectory(prefix="dm_smoke_") as tmpdir:
        ephemeral_vehicles_path = Path(tmpdir) / "smoke_vehicles.json"
        ephemeral_vehicles_path.write_text(
            json.dumps(fixture_vehicles, ensure_ascii=False),
            encoding="utf-8",
        )
        settings = Settings(
            _env_file=None,
            dm_host="127.0.0.1",
            dm_port=api_port,
            dm_ml_api_url=f"http://127.0.0.1:{ml_server.server_port}",
            dm_toir_api_url=f"http://127.0.0.1:{toir_server.server_port}",
            dm_llm_base_url=f"http://127.0.0.1:{llm_server.server_port}/v1",
            dm_llm_model="smoke-local-model",
            dm_vehicles_path=str(ephemeral_vehicles_path),
            dm_fault_types_path=str(_REPO_ROOT / "fixtures" / "fault_types.json"),
            dm_index_dir=str(_REPO_ROOT / "fixtures" / "index"),
            dm_sqlite_path=str(Path(tmpdir) / "smoke.sqlite3"),
            dm_rate_limit_per_min=300,
        )
        app = create_app(settings=settings)
        uv_config = uvicorn.Config(app, host="127.0.0.1", port=api_port, log_level="warning", access_log=False)
        uv_server = uvicorn.Server(uv_config)
        uv_thread = threading.Thread(target=uv_server.run, daemon=True)
        uv_thread.start()

        base_url = f"http://127.0.0.1:{api_port}"
        deadline = time.monotonic() + 10.0
        ready = False
        with httpx.Client(trust_env=False, follow_redirects=False, timeout=1.0) as probe:
            while time.monotonic() < deadline:
                try:
                    resp = probe.get(f"{base_url}/api/v1/health")
                    if resp.status_code == 200:
                        ready = True
                        break
                except httpx.HTTPError:
                    time.sleep(0.05)
        try:
            _assert(ready, "Local loopback API server failed to become ready within 10s")
            yield base_url
        finally:
            uv_server.should_exit = True
            uv_thread.join(timeout=5.0)
            for srv in (ml_server, toir_server, llm_server):
                srv.shutdown()
                srv.server_close()


def _verify_degraded_llm_readiness(
    base_url: str,
    llm_health_state: dict[str, bool],
    *,
    timeout: float,
) -> dict[str, Any]:
    """Verify /api/v1/health reports degraded and ?strict=true returns 503 when LLM becomes unavailable."""
    llm_health_state["healthy"] = False
    try:
        with httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            trust_env=False,
            follow_redirects=False,
        ) as client:
            deg_resp = client.get("/api/v1/health")
            _assert(deg_resp.status_code == 200, f"Expected 200 on degraded /api/v1/health, got {deg_resp.status_code}")
            deg_data = deg_resp.json()
            _assert(
                deg_data.get("status") == "degraded" and deg_data.get("llm_ok") is False,
                f"Expected status='degraded' & llm_ok=False when LLM is 503, got {deg_data}",
            )
            strict_deg = client.get("/api/v1/health?strict=true")
            _assert(
                strict_deg.status_code == 503 and strict_deg.json().get("llm_ok") is False,
                f"Expected 503 on degraded /api/v1/health?strict=true, got {strict_deg.status_code}",
            )
            return {
                "passed": True,
                "degraded_status": deg_data.get("status"),
                "degraded_reasons": deg_data.get("degraded_reasons"),
                "strict_http_status": strict_deg.status_code,
            }
    finally:
        llm_health_state["healthy"] = True


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint running end-to-end HTTP smoke checks."""
    parser = argparse.ArgumentParser(description="Run Digital Mechanic HTTP API smoke checks.")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Target base URL of a running Digital Mechanic API server.",
    )
    parser.add_argument(
        "--local-loopback",
        action="store_true",
        help="Start ephemeral local loopback mock ML, mock TOiR, mock LLM, and API servers automatically.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP client request timeout in seconds.",
    )
    args = parser.parse_args(argv)

    try:
        if args.local_loopback:
            llm_health_state = {"healthy": True}
            with _run_local_loopback_stack(llm_health_state=llm_health_state) as loopback_url:
                result = run_smoke_suite(loopback_url, timeout=args.timeout)
                result["checks"]["degraded_llm_readiness"] = _verify_degraded_llm_readiness(
                    loopback_url,
                    llm_health_state,
                    timeout=args.timeout,
                )
        else:
            result = run_smoke_suite(args.base_url, timeout=args.timeout)
    except Exception as exc:
        print(json.dumps({"passed": False, "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
