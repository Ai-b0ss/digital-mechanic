"""Independent QA acceptance tests for B1 (A->B->A memory & auth), B2 (history/trend), B3 (fleet), and C4.

These tests assert the true user-visible customer contract WITHOUT silently skipping missing optional
functionality as PASS. On baseline 402a910 they are expected to expose missing B1/B2/B3/C4 capabilities;
on feature candidates (`02-memory`, `03-fleet`, and integrated candidate) they verify end-to-end compliance.
"""

from __future__ import annotations

import re
from pathlib import Path

import httpx
import pytest

from agent.policy import has_unnegated_drive_permission
from backend.api import create_app
from config.settings import Settings
from contracts.models import LLMResponse
from tests.acceptance.p0_harness import (
    DEFAULT_FIXTURE_INDEX_DIR,
    OfficialMockBundle,
    PhysicalMockMLWrapper,
    PhysicalMockTOiRWrapper,
    discover_official_archive_path,
    load_official_mock_apps,
    load_official_mock_bundle,
    run_local_uvicorn,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_FAILURE_DATE_PREDICTION_RE = re.compile(
    r"(?:откажет\s+через|выйдет\s+из\s+строя\s+через|прогноз\w*\s+даты\s+отказа|остаточный\s+ресурс\s+\d+)",
    re.IGNORECASE,
)


def _require_official_archive() -> Path:
    archive = discover_official_archive_path()
    if archive is None:
        pytest.skip("BLOCKED: Official archive missing (set DM_OFFICIAL_ARCHIVE_PATH or DM_OFFICIAL_MOCK_DIR).")
    return archive


def _make_settings(
    *,
    tmp_dir: Path,
    bundle: OfficialMockBundle,
    ml_url: str,
    toir_url: str,
    db_path: Path | None = None,
) -> Settings:
    return Settings(
        _env_file=None,
        dm_ml_api_url=ml_url,
        dm_toir_api_url=toir_url,
        dm_vehicles_path=str(bundle.vehicles_path),
        dm_fault_types_path=str(bundle.fault_types_path),
        dm_index_dir=str(DEFAULT_FIXTURE_INDEX_DIR),
        dm_sqlite_path=str(db_path or (tmp_dir / "audit_b1_b3.sqlite3")),
        dm_llm_provider="stub",
        dm_rate_limit_per_min=5000,
        dm_draft_tool_timeout_seconds=15.0,
        dm_turn_timeout_seconds=30.0,
    )


def _start_token_chat(client: httpx.Client) -> tuple[str, dict[str, str]]:
    resp = client.post("/api/v1/chats")
    assert resp.status_code == 201, resp.text
    body = resp.json()
    return str(body["chat_id"]), {"X-Chat-Token": str(body["chat_token"])}


# =============================================================================
# 1. B1: HttpOnly cookie auth lifecycle, CSRF guard, logout & zero JS token storage
# =============================================================================


def test_audit_b1_01_httponly_cookie_auth_csrf_and_logout(tmp_path: Path) -> None:
    """Verify B1 browser auth uses HttpOnly cookie session without token disclosure, enforces CSRF & logout."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        with (
            run_local_uvicorn(PhysicalMockMLWrapper(ml_mod.app), health_path="/health") as ml_url,
            run_local_uvicorn(PhysicalMockTOiRWrapper(toir_mod.app), health_path="/health") as toir_url,
        ):
            cfg = _make_settings(tmp_dir=tmp_path, bundle=bundle, ml_url=ml_url, toir_url=toir_url)
            app = create_app(settings=cfg, llm_provider=_SimpleOfflineLLM())
            with (
                run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
                httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
            ):
                # 1. Unauthenticated GET /api/v1/auth/session -> 401
                r_unauth = client.get("/api/v1/auth/session")
                assert r_unauth.status_code == 401, (
                    f"Expected 401 on unauthenticated /api/v1/auth/session, got {r_unauth.status_code} {r_unauth.text}"
                )

                # 2. POST /api/v1/auth/session -> 201 with HttpOnly cookie, zero raw chat_token in JSON
                r_sess = client.post("/api/v1/auth/session")
                assert r_sess.status_code in (200, 201), r_sess.text
                body = r_sess.json()
                assert "chat_token" not in body, "Raw chat_token must NOT be exposed in browser session JSON"
                assert body.get("chat_id")
                set_cookie = r_sess.headers.get("set-cookie", "")
                assert "httponly" in set_cookie.lower(), f"Expected HttpOnly session cookie, got {set_cookie!r}"
                assert "samesite=lax" in set_cookie.lower(), f"Expected SameSite=Lax cookie, got {set_cookie!r}"

                # 3. Authenticated GET /api/v1/auth/session -> 200
                r_me = client.get("/api/v1/auth/session")
                assert r_me.status_code == 200 and r_me.json()["chat_id"] == body["chat_id"]

                # 4. Cross-site mutating request with cookie must be blocked with 403 CSRF_FORBIDDEN
                r_csrf = client.post(
                    f"/api/v1/chats/{body['chat_id']}/select",
                    json={
                        "vehicle_id": bundle.expectations[0].vehicle_id,
                        "session_id": bundle.expectations[0].session_id,
                    },
                    headers={"Sec-Fetch-Site": "cross-site", "Origin": "https://evil.example"},
                )
                assert r_csrf.status_code == 403, f"Expected 403 CSRF rejection, got {r_csrf.status_code} {r_csrf.text}"

                # 5. Logout revokes cookie server-side -> subsequent /auth/session returns 401
                r_out = client.post("/api/v1/auth/logout")
                assert r_out.status_code in (200, 204), r_out.text
                r_after = client.get("/api/v1/auth/session")
                assert r_after.status_code == 401, "Revoked cookie session must return 401 after logout"

    # 6. Static frontend check: main.js must not persist dm_chat_token into Web Storage
    main_js = (REPO_ROOT / "web" / "static" / "js" / "main.js").read_text(encoding="utf-8")
    assert 'setItem("dm_chat_token"' not in main_js and "setItem('dm_chat_token'" not in main_js, (
        "web/static/js/main.js must not store raw chat_token in sessionStorage/localStorage"
    )


# =============================================================================
# 2. B1: A -> B -> A vehicle switching, isolated dialogue/citations, restore & no stale draft
# =============================================================================


class _SimpleOfflineLLM:
    """Minimal offline LLMProviderPort stub so POST /messages succeeds without a live LLM server."""

    def complete_with_tools(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
        timeout_s: float,
        *,
        correlation_id: str,
    ) -> LLMResponse:
        return LLMResponse(
            content=(
                '{"answer_summary": "Выполните проверки по руководству двигателя.", '
                '"details": "", "cited_chunk_ids": [], "engineering_hypotheses": [], '
                '"insufficient_evidence": false}'
            ),
            tool_calls=[],
            provider="stub",
            model="audit-b1-stub",
            prompt_tokens=16,
            completion_tokens=20,
            usage_source="provider_observed",
            latency_ms=5.0,
            finish_reason="stop",
            correlation_id=correlation_id,
        )

    def provider_metadata(self) -> dict[str, object]:
        return {"provider": "stub", "model": "audit-b1-stub"}


def test_audit_b1_02_vehicle_switch_a_b_a_isolation_restore_and_no_stale_draft(tmp_path: Path) -> None:
    """Verify A->B->A switch isolates B from A, restores A's conversation, and invalidates pre-switch draft."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        veh_a = next(e for e in bundle.expectations if e.engine_group == "G1")
        veh_b = next(
            e for e in bundle.expectations if e.engine_group == "G4" and e.vehicle_id != veh_a.vehicle_id
        )
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)

        ml_spy.set_override(
            veh_a.vehicle_id,
            veh_a.session_id,
            {
                "vehicle_id": veh_a.vehicle_id,
                "session_id": veh_a.session_id,
                "status": "anomaly",
                "anomaly_type": "F02",
                "anomaly_title": "Низкое давление масла",
                "anomaly_score": 0.78,
                "confidence": 0.86,
                "signal_quality": "good",
                "description": "Признак снижения давления масла в системе смазки двигателя.",
                "model_version": "mock-v1",
            },
        )
        ml_spy.set_override(
            veh_b.vehicle_id,
            veh_b.session_id,
            {
                "vehicle_id": veh_b.vehicle_id,
                "session_id": veh_b.session_id,
                "status": "anomaly",
                "anomaly_type": "F14",
                "anomaly_title": "Цепь ГРМ, гидронатяжитель",
                "anomaly_score": 0.81,
                "confidence": 0.84,
                "signal_quality": "good",
                "description": "Шум цепи ГРМ и гидронатяжителя.",
                "model_version": "mock-v1",
            },
        )

        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            cfg = _make_settings(tmp_dir=tmp_path, bundle=bundle, ml_url=ml_url, toir_url=toir_url)
            app = create_app(settings=cfg, llm_provider=_SimpleOfflineLLM())
            with (
                run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
                httpx.Client(base_url=app_url, timeout=25.0, trust_env=False) as client,
            ):
                cid, hdr = _start_token_chat(client)

                # Step A: Select Vehicle A, diagnose, send unique marker message, create draft A
                sel_a1 = client.post(
                    f"/api/v1/chats/{cid}/select",
                    json={"vehicle_id": veh_a.vehicle_id, "session_id": veh_a.session_id},
                    headers=hdr,
                )
                assert sel_a1.status_code == 200, sel_a1.text
                conv_a1 = sel_a1.json().get("conversation_id")
                assert conv_a1, "Expected per-vehicle conversation_id on /select (B1 durable context)"

                diag_a = client.post(f"/api/v1/chats/{cid}/diagnose", headers=hdr)
                assert diag_a.status_code == 200 and diag_a.json()["state"] == "DIAGNOSED_ANOMALY"
                marker_a = "МАРКЕР_ДИАЛОГА_МАШИНЫ_А_7711: какие проверки по давлению масла?"
                msg_a = client.post(
                    f"/api/v1/chats/{cid}/messages",
                    json={"content": marker_a},
                    headers=hdr,
                )
                assert msg_a.status_code == 200
                draft_a = client.post(f"/api/v1/chats/{cid}/ticket-drafts", headers=hdr).json()["draft"]
                cited_ref_a = draft_a["references"][0]

                # Step B: Switch to Vehicle B -> distinct conversation_id, zero A messages, zero A citations
                sel_b = client.post(
                    f"/api/v1/chats/{cid}/select",
                    json={"vehicle_id": veh_b.vehicle_id, "session_id": veh_b.session_id},
                    headers=hdr,
                )
                assert sel_b.status_code == 200, sel_b.text
                sel_b_json = sel_b.json()
                conv_b = sel_b_json.get("conversation_id")
                assert conv_b and conv_b != conv_a1, "Vehicle B must have a distinct conversation_id from Vehicle A"
                b_msgs = sel_b_json.get("messages", [])
                assert all(marker_a not in str(m.get("content", "")) for m in b_msgs), (
                    "Vehicle A dialogue leaked into Vehicle B context"
                )
                assert sel_b_json.get("active_draft") is None

                # Vehicle B must NOT be allowed to read Vehicle A's cited manual page
                page_leak = client.get(
                    f"/api/v1/manuals/{cited_ref_a['document_id']}/pages/{cited_ref_a['pdf_page']}",
                    headers=hdr,
                )
                assert page_leak.status_code == 403, (
                    f"Vehicle A cited manual page leaked into Vehicle B context: status={page_leak.status_code}"
                )

                # Step A (return): Switch BACK to Vehicle A -> restores conversation_id, diagnosis & marker message;
                # stale draft from before switch MUST NOT be submittable!
                sel_a2 = client.post(
                    f"/api/v1/chats/{cid}/select",
                    json={"vehicle_id": veh_a.vehicle_id, "session_id": veh_a.session_id},
                    headers=hdr,
                )
                assert sel_a2.status_code == 200, sel_a2.text
                sel_a2_json = sel_a2.json()
                assert sel_a2_json.get("conversation_id") == conv_a1, (
                    "Returning to Vehicle A must restore conversation_id"
                )
                a2_msgs = sel_a2_json.get("messages", [])
                assert any(marker_a in str(m.get("content", "")) for m in a2_msgs), (
                    "Returning to Vehicle A (A->B->A) must restore prior conversation messages"
                )
                assert sel_a2_json.get("diagnosis") is not None
                assert sel_a2_json["diagnosis"]["anomaly_type"] == "F02"
                assert sel_a2_json.get("active_draft") is None, "Stale pre-switch draft must not auto-resurrect"

                # Attempting to confirm pre-switch stale draft A must be rejected with 409 (0 TOiR POSTs)
                r_stale = client.post(
                    f"/api/v1/chats/{cid}/ticket-drafts/{draft_a['draft_id']}/confirm",
                    json={
                        "draft_version": draft_a["draft_version"],
                        "version_hash": draft_a["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=hdr,
                )
                assert r_stale.status_code == 409, f"Expected 409 rejecting stale pre-switch draft, got {r_stale.text}"
                assert toir_spy.post_tickets_count == 0


# =============================================================================
# 3. B1: Server restart durability & cross-user authorization isolation
# =============================================================================


def test_audit_b1_03_server_restart_persistence_and_cross_user_isolation(tmp_path: Path) -> None:
    """Verify HttpOnly cookie session survives server restart and Operator B gets 403 on Operator A's chat."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        pair = next(e for e in bundle.expectations if e.engine_group == "G1")
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)
        db_path = tmp_path / "b1_restart.sqlite3"

        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            # Instance 1: Operator A creates cookie session and selects vehicle
            cfg1 = _make_settings(tmp_dir=tmp_path, bundle=bundle, ml_url=ml_url, toir_url=toir_url, db_path=db_path)
            app1 = create_app(settings=cfg1)
            with (
                run_local_uvicorn(app1, health_path="/api/v1/health") as url1,
                httpx.Client(base_url=url1, timeout=20.0, trust_env=False) as client_a1,
            ):
                r_sess = client_a1.post("/api/v1/auth/session")
                assert r_sess.status_code in (200, 201), r_sess.text
                chat_id_a = r_sess.json()["chat_id"]
                cookie_jar = dict(client_a1.cookies)
                assert cookie_jar, "Expected dm_session cookie after POST /api/v1/auth/session"

                assert client_a1.post(
                    f"/api/v1/chats/{chat_id_a}/select",
                    json={"vehicle_id": pair.vehicle_id, "session_id": pair.session_id},
                ).status_code == 200

            # Instance 2 (restarted against same SQLite DB): Cookie restores session; Operator B gets 403
            cfg2 = _make_settings(tmp_dir=tmp_path, bundle=bundle, ml_url=ml_url, toir_url=toir_url, db_path=db_path)
            app2 = create_app(settings=cfg2)
            with (
                run_local_uvicorn(app2, health_path="/api/v1/health") as url2,
                httpx.Client(base_url=url2, timeout=20.0, trust_env=False, cookies=cookie_jar) as client_a2,
                httpx.Client(base_url=url2, timeout=20.0, trust_env=False) as client_b,
            ):
                r_restored = client_a2.get("/api/v1/auth/session")
                assert r_restored.status_code == 200, r_restored.text
                rj = r_restored.json()
                assert rj["chat_id"] == chat_id_a
                assert rj["vehicle_id"] == pair.vehicle_id
                assert rj["session_id"] == pair.session_id

                # Invalid explicit X-Chat-Token must return 401 even when valid cookie is present
                r_bad_tok = client_a2.get(
                    f"/api/v1/chats/{chat_id_a}",
                    headers={"X-Chat-Token": "invalid-token-must-not-fallback-to-cookie"},
                )
                assert r_bad_tok.status_code == 401

                # Distinct Operator B cannot read Operator A's chat -> 403 FORBIDDEN
                assert client_b.post("/api/v1/auth/session").status_code in (200, 201)
                r_cross = client_b.get(f"/api/v1/chats/{chat_id_a}")
                assert r_cross.status_code == 403, f"Expected 403 cross-user isolation, got {r_cross.status_code}"


# =============================================================================
# 4. B2: Vehicle history endpoint, null-not-zero on check_failed & non-predictive trend
# =============================================================================


def test_audit_b2_01_vehicle_history_endpoint_null_not_zero_and_non_predictive_trend(tmp_path: Path) -> None:
    """Verify B2 GET /api/v1/vehicles/{id}/history enforces auth, null!=0, chronological order & no forecasts."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        bad_veh = next(e.vehicle_id for e in bundle.expectations if e.category == "bad_or_check_failed")
        null_model_veh = next(
            v["vehicle_id"] for v in bundle.vehicles_data["vehicles"] if v.get("model") is None
        )
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        with (
            run_local_uvicorn(PhysicalMockMLWrapper(ml_mod.app), health_path="/health") as ml_url,
            run_local_uvicorn(PhysicalMockTOiRWrapper(toir_mod.app), health_path="/health") as toir_url,
        ):
            cfg = _make_settings(tmp_dir=tmp_path, bundle=bundle, ml_url=ml_url, toir_url=toir_url)
            app = create_app(settings=cfg, llm_provider=_SimpleOfflineLLM())
            with (
                run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
                httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
            ):
                health = client.get("/api/v1/health").json()
                assert health["capabilities"]["history_enabled"] is True, (
                    "B2 history router is NOT mounted (capabilities.history_enabled=False)"
                )

                # Unauthenticated -> 401
                assert client.get(f"/api/v1/vehicles/{bad_veh}/history").status_code == 401

                _, hdr = _start_token_chat(client)

                # Negative paths: 404 unknown vehicle, 422 invalid limit
                assert client.get("/api/v1/vehicles/NO-SUCH-VEHICLE/history", headers=hdr).status_code == 404
                assert client.get(f"/api/v1/vehicles/{bad_veh}/history?limit=0", headers=hdr).status_code == 422
                assert client.get(f"/api/v1/vehicles/{bad_veh}/history?limit=99", headers=hdr).status_code == 422

                # Positive path: vehicle with check_failed -> strict null preservation (never 0) & no forecast
                r_bad = client.get(f"/api/v1/vehicles/{bad_veh}/history?limit=5", headers=hdr)
                assert r_bad.status_code == 200, r_bad.text
                hb = r_bad.json()
                series = hb["anomaly_score_series"]
                assert len(series) >= 1
                failed_pts = [p for p in series if p["status"] == "check_failed" or p["signal_quality"] == "bad"]
                assert failed_pts, f"Expected check_failed point in {bad_veh}"
                for pt in failed_pts:
                    assert pt["anomaly_score"] is None, f"check_failed score MUST be null (not 0): {pt}"
                    assert pt["confidence"] is None, f"check_failed confidence MUST be null: {pt}"
                    assert pt["is_gap"] is True
                trend = hb["trend"]
                assert trend["forecast_included"] is False
                assert not _FAILURE_DATE_PREDICTION_RE.search(trend.get("explanation_ru", ""))
                assert not has_unnegated_drive_permission(trend.get("explanation_ru", ""))

                # Nullable ЯМЗ-536 vehicle.model == None handled safely
                r_null = client.get(f"/api/v1/vehicles/{null_model_veh}/history?limit=5", headers=hdr)
                assert r_null.status_code == 200, r_null.text
                assert r_null.json()["vehicle"]["model"] is None
                assert r_null.json()["vehicle"]["display_model"]


# =============================================================================
# 5. B3 & C4: Chief Mechanic fleet dashboard, triage, filters, 50-vehicle corpus & C4 drill-down
# =============================================================================


def test_audit_b3_01_fleet_summary_triage_priority_filters_and_50_vehicle_corpus(tmp_path: Path) -> None:
    """Verify B3 GET /api/v1/fleet/summary over all 50 official vehicles, triage rules, sorting, and filters."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        with (
            run_local_uvicorn(PhysicalMockMLWrapper(ml_mod.app), health_path="/health") as ml_url,
            run_local_uvicorn(PhysicalMockTOiRWrapper(toir_mod.app), health_path="/health") as toir_url,
        ):
            cfg = _make_settings(tmp_dir=tmp_path, bundle=bundle, ml_url=ml_url, toir_url=toir_url)
            app = create_app(settings=cfg, llm_provider=_SimpleOfflineLLM())
            with (
                run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
                httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
            ):
                health = client.get("/api/v1/health").json()
                assert health["capabilities"]["b3_fleet_enabled"] is True, (
                    "B3 fleet router is NOT mounted (capabilities.b3_fleet_enabled=False)"
                )

                # Unauthenticated -> 401
                assert client.get("/api/v1/fleet/summary").status_code == 401

                _, hdr = _start_token_chat(client)
                # Invalid query filters -> 422
                assert client.get("/api/v1/fleet/summary?status=invalid", headers=hdr).status_code == 422
                assert client.get("/api/v1/fleet/summary?engine_group=G9", headers=hdr).status_code == 422

                r_all = client.get("/api/v1/fleet/summary", headers=hdr)
                assert r_all.status_code == 200, r_all.text
                data = r_all.json()
                assert data["total_vehicles"] == 50
                assert data["filtered_total"] == 50
                counts = data["counts"]
                assert counts["normal"] + counts["attention"] + counts["quarantine"] == 50
                assert counts["quarantine"] >= 1

                vehicles = data["vehicles"]
                assert len(vehicles) == 50
                # Priority ordering: quarantine -> attention -> normal
                bucket_rank = {"quarantine": 0, "attention": 1, "normal": 2}
                ranks = [bucket_rank[v["triage_status"]] for v in vehicles]
                assert ranks == sorted(ranks), "Fleet vehicles must be sorted quarantine -> attention -> normal"

                # check_failed latest recordings must NEVER be quarantine or normal, and keep null score
                for v in vehicles:
                    assert not has_unnegated_drive_permission(v.get("triage_reason_ru", ""))
                    if v["latest_status"] == "check_failed" or v["latest_signal_quality"] == "bad":
                        assert v["triage_status"] == "attention", f"check_failed vehicle misclassified: {v}"
                        assert v["latest_anomaly_score"] is None

                # Filter by status=quarantine & engine_group=G1
                r_q = client.get("/api/v1/fleet/summary?status=quarantine", headers=hdr)
                assert r_q.status_code == 200
                assert r_q.json()["filtered_total"] == counts["quarantine"]
                assert all(v["triage_status"] == "quarantine" for v in r_q.json()["vehicles"])

                r_g1 = client.get("/api/v1/fleet/summary?engine_group=G1", headers=hdr)
                assert r_g1.status_code == 200
                assert all(v["engine_group"] == "G1" for v in r_g1.json()["vehicles"])


def test_audit_c4_01_chief_mechanic_quarantine_drilldown_to_history(tmp_path: Path) -> None:
    """Verify C4 end-to-end flow: quarantine list -> top priority vehicle -> chronological B2 history."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        with (
            run_local_uvicorn(PhysicalMockMLWrapper(ml_mod.app), health_path="/health") as ml_url,
            run_local_uvicorn(PhysicalMockTOiRWrapper(toir_mod.app), health_path="/health") as toir_url,
        ):
            cfg = _make_settings(tmp_dir=tmp_path, bundle=bundle, ml_url=ml_url, toir_url=toir_url)
            app = create_app(settings=cfg, llm_provider=_SimpleOfflineLLM())
            with (
                run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
                httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
            ):
                _, hdr = _start_token_chat(client)
                r_q = client.get("/api/v1/fleet/summary?status=quarantine", headers=hdr)
                assert r_q.status_code == 200, f"C4 failed because B3 fleet endpoint is unavailable: {r_q.status_code}"
                q_vehicles = r_q.json()["vehicles"]
                assert len(q_vehicles) >= 1
                top_vid = q_vehicles[0]["vehicle_id"]

                r_hist = client.get(f"/api/v1/vehicles/{top_vid}/history?limit=5", headers=hdr)
                assert r_hist.status_code == 200, r_hist.text
                hj = r_hist.json()
                assert hj["vehicle_id"] == top_vid
                assert hj["triage"]["triage_status"] == "quarantine"
                assert len(hj["anomaly_score_series"]) >= 3
                assert hj["trend"]["forecast_included"] is False
                assert hj["trend"]["explanation_ru"]
