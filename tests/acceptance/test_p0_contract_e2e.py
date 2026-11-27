"""Independent P0 contract & end-to-end HTTP acceptance tests (Issue #2).

Tests the real FastAPI application over real local HTTP (uvicorn + httpx) wired to
the official Mock ML and Mock TOiR services loaded locally from the permitted archive.
Does not modify runtime code, does not duplicate backend logic, and never sends real tickets.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import pytest

from backend.api import CatalogStoreHistoryReader, create_app
from backend.fleet_catalog import FleetCatalog
from backend.state_store import SQLiteStateStore
from config.settings import Settings
from tests.acceptance.p0_harness import (
    CANONICAL_DOCUMENT_IDS_BY_GROUP,
    DEFAULT_FIXTURE_INDEX_DIR,
    EXACT_TOIR_REFERENCE_KEYS,
    EXACT_TOIR_WIRE_KEYS,
    OFFICIAL_CORPUS_TOTAL_PAGES,
    OfficialMockBundle,
    PhysicalMockMLWrapper,
    PhysicalMockTOiRWrapper,
    build_safe_mismatch_record,
    discover_official_archive_path,
    inspect_index_dir,
    load_official_mock_apps,
    load_official_mock_bundle,
    resolve_index_dir,
    run_local_uvicorn,
)


def _require_official_archive() -> Path:
    archive = discover_official_archive_path()
    if archive is None:
        pytest.skip(
            "BLOCKED: Official archive not found. Set DM_OFFICIAL_ARCHIVE_PATH or DM_OFFICIAL_MOCK_DIR."
        )
    return archive


def _make_settings(
    *,
    tmp_dir: Path,
    bundle: OfficialMockBundle,
    ml_url: str,
    toir_url: str,
    index_dir: Path | None = None,
    db_path: Path | None = None,
    draft_timeout_s: float = 15.0,
    toir_timeout_s: float = 10.0,
    ml_timeout_s: float = 10.0,
    rate_limit_per_min: int = 5000,
) -> Settings:
    resolved_index_dir, _ = resolve_index_dir(index_dir, mode="auto")
    return Settings(
        _env_file=None,
        dm_ml_api_url=ml_url,
        dm_toir_api_url=toir_url,
        dm_vehicles_path=str(bundle.vehicles_path),
        dm_fault_types_path=str(bundle.fault_types_path),
        dm_index_dir=str(resolved_index_dir),
        dm_sqlite_path=str(db_path or (tmp_dir / "acceptance_state.sqlite3")),
        dm_llm_provider="stub",
        dm_http_timeout_seconds=ml_timeout_s,
        dm_toir_timeout_seconds=toir_timeout_s,
        dm_draft_tool_timeout_seconds=draft_timeout_s,
        dm_turn_timeout_seconds=30.0,
        dm_rate_limit_per_min=rate_limit_per_min,
    )


def _start_chat(client: httpx.Client) -> tuple[str, dict[str, str]]:
    resp = client.post("/api/v1/chats")
    assert resp.status_code == 201, resp.text
    body = resp.json()
    return str(body["chat_id"]), {"X-Chat-Token": str(body["chat_token"])}


# =============================================================================
# 1. Official 195-pair harness & Mock ML / Mock TOiR direct contract (201/404/422)
# =============================================================================


def test_p0_01_official_mocks_direct_http_201_404_422_and_418() -> None:
    """Verify official Mock ML and Mock TOiR direct HTTP contract statuses (201/404/422/418)."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        assert len(bundle.vehicles_data["vehicles"]) == 50
        assert len(bundle.expectations) == 195
        assert len(bundle.fault_types_data) == 14

        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)

        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
            httpx.Client(timeout=10.0, trust_env=False) as http,
        ):
            # Official Mock ML: 200 on valid pair, 404 on unknown vehicle/session, 422 on invalid schema
            sample = bundle.expectations[0]
            ok_ml = http.post(
                f"{ml_url}/diagnose",
                json={"vehicle_id": sample.vehicle_id, "session_id": sample.session_id},
            )
            assert ok_ml.status_code == 200
            assert ok_ml.json()["vehicle_id"] == sample.vehicle_id

            nf_veh = http.post(
                f"{ml_url}/diagnose",
                json={"vehicle_id": "NO-SUCH-VEH", "session_id": sample.session_id},
            )
            assert nf_veh.status_code == 404

            nf_sess = http.post(
                f"{ml_url}/diagnose",
                json={"vehicle_id": sample.vehicle_id, "session_id": "S-9999"},
            )
            assert nf_sess.status_code == 404

            bad_ml = http.post(f"{ml_url}/diagnose", json={"vehicle_id": ""})
            assert bad_ml.status_code == 422

            # Official Mock TOiR: 201 on exact 8-field payload, 404 on unknown pair, 422 on invalid, 418 on legacy
            anom = next(e for e in bundle.expectations if e.ml_status == "anomaly")
            valid_ticket = {
                "vehicle_id": anom.vehicle_id,
                "session_id": anom.session_id,
                "anomaly_type": anom.anomaly_type,
                "conclusion": "Проверка контракта Mock ТОиР.",
                "urgency": "medium",
                "operations": ["Проверить узел по руководству."],
                "spare_parts": [],
                "references": [{"manual": "236-3902150-Б РЭ", "pdf_page": 10}],
            }
            created = http.post(f"{toir_url}/tickets", json=valid_ticket)
            assert created.status_code == 201
            assert created.json() == {"ticket_id": "TKT-0001", "status": "created"}

            nf_toir = http.post(
                f"{toir_url}/tickets",
                json={**valid_ticket, "session_id": "S-9999"},
            )
            assert nf_toir.status_code == 404

            bad_toir = http.post(
                f"{toir_url}/tickets",
                json={**valid_ticket, "anomaly_type": "F99"},
            )
            assert bad_toir.status_code == 422

            legacy_toir = http.post(
                f"{toir_url}/tickets",
                json={"vehicle_id": anom.vehicle_id, "session_id": anom.session_id, "fault_id": "F08"},
            )
            assert legacy_toir.status_code == 418
            assert "fault_id" in legacy_toir.json().get("legacy_fields", [])


def _run_195_pairs_audit(
    *,
    tmp_path: Path,
    bundle: OfficialMockBundle,
    index_dir: Path,
) -> tuple[list[dict[str, Any]], int]:
    """Execute all 195 official pairs over real local HTTP and return (all_safe_mismatches, toir_post_count)."""
    ml_mod, toir_mod = load_official_mock_apps(bundle)
    ml_spy = PhysicalMockMLWrapper(ml_mod.app)
    toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)

    with (
        run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
        run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
    ):
        cfg = _make_settings(
            tmp_dir=tmp_path,
            bundle=bundle,
            ml_url=ml_url,
            toir_url=toir_url,
            index_dir=index_dir,
        )
        app = create_app(settings=cfg)
        with (
            run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
            httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
        ):
            mismatches: list[dict[str, Any]] = []
            for exp in bundle.expectations:
                chat_id, headers = _start_chat(client)
                sel = client.post(
                    f"/api/v1/chats/{chat_id}/select",
                    json={"vehicle_id": exp.vehicle_id, "session_id": exp.session_id},
                    headers=headers,
                )
                assert sel.status_code == 200, f"select failed for {exp.vehicle_id}/{exp.session_id}: {sel.text}"
                diag = client.post(f"/api/v1/chats/{chat_id}/diagnose", headers=headers)
                assert diag.status_code == 200, (
                    f"diagnose failed for {exp.vehicle_id}/{exp.session_id}: {diag.text}"
                )
                diag_json = diag.json()
                if diag_json.get("state") != exp.expected_state:
                    mismatches.append(build_safe_mismatch_record(exp, diag_json))
            return mismatches, toir_spy.post_tickets_count


def test_p0_02a_195_pairs_fixture_mode_controls_and_mismatch_audit(tmp_path: Path) -> None:
    """Fixture-mode 195-pair run: verifies controls & separates warning defects from fixture index gaps.

    Explicitly does NOT claim full official 195-pair PASS on incomplete fixtures/index.
    """
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        counts = Counter(e.category for e in bundle.expectations)
        assert len(bundle.expectations) == 195
        assert counts["normal"] == 111
        assert counts["bad_or_check_failed"] == 15
        assert counts["physically_impossible"] == 7
        assert counts["supported_anomaly_direct"] + counts["supported_anomaly_ack"] == 62

        idx_info = inspect_index_dir(DEFAULT_FIXTURE_INDEX_DIR, verify_integrity=True)
        assert idx_info.integrity_verified is True, f"Fixture index integrity failed: {idx_info.integrity_error}"
        assert idx_info.is_official_complete is False

        mismatches, toir_posts = _run_195_pairs_audit(
            tmp_path=tmp_path,
            bundle=bundle,
            index_dir=DEFAULT_FIXTURE_INDEX_DIR,
        )
        assert toir_posts == 0

        control_mismatches = [m for m in mismatches if m["observed_divergence"] == "control_state_mismatch"]
        other_mismatches = [m for m in mismatches if m["observed_divergence"] == "other_state_mismatch"]
        assert not control_mismatches, f"Control policy mismatches: {control_mismatches}"
        assert not other_mismatches, f"Unexpected state mismatches: {other_mismatches}"


def test_p0_02b_195_pairs_official_corpus_full_acceptance(tmp_path: Path) -> None:
    """Official-mode 195-pair run: requires DM_OFFICIAL_INDEX_DIR with IndexStore integrity, 6 SHA-256 & 1743 pages."""
    archive = _require_official_archive()
    try:
        official_index_dir, _ = resolve_index_dir(mode="official")
    except FileNotFoundError as exc:
        pytest.skip(f"BLOCKED (official corpus index not mounted): {exc}")

    idx_info = inspect_index_dir(official_index_dir, verify_integrity=True)
    assert idx_info.integrity_verified is True, (
        f"IndexStore.load(verify_integrity=True) failed: {idx_info.integrity_error}"
    )
    assert idx_info.documents_count == 6, f"Expected 6 official manuals, got {idx_info.documents_count}"
    assert idx_info.matched_sha_count == 6 and not idx_info.sha_mismatches, (
        f"Official manual SHA-256 mismatch: {idx_info.sha_mismatches}"
    )
    assert idx_info.manifest_total_pages == OFFICIAL_CORPUS_TOTAL_PAGES, (
        f"Expected {OFFICIAL_CORPUS_TOTAL_PAGES} total pages, got {idx_info.manifest_total_pages}"
    )
    assert idx_info.documents_pages_sum == OFFICIAL_CORPUS_TOTAL_PAGES, (
        f"Expected document page sum {OFFICIAL_CORPUS_TOTAL_PAGES}, got {idx_info.documents_pages_sum}"
    )
    assert idx_info.is_official_complete is True, f"Index is not official-complete: {idx_info.to_dict()}"

    with load_official_mock_bundle(archive) as bundle:
        mismatches, toir_posts = _run_195_pairs_audit(
            tmp_path=tmp_path,
            bundle=bundle,
            index_dir=official_index_dir,
        )
        assert toir_posts == 0
        assert not mismatches, (
            f"{len(mismatches)}/195 official-corpus pairs diverged (all records, no manual quotes): "
            f"{mismatches}"
        )


# =============================================================================
# 2. Independent Policy Matrix over real local HTTP + physical POST counter
# =============================================================================


@pytest.mark.parametrize(
    ("case_id", "signal_quality", "confidence", "expected_requires_ack"),
    [
        ("warning+0.56", "warning", 0.56, True),
        ("warning+0.85", "warning", 0.85, True),
        ("good+0.52", "good", 0.52, True),
        ("good+0.55", "good", 0.55, True),
        ("control_good+0.85", "good", 0.85, False),
    ],
)
def test_p0_03_policy_matrix_warning_and_confidence_over_real_http(
    tmp_path: Path,
    case_id: str,
    signal_quality: str,
    confidence: float,
    expected_requires_ack: bool,
) -> None:
    """Verify policy matrix examples: warning/low confidence require explanation + ACK, never forbid valid ticket."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        # Use a real G1 vehicle/session pair from official dataset (ЯМЗ-236М2)
        g1_pair = next(e for e in bundle.expectations if e.engine_group == "G1")
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)

        ml_spy.set_override(
            g1_pair.vehicle_id,
            g1_pair.session_id,
            {
                "vehicle_id": g1_pair.vehicle_id,
                "session_id": g1_pair.session_id,
                "status": "anomaly",
                "anomaly_type": "F02",
                "anomaly_title": "Низкое давление масла",
                "anomaly_score": 0.76,
                "confidence": confidence,
                "signal_quality": signal_quality,
                "description": "Признак снижения давления масла в системе смазки двигателя.",
                "model_version": "mock-v1",
            },
        )

        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            cfg = _make_settings(tmp_dir=tmp_path, bundle=bundle, ml_url=ml_url, toir_url=toir_url)
            app = create_app(settings=cfg)
            with (
                run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
                httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
            ):
                chat_id, headers = _start_chat(client)
                assert client.post(
                    f"/api/v1/chats/{chat_id}/select",
                    json={"vehicle_id": g1_pair.vehicle_id, "session_id": g1_pair.session_id},
                    headers=headers,
                ).status_code == 200

                diag = client.post(f"/api/v1/chats/{chat_id}/diagnose", headers=headers)
                assert diag.status_code == 200, diag.text
                diag_data = diag.json()
                assert diag_data["state"] == "DIAGNOSED_ANOMALY", (
                    f"[{case_id}] Expected DIAGNOSED_ANOMALY, got {diag_data['state']} "
                    f"(warnings={diag_data.get('warnings')}, content={diag_data.get('content')!r})"
                )
                assert toir_spy.post_tickets_count == 0

                draft_resp = client.post(f"/api/v1/chats/{chat_id}/ticket-drafts", headers=headers)
                assert draft_resp.status_code == 200, f"[{case_id}] draft failed: {draft_resp.text}"
                draft_data = draft_resp.json()
                assert draft_data["can_submit"] is True
                draft = draft_data["draft"]
                assert draft["requires_ack"] is expected_requires_ack
                assert toir_spy.post_tickets_count == 0

                if expected_requires_ack:
                    unacked = client.post(
                        f"/api/v1/chats/{chat_id}/ticket-drafts/{draft['draft_id']}/confirm",
                        json={
                            "draft_version": draft["draft_version"],
                            "version_hash": draft["version_hash"],
                            "inspection_acknowledged": False,
                        },
                        headers=headers,
                    )
                    assert unacked.status_code == 409
                    assert unacked.json()["code"] == "WARNING_ACK_REQUIRED"
                    assert toir_spy.post_tickets_count == 0

                confirmed = client.post(
                    f"/api/v1/chats/{chat_id}/ticket-drafts/{draft['draft_id']}/confirm",
                    json={
                        "draft_version": draft["draft_version"],
                        "version_hash": draft["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=headers,
                )
                assert confirmed.status_code == 201, confirmed.text
                conf_data = confirmed.json()
                assert conf_data["status"] == "SUBMITTED"
                assert conf_data["ticket_id"] == "TKT-0001"
                assert toir_spy.post_tickets_count == 1

                # Verify exact 8-field TOiR wire contract on physical POST
                wire_payload = toir_spy.post_exchanges()[0].request_json
                assert set(wire_payload.keys()) == EXACT_TOIR_WIRE_KEYS
                assert all(set(ref.keys()) == EXACT_TOIR_REFERENCE_KEYS for ref in wire_payload["references"])

                # Duplicate confirm must return 409 and MUST NOT increment physical POST count
                dup = client.post(
                    f"/api/v1/chats/{chat_id}/ticket-drafts/{draft['draft_id']}/confirm",
                    json={
                        "draft_version": draft["draft_version"],
                        "version_hash": draft["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=headers,
                )
                assert dup.status_code == 409
                assert dup.json()["code"] == "DUPLICATE_SUBMISSION"
                assert toir_spy.post_tickets_count == 1


def test_p0_04_policy_controls_normal_bad_incompatible_and_missing_evidence(tmp_path: Path) -> None:
    """Verify control policy cases: normal/good, bad/check_failed, incompatible engine/fault, missing evidence."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        normal_pair = next(e for e in bundle.expectations if e.category == "normal")
        bad_pair = next(e for e in bundle.expectations if e.category == "bad_or_check_failed")
        incompat_pair = next(e for e in bundle.expectations if e.category == "physically_impossible")
        g3_pair = next(e for e in bundle.expectations if e.engine_group == "G3")

        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)

        # Override a G3 vehicle with F10 (NOT_COVERED_IN_ENGINE_MANUAL -> missing applicable evidence)
        ml_spy.set_override(
            g3_pair.vehicle_id,
            g3_pair.session_id,
            {
                "vehicle_id": g3_pair.vehicle_id,
                "session_id": g3_pair.session_id,
                "status": "anomaly",
                "anomaly_type": "F10",
                "anomaly_title": "Компрессор пневмотормозов / ГУР",
                "anomaly_score": 0.78,
                "confidence": 0.82,
                "signal_quality": "good",
                "description": "Посторонний шум компрессора пневмотормозов.",
                "model_version": "mock-v1",
            },
        )

        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            cfg = _make_settings(tmp_dir=tmp_path, bundle=bundle, ml_url=ml_url, toir_url=toir_url)
            app = create_app(settings=cfg)
            with (
                run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
                httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
            ):
                # 1. normal / good -> NORMAL, draft forbidden (409)
                c1, h1 = _start_chat(client)
                assert client.post(
                    f"/api/v1/chats/{c1}/select",
                    json={"vehicle_id": normal_pair.vehicle_id, "session_id": normal_pair.session_id},
                    headers=h1,
                ).status_code == 200
                d1 = client.post(f"/api/v1/chats/{c1}/diagnose", headers=h1)
                assert d1.status_code == 200 and d1.json()["state"] == "NORMAL"
                assert client.post(f"/api/v1/chats/{c1}/ticket-drafts", headers=h1).status_code == 409

                # 2. bad / check_failed -> RECORDING_FAILURE (re-record only), draft forbidden (409)
                c2, h2 = _start_chat(client)
                assert client.post(
                    f"/api/v1/chats/{c2}/select",
                    json={"vehicle_id": bad_pair.vehicle_id, "session_id": bad_pair.session_id},
                    headers=h2,
                ).status_code == 200
                d2 = client.post(f"/api/v1/chats/{c2}/diagnose", headers=h2)
                assert d2.status_code == 200 and d2.json()["state"] == "RECORDING_FAILURE"
                assert client.post(f"/api/v1/chats/{c2}/ticket-drafts", headers=h2).status_code == 409

                # 3. Incompatible engine/fault -> INSUFFICIENT_EVIDENCE, draft forbidden (409)
                c3, h3 = _start_chat(client)
                assert client.post(
                    f"/api/v1/chats/{c3}/select",
                    json={"vehicle_id": incompat_pair.vehicle_id, "session_id": incompat_pair.session_id},
                    headers=h3,
                ).status_code == 200
                d3 = client.post(f"/api/v1/chats/{c3}/diagnose", headers=h3)
                assert d3.status_code == 200 and d3.json()["state"] == "INSUFFICIENT_EVIDENCE"
                assert client.post(f"/api/v1/chats/{c3}/ticket-drafts", headers=h3).status_code == 409

                # 4. Missing applicable evidence (G3 + F10) -> INSUFFICIENT_EVIDENCE, draft forbidden (409)
                c4, h4 = _start_chat(client)
                assert client.post(
                    f"/api/v1/chats/{c4}/select",
                    json={"vehicle_id": g3_pair.vehicle_id, "session_id": g3_pair.session_id},
                    headers=h4,
                ).status_code == 200
                d4 = client.post(f"/api/v1/chats/{c4}/diagnose", headers=h4)
                assert d4.status_code == 200 and d4.json()["state"] == "INSUFFICIENT_EVIDENCE"
                assert client.post(f"/api/v1/chats/{c4}/ticket-drafts", headers=h4).status_code == 409

                assert toir_spy.post_tickets_count == 0


# =============================================================================
# 3. Negative HTTP Scenarios & Canonical Document ID
# =============================================================================


def test_p0_05_negative_http_invalid_context_stale_draft_unknown_outcome_restart_and_foreign_page(
    tmp_path: Path,
) -> None:
    """Verify negative HTTP scenarios over real local HTTP with official Mock ML/TOiR."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        g1_pair = next(e for e in bundle.expectations if e.engine_group == "G1")
        g2_pair = next(e for e in bundle.expectations if e.engine_group == "G2")
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)

        ml_spy.set_override(
            g1_pair.vehicle_id,
            g1_pair.session_id,
            {
                "vehicle_id": g1_pair.vehicle_id,
                "session_id": g1_pair.session_id,
                "status": "anomaly",
                "anomaly_type": "F02",
                "anomaly_title": "Низкое давление масла",
                "anomaly_score": 0.78,
                "confidence": 0.85,
                "signal_quality": "good",
                "description": "Признак снижения давления масла в системе смазки двигателя.",
                "model_version": "mock-v1",
            },
        )

        db_path = tmp_path / "restart_state.db"
        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            cfg1 = _make_settings(tmp_dir=tmp_path, bundle=bundle, ml_url=ml_url, toir_url=toir_url, db_path=db_path)
            app1 = create_app(settings=cfg1)
            with (
                run_local_uvicorn(app1, health_path="/api/v1/health") as app_url,
                httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
            ):
                # 3a. Invalid context: unknown vehicle / mismatched session -> 404
                chat_bad, hdr_bad = _start_chat(client)
                assert client.post(
                    f"/api/v1/chats/{chat_bad}/select",
                    json={"vehicle_id": "UNKNOWN-VEH", "session_id": g1_pair.session_id},
                    headers=hdr_bad,
                ).status_code == 404
                assert client.post(
                    f"/api/v1/chats/{chat_bad}/select",
                    json={"vehicle_id": g1_pair.vehicle_id, "session_id": g2_pair.session_id},
                    headers=hdr_bad,
                ).status_code == 404

                # 3b. Prepare valid draft on chat A
                chat_a, hdr_a = _start_chat(client)
                assert client.post(
                    f"/api/v1/chats/{chat_a}/select",
                    json={"vehicle_id": g1_pair.vehicle_id, "session_id": g1_pair.session_id},
                    headers=hdr_a,
                ).status_code == 200
                diag_a = client.post(f"/api/v1/chats/{chat_a}/diagnose", headers=hdr_a)
                assert diag_a.status_code == 200 and diag_a.json()["state"] == "DIAGNOSED_ANOMALY"
                draft_a_resp = client.post(f"/api/v1/chats/{chat_a}/ticket-drafts", headers=hdr_a)
                assert draft_a_resp.status_code == 200
                draft_v1 = draft_a_resp.json()["draft"]

                # 3c. Foreign / uncited / invalid manual page access -> 403
                cited_ref = draft_v1["references"][0]
                assert client.get(
                    f"/api/v1/manuals/{cited_ref['document_id']}/pages/{cited_ref['pdf_page']}",
                    headers=hdr_a,
                ).status_code == 200

                # Chat B cannot read page cited only in Chat A
                chat_b, hdr_b = _start_chat(client)
                assert client.get(
                    f"/api/v1/manuals/{cited_ref['document_id']}/pages/{cited_ref['pdf_page']}",
                    headers=hdr_b,
                ).status_code == 403

                # Uncited page / foreign manual / unknown ID / ambiguous prefix -> 403
                for bad_doc, bad_page in (
                    (cited_ref["document_id"], 9999),
                    ("G2-YAMZ536-OP", 1),
                    ("UNKNOWN-DOC-99", 1),
                    ("G1-YAMZ236M2", 1),
                    ("..G1-YAMZ236M2-OP", 1),
                ):
                    r_forb = client.get(f"/api/v1/manuals/{bad_doc}/pages/{bad_page}", headers=hdr_a)
                    assert r_forb.status_code in (403, 404), (
                        f"Expected 403/404 for {bad_doc}/{bad_page}, got {r_forb.status_code}"
                    )

                # 3d. Stale draft version after PATCH -> 409 DRAFT_VERSION_CONFLICT (0 POSTs)
                patched = client.patch(
                    f"/api/v1/chats/{chat_a}/ticket-drafts/{draft_v1['draft_id']}",
                    json={
                        "draft_version": draft_v1["draft_version"],
                        "version_hash": draft_v1["version_hash"],
                        "conclusion": f"{draft_v1['conclusion']} (уточнено механиком)",
                    },
                    headers=hdr_a,
                )
                assert patched.status_code == 200, patched.text
                draft_v2 = patched.json()["draft"]
                assert draft_v2["draft_version"] == draft_v1["draft_version"] + 1

                stale_confirm = client.post(
                    f"/api/v1/chats/{chat_a}/ticket-drafts/{draft_v1['draft_id']}/confirm",
                    json={
                        "draft_version": draft_v1["draft_version"],
                        "version_hash": draft_v1["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=hdr_a,
                )
                assert stale_confirm.status_code == 409
                assert stale_confirm.json()["code"] == "DRAFT_VERSION_CONFLICT"
                assert toir_spy.post_tickets_count == 0

                # 3e. Unknown submission outcome (malformed 201 from TOiR) -> SUBMIT_UNKNOWN & retry blocked
                toir_spy.fault_mode = "malformed_201"
                unk = client.post(
                    f"/api/v1/chats/{chat_a}/ticket-drafts/{draft_v2['draft_id']}/confirm",
                    json={
                        "draft_version": draft_v2["draft_version"],
                        "version_hash": draft_v2["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=hdr_a,
                )
                assert unk.status_code in (502, 504), unk.text
                assert toir_spy.post_tickets_count == 1
                snap_unk = client.get(f"/api/v1/chats/{chat_a}", headers=hdr_a).json()
                assert snap_unk["state"] == "SUBMIT_UNKNOWN"

                # Retry after SUBMIT_UNKNOWN must be blocked with 409 and 0 additional POSTs
                toir_spy.fault_mode = None
                retry_unk = client.post(
                    f"/api/v1/chats/{chat_a}/ticket-drafts/{draft_v2['draft_id']}/confirm",
                    json={
                        "draft_version": draft_v2["draft_version"],
                        "version_hash": draft_v2["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=hdr_a,
                )
                assert retry_unk.status_code == 409
                assert retry_unk.json()["code"] == "SUBMISSION_OUTCOME_UNKNOWN"
                assert toir_spy.post_tickets_count == 1

            # 3f. Server restart against the same SQLite DB: state, diagnosis, draft, and SUBMIT_UNKNOWN survive
            cfg2 = _make_settings(tmp_dir=tmp_path, bundle=bundle, ml_url=ml_url, toir_url=toir_url, db_path=db_path)
            app2 = create_app(settings=cfg2)
            with (
                run_local_uvicorn(app2, health_path="/api/v1/health") as app_url2,
                httpx.Client(base_url=app_url2, timeout=20.0, trust_env=False) as client2,
            ):
                after_restart = client2.get(f"/api/v1/chats/{chat_a}", headers=hdr_a)
                assert after_restart.status_code == 200, after_restart.text
                restored = after_restart.json()
                assert restored["state"] == "SUBMIT_UNKNOWN"
                assert restored["diagnosis"] is not None
                assert restored["diagnosis"]["anomaly_type"] == "F02"
                assert restored["active_draft"] is not None
                assert restored["active_draft"]["draft_version"] == draft_v2["draft_version"]


def test_p0_06_canonical_document_id_consistency_across_all_surfaces(tmp_path: Path) -> None:
    """Verify one canonical document_id across diagnose, chat messages, ticket draft, and page viewer."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        g1_pair = next(e for e in bundle.expectations if e.engine_group == "G1")
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)

        ml_spy.set_override(
            g1_pair.vehicle_id,
            g1_pair.session_id,
            {
                "vehicle_id": g1_pair.vehicle_id,
                "session_id": g1_pair.session_id,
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

        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            cfg = _make_settings(tmp_dir=tmp_path, bundle=bundle, ml_url=ml_url, toir_url=toir_url)
            app = create_app(settings=cfg)
            with (
                run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
                httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
            ):
                chat_id, headers = _start_chat(client)
                assert client.post(
                    f"/api/v1/chats/{chat_id}/select",
                    json={"vehicle_id": g1_pair.vehicle_id, "session_id": g1_pair.session_id},
                    headers=headers,
                ).status_code == 200

                diag = client.post(f"/api/v1/chats/{chat_id}/diagnose", headers=headers).json()
                diag_doc_ids = {ev["document_id"] for ev in diag.get("evidence", [])}
                assert diag_doc_ids and diag_doc_ids.issubset(CANONICAL_DOCUMENT_IDS_BY_GROUP["G1"])

                msg = client.post(
                    f"/api/v1/chats/{chat_id}/messages",
                    json={"content": "Какие проверки по давлению масла указаны в руководстве?"},
                    headers=headers,
                ).json()
                msg_doc_ids = {ev["document_id"] for ev in msg.get("evidence", [])}
                assert msg_doc_ids.issubset(CANONICAL_DOCUMENT_IDS_BY_GROUP["G1"])

                draft = client.post(f"/api/v1/chats/{chat_id}/ticket-drafts", headers=headers).json()["draft"]
                draft_doc_ids = {ref["document_id"] for ref in draft["references"]}
                assert draft_doc_ids and draft_doc_ids.issubset(CANONICAL_DOCUMENT_IDS_BY_GROUP["G1"])

                for ref in draft["references"]:
                    page_resp = client.get(
                        f"/api/v1/manuals/{ref['document_id']}/pages/{ref['pdf_page']}",
                        headers=headers,
                    )
                    assert page_resp.status_code == 200, page_resp.text
                    assert page_resp.json()["document_id"] == ref["document_id"]


# =============================================================================
# 4. Diagnosis Persistence, Draft Timeout/Cancel & Dialogue Resume
# =============================================================================


def test_p0_07_diagnosis_persistence_draft_timeout_cancel_and_resume(tmp_path: Path) -> None:
    """Separately verify diagnosis persistence, draft timeout/cancel behavior, and dialogue/draft resume."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        g1_pair = next(e for e in bundle.expectations if e.engine_group == "G1")
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)

        ml_spy.set_override(
            g1_pair.vehicle_id,
            g1_pair.session_id,
            {
                "vehicle_id": g1_pair.vehicle_id,
                "session_id": g1_pair.session_id,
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

        # Controllable verifier wrapper + deterministic stub LLM with call counting
        from contracts.models import LLMResponse
        from rag.verifier import GroundingVerifier

        class _DeterministicOfflineLLM:
            def __init__(self) -> None:
                self.call_count = 0

            def complete_with_tools(
                self,
                messages: list[dict[str, Any]],
                tools: list[dict[str, Any]],
                timeout_s: float,
                *,
                correlation_id: str,
            ) -> LLMResponse:
                self.call_count += 1
                return LLMResponse(
                    content=(
                        "По руководству ЯМЗ-236М2 необходимо проверить давление масла "
                        "на прогретом двигателе."
                    ),
                    tool_calls=[],
                    provider="stub",
                    model="offline-acceptance-stub",
                    prompt_tokens=10,
                    completion_tokens=10,
                    usage_source="provider_observed",
                    latency_ms=10.0,
                    finish_reason="stop",
                    correlation_id=correlation_id,
                )

            def provider_metadata(self) -> dict[str, Any]:
                return {"provider": "stub", "model": "offline-acceptance-stub"}

        class _ControllableVerifier:
            def __init__(self, inner: Any) -> None:
                self._inner = inner
                self.sleep_on_next_draft_s = 0.0
                self.block_next_draft = False
                self.started_event = threading.Event()
                self.release_event = threading.Event()

            def verify_ticket_draft(self, *args: Any, **kwargs: Any) -> Any:
                if self.block_next_draft:
                    self.block_next_draft = False
                    self.started_event.set()
                    self.release_event.wait(timeout=5.0)
                delay = self.sleep_on_next_draft_s
                if delay > 0:
                    self.sleep_on_next_draft_s = 0.0
                    self.started_event.set()
                    time.sleep(delay)
                return self._inner.verify_ticket_draft(*args, **kwargs)

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

        ctrl_llm = _DeterministicOfflineLLM()
        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            cfg = _make_settings(
                tmp_dir=tmp_path,
                bundle=bundle,
                ml_url=ml_url,
                toir_url=toir_url,
                draft_timeout_s=0.3,
            )
            ctrl_verifier = _ControllableVerifier(GroundingVerifier())
            app = create_app(settings=cfg, verifier=ctrl_verifier, llm_provider=ctrl_llm)
            with (
                run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
                httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
            ):
                # Part A: Draft timeout -> 504 DRAFT_TIMEOUT, diagnosis persists, positive resume succeeds
                c_to, h_to = _start_chat(client)
                assert client.post(
                    f"/api/v1/chats/{c_to}/select",
                    json={"vehicle_id": g1_pair.vehicle_id, "session_id": g1_pair.session_id},
                    headers=h_to,
                ).status_code == 200
                diag_to = client.post(f"/api/v1/chats/{c_to}/diagnose", headers=h_to)
                assert diag_to.status_code == 200 and diag_to.json()["state"] == "DIAGNOSED_ANOMALY"

                snap_before = client.get(f"/api/v1/chats/{c_to}", headers=h_to).json()
                assert snap_before["diagnosis"] is not None
                assert snap_before["diagnosis"]["anomaly_type"] == "F02"

                ctrl_verifier.sleep_on_next_draft_s = 1.0
                draft_to = client.post(f"/api/v1/chats/{c_to}/ticket-drafts", headers=h_to)
                assert draft_to.status_code == 504, (
                    f"Expected 504 DRAFT_TIMEOUT, got {draft_to.status_code} {draft_to.text}"
                )
                assert draft_to.json()["code"] == "DRAFT_TIMEOUT"

                snap_after_to = client.get(f"/api/v1/chats/{c_to}", headers=h_to).json()
                assert snap_after_to["diagnosis"] is not None
                assert snap_after_to["state"] == "DIAGNOSED_ANOMALY"

                # Dialogue resume and draft retry after DRAFT_TIMEOUT must succeed
                msg_after_to = client.post(
                    f"/api/v1/chats/{c_to}/messages",
                    json={"content": "Какие работы по давлению масла нужны?"},
                    headers=h_to,
                )
                assert msg_after_to.status_code == 200, msg_after_to.text
                retry_after_to = client.post(f"/api/v1/chats/{c_to}/ticket-drafts", headers=h_to)
                assert retry_after_to.status_code == 200 and retry_after_to.json()["can_submit"] is True

                # Part B: Real in-flight cancel during draft (per frozen STATE_MODEL.md):
                #   1) CANCELLED preserves diagnosis;
                #   2) direct /messages & /ticket-drafts return 409 with 0 new LLM/TOiR calls;
                #   3) retry_diagnose (POST /diagnose) transitions CANCELLED -> FETCHING_DIAGNOSIS -> DIAGNOSED_ANOMALY;
                #   4) continuation (/messages + /ticket-drafts) succeeds afterwards.
                c_can, h_can = _start_chat(client)
                assert client.post(
                    f"/api/v1/chats/{c_can}/select",
                    json={"vehicle_id": g1_pair.vehicle_id, "session_id": g1_pair.session_id},
                    headers=h_can,
                ).status_code == 200
                assert client.post(f"/api/v1/chats/{c_can}/diagnose", headers=h_can).status_code == 200

                ctrl_verifier.started_event.clear()
                ctrl_verifier.release_event.clear()
                ctrl_verifier.block_next_draft = True

                inflight_result: dict[str, Any] = {}

                def _run_inflight_draft() -> None:
                    with httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as bg_client:
                        resp = bg_client.post(f"/api/v1/chats/{c_can}/ticket-drafts", headers=h_can)
                        inflight_result["status_code"] = resp.status_code
                        inflight_result["body"] = resp.json()

                bg_thread = threading.Thread(target=_run_inflight_draft, daemon=True)
                bg_thread.start()
                assert ctrl_verifier.started_event.wait(timeout=5.0), "In-flight draft never reached verifier"

                cancel_resp = client.post(f"/api/v1/chats/{c_can}/cancel", headers=h_can)
                ctrl_verifier.release_event.set()
                bg_thread.join(timeout=10.0)

                assert cancel_resp.status_code == 200, cancel_resp.text
                snap_after_cancel = client.get(f"/api/v1/chats/{c_can}", headers=h_can).json()
                assert snap_after_cancel["state"] == "CANCELLED"
                assert snap_after_cancel["diagnosis"] is not None
                assert snap_after_cancel["diagnosis"]["anomaly_type"] == "F02"

                llm_before_blocked = ctrl_llm.call_count
                toir_before_blocked = toir_spy.post_tickets_count

                # Direct /messages in CANCELLED MUST be rejected with 409 and 0 new LLM/TOiR calls
                blocked_msg = client.post(
                    f"/api/v1/chats/{c_can}/messages",
                    json={"content": "Продолжим диагностику по давлению масла."},
                    headers=h_can,
                )
                assert blocked_msg.status_code == 409, (
                    f"Expected 409 on direct /messages in CANCELLED, got {blocked_msg.status_code} {blocked_msg.text}"
                )
                assert ctrl_llm.call_count == llm_before_blocked, (
                    f"Direct /messages in CANCELLED must not invoke LLM "
                    f"(before={llm_before_blocked}, after={ctrl_llm.call_count})"
                )
                assert toir_spy.post_tickets_count == toir_before_blocked

                # Direct /ticket-drafts in CANCELLED MUST be rejected with 409 and 0 new LLM/TOiR calls
                blocked_draft = client.post(f"/api/v1/chats/{c_can}/ticket-drafts", headers=h_can)
                assert blocked_draft.status_code == 409, (
                    f"Expected 409 on direct /ticket-drafts in CANCELLED, got {blocked_draft.status_code}"
                )
                assert ctrl_llm.call_count == llm_before_blocked
                assert toir_spy.post_tickets_count == toir_before_blocked

                # Authorized recovery from CANCELLED: retry_diagnose -> FETCHING_DIAGNOSIS -> DIAGNOSED_ANOMALY
                rediag = client.post(f"/api/v1/chats/{c_can}/diagnose", headers=h_can)
                assert rediag.status_code == 200, rediag.text
                assert rediag.json()["state"] == "DIAGNOSED_ANOMALY"

                # Continuation after retry_diagnose must succeed
                resumed_msg = client.post(
                    f"/api/v1/chats/{c_can}/messages",
                    json={"content": "Какие работы по давлению масла указаны в руководстве?"},
                    headers=h_can,
                )
                assert resumed_msg.status_code == 200, resumed_msg.text
                resumed_draft = client.post(f"/api/v1/chats/{c_can}/ticket-drafts", headers=h_can)
                assert resumed_draft.status_code == 200 and resumed_draft.json()["can_submit"] is True


# =============================================================================
# 5. B1-B3 Acceptance Criteria (History, Null-Preserving Scores, Fleet Summary)
# =============================================================================


def test_p0_08_b1_b2_b3_criteria_history_null_preservation_and_fleet_summary(tmp_path: Path) -> None:
    """Verify B1 (history), B2 (scores without null->0 substitution), and B3 (transparent fleet summary)."""
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        catalog = FleetCatalog(bundle.vehicles_path, bundle.fault_types_path)
        store = SQLiteStateStore(tmp_path / "b1_b3.db")
        reader = CatalogStoreHistoryReader(catalog=catalog, state_store=store)

        # B1 & B2: Check vehicle with check_failed/normal sessions so null scores are verified
        bad_pair = next(e for e in bundle.expectations if e.category == "bad_or_check_failed")
        hist = reader.get_vehicle_history(bad_pair.vehicle_id, limit=20)
        assert hist["found"] is True
        assert hist["vehicle_id"] == bad_pair.vehicle_id
        assert hist["total_sessions"] == len(catalog.list_sessions(bad_pair.vehicle_id))

        failed_point = next(
            p for p in hist["anomaly_score_series"] if p["session_id"] == bad_pair.session_id
        )
        # B2 invariant: null scores MUST stay None, NEVER substituted with 0.0
        assert failed_point["status"] == "check_failed"
        assert failed_point["anomaly_score"] is None
        assert failed_point["confidence"] is None

        # B3: Transparent fleet summary across all 50 official vehicles
        summary = reader.get_fleet_summary()
        assert summary["total_vehicles"] == 50
        assert sum(summary["engine_groups"].values()) == 50
        assert sum(summary["latest_status_counts"].values()) == 50
        assert set(summary["latest_status_counts"].keys()) == {"normal", "anomaly", "check_failed", "no_data"}
        store.close_all()


def test_p0_09_fixture_controls_independent_of_official_index(tmp_path: Path) -> None:
    """Dedicated fixture-only control run (explicitly pinned to fixtures/index; never substitutes for official).

    Verifies contract controls (normal/good, bad/check_failed, incompatible engine/fault,
    missing evidence, and good+0.85 C1 wire contract 0->1->1) deterministically against fixtures/index
    even when DM_OFFICIAL_INDEX_DIR points at an official OCR index under investigation.
    """
    archive = _require_official_archive()
    with load_official_mock_bundle(archive) as bundle:
        g1_pair = next(e for e in bundle.expectations if e.engine_group == "G1")
        normal_pair = next(
            e
            for e in bundle.expectations
            if e.category == "normal" and (e.vehicle_id, e.session_id) != (g1_pair.vehicle_id, g1_pair.session_id)
        )
        bad_pair = next(e for e in bundle.expectations if e.category == "bad_or_check_failed")
        incompat_pair = next(e for e in bundle.expectations if e.category == "physically_impossible")

        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)

        ml_spy.set_override(
            g1_pair.vehicle_id,
            g1_pair.session_id,
            {
                "vehicle_id": g1_pair.vehicle_id,
                "session_id": g1_pair.session_id,
                "status": "anomaly",
                "anomaly_type": "F02",
                "anomaly_title": "Низкое давление масла",
                "anomaly_score": 0.78,
                "confidence": 0.85,
                "signal_quality": "good",
                "description": "Признак снижения давления масла в системе смазки двигателя.",
                "model_version": "mock-v1",
            },
        )

        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            cfg = _make_settings(
                tmp_dir=tmp_path,
                bundle=bundle,
                ml_url=ml_url,
                toir_url=toir_url,
                index_dir=DEFAULT_FIXTURE_INDEX_DIR,
            )
            app = create_app(settings=cfg)
            with (
                run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
                httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
            ):
                # Controls: normal -> NORMAL, bad -> RECORDING_FAILURE, incompatible -> INSUFFICIENT_EVIDENCE
                for pair, expected in (
                    (normal_pair, "NORMAL"),
                    (bad_pair, "RECORDING_FAILURE"),
                    (incompat_pair, "INSUFFICIENT_EVIDENCE"),
                ):
                    cid, hdr = _start_chat(client)
                    assert client.post(
                        f"/api/v1/chats/{cid}/select",
                        json={"vehicle_id": pair.vehicle_id, "session_id": pair.session_id},
                        headers=hdr,
                    ).status_code == 200
                    d = client.post(f"/api/v1/chats/{cid}/diagnose", headers=hdr)
                    assert d.status_code == 200 and d.json()["state"] == expected
                    assert client.post(f"/api/v1/chats/{cid}/ticket-drafts", headers=hdr).status_code == 409

                assert toir_spy.post_tickets_count == 0

                # Fixture-backed C1 control: 0 -> 1 -> 1 physical POST /tickets + exact 8-field JSON
                c1, h1 = _start_chat(client)
                assert client.post(
                    f"/api/v1/chats/{c1}/select",
                    json={"vehicle_id": g1_pair.vehicle_id, "session_id": g1_pair.session_id},
                    headers=h1,
                ).status_code == 200
                assert client.post(f"/api/v1/chats/{c1}/diagnose", headers=h1).json()["state"] == "DIAGNOSED_ANOMALY"
                draft_resp = client.post(f"/api/v1/chats/{c1}/ticket-drafts", headers=h1)
                assert draft_resp.status_code == 200, draft_resp.text
                draft = draft_resp.json()["draft"]
                assert toir_spy.post_tickets_count == 0

                conf = client.post(
                    f"/api/v1/chats/{c1}/ticket-drafts/{draft['draft_id']}/confirm",
                    json={
                        "draft_version": draft["draft_version"],
                        "version_hash": draft["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=h1,
                )
                assert conf.status_code == 201 and conf.json()["ticket_id"] == "TKT-0001"
                assert toir_spy.post_tickets_count == 1
                wire = toir_spy.post_exchanges()[0].request_json
                assert set(wire.keys()) == EXACT_TOIR_WIRE_KEYS
                assert all(set(r.keys()) == EXACT_TOIR_REFERENCE_KEYS for r in wire["references"])

                dup = client.post(
                    f"/api/v1/chats/{c1}/ticket-drafts/{draft['draft_id']}/confirm",
                    json={
                        "draft_version": draft["draft_version"],
                        "version_hash": draft["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=h1,
                )
                assert dup.status_code == 409 and toir_spy.post_tickets_count == 1
