"""Regression tests for GET /api/v1/manuals/{document_id}/pages/{pdf_page} context & index_version isolation."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from agent.llm_provider import LLMUnavailableError
from backend.api import create_app
from backend.fleet_catalog import FleetCatalog
from config.settings import Settings
from contracts.models import MLDiagnosis

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "fixtures"
FIXTURE_INDEX_DIR = FIXTURES_DIR / "index"


class _OfflineFallbackLLM:
    def complete_with_tools(self, *args, **kwargs):
        raise LLMUnavailableError("Offline deterministic fallback")


class _StubMLClient:
    def __init__(self, mapping: dict[tuple[str, str], MLDiagnosis]) -> None:
        self._mapping = mapping

    def health_check(self) -> bool:
        return True

    def diagnose(self, vehicle_id: str, session_id: str, **kwargs) -> MLDiagnosis:
        return self._mapping[(vehicle_id, session_id)]


class _NoSubmitToirClient:
    def health_check(self) -> bool:
        return True

    def submit_ticket(self, *args, **kwargs):
        raise AssertionError("TOiR submit must not be called in manual viewer security tests")


def _build_alt_index_version_copy(src_index_dir: Path, dst_index_dir: Path, new_version: str) -> None:
    """Create a valid copy of src_index_dir with a distinct index_version to simulate snapshot rotation."""
    import json

    from rag.index_store import IndexStore, stage_and_publish_snapshot

    store = IndexStore.load(src_index_dir, verify_integrity=True)
    src_manifest = store.manifest
    src_chunks_file = src_index_dir / "snapshots" / src_manifest.snapshot_id / "chunks.jsonl"

    records = [
        {**json.loads(line), "index_version": new_version}
        for line in src_chunks_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    new_manifest = src_manifest.model_copy(
        update={
            "snapshot_id": "rotated_v2",
            "index_version": new_version,
        }
    )
    stage_and_publish_snapshot(
        dst_index_dir,
        snapshot_id="rotated_v2",
        manifest=new_manifest,
        chunk_records=records,
    )


def test_manual_page_viewer_blocks_context_switch_and_stale_index_version_across_restarts(tmp_path: Path) -> None:
    """Verify GET /api/v1/manuals/{doc}/pages/{page} enforces active context_version, engine, and index_version."""
    catalog = FleetCatalog(FIXTURES_DIR / "vehicles_fixture.json", FIXTURES_DIR / "fault_types.json")
    g1_v = next(v for v in catalog.list_vehicles() if v.engine_group == "G1")
    g1_s = catalog.list_sessions(g1_v.vehicle_id)[0]
    g2_v = next(v for v in catalog.list_vehicles() if v.engine_group == "G2")
    g2_s = catalog.list_sessions(g2_v.vehicle_id)[0]

    ml_map = {
        (g1_v.vehicle_id, g1_s.session_id): MLDiagnosis(
            vehicle_id=g1_v.vehicle_id,
            session_id=g1_s.session_id,
            status="anomaly",
            anomaly_type="F02",
            anomaly_title="Низкое давление масла",
            anomaly_score=0.91,
            confidence=0.92,
            signal_quality="good",
            description="Признаки снижения давления в системе смазки двигателя.",
            model_version="test-v1",
        ),
        (g2_v.vehicle_id, g2_s.session_id): MLDiagnosis(
            vehicle_id=g2_v.vehicle_id,
            session_id=g2_s.session_id,
            status="anomaly",
            anomaly_type="F02",
            anomaly_title="Низкое давление масла",
            anomaly_score=0.87,
            confidence=0.90,
            signal_quality="good",
            description="Признаки снижения давления в системе смазки двигателя.",
            model_version="test-v1",
        ),
    }

    idx_v1_dir = tmp_path / "idx_v1"
    shutil.copytree(FIXTURE_INDEX_DIR, idx_v1_dir)
    idx_v2_dir = tmp_path / "idx_v2"
    _build_alt_index_version_copy(FIXTURE_INDEX_DIR, idx_v2_dir, "idx-rotated00000002")

    db_path = tmp_path / "state.sqlite3"
    settings_v1 = Settings(
        dm_mode="fixture",
        dm_index_dir=str(idx_v1_dir),
        dm_sqlite_path=str(db_path),
        dm_vehicles_fixture=str(FIXTURES_DIR / "vehicles_fixture.json"),
        dm_fault_types_fixture=str(FIXTURES_DIR / "fault_types.json"),
        dm_session_secret="test-secret-key-0123456789abcdef",
        dm_rate_limit_per_min=1000,
    )

    ml_client = _StubMLClient(ml_map)
    toir_client = _NoSubmitToirClient()

    app1 = create_app(
        settings=settings_v1,
        catalog=catalog,
        ml_client=ml_client,
        toir_client=toir_client,
        llm_provider=_OfflineFallbackLLM(),
    )

    with TestClient(app1) as client:
        # Chat A: diagnose G1, verify cited G1 page -> 200
        chat_a = client.post("/api/v1/chats").json()
        chat_a_id, hdrs_a = chat_a["chat_id"], {"X-Chat-Token": chat_a["chat_token"]}
        assert client.post(
            f"/api/v1/chats/{chat_a_id}/select",
            json={"vehicle_id": g1_v.vehicle_id, "session_id": g1_s.session_id},
            headers=hdrs_a,
        ).status_code == 200
        diag_a = client.post(f"/api/v1/chats/{chat_a_id}/diagnose", headers=hdrs_a)
        assert diag_a.status_code == 200
        ev_a = diag_a.json()["evidence"]
        assert ev_a
        g1_doc, g1_page = ev_a[0]["document_id"], int(ev_a[0]["pdf_page"])

        ok_a = client.get(f"/api/v1/manuals/{g1_doc}/pages/{g1_page}", headers=hdrs_a)
        assert ok_a.status_code == 200, ok_a.text
        assert ok_a.json()["document_id"] == g1_doc
        assert ok_a.json()["pdf_page"] == g1_page

        # Switch Chat A to G2 vehicle (context_version increments) -> old G1 page MUST be 403!
        assert client.post(
            f"/api/v1/chats/{chat_a_id}/select",
            json={"vehicle_id": g2_v.vehicle_id, "session_id": g2_s.session_id},
            headers=hdrs_a,
        ).status_code == 200
        after_switch = client.get(f"/api/v1/manuals/{g1_doc}/pages/{g1_page}", headers=hdrs_a)
        assert after_switch.status_code == 403
        assert after_switch.json()["code"] == "MANUAL_PAGE_NOT_CITED"

        # Chat B: diagnose G1 and keep active (no switch) for restart & stale index_version checks
        chat_b = client.post("/api/v1/chats").json()
        chat_b_id, hdrs_b = chat_b["chat_id"], {"X-Chat-Token": chat_b["chat_token"]}
        assert client.post(
            f"/api/v1/chats/{chat_b_id}/select",
            json={"vehicle_id": g1_v.vehicle_id, "session_id": g1_s.session_id},
            headers=hdrs_b,
        ).status_code == 200
        diag_b = client.post(f"/api/v1/chats/{chat_b_id}/diagnose", headers=hdrs_b)
        assert diag_b.status_code == 200
        ev_b = diag_b.json()["evidence"]
        b_doc, b_page = ev_b[0]["document_id"], int(ev_b[0]["pdf_page"])

    # Restart with SAME index_version -> Chat B stays 200, switched Chat A stays 403
    app_same = create_app(
        settings=settings_v1,
        catalog=catalog,
        ml_client=ml_client,
        toir_client=toir_client,
        llm_provider=_OfflineFallbackLLM(),
    )
    with TestClient(app_same) as client_same:
        assert client_same.get(f"/api/v1/manuals/{b_doc}/pages/{b_page}", headers=hdrs_b).status_code == 200
        assert client_same.get(f"/api/v1/manuals/{g1_doc}/pages/{g1_page}", headers=hdrs_a).status_code == 403

    # Restart with ROTATED index_version -> Chat B's citation from old index_version MUST be rejected (409)!
    from backend.state_store import SQLiteStateStore
    from contracts.models import SessionState

    settings_v2 = settings_v1.model_copy(update={"dm_index_dir": str(idx_v2_dir)})
    state_store_rot = SQLiteStateStore(db_path)
    app_rotated = create_app(
        settings=settings_v2,
        catalog=catalog,
        ml_client=ml_client,
        toir_client=toir_client,
        state_store=state_store_rot,
        llm_provider=_OfflineFallbackLLM(),
    )
    with TestClient(app_rotated) as client_rot:
        stale_resp = client_rot.get(f"/api/v1/manuals/{b_doc}/pages/{b_page}", headers=hdrs_b)
        assert stale_resp.status_code == 409, stale_resp.text
        assert stale_resp.json()["code"] == "MANUAL_INDEX_VERSION_MISMATCH"

        # Mixed refs across index versions in the same context_version:
        # retry diagnose under v2 (same context_version) adds a fresh v2 ref alongside the stale v1 ref -> 200!
        sess_b = state_store_rot.get_chat_session(chat_b_id)
        assert sess_b is not None
        state_store_rot.transition_state(
            chat_b_id,
            SessionState.CANCELLED,
            expected_context_version=sess_b.context_version,
        )
        rediag = client_rot.post(f"/api/v1/chats/{chat_b_id}/diagnose", headers=hdrs_b)
        assert rediag.status_code == 200, rediag.text
        fresh_resp = client_rot.get(f"/api/v1/manuals/{b_doc}/pages/{b_page}", headers=hdrs_b)
        assert fresh_resp.status_code == 200, fresh_resp.text
        assert fresh_resp.json()["index_version"] == "idx-rotated00000002"


def test_manual_page_viewer_rejects_cited_pages_without_refs_and_handles_cancelled_retry(tmp_path: Path) -> None:
    """Verify fail-closed on cited_pages without TicketReference, CANCELLED -> 403, and retry -> 200."""
    from backend.state_store import SQLiteStateStore
    from contracts.models import ChatMessage, SessionState

    catalog = FleetCatalog(FIXTURES_DIR / "vehicles_fixture.json", FIXTURES_DIR / "fault_types.json")
    g1_v = next(v for v in catalog.list_vehicles() if v.engine_group == "G1")
    g1_s = catalog.list_sessions(g1_v.vehicle_id)[0]

    ml_client = _StubMLClient(
        {
            (g1_v.vehicle_id, g1_s.session_id): MLDiagnosis(
                vehicle_id=g1_v.vehicle_id,
                session_id=g1_s.session_id,
                status="anomaly",
                anomaly_type="F02",
                anomaly_title="Низкое давление масла",
                anomaly_score=0.91,
                confidence=0.92,
                signal_quality="good",
                description="Признаки снижения давления в системе смазки двигателя.",
                model_version="test-v1",
            )
        }
    )
    db_path = tmp_path / "edge.sqlite3"
    state_store = SQLiteStateStore(db_path)
    settings = Settings(
        dm_mode="fixture",
        dm_index_dir=str(FIXTURE_INDEX_DIR),
        dm_sqlite_path=str(db_path),
        dm_vehicles_fixture=str(FIXTURES_DIR / "vehicles_fixture.json"),
        dm_fault_types_fixture=str(FIXTURES_DIR / "fault_types.json"),
        dm_session_secret="test-secret-key-0123456789abcdef",
        dm_rate_limit_per_min=1000,
    )
    app = create_app(
        settings=settings,
        catalog=catalog,
        ml_client=ml_client,
        toir_client=_NoSubmitToirClient(),
        state_store=state_store,
        llm_provider=_OfflineFallbackLLM(),
    )

    with TestClient(app) as client:
        # 1. Message with cited_pages but sections=None (no TicketReference / index_version) -> 403 fail-closed
        c_raw = client.post("/api/v1/chats").json()
        cid_raw, hdrs_raw = c_raw["chat_id"], {"X-Chat-Token": c_raw["chat_token"]}
        assert client.post(
            f"/api/v1/chats/{cid_raw}/select",
            json={"vehicle_id": g1_v.vehicle_id, "session_id": g1_s.session_id},
            headers=hdrs_raw,
        ).status_code == 200
        sess_raw = state_store.get_chat_session(cid_raw)
        assert sess_raw is not None
        state_store.append_message(
            cid_raw,
            ChatMessage(
                message_id=99,
                chat_id=cid_raw,
                context_version=sess_raw.context_version,
                role="assistant",
                content="Legacy message without structured TicketReference.",
                sections=None,
                cited_pages=[("G1-YAMZ236M2-OP", 7)],
                correlation_id="corr-raw",
                created_at="2026-11-27T00:00:00Z",
            ),
        )
        assert client.get("/api/v1/manuals/G1-YAMZ236M2-OP/pages/7", headers=hdrs_raw).status_code == 403

        # 2. CANCELLED blocks viewer (403); retry /diagnose restores access (200)
        c_can = client.post("/api/v1/chats").json()
        cid_can, hdrs_can = c_can["chat_id"], {"X-Chat-Token": c_can["chat_token"]}
        assert client.post(
            f"/api/v1/chats/{cid_can}/select",
            json={"vehicle_id": g1_v.vehicle_id, "session_id": g1_s.session_id},
            headers=hdrs_can,
        ).status_code == 200
        d1 = client.post(f"/api/v1/chats/{cid_can}/diagnose", headers=hdrs_can)
        assert d1.status_code == 200
        doc_c, page_c = d1.json()["evidence"][0]["document_id"], int(d1.json()["evidence"][0]["pdf_page"])
        assert client.get(f"/api/v1/manuals/{doc_c}/pages/{page_c}", headers=hdrs_can).status_code == 200

        sess_can = state_store.get_chat_session(cid_can)
        assert sess_can is not None
        state_store.transition_state(
            cid_can,
            SessionState.CANCELLED,
            expected_context_version=sess_can.context_version,
        )
        assert client.get(f"/api/v1/manuals/{doc_c}/pages/{page_c}", headers=hdrs_can).status_code == 403

        # Retry diagnose from CANCELLED -> DIAGNOSED_ANOMALY -> 200
        d2 = client.post(f"/api/v1/chats/{cid_can}/diagnose", headers=hdrs_can)
        assert d2.status_code == 200
        assert client.get(f"/api/v1/manuals/{doc_c}/pages/{page_c}", headers=hdrs_can).status_code == 200
