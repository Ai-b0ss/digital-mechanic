"""Tests for B2 vehicle history/trend, B3 Chief Mechanic fleet dashboard, and C4 UI flow."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent.policy import (
    OPERATION_BAN_EXPLICIT_RE,
    has_unnegated_drive_permission,
)
from backend.api import CatalogStoreHistoryReader
from backend.fleet_catalog import FleetCatalog
from backend.state_store import SQLiteStateStore
from contracts.models import MLDiagnosis, SessionSummary, VehicleCard
from tests.test_http_api import (
    FIXTURE_FAULTS,
    FIXTURE_VEHICLES,
    _build_test_app,
    _StubMLClient,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"

_FORBIDDEN_PREDICTION_RE = re.compile(
    r"(?:откажет\s+через|поломк\w*\s+через|осталось\s+\d+\s*(?:дн|сут|нед|мес|км|моточас)|"
    r"ресурс\w*\s+состав\w*\s+\d+|прогнозируем\w*\s+дат\w*\s+отказ|выход\s+из\s+строя\s+через)",
    re.IGNORECASE,
)


class _CustomCatalog:
    """In-memory FleetCatalogPort for edge-case testing."""

    def __init__(
        self,
        vehicles: list[VehicleCard],
        sessions_by_vehicle: dict[str, list[SessionSummary]],
    ) -> None:
        self._vehicles = {v.vehicle_id: v for v in vehicles}
        self._sessions = sessions_by_vehicle
        self._base = FleetCatalog(FIXTURE_VEHICLES, FIXTURE_FAULTS)

    def list_vehicles(self) -> list[VehicleCard]:
        return list(self._vehicles.values())

    def get_vehicle(self, vehicle_id: str) -> VehicleCard | None:
        return self._vehicles.get(vehicle_id.strip())

    def list_sessions(self, vehicle_id: str) -> list[SessionSummary]:
        return list(self._sessions.get(vehicle_id.strip(), []))

    def get_fault_type(self, code: str) -> Any:
        return self._base.get_fault_type(code)

    def list_fault_types(self) -> list[Any]:
        return self._base.list_fault_types()


def _create_auth_headers(client: TestClient) -> tuple[str, dict[str, str]]:
    resp = client.post("/api/v1/chats")
    assert resp.status_code == 201
    data = resp.json()
    return data["chat_id"], {"X-Chat-Token": data["chat_token"]}


def _card(
    vehicle_id: str,
    *,
    model: str | None = "МАЗ-5337",
    engine_model: str = "ЯМЗ-236М2",
    engine_group: Any = "G1",
    session_count: int = 1,
) -> VehicleCard:
    return VehicleCard(
        vehicle_id=vehicle_id,
        plate=vehicle_id,
        model=model,
        engine_model=engine_model,
        engine_group=engine_group,
        session_count=session_count,
    )


def _sess(
    session_id: str,
    vehicle_id: str,
    recorded_at: str,
    *,
    status: Any = "normal",
    signal_quality: Any = "good",
    score: float | None = 0.15,
    conf: float | None = 0.82,
    fault: str | None = None,
) -> SessionSummary:
    return SessionSummary(
        session_id=session_id,
        vehicle_id=vehicle_id,
        recorded_at=recorded_at,
        status=status,
        signal_quality=signal_quality,
        anomaly_score=score,
        confidence=conf,
        anomaly_type=fault,
    )


# ---------------------------------------------------------------------------
# 1. Authentication, Negative Paths & Capabilities
# ---------------------------------------------------------------------------


def test_b2_b3_auth_errors_and_capabilities(tmp_path: Path) -> None:
    app, _, _, _, _ = _build_test_app(tmp_path)
    with TestClient(app) as client:
        health = client.get("/api/v1/health").json()
        assert health["capabilities"]["history_enabled"] is True
        assert health["capabilities"]["b3_fleet_enabled"] is True

        for path in ("/api/v1/vehicles/SYN-001/history", "/api/v1/fleet/summary"):
            unauth = client.get(path)
            assert unauth.status_code == 401
            assert unauth.json()["code"] == "UNAUTHORIZED"
            assert unauth.json()["correlation_id"] == unauth.headers["X-Correlation-ID"]
            assert "no-store" in unauth.headers.get("Cache-Control", "")

            bad_tok = client.get(path, headers={"X-Chat-Token": "invalid-secret-token"})
            assert bad_tok.status_code == 401
            assert bad_tok.json()["code"] == "UNAUTHORIZED"

        _, headers = _create_auth_headers(client)

        missing = client.get("/api/v1/vehicles/UNKNOWN-404/history", headers=headers)
        assert missing.status_code == 404
        assert missing.json()["code"] == "NOT_FOUND"

        trav = client.get("/api/v1/vehicles/..etc/history", headers=headers)
        assert trav.status_code == 404
        assert trav.json()["code"] == "NOT_FOUND"

        assert client.get("/api/v1/vehicles/SYN-001/history?limit=0", headers=headers).status_code == 422
        assert client.get("/api/v1/vehicles/SYN-001/history?limit=50", headers=headers).status_code == 422
        assert client.get("/api/v1/fleet/summary?status=broken", headers=headers).status_code == 422
        assert client.get("/api/v1/fleet/summary?engine_group=G9", headers=headers).status_code == 422


# ---------------------------------------------------------------------------
# 2. B2 Chronological Points, Null Not 0, Non-Predictive Trends & Safety
# ---------------------------------------------------------------------------


def test_b2_chronological_null_not_zero_and_trend_explanations(tmp_path: Path) -> None:
    store = SQLiteStateStore(tmp_path / "b2_edge.sqlite3")
    vehicles = [
        _card("V-RISE", session_count=4),
        _card("V-SPIKE-DROP", session_count=3),
        _card("V-FAIL-LAST", model=None, engine_model="ЯМЗ-536", engine_group="G2", session_count=3),
        _card("V-EMPTY", model=None, engine_model="ЯМЗ-536", engine_group="G2", session_count=0),
        _card("V-ONE", model="ПАЗ-3205", engine_model="ЗМЗ-5234.10", engine_group="G3", session_count=2),
        _card("V-CONF-HI", model="УАЗ", engine_model="ЗМЗ-40905.10", engine_group="G4", session_count=1),
        _card("V-CONF-LO", model="УАЗ", engine_model="ЗМЗ-40905.10", engine_group="G4", session_count=1),
        _card("V-LOW-ESC", model="МАЗ", engine_model="ЯМЗ-236М2", engine_group="G1", session_count=1),
    ]
    sessions_map: dict[str, list[SessionSummary]] = {
        "V-RISE": [
            _sess("S4", "V-RISE", "2026-11-20T10:00:00+03:00", status="anomaly", score=0.93, conf=0.77, fault="F01"),
            _sess(
                "S2",
                "V-RISE",
                "2026-10-20T10:00:00+03:00",
                status="check_failed",
                signal_quality="bad",
                score=None,
                conf=None,
            ),
            _sess("S1", "V-RISE", "2026-10-05T10:00:00+03:00", status="normal", score=0.33, conf=0.81),
            _sess("S3", "V-RISE", "2026-11-05T10:00:00+03:00", status="anomaly", score=0.66, conf=0.74, fault="F01"),
        ],
        "V-SPIKE-DROP": [
            _sess("SD1", "V-SPIKE-DROP", "2026-10-08T07:20:00+03:00", status="normal", score=0.17, conf=0.73),
            _sess(
                "SD2",
                "V-SPIKE-DROP",
                "2026-10-29T15:20:00+03:00",
                status="anomaly",
                score=0.76,
                conf=0.73,
                fault="F08",
            ),
            _sess("SD3", "V-SPIKE-DROP", "2026-11-19T14:50:00+03:00", status="normal", score=0.22, conf=0.88),
        ],
        "V-FAIL-LAST": [
            _sess("FL1", "V-FAIL-LAST", "2026-10-17T10:00:00+03:00", status="normal", score=0.05, conf=0.81),
            _sess("FL2", "V-FAIL-LAST", "2026-10-31T10:00:00+03:00", status="normal", score=0.13, conf=0.82),
            # Malformed score on bad signal must still be masked to null (not 0).
            _sess(
                "FL3",
                "V-FAIL-LAST",
                "2026-11-19T13:30:00+03:00",
                status="check_failed",
                signal_quality="bad",
                score=0.44,
                conf=0.50,
            ),
        ],
        "V-EMPTY": [],
        "V-ONE": [
            _sess(
                "O1",
                "V-ONE",
                "2026-11-01T10:00:00+03:00",
                status="check_failed",
                signal_quality="bad",
                score=None,
                conf=None,
            ),
            _sess("O2", "V-ONE", "2026-11-10T10:00:00+03:00", status="anomaly", score=0.72, conf=0.80, fault="F13"),
        ],
        "V-CONF-HI": [
            _sess(
                "CH1",
                "V-CONF-HI",
                "2026-11-15T10:00:00+03:00",
                status="anomaly",
                score=0.70,
                conf=0.95,
                fault="F03",
            ),
        ],
        "V-CONF-LO": [
            _sess(
                "CL1",
                "V-CONF-LO",
                "2026-11-15T10:00:00+03:00",
                status="anomaly",
                signal_quality="warning",
                score=0.70,
                conf=0.52,
                fault="F03",
            ),
        ],
        "V-LOW-ESC": [
            _sess(
                "LE1",
                "V-LOW-ESC",
                "2026-11-15T10:00:00+03:00",
                status="anomaly",
                score=0.92,
                conf=0.90,
                fault="F05",
            ),
        ],
    }

    catalog = _CustomCatalog(vehicles, sessions_map)
    reader = CatalogStoreHistoryReader(catalog, store)

    # 1. Unsorted input is ordered chronologically; middle check_failed is null (is_gap=True), not 0.
    h_rise = reader.get_vehicle_history("V-RISE", limit=5)
    series = h_rise["anomaly_score_series"]
    assert [p["session_id"] for p in series] == ["S1", "S2", "S3", "S4"]
    assert series[1]["anomaly_score"] is None
    assert series[1]["confidence"] is None
    assert series[1]["is_gap"] is True
    assert series[1]["requires_repeat_recording"] is True
    assert h_rise["trend"]["direction"] == "increasing"
    assert h_rise["trend"]["delta"] == pytest.approx(0.60)
    assert h_rise["trend"]["valid_points_count"] == 3
    assert h_rise["trend"]["gap_points_count"] == 1
    assert h_rise["trend"]["forecast_included"] is False
    assert "null" in h_rise["trend"]["explanation_ru"]
    assert h_rise["triage"]["triage_status"] == "quarantine"
    assert h_rise["triage"]["triage_reason_code"] == "escalated_score_high"

    # 2. Spike-then-drop [0.17, 0.76, 0.22] is decreasing, not falsely increasing.
    h_drop = reader.get_vehicle_history("V-SPIKE-DROP", limit=5)
    assert h_drop["trend"]["direction"] == "decreasing"
    assert h_drop["trend"]["latest_step_delta"] == pytest.approx(-0.54)
    assert not has_unnegated_drive_permission(h_drop["trend"]["explanation_ru"])

    # 3. Bad recording as latest check -> masked to null, attention (repeat_recording), NEVER quarantine.
    h_fail = reader.get_vehicle_history("V-FAIL-LAST", limit=5)
    assert h_fail["anomaly_score_series"][-1]["anomaly_score"] is None
    assert h_fail["anomaly_score_series"][-1]["confidence"] is None
    assert h_fail["trend"]["latest_check_failed"] is True
    assert h_fail["triage"]["triage_status"] == "attention"
    assert h_fail["triage"]["triage_reason_code"] == "repeat_recording_required"
    assert h_fail["triage"]["requires_repeat_recording"] is True
    assert h_fail["vehicle"]["model"] is None
    assert h_fail["vehicle"]["display_model"] == "Модель не указана"

    # 4. Missing data safe: empty sessions -> insufficient_data + attention(missing_data), never normal.
    h_empty = reader.get_vehicle_history("V-EMPTY", limit=5)
    assert h_empty["anomaly_score_series"] == []
    assert h_empty["trend"]["direction"] == "insufficient_data"
    assert h_empty["trend"]["delta"] is None
    assert h_empty["triage"]["triage_status"] == "attention"
    assert h_empty["triage"]["triage_reason_code"] == "missing_data"

    # 5. Single valid check + 1 gap -> insufficient_data, delta None.
    h_one = reader.get_vehicle_history("V-ONE", limit=5)
    assert h_one["trend"]["direction"] == "insufficient_data"
    assert h_one["trend"]["valid_points_count"] == 1
    assert h_one["trend"]["gap_points_count"] == 1
    assert h_one["trend"]["delta"] is None

    # 6. Confidence invariance & bounded +1 escalation on fleet summary.
    summary = reader.get_fleet_summary()
    by_id = {item["vehicle_id"]: item for item in summary["vehicles"]}
    assert by_id["V-CONF-HI"]["triage_status"] == "quarantine"
    assert by_id["V-CONF-LO"]["triage_status"] == "quarantine"
    assert by_id["V-CONF-HI"]["priority_score"] == by_id["V-CONF-LO"]["priority_score"]
    assert by_id["V-CONF-HI"]["requires_ack_warning"] is False
    assert by_id["V-CONF-LO"]["requires_ack_warning"] is True
    assert by_id["V-LOW-ESC"]["urgency"] == "medium"
    assert by_id["V-LOW-ESC"]["triage_status"] == "attention"
    assert by_id["V-FAIL-LAST"]["triage_status"] == "attention"
    assert by_id["V-FAIL-LAST"]["latest_anomaly_score"] is None
    assert by_id["V-EMPTY"]["triage_status"] == "attention"

    # 7. Exact priority sorting order.
    ordered_ids = [item["vehicle_id"] for item in summary["vehicles"]]
    assert ordered_ids.index("V-CONF-HI") < ordered_ids.index("V-RISE")
    assert ordered_ids.index("V-RISE") < ordered_ids.index("V-LOW-ESC")
    assert ordered_ids.index("V-LOW-ESC") < ordered_ids.index("V-FAIL-LAST")
    assert ordered_ids.index("V-FAIL-LAST") < ordered_ids.index("V-EMPTY")
    assert ordered_ids.index("V-EMPTY") < ordered_ids.index("V-SPIKE-DROP")

    store.close_all()


# ---------------------------------------------------------------------------
# 3. Fixture 50-Vehicle Fleet Summary, Filtering, Sorting & Ticket Linkage
# ---------------------------------------------------------------------------


def test_b3_fixture_50_vehicles_filters_and_submitted_ticket_reflection(tmp_path: Path) -> None:
    ml_diag = MLDiagnosis(
        vehicle_id="SYN-001",
        session_id="SYN-S-0004",
        status="anomaly",
        anomaly_type="F02",
        anomaly_title="Низкое давление масла",
        anomaly_score=0.66,
        confidence=0.77,
        signal_quality="good",
        description="Признак снижения давления масла в системе смазки двигателя.",
        model_version="fixture-v1",
    )
    app, _, _, _, _ = _build_test_app(
        tmp_path,
        ml_client=_StubMLClient({("SYN-001", "SYN-S-0004"): ml_diag}),
    )

    with TestClient(app) as client:
        chat_id, headers = _create_auth_headers(client)
        fleet_resp = client.get("/api/v1/fleet/summary", headers=headers)
        assert fleet_resp.status_code == 200
        fleet = fleet_resp.json()

        assert fleet["total_vehicles"] == 50
        assert fleet["filtered_total"] == 50
        counts = fleet["counts"]
        assert counts["normal"] + counts["attention"] + counts["quarantine"] == 50
        assert fleet["triage_policy"]["bad_recording_is_quarantine"] is False
        assert not has_unnegated_drive_permission(fleet["triage_policy"]["dispatch_permission_note_ru"])
        assert not has_unnegated_drive_permission(fleet["triage_policy"]["normal_rule_ru"])

        bucket_weight = {"quarantine": 3, "attention": 2, "normal": 1}
        ranks = [v["priority_rank"] for v in fleet["vehicles"]]
        assert ranks == list(range(1, 51))
        weights = [bucket_weight[v["triage_status"]] for v in fleet["vehicles"]]
        assert weights == sorted(weights, reverse=True)

        for item in fleet["vehicles"]:
            assert not has_unnegated_drive_permission(item["triage_reason_ru"]), item["vehicle_id"]
            assert not _FORBIDDEN_PREDICTION_RE.search(item["triage_reason_ru"]), item["vehicle_id"]
            if item["requires_repeat_recording"]:
                assert item["triage_status"] == "attention"
                assert item["latest_anomaly_score"] is None
                assert item["latest_confidence"] is None

        q_resp = client.get("/api/v1/fleet/summary?status=quarantine", headers=headers).json()
        assert q_resp["total_vehicles"] == 50
        assert q_resp["filtered_total"] == counts["quarantine"]
        assert all(v["triage_status"] == "quarantine" for v in q_resp["vehicles"])

        g2_resp = client.get("/api/v1/fleet/summary?engine_group=G2", headers=headers).json()
        assert g2_resp["filtered_total"] == fleet["engine_groups"]["G2"]
        assert all(v["engine_group"] == "G2" for v in g2_resp["vehicles"])
        assert all(v["display_model"] == "Модель не указана" for v in g2_resp["vehicles"] if v["model"] is None)

        # Submit a confirmed TOiR ticket for SYN-001/SYN-S-0004 and verify linkage in B2 & B3 endpoints.
        assert (
            client.post(
                f"/api/v1/chats/{chat_id}/select",
                json={"vehicle_id": "SYN-001", "session_id": "SYN-S-0004"},
                headers=headers,
            ).status_code
            == 200
        )
        assert client.post(f"/api/v1/chats/{chat_id}/diagnose", headers=headers).status_code == 200
        draft_resp = client.post(f"/api/v1/chats/{chat_id}/ticket-drafts", headers=headers)
        assert draft_resp.status_code == 200
        draft = draft_resp.json()["draft"]
        assert draft is not None and draft["can_submit"] is True
        conf_resp = client.post(
            f"/api/v1/chats/{chat_id}/ticket-drafts/{draft['draft_id']}/confirm",
            json={
                "draft_version": draft["draft_version"],
                "version_hash": draft["version_hash"],
                "inspection_acknowledged": True,
            },
            headers=headers,
        )
        assert conf_resp.status_code == 201
        ticket_id = conf_resp.json()["ticket_id"]

        hist_after = client.get("/api/v1/vehicles/SYN-001/history?limit=5", headers=headers).json()
        assert hist_after["total_submitted_tickets"] == 1
        assert hist_after["submitted_tickets"][0]["external_ticket_id"] == ticket_id
        s4_point = next(p for p in hist_after["anomaly_score_series"] if p["session_id"] == "SYN-S-0004")
        assert s4_point["has_submitted_ticket"] is True
        assert ticket_id in s4_point["ticket_ids"]

        fleet_after = client.get("/api/v1/fleet/summary?q=SYN-001", headers=headers).json()
        assert fleet_after["filtered_total"] == 1
        syn1 = fleet_after["vehicles"][0]
        assert syn1["submitted_tickets_count"] == 1
        assert syn1["latest_ticket_id"] == ticket_id


# ---------------------------------------------------------------------------
# 4. Official 50-Vehicle Corpus Verification (Local Read-Only ZIP)
# ---------------------------------------------------------------------------


def test_official_50_vehicle_corpus_b2_b3_invariants(tmp_path: Path) -> None:
    """Verify exact B2/B3 behavior across all 50 official vehicles when local customer archive is mounted."""
    official_zip = Path(
        r"K:\AgentInfra\DM-Architecture-Freeze-20261126\customer\neurodvs_hackathon_mock_2026-11-16.zip"
    )
    if not official_zip.is_file():
        pytest.skip("Local customer mock archive not mounted in this environment")

    with zipfile.ZipFile(official_zip) as zf:
        raw_vehicles = json.loads(
            zf.read("neurodvs_hackathon_mock_2026-11-16/data/vehicles.json").decode("utf-8")
        )
        raw_faults = json.loads(
            zf.read("neurodvs_hackathon_mock_2026-11-16/data/fault_types.json").decode("utf-8")
        )

    catalog = FleetCatalog.from_raw(raw_vehicles, raw_faults)
    store = SQLiteStateStore(tmp_path / "official_b2_b3.sqlite3")
    reader = CatalogStoreHistoryReader(catalog, store)

    summary = reader.get_fleet_summary()
    assert summary["total_vehicles"] == 50
    assert summary["counts"] == {"quarantine": 12, "attention": 13, "normal": 25}
    assert summary["attention_breakdown"] == {"anomaly": 11, "repeat_recording": 2, "missing_data": 0}

    by_id = {v["vehicle_id"]: v for v in summary["vehicles"]}

    # Bad recordings (P456AT178, H142OX78) MUST be repeat_recording in attention, NEVER quarantine.
    for bad_vid in ("P456AT178", "H142OX78"):
        assert by_id[bad_vid]["triage_status"] == "attention"
        assert by_id[bad_vid]["triage_reason_code"] == "repeat_recording_required"
        assert by_id[bad_vid]["requires_repeat_recording"] is True
        assert by_id[bad_vid]["latest_anomaly_score"] is None
        assert by_id[bad_vid]["latest_confidence"] is None

    # Low-base faults with score >= 0.85 (O263CH47 F05, T976XB47 F11) escalate +1 -> medium (attention).
    for esc_low_vid in ("O263CH47", "T976XB47"):
        assert by_id[esc_low_vid]["base_urgency"] == "low"
        assert by_id[esc_low_vid]["urgency"] == "medium"
        assert by_id[esc_low_vid]["triage_status"] == "attention"

    for q_vid in ("A427MA78", "T792HO98", "Y040TP178", "Y815BM178", "A001MC178", "K484EP47"):
        assert by_id[q_vid]["triage_status"] == "quarantine"
        assert by_id[q_vid]["urgency"] == "high"

    g2_items = [v for v in summary["vehicles"] if v["engine_group"] == "G2"]
    assert len(g2_items) == 12
    assert all(v["model"] is None and v["display_model"] == "Модель не указана" for v in g2_items)

    for card in catalog.list_vehicles():
        hist = reader.get_vehicle_history(card.vehicle_id, limit=5)
        pts = hist["anomaly_score_series"]
        assert 3 <= len(pts) <= 5
        times = [p["recorded_at"] for p in pts]
        assert times == sorted(times)
        for pt in pts:
            if pt["status"] == "check_failed" or pt["signal_quality"] == "bad":
                assert pt["anomaly_score"] is None
                assert pt["confidence"] is None
                assert pt["is_gap"] is True
        trend = hist["trend"]
        assert trend["forecast_included"] is False
        assert not _FORBIDDEN_PREDICTION_RE.search(trend["explanation_ru"]), card.vehicle_id
        assert not has_unnegated_drive_permission(trend["explanation_ru"]), card.vehicle_id
        assert not has_unnegated_drive_permission(hist["triage"]["triage_reason_ru"]), card.vehicle_id
        assert not OPERATION_BAN_EXPLICIT_RE.search(hist["triage"]["triage_reason_ru"]), card.vehicle_id

    h_a001 = reader.get_vehicle_history("A001MC178", limit=5)
    assert [p["anomaly_score"] for p in h_a001["anomaly_score_series"]] == [0.33, None, 0.66, 0.93]
    assert h_a001["trend"]["direction"] == "increasing"
    assert h_a001["trend"]["gap_points_count"] == 1

    h_m333 = reader.get_vehicle_history("M333YK47", limit=5)
    assert [p["anomaly_score"] for p in h_m333["anomaly_score_series"]] == [0.17, 0.76, 0.22]
    assert h_m333["trend"]["direction"] == "decreasing"

    # Also verify full HTTP FastAPI router validation across official 50 vehicles.
    veh_json = tmp_path / "official_vehicles.json"
    flt_json = tmp_path / "official_faults.json"
    veh_json.write_text(json.dumps(raw_vehicles, ensure_ascii=False), encoding="utf-8")
    flt_json.write_text(json.dumps(raw_faults, ensure_ascii=False), encoding="utf-8")
    app, _, _, _, _ = _build_test_app(
        tmp_path / "official_http",
        settings_overrides={
            "dm_vehicles_path": str(veh_json),
            "dm_fault_types_path": str(flt_json),
        },
    )
    with TestClient(app) as client:
        _, headers = _create_auth_headers(client)
        http_fleet = client.get("/api/v1/fleet/summary", headers=headers)
        assert http_fleet.status_code == 200
        http_data = http_fleet.json()
        assert http_data["total_vehicles"] == 50
        assert http_data["counts"] == {"quarantine": 12, "attention": 13, "normal": 25}
        assert http_data["attention_breakdown"] == {"anomaly": 11, "repeat_recording": 2, "missing_data": 0}
        for sample_vid in ("P456AT178", "H142OX78", "A001MC178", "M333YK47", "O727CA198", "T792HO98"):
            hr = client.get(f"/api/v1/vehicles/{sample_vid}/history?limit=5", headers=headers)
            assert hr.status_code == 200
            hbody = hr.json()
            assert hbody["trend"]["forecast_included"] is False
            if sample_vid in ("P456AT178", "H142OX78"):
                assert hbody["anomaly_score_series"][-1]["anomaly_score"] is None
                assert hbody["triage"]["triage_status"] == "attention"

    store.close_all()


# ---------------------------------------------------------------------------
# 5. Frontend B2/B3/C4 Components, XSS Safety, Sorting & DOM Behavior (Node)
# ---------------------------------------------------------------------------


_DOM_HARNESS = r"""
class FakeElement {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.attributes = Object.create(null);
    this.dataset = Object.create(null);
    this.children = [];
    this.childNodes = this.children;
    this.listeners = Object.create(null);
    this.hidden = false;
    this.disabled = false;
    this.checked = false;
    this.value = "";
    this.parentNode = null;
    this._className = "";
    this._text = "";
    this.classList = {
      toggle: (cls, force) => {
        const set = new Set(this._className.split(/\s+/).filter(Boolean));
        const shouldAdd = force === undefined ? !set.has(cls) : Boolean(force);
        if (shouldAdd) set.add(cls); else set.delete(cls);
        this._className = [...set].join(" ");
      },
      contains: (cls) => this._className.split(/\s+/).includes(cls),
    };
  }
  get className() { return this._className; }
  set className(v) { this._className = String(v || ""); }
  get firstChild() { return this.children[0] || null; }
  get textContent() {
    if (this.children.length === 0) return this._text;
    return this.children.map((c) => c.textContent).join("");
  }
  set textContent(v) {
    this.children = [];
    this.childNodes = this.children;
    this._text = String(v ?? "");
  }
  setAttribute(k, v) {
    const val = String(v);
    this.attributes[k] = val;
    if (k === "id") this.id = val;
    if (k === "class") this._className = val;
    if (k === "hidden") this.hidden = true;
    if (k === "disabled") this.disabled = true;
    if (k === "checked") this.checked = true;
  }
  getAttribute(k) { return k in this.attributes ? this.attributes[k] : null; }
  removeAttribute(k) { delete this.attributes[k]; }
  appendChild(child) {
    if (!(child instanceof FakeElement) && child?.nodeType !== 3) {
      throw new TypeError("Failed to execute 'appendChild' on 'Node': parameter 1 is not of type 'Node'");
    }
    if (child && child.parentNode && child.parentNode.children) {
      const idx = child.parentNode.children.indexOf(child);
      if (idx >= 0) child.parentNode.children.splice(idx, 1);
    }
    if (child && typeof child === "object") child.parentNode = this;
    this.children.push(child);
    return child;
  }
  append(...nodes) {
    for (const n of nodes) this.appendChild(typeof n === "string" ? { nodeType: 3, textContent: n } : n);
  }
  replaceChildren(...nodes) {
    this.children.length = 0;
    this.append(...nodes);
  }
  moveBefore(node, ref) {
    const curIdx = this.children.indexOf(node);
    if (curIdx >= 0) this.children.splice(curIdx, 1);
    if (ref == null) {
      this.children.push(node);
    } else {
      const targetIdx = this.children.indexOf(ref);
      this.children.splice(targetIdx >= 0 ? targetIdx : this.children.length, 0, node);
    }
    node.parentNode = this;
  }
  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx >= 0) this.children.splice(idx, 1);
    return child;
  }
  closest(tag) {
    const want = String(tag).toUpperCase();
    let cur = this;
    while (cur) {
      if (cur.tagName === want) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
  addEventListener(ev, fn) {
    if (!this.listeners[ev]) this.listeners[ev] = [];
    this.listeners[ev].push(fn);
  }
  dispatch(ev, payload = {}) {
    for (const fn of (this.listeners[ev] || [])) fn({ target: this, preventDefault() {}, ...payload });
  }
  findAll(pred, out = []) {
    if (pred(this)) out.push(this);
    for (const c of this.children) if (c instanceof FakeElement) c.findAll(pred, out);
    return out;
  }
  find(pred) { return this.findAll(pred)[0] || null; }
}
const headEl = new FakeElement("head");
globalThis.document = {
  head: headEl,
  createElement: (tag) => new FakeElement(tag),
  createElementNS: (_ns, tag) => new FakeElement(tag),
  createTextNode: (txt) => ({ nodeType: 3, textContent: String(txt) }),
  querySelector: (sel) => {
    if (sel.includes("data-dm-fleet-css")) {
      return headEl.find((n) => n.dataset?.dmFleetCss === "1");
    }
    return null;
  },
};
"""


def _run_fleet_node_test(script_body: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    node_bin = shutil.which("node")
    assert node_bin, "Node.js runtime is required for B2/B3 frontend tests (never silently skip)"
    js_root = (WEB_DIR / "static" / "js").resolve().as_uri() + "/"
    payload_json = json.dumps(payload or {}, ensure_ascii=False)
    full_script = (
        f"const JS_ROOT = {json.dumps(js_root)};\n"
        f"const INPUT = {payload_json};\n"
        f"{_DOM_HARNESS}\n{script_body}\n"
    )
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", full_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, "Expected JSON output from Node test"
    return json.loads(lines[-1])


def test_b2_b3_frontend_security_strict_csp_and_zero_unsafe_sinks() -> None:
    fleet_js = WEB_DIR / "static" / "js" / "components" / "fleet_dashboard.js"
    trend_js = WEB_DIR / "static" / "js" / "components" / "trend_chart.js"
    fleet_css = WEB_DIR / "static" / "css" / "fleet.css"
    assert fleet_js.is_file()
    assert trend_js.is_file()
    assert fleet_css.is_file()

    unsafe_patterns = (
        r"\.innerHTML\b",
        r"\.outerHTML\b",
        r"\binsertAdjacentHTML\b",
        r"\bdocument\.write\b",
        r"\beval\s*\(",
        r"\bnew\s+Function\b",
        r"javascript:",
        r"\.style\.",
    )
    for path in (fleet_js, trend_js):
        src = path.read_text(encoding="utf-8")
        for pat in unsafe_patterns:
            assert re.search(pat, src) is None, f"Unsafe pattern {pat} found in {path.name}"

    css_text = fleet_css.read_text(encoding="utf-8")
    assert "@container" in css_text
    assert "min-height: 44px" in css_text


def test_b2_trend_chart_null_gaps_empty_and_xss_safety() -> None:
    xss = '<img src=x onerror="globalThis.__xss=1"><script>globalThis.__xss=2</script>'
    history_payload = {
        "vehicle_id": "A001MC178",
        "vehicle": {
            "vehicle_id": "A001MC178",
            "plate": "A001MC178",
            "model": "УАЗ Патриот",
            "display_model": "УАЗ Патриот",
            "engine_model": "ЗМЗ-40905.10",
            "engine_group": "G4",
            "session_count": 4,
        },
        "anomaly_score_series": [
            {
                "session_id": "S-1",
                "recorded_at": "2026-10-01T10:00:00+03:00",
                "status": "normal",
                "signal_quality": "good",
                "anomaly_score": 0.33,
                "confidence": 0.80,
                "anomaly_type": None,
                "anomaly_title": None,
                "is_gap": False,
                "requires_repeat_recording": False,
                "has_submitted_ticket": False,
                "ticket_ids": [],
            },
            {
                "session_id": "S-2",
                "recorded_at": "2026-10-15T10:00:00+03:00",
                "status": "check_failed",
                "signal_quality": "bad",
                "anomaly_score": None,
                "confidence": None,
                "anomaly_type": None,
                "anomaly_title": None,
                "is_gap": True,
                "requires_repeat_recording": True,
                "has_submitted_ticket": False,
                "ticket_ids": [],
            },
            {
                "session_id": "S-3",
                "recorded_at": "2026-11-01T10:00:00+03:00",
                "status": "anomaly",
                "signal_quality": "good",
                "anomaly_score": 0.66,
                "confidence": 0.74,
                "anomaly_type": "F01",
                "anomaly_title": "Клапанный механизм",
                "is_gap": False,
                "requires_repeat_recording": False,
                "has_submitted_ticket": False,
                "ticket_ids": [],
            },
            {
                "session_id": "S-4",
                "recorded_at": "2026-11-18T10:00:00+03:00",
                "status": "anomaly",
                "signal_quality": "good",
                "anomaly_score": 0.93,
                "confidence": 0.77,
                "anomaly_type": "F01",
                "anomaly_title": "Клапанный механизм",
                "is_gap": False,
                "requires_repeat_recording": False,
                "has_submitted_ticket": True,
                "ticket_ids": ["TKT-0007"],
            },
        ],
        "trend": {
            "direction": "increasing",
            "direction_label_ru": "Рост показателя",
            "delta": 0.60,
            "latest_step_delta": 0.27,
            "valid_points_count": 3,
            "gap_points_count": 1,
            "latest_check_failed": False,
            "has_anomaly_in_window": True,
            "explanation_ru": "Зафиксирован рост anomaly_score с 0.33 до 0.93. Пропущено замеров: 1 (разрыв null).",
            "no_failure_prediction_note": "Не является прогнозом даты отказа.",
            "forecast_included": False,
        },
        "submitted_tickets": [
            {
                "submission_id": "sub-1",
                "external_ticket_id": "TKT-0007",
                "session_id": "S-4",
                "draft_id": "d-1",
                "status": "SUBMITTED",
                "created_at": "2026-11-18T11:00:00Z",
            }
        ],
    }

    res = _run_fleet_node_test(
        r"""
        const { renderTrendChart } = await import(JS_ROOT + "components/trend_chart.js");

        const box1 = document.createElement("div");
        const clickedSessions = [];
        renderTrendChart(box1, INPUT.history, {
          onSelectSession: (v, s) => clickedSessions.push([v, s]),
        });

        const svg = box1.find((n) => n.tagName === "SVG");
        const paths = box1.findAll((n) => n.tagName === "PATH");
        const gapCircle = box1.find((n) => n.tagName === "CIRCLE" && n.dataset.pointGap === "true");
        const gapItem = box1.find((n) => n.tagName === "LI" && n.dataset.sessionId === "S-2");
        const openBtn = box1.find((n) => n.tagName === "BUTTON" && n.dataset.openSession === "S-4");
        openBtn.dispatch("click");

        const boxEmpty = document.createElement("div");
        renderTrendChart(boxEmpty, { vehicle_id: "V-EMPTY", anomaly_score_series: [], submitted_tickets: [] });

        const xss = INPUT.xss;
        const boxXss = document.createElement("div");
        renderTrendChart(boxXss, {
          vehicle_id: "V-XSS",
          anomaly_score_series: [
            {
              session_id: "SX-1", recorded_at: "2026-11-10T10:00:00Z", status: "anomaly",
              signal_quality: "good", anomaly_score: 0.81, confidence: 0.8,
              anomaly_type: "F02", anomaly_title: xss, is_gap: false,
              requires_repeat_recording: false, has_submitted_ticket: true, ticket_ids: [xss],
            },
          ],
          submitted_tickets: [
            {
              submission_id: "s-x", external_ticket_id: xss, session_id: "SX-1",
              draft_id: "d-x", status: "SUBMITTED", created_at: "2026-11-10T10:05:00Z",
            },
          ],
        });

        console.log(JSON.stringify({
          hasSvg: Boolean(svg),
          pathCount: paths.length,
          hasGapCircle: Boolean(gapCircle),
          gapCy: gapCircle ? Number(gapCircle.getAttribute("cy")) : null,
          gapItemText: gapItem?.textContent || "",
          hasTicketText: box1.textContent.includes("TKT-0007"),
          hasNoPredText: box1.textContent.includes("Не является прогнозом даты отказа"),
          clickedSessions,
          emptyRendered: Boolean(boxEmpty.find((n) => n.dataset.trendEmpty === "true")),
          xssTagCount: boxXss.findAll((n) => n.tagName === "IMG" || n.tagName === "SCRIPT").length,
          xssLiteralKept: boxXss.textContent.includes(xss),
          cssLinksLoaded: document.head.findAll((n) => n.dataset.dmFleetCss === "1").length,
        }));
        """,
        payload={"history": history_payload, "xss": xss},
    )

    assert res["hasSvg"] is True
    assert res["pathCount"] == 1
    assert res["hasGapCircle"] is True
    assert res["gapCy"] < 110
    assert "н/д (сбой записи, не 0.00)" in res["gapItemText"]
    assert res["hasTicketText"] is True
    assert res["hasNoPredText"] is True
    assert res["clickedSessions"] == [["A001MC178", "S-4"]]
    assert res["emptyRendered"] is True
    assert res["xssTagCount"] == 0
    assert res["xssLiteralKept"] is True
    assert res["cssLinksLoaded"] == 1


def test_b3_c4_fleet_dashboard_filter_sort_clickthrough_and_error_recovery() -> None:
    summary_payload = {
        "total_vehicles": 4,
        "filtered_total": 4,
        "counts": {"quarantine": 1, "attention": 2, "normal": 1},
        "attention_breakdown": {"anomaly": 1, "repeat_recording": 1, "missing_data": 0},
        "engine_groups": {"G1": 2, "G2": 1, "G3": 1, "G4": 0},
        "latest_status_counts": {"anomaly": 2, "check_failed": 1, "normal": 1, "no_data": 0},
        "triage_policy": {
            "rule_version": "b3-triage-v1",
            "score_escalation_threshold": 0.85,
            "high_base_faults": ["F02", "F03", "F14"],
            "bad_recording_is_quarantine": False,
            "quarantine_rule_ru": "Высокий приоритет.",
            "attention_rule_ru": "Внимание и повтор записи.",
            "normal_rule_ru": "Норма.",
            "dispatch_permission_note_ru": "Без автоматического допуска.",
        },
        "vehicles": [
            {
                "vehicle_id": "V-Q1",
                "plate": "А001АА78",
                "model": "МАЗ-5337",
                "display_model": "МАЗ-5337",
                "engine_model": "ЯМЗ-236М2",
                "engine_group": "G1",
                "session_count": 3,
                "triage_status": "quarantine",
                "triage_label_ru": "Карантин",
                "triage_reason_code": "critical_fault_high",
                "triage_reason_ru": "Высокий приоритет F02.",
                "urgency": "high",
                "base_urgency": "high",
                "priority_score": 99,
                "priority_rank": 1,
                "requires_repeat_recording": False,
                "requires_ack_warning": False,
                "latest_session_id": "S-10",
                "latest_recorded_at": "2026-11-20T10:00:00Z",
                "latest_status": "anomaly",
                "latest_signal_quality": "good",
                "latest_anomaly_type": "F02",
                "latest_anomaly_title": "Низкое давление масла",
                "latest_anomaly_score": 0.89,
                "latest_confidence": 0.91,
                "trend_direction": "increasing",
                "trend_delta": 0.72,
                "submitted_tickets_count": 1,
                "latest_ticket_id": "TKT-0001",
            },
            {
                "vehicle_id": "V-A1",
                "plate": "В002ВВ78",
                "model": None,
                "display_model": "Модель не указана",
                "engine_model": "ЯМЗ-536",
                "engine_group": "G2",
                "session_count": 3,
                "triage_status": "attention",
                "triage_label_ru": "Требует внимания",
                "triage_reason_code": "anomaly_medium",
                "triage_reason_ru": "Средний приоритет F08.",
                "urgency": "medium",
                "base_urgency": "medium",
                "priority_score": 69,
                "priority_rank": 2,
                "requires_repeat_recording": False,
                "requires_ack_warning": True,
                "latest_session_id": "S-20",
                "latest_recorded_at": "2026-11-19T10:00:00Z",
                "latest_status": "anomaly",
                "latest_signal_quality": "warning",
                "latest_anomaly_type": "F08",
                "latest_anomaly_title": "Дизельная топливоподача",
                "latest_anomaly_score": 0.71,
                "latest_confidence": 0.56,
                "trend_direction": "increasing",
                "trend_delta": 0.40,
                "submitted_tickets_count": 0,
                "latest_ticket_id": None,
            },
            {
                "vehicle_id": "V-BAD",
                "plate": "С003СС78",
                "model": "ПАЗ-3205",
                "display_model": "ПАЗ-3205",
                "engine_model": "ЗМЗ-5234.10",
                "engine_group": "G3",
                "session_count": 3,
                "triage_status": "attention",
                "triage_label_ru": "Требует внимания",
                "triage_reason_code": "repeat_recording_required",
                "triage_reason_ru": "Повторная запись, не карантин.",
                "urgency": None,
                "base_urgency": None,
                "priority_score": 30,
                "priority_rank": 3,
                "requires_repeat_recording": True,
                "requires_ack_warning": False,
                "latest_session_id": "S-30",
                "latest_recorded_at": "2026-11-18T10:00:00Z",
                "latest_status": "check_failed",
                "latest_signal_quality": "bad",
                "latest_anomaly_type": None,
                "latest_anomaly_title": None,
                "latest_anomaly_score": None,
                "latest_confidence": None,
                "trend_direction": "stable",
                "trend_delta": 0.02,
                "submitted_tickets_count": 0,
                "latest_ticket_id": None,
            },
            {
                "vehicle_id": "V-OK",
                "plate": "Е004ЕЕ78",
                "model": "МАЗ-5551",
                "display_model": "МАЗ-5551",
                "engine_model": "ЯМЗ-236М2",
                "engine_group": "G1",
                "session_count": 3,
                "triage_status": "normal",
                "triage_label_ru": "Норма",
                "triage_reason_code": "normal_latest",
                "triage_reason_ru": "Отклонений нет.",
                "urgency": None,
                "base_urgency": None,
                "priority_score": 3,
                "priority_rank": 4,
                "requires_repeat_recording": False,
                "requires_ack_warning": False,
                "latest_session_id": "S-40",
                "latest_recorded_at": "2026-11-17T10:00:00Z",
                "latest_status": "normal",
                "latest_signal_quality": "good",
                "latest_anomaly_type": None,
                "latest_anomaly_title": None,
                "latest_anomaly_score": 0.14,
                "latest_confidence": 0.88,
                "trend_direction": "stable",
                "trend_delta": -0.01,
                "submitted_tickets_count": 0,
                "latest_ticket_id": None,
            },
        ],
    }

    detail_history = {
        "vehicle_id": "V-Q1",
        "found": True,
        "vehicle": {
            "vehicle_id": "V-Q1",
            "plate": "А001АА78",
            "model": "МАЗ-5337",
            "display_model": "МАЗ-5337",
            "engine_model": "ЯМЗ-236М2",
            "engine_group": "G1",
            "session_count": 3,
        },
        "anomaly_score_series": [
            {
                "session_id": "S-08",
                "recorded_at": "2026-10-10T10:00:00Z",
                "status": "normal",
                "signal_quality": "good",
                "anomaly_score": 0.17,
                "confidence": 0.85,
                "anomaly_type": None,
                "anomaly_title": None,
                "is_gap": False,
                "requires_repeat_recording": False,
                "has_submitted_ticket": False,
                "ticket_ids": [],
            },
            {
                "session_id": "S-09",
                "recorded_at": "2026-11-01T10:00:00Z",
                "status": "anomaly",
                "signal_quality": "good",
                "anomaly_score": 0.68,
                "confidence": 0.82,
                "anomaly_type": "F02",
                "anomaly_title": "Низкое давление масла",
                "is_gap": False,
                "requires_repeat_recording": False,
                "has_submitted_ticket": False,
                "ticket_ids": [],
            },
            {
                "session_id": "S-10",
                "recorded_at": "2026-11-20T10:00:00Z",
                "status": "anomaly",
                "signal_quality": "good",
                "anomaly_score": 0.89,
                "confidence": 0.91,
                "anomaly_type": "F02",
                "anomaly_title": "Низкое давление масла",
                "is_gap": False,
                "requires_repeat_recording": False,
                "has_submitted_ticket": True,
                "ticket_ids": ["TKT-0001"],
            },
        ],
        "trend": {
            "direction": "increasing",
            "direction_label_ru": "Рост показателя",
            "delta": 0.72,
            "latest_step_delta": 0.21,
            "valid_points_count": 3,
            "gap_points_count": 0,
            "latest_check_failed": False,
            "has_anomaly_in_window": True,
            "explanation_ru": "Рост с 0.17 до 0.89.",
            "no_failure_prediction_note": "Без прогноза отказа.",
            "forecast_included": False,
        },
        "triage": {
            "triage_status": "quarantine",
            "triage_label_ru": "Карантин",
            "triage_reason_code": "critical_fault_high",
            "triage_reason_ru": "Высокий приоритет F02.",
            "urgency": "high",
            "base_urgency": "high",
            "priority_score": 99,
            "requires_repeat_recording": False,
            "requires_ack_warning": False,
        },
        "submitted_tickets": [
            {
                "submission_id": "sub-1",
                "external_ticket_id": "TKT-0001",
                "session_id": "S-10",
                "draft_id": "d-1",
                "status": "SUBMITTED",
                "created_at": "2026-11-20T10:05:00Z",
            }
        ],
        "total_sessions": 3,
        "total_submitted_tickets": 1,
    }

    res = _run_fleet_node_test(
        r"""
        const { mountFleetDashboard, sortFleetVehicles } = await import(JS_ROOT + "components/fleet_dashboard.js");
        const trendChart = await import(JS_ROOT + "components/trend_chart.js");

        const historyCalls = [];
        const selectedCalls = [];
        const api = {
          getFleetSummary: async () => INPUT.summary,
          getVehicleHistory: async (vid, lim) => {
            historyCalls.push([vid, lim]);
            return { ...INPUT.detail, vehicle_id: vid };
          },
        };

        const container = document.createElement("div");
        const ctrl = mountFleetDashboard(container, {
          api,
          trendChart,
          onSelectVehicle: (v, s) => selectedCalls.push([v, s]),
        });
        await ctrl.refresh();

        const tbody = container.find((n) => n.tagName === "TBODY");
        const initialRows = [...tbody.children];
        const scoreSortBtn = container.find(
          (n) => n.tagName === "BUTTON" && n.dataset.sortKey === "latest_anomaly_score"
        );
        scoreSortBtn.dispatch("click");
        const ascOrder = tbody.children.map((tr) => tr.dataset.vehicleId);
        const ascSameRefs = initialRows.every((r) => tbody.children.includes(r));
        const sortedHeadersAfterAsc = container
          .findAll((n) => n.tagName === "TH" && n.getAttribute("aria-sort") != null)
          .map((th) => [th.dataset.sortKey, th.getAttribute("aria-sort")]);

        scoreSortBtn.dispatch("click");
        const descOrder = tbody.children.map((tr) => tr.dataset.vehicleId);

        const qFilterBtn = container.find(
          (n) => n.tagName === "BUTTON" && n.dataset.triageFilter === "quarantine"
        );
        qFilterBtn.dispatch("click");
        const quarantineRowIds = tbody.children.map((tr) => tr.dataset.vehicleId);

        const qVehBtn = container.find(
          (n) => n.tagName === "BUTTON" && n.dataset.vehicleSelect === "V-Q1"
        );
        qVehBtn.dispatch("click");
        await new Promise((r) => setTimeout(r, 20));

        const detailHasSvg = Boolean(container.find((n) => n.tagName === "SVG"));
        const detailHasTicket = container.textContent.includes("TKT-0001");

        const errBox = document.createElement("div");
        const errCtrl = mountFleetDashboard(errBox, {
          api: {
            getFleetSummary: async () => { throw { messageRu: "Сервер временно недоступен." }; },
            getVehicleHistory: async () => { throw { messageRu: "История недоступна." }; },
          },
          trendChart,
        });
        await errCtrl.refresh();
        const alertEl = errBox.find((n) => n.getAttribute("role") === "alert");

        const pureDesc = sortFleetVehicles(
          INPUT.summary.vehicles,
          "latest_anomaly_score",
          "descending"
        ).map((v) => v.vehicle_id);

        console.log(JSON.stringify({
          ascOrder,
          ascSameRefs,
          sortedHeadersAfterAsc,
          descOrder,
          pureDesc,
          quarantineRowIds,
          selectedCalls,
          historyCalls,
          detailHasSvg,
          detailHasTicket,
          alertText: alertEl?.textContent || "",
          attnSubHasRepeat: container.textContent.includes("повтор записи: 1"),
        }));
        """,
        payload={"summary": summary_payload, "detail": detail_history},
    )

    assert res["ascOrder"] == ["V-OK", "V-A1", "V-Q1", "V-BAD"]
    assert res["ascSameRefs"] is True
    assert res["sortedHeadersAfterAsc"] == [["latest_anomaly_score", "ascending"]]
    assert res["descOrder"] == ["V-Q1", "V-A1", "V-OK", "V-BAD"]
    assert res["pureDesc"] == ["V-Q1", "V-A1", "V-OK", "V-BAD"]
    assert res["quarantineRowIds"] == ["V-Q1"]
    assert ["V-Q1", "S-10"] in res["selectedCalls"]
    assert ["V-Q1", 5] in res["historyCalls"]
    assert res["detailHasSvg"] is True
    assert res["detailHasTicket"] is True
    assert "Сервер временно недоступен" in res["alertText"]
    assert res["attnSubHasRepeat"] is True


def test_api_js_history_and_fleet_methods_send_auth_and_query_params() -> None:
    res = _run_fleet_node_test(
        r"""
        const { createApiClient } = await import(JS_ROOT + "api.js");
        const calls = [];
        const api = createApiClient({
          fetchImpl: async (url, init) => {
            calls.push({ url, method: init.method, token: init.headers["X-Chat-Token"] || null });
            return {
              ok: true,
              status: 200,
              headers: { get: () => "corr-test" },
              text: async () => JSON.stringify({ ok: true }),
            };
          },
        });
        api.setToken("secret-chat-tok");
        await api.getVehicleHistory("M333YK47", 4);
        await api.getFleetSummary({ status: "quarantine", engine_group: "G1", q: "МАЗ" });
        console.log(JSON.stringify({ calls }));
        """
    )
    assert len(res["calls"]) == 2
    assert res["calls"][0]["url"] == "/api/v1/vehicles/M333YK47/history?limit=4"
    assert res["calls"][0]["token"] == "secret-chat-tok"
    assert res["calls"][1]["url"].startswith("/api/v1/fleet/summary?")
    assert "status=quarantine" in res["calls"][1]["url"]
    assert "engine_group=G1" in res["calls"][1]["url"]
    assert res["calls"][1]["token"] == "secret-chat-tok"
