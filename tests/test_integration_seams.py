"""Cross-track integration seam regression tests for closure-20261128/09-integration."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from agent.policy import NOT_COVERED_PAIRS, PHYSICALLY_IMPOSSIBLE_PAIRS, resolve_capability_status
from backend.api import create_app
from config.settings import Settings
from contracts.models import CapabilityStatus, EvidenceChunk, LLMResponse, MLDiagnosis, TOiRTicketResponse
from rag.manual_registry import (
    NOT_COVERED_IN_MANUAL_PAIRS,
    ManualRegistry,
)
from rag.manual_registry import (
    PHYSICALLY_IMPOSSIBLE_PAIRS as REGISTRY_IMPOSSIBLE_PAIRS,
)
from rag.verifier import GroundingVerifier

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_VEHICLES = REPO_ROOT / "fixtures" / "vehicles_fixture.json"
FIXTURE_FAULTS = REPO_ROOT / "fixtures" / "fault_types.json"
FIXTURE_INDEX = REPO_ROOT / "fixtures" / "index"


def test_integration_seam_capability_matrix_and_verifier_alias_parity() -> None:
    """agent.policy and rag.manual_registry agree 100% on 14 impossible & 6 not-covered pairs + verifier alias."""
    assert PHYSICALLY_IMPOSSIBLE_PAIRS == REGISTRY_IMPOSSIBLE_PAIRS
    assert len(PHYSICALLY_IMPOSSIBLE_PAIRS) == 14
    assert ("G3", "F14") in PHYSICALLY_IMPOSSIBLE_PAIRS

    assert NOT_COVERED_PAIRS == NOT_COVERED_IN_MANUAL_PAIRS
    assert len(NOT_COVERED_PAIRS) == 6
    assert ("G2", "F06") in NOT_COVERED_PAIRS

    registry = ManualRegistry()
    assert resolve_capability_status("ЗМЗ-5234.10", "F14") == CapabilityStatus.PHYSICALLY_IMPOSSIBLE
    assert resolve_capability_status("ЗМЗ-5234.10", "F14", registry) == CapabilityStatus.PHYSICALLY_IMPOSSIBLE
    assert resolve_capability_status("ЯМЗ-536", "F06") == CapabilityStatus.NOT_COVERED_IN_ENGINE_MANUAL
    assert resolve_capability_status("ЯМЗ-536", "F06", registry) == CapabilityStatus.NOT_COVERED_IN_ENGINE_MANUAL

    verifier = GroundingVerifier(registry=registry)
    chunk = EvidenceChunk(
        chunk_id="G1-YAMZ236M2-REP-P0255-C01",
        document_id="G1-YAMZ236M2-REP",
        manual="236.01.01 РК",
        engine_group="G1",
        pdf_page=255,
        document_sha256="a" * 64,
        document_version="v1",
        index_version="idx-seam",
        text=(
            "При несовпадении установочных меток отрегулировать угол опережения впрыска топлива "
            "поворотом муфты привода ТНВД."
        ),
        breadcrumb="Топливная аппаратура",
        score=2.0,
        provenance_verified=True,
        citation_eligible=True,
        numeric_norms_eligible=True,
    )
    ml = MLDiagnosis(
        vehicle_id="M333YK47",
        session_id="S-0005",
        status="anomaly",
        anomaly_type="F08",
        anomaly_title="Дизельная топливоподача",
        anomaly_score=0.76,
        confidence=0.73,
        signal_quality="good",
        description="Стук в цилиндрах",
        model_version="mock-v1",
    )
    via_actions = verifier.extract_verified_repair_actions("ЯМЗ-236М2", ml, [chunk], [])
    via_alias = verifier.extract_verified_repairs("ЯМЗ-236М2", ml, [chunk], [])
    assert len(via_actions) >= 1
    assert [i.text for i in via_actions] == [i.text for i in via_alias]


def test_integration_seam_http_direct_draft_inspection_confirmed_and_b1_b2_history_schema(
    tmp_path: Path,
) -> None:
    """Direct HTTP POST /ticket-drafts forwards inspection_confirmed/note and GET /history merges B1+B2 cleanly."""
    official_idx = os.environ.get("DM_OFFICIAL_INDEX_DIR", "").strip()
    use_idx = (
        Path(official_idx)
        if (official_idx and (Path(official_idx) / "CURRENT.json").is_file())
        else FIXTURE_INDEX
    )

    class _MLStub:
        def diagnose(
            self,
            vehicle_id: str,
            session_id: str,
            *,
            timeout_s: float = 10.0,
            cancel_event: Any = None,
            correlation_id: str = "",
        ) -> MLDiagnosis:
            return MLDiagnosis(
                vehicle_id=vehicle_id,
                session_id=session_id,
                status="anomaly",
                anomaly_type="F08" if use_idx != FIXTURE_INDEX else "F01",
                anomaly_title="Дизельная топливоподача" if use_idx != FIXTURE_INDEX else "Клапанный механизм",
                anomaly_score=0.76,
                confidence=0.73,
                signal_quality="good",
                description="Подозрение на отклонение",
                model_version="mock-v1",
            )

        def health_check(self) -> bool:
            return True

    class _TOiRStub:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def create_ticket(
            self,
            payload: dict[str, Any],
            *,
            correlation_id: str = "",
        ) -> TOiRTicketResponse:
            self.calls.append(dict(payload))
            return TOiRTicketResponse(ticket_id=f"TKT-{len(self.calls):04d}", status="created")

        def health_check(self) -> bool:
            return True

    class _LLMStub:
        def complete_with_tools(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
            timeout_s: float,
            *,
            correlation_id: str,
        ) -> LLMResponse:
            return LLMResponse(
                content="Подготовлено краткое резюме.",
                tool_calls=[],
                provider="stub",
                model="stub",
                prompt_tokens=10,
                completion_tokens=10,
                usage_source="provider_observed",
                latency_ms=2.0,
                finish_reason="stop",
                correlation_id=correlation_id,
            )

        def provider_metadata(self) -> dict[str, Any]:
            return {"provider": "stub", "model": "stub"}

        def readiness_status(self, timeout_s: float = 2.0) -> dict[str, Any]:
            return {"ok": True, "status": "ok", "provider": "stub", "model": "stub"}

    toir = _TOiRStub()
    cfg = Settings(
        _env_file=None,
        dm_vehicles_path=str(FIXTURE_VEHICLES),
        dm_fault_types_path=str(FIXTURE_FAULTS),
        dm_index_dir=str(use_idx),
        dm_sqlite_path=str(tmp_path / "seam.sqlite3"),
        dm_llm_provider="stub",
        dm_rate_limit_per_min=500,
    )
    app = create_app(settings=cfg, ml_client=_MLStub(), toir_client=toir, llm_provider=_LLMStub())
    with TestClient(app) as client:
        # 1. Cookie session auth works across chat + B2 history + B3 fleet endpoints simultaneously.
        auth_resp = client.post("/api/v1/auth/session")
        assert auth_resp.status_code in (200, 201)
        chat_id = auth_resp.json()["chat_id"]

        sel = client.post(
            f"/api/v1/chats/{chat_id}/select",
            json={"vehicle_id": "SYN-001", "session_id": "SYN-S-0001"},
        )
        assert sel.status_code == 200
        assert "vehicle_memory" in sel.json()

        diag = client.post(f"/api/v1/chats/{chat_id}/diagnose")
        assert diag.status_code == 200

        # 2. Direct HTTP POST /ticket-drafts accepts optional inspection_confirmed + inspection_note cleanly.
        draft_resp = client.post(
            f"/api/v1/chats/{chat_id}/ticket-drafts",
            json={
                "inspection_confirmed": True,
                "inspection_note": "При очном осмотре дефект подтверждён, метки не совпали.",
            },
        )
        assert draft_resp.status_code == 200
        draft_body = draft_resp.json()["draft"]
        assert draft_body["operations"]
        if use_idx != FIXTURE_INDEX:
            assert any(
                item.get("item_kind") == "repair_action" for item in draft_body.get("operation_evidence", [])
            )
        assert len(toir.calls) == 0  # HITL preserved: zero TOiR POSTs before explicit /confirm

        # 3. Confirm draft, then verify GET /api/v1/vehicles/SYN-001/history returns unified B1 + B2 schema (HTTP 200).
        conf = client.post(
            f"/api/v1/chats/{chat_id}/ticket-drafts/{draft_body['draft_id']}/confirm",
            json={
                "draft_version": draft_body["draft_version"],
                "version_hash": draft_body["version_hash"],
                "inspection_acknowledged": True,
            },
        )
        assert conf.status_code == 201
        assert len(toir.calls) == 1

        hist_resp = client.get("/api/v1/vehicles/SYN-001/history?limit=5")
        assert hist_resp.status_code == 200
        hist = hist_resp.json()
        assert hist["trend"]["forecast_included"] is False
        assert "triage" in hist and hist["triage"]["triage_status"] in ("normal", "attention", "quarantine")
        assert "trend_direction" in hist
        assert isinstance(hist["comparison_notes"], list)
        assert hist["submitted_tickets"][0]["external_ticket_id"] == "TKT-0001"
        assert hist["submitted_tickets"][0]["urgency"] in ("low", "medium", "high")


def test_integration_seam_optional_memory_slot_renders_b1_summary() -> None:
    """inspection_panel.js::renderOptionalMemorySlot renders 02-memory VehicleMemorySummary comparison_notes."""
    script = r"""
import { renderOptionalMemorySlot } from "./web/static/js/components/inspection_panel.js";
const makeEl = (tag) => {
  const n = { tagName: tag.toUpperCase(), className: "", textContent: "", hidden: false, children: [], dataset: {},
    setAttribute(k, v) { this[k] = v; },
    append(...xs) { xs.forEach((x) => this.children.push(x)); },
    appendChild(x) { this.children.push(x); },
    get firstChild() { return this.children[0] || null; },
    removeChild(x) { this.children = this.children.filter((c) => c !== x); },
  };
  return n;
};
globalThis.document = { createElement: makeEl, createTextNode: (t) => ({ textContent: String(t) }) };
const slot = makeEl("section");
renderOptionalMemorySlot(slot, {
  vehicle_id: "SYN-001",
  trend_direction: "worsening",
  comparison_notes: ["Сравнение проверок: 0.20 -> 0.82 (+0.62).", "Заявка TKT-0001 (F01)."],
  submitted_tickets: [{ external_ticket_id: "TKT-0001" }],
});
if (slot.hidden !== false) throw new Error("slot should be visible for B1 VehicleMemorySummary");
const ul = slot.children.find((c) => c.tagName === "UL");
if (!ul || ul.children.length !== 2) throw new Error("expected 2 B1 comparison_notes list items");
console.log("MEMORY_SLOT_B1_OK");
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "MEMORY_SLOT_B1_OK" in proc.stdout
