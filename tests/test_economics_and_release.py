"""Release gate, economics CLI, architecture parity, and end-to-end verification tests."""

from __future__ import annotations

import csv
import json
import re
import shutil
import struct
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from backend.api import create_app
from backend.state_store import SQLiteStateStore
from config.settings import Settings
from contracts.models import (
    OFFICIAL_FAULT_TYPES,
    TOIR_WIRE_ALLOWED_KEYS,
    AttemptRecord,
)
from economics.fleet import FleetScenarioAssumptions
from scripts.economics import (
    ATTEMPT_STEP_KINDS,
    build_economics_report,
    render_economics_markdown,
)
from scripts.economics import (
    main as economics_main,
)
from scripts.release_qa import (
    check_demo_video_duration,
    run_architecture_and_parity_audit,
    run_docs_check,
    run_http_semantic_qa,
    run_license_and_hygiene_check,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAYWRIGHT_SCRIPT = REPO_ROOT / "tests" / "e2e_browser" / "playwright_customer_e2e.mjs"

REQUIRED_RELEASE_TEST_IDS: tuple[str, ...] = (
    "T-ECON-01",
    "T-ECON-02",
    "T-E2E-01",
    "T-E2E-02",
    "T-E2E-03",
    "T-E2E-04",
    "T-E2E-05",
    "T-E2E-06",
    "T-E2E-07",
    "T-E2E-08",
    "T-E2E-09",
    "T-E2E-10",
    "T-REL-01",
    "T-REL-02",
    "T-REL-03",
    "T-AUD-01",
    "T-AUD-02",
    "T-AUD-03",
    "T-AUD-04",
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _make_synthetic_mp4(duration_seconds: float, timescale: int = 1000) -> bytes:
    """Create a minimal valid ISO BMFF MP4 container carrying an mvhd duration header."""
    ftyp_payload = b"isom\x00\x00\x02\x00isomiso2"
    ftyp = struct.pack(">I4s", 8 + len(ftyp_payload), b"ftyp") + ftyp_payload
    ticks = int(round(duration_seconds * timescale))
    # mvhd version 0: 4 bytes version/flags + 4 create + 4 mod + 4 timescale + 4 duration + 80 tail = 100 bytes
    mvhd_payload = struct.pack(">4sIIII", b"\x00\x00\x00\x00", 0, 0, timescale, ticks) + (b"\x00" * 80)
    mvhd = struct.pack(">I4s", 8 + len(mvhd_payload), b"mvhd") + mvhd_payload
    moov = struct.pack(">I4s", 8 + len(mvhd), b"moov") + mvhd
    return ftyp + moov


def _seed_attempts_db(db_path: Path) -> None:
    store = SQLiteStateStore(db_path, token_secret="test-econ-secret")
    try:
        chat, _ = store.create_chat_session()
        now = _utc_now()
        records = [
            AttemptRecord(
                attempt_id="att-ml-1",
                chat_id=chat.chat_id,
                scenario_id="scen-complete",
                correlation_id="corr-1",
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
                latency_ms=18,
                succeeded=True,
                created_at=now,
            ),
            AttemptRecord(
                attempt_id="att-emb-1",
                chat_id=chat.chat_id,
                scenario_id="scen-complete",
                correlation_id="corr-1",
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
                latency_ms=4,
                succeeded=True,
                created_at=now,
            ),
            AttemptRecord(
                attempt_id="att-ans-1",
                chat_id=chat.chat_id,
                scenario_id="scen-complete",
                correlation_id="corr-1",
                step_kind="answer_generation",
                provider="parametric_api_economy",
                model="parametric-mini",
                prompt_tokens=1000,
                completion_tokens=250,
                embedding_tokens=None,
                llm_cost_usd=None,
                embedding_cost_usd=None,
                usage_source="provider_observed",
                accounting_complete=True,
                latency_ms=920,
                succeeded=True,
                created_at=now,
            ),
            AttemptRecord(
                attempt_id="att-retry-1",
                chat_id=chat.chat_id,
                scenario_id="scen-complete",
                correlation_id="corr-1",
                step_kind="retry_correction",
                provider="parametric_api_economy",
                model="parametric-mini",
                prompt_tokens=500,
                completion_tokens=100,
                embedding_tokens=None,
                llm_cost_usd=None,
                embedding_cost_usd=None,
                usage_source="provider_observed",
                accounting_complete=True,
                latency_ms=410,
                succeeded=True,
                created_at=now,
            ),
            AttemptRecord(
                attempt_id="att-unk-1",
                chat_id=chat.chat_id,
                scenario_id="scen-unknown-usage",
                correlation_id="corr-2",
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
                latency_ms=1500,
                succeeded=False,
                error_code="TURN_TIMEOUT",
                created_at=now,
            ),
            AttemptRecord(
                attempt_id="att-unk-2",
                chat_id=chat.chat_id,
                scenario_id="scen-unknown-usage",
                correlation_id="corr-2",
                step_kind="tool_selection",
                provider="parametric_api_economy",
                model="parametric-mini",
                prompt_tokens=400,
                completion_tokens=80,
                embedding_tokens=None,
                llm_cost_usd=None,
                embedding_cost_usd=None,
                usage_source="provider_observed",
                accounting_complete=True,
                latency_ms=300,
                succeeded=True,
                created_at=now,
            ),
        ]
        for rec in records:
            store.record_attempt(rec)
    finally:
        store.close_all()


def test_t_econ_01_full_scenario_per_step_one_time_indexing_and_null_not_zero(tmp_path: Path) -> None:
    """T-ECON-01: Aggregate full scenario, per-step, lexical zero embedding, one-time indexing, and NULL != 0."""
    db_path = tmp_path / "econ.sqlite3"
    _seed_attempts_db(db_path)

    report = build_economics_report(db_path=db_path, ocr_measurement_status="PARAMETERIZED_RANGE")
    markdown = render_economics_markdown(report)

    scenarios = {sc["scenario_id"]: sc for sc in report["table_1_full_scenario_cost"]["recorded_scenarios"]}
    assert set(scenarios) == {"scen-complete", "scen-unknown-usage"}

    # Complete scenario sums all LLM calls + retries and records lexical zero embeddings as 0 / $0.00.
    complete = scenarios["scen-complete"]
    assert complete["accounting_complete"] is True
    assert complete["llm_calls_count"] == 2
    assert complete["retry_calls_count"] == 1
    assert complete["prompt_tokens_total"] == 1500
    assert complete["completion_tokens_total"] == 350
    assert complete["query_embedding_tokens"] == 0
    assert complete["query_embedding_cost_usd"] == 0.0
    # parametric-mini: $0.30/1M in, $1.20/1M out => (1500*0.30 + 350*1.20)/1e6 = 0.00087 USD
    assert complete["total_actual_cost_usd"] == pytest.approx(0.00087, abs=1e-8)

    # Unknown-usage scenario preserves NULL != 0 and exposes lower bound separately.
    unk = scenarios["scen-unknown-usage"]
    assert unk["accounting_complete"] is False
    assert unk["unknown_accounting_attempts"] == 1
    assert unk["prompt_tokens_total"] is None
    assert unk["completion_tokens_total"] is None
    assert unk["total_actual_cost_usd"] is None
    assert unk["known_lower_bound_cost_usd"] > 0.0

    # Table 2 covers all 11 canonical AttemptStepKind stages.
    step_rows = {row["step_kind"]: row for row in report["table_2_per_step_breakdown"]["recorded_per_step"]}
    assert set(step_rows) == set(ATTEMPT_STEP_KINDS)
    assert step_rows["answer_generation"]["accounting_complete"] is False
    assert step_rows["answer_generation"]["actual_cost_usd"] is None
    assert step_rows["query_embedding"]["embedding_tokens"] == 0
    assert step_rows["query_embedding"]["actual_cost_usd"] == 0.0

    # Table 3 separates one-time indexing with explicit OCR measurement status and $0.00 lexical index embeddings.
    one_time = report["table_3_one_time_indexing_cost"]
    assert one_time["pdf_count"] == 6
    assert one_time["total_pages"] == 1743
    assert one_time["index_embedding_tokens"] == 0
    assert one_time["index_embedding_cost"] == 0.0
    assert one_time["ocr_measurement_status"] == "PARAMETERIZED_RANGE"
    assert set(one_time["bands"]) == {"low", "base", "high"}

    # Verify Markdown contains all 4 mandatory tables and UNKNOWN markers.
    assert "## Table 1." in markdown
    assert "## Table 2." in markdown
    assert "One-Time PDF Ingestion" in markdown
    assert "Recurring Fleet Operating Cost" in markdown
    assert "UNKNOWN" in markdown

    # Verify CLI writes sanitized JSON, Markdown, and CSV artifacts cleanly.
    out_json = tmp_path / "out" / "econ.json"
    out_md = tmp_path / "out" / "econ.md"
    out_csv = tmp_path / "out" / "fleet.csv"
    rc = economics_main(
        [
            "--db",
            str(db_path),
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
            "--output-csv",
            str(out_csv),
            "--stdout-format",
            "json",
        ]
    )
    assert rc == 0
    assert out_json.is_file() and out_md.is_file() and out_csv.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "dm.economics_report.v1"


def test_t_econ_02_fifty_vehicle_fleet_extrapolation_and_provisional_cloud_bands(tmp_path: Path) -> None:
    """T-ECON-02: 50-vehicle biweekly fleet extrapolation preserves local GPU physics and provisional cloud bands."""
    assumptions = FleetScenarioAssumptions(vehicles_count=50, check_interval_days=14.0)
    report = build_economics_report(db_path=None, assumptions=assumptions)
    t4 = report["table_4_fleet_extrapolation"]

    assert t4["assumptions"]["vehicles_count"] == 50
    assert t4["assumptions"]["check_interval_days"] == 14.0
    assert t4["assumptions"]["questions_per_check_low"] == 2.0
    assert t4["assumptions"]["questions_per_check_base"] == 2.5
    assert t4["assumptions"]["questions_per_check_high"] == 3.0
    assert t4["assumptions"]["monthly_checks_fleet"] == pytest.approx(108.71, abs=0.05)

    tariffs = t4["recurring_fleet_costs_by_tariff"]
    assert len(tariffs) >= 5

    local_tariffs = [t for t in tariffs if t["billing_mode"] == "local_gpu_amortization_energy"]
    assert local_tariffs, "Expected local GPU amortization+energy tariffs"
    for lt in local_tariffs:
        assert lt["requires_external_egress_clearance"] is False
        assert lt["bands"]["base"]["llm_fixed_compute_monthly_usd"] > 0.0
        assert lt["bands"]["base"]["recurring_per_check_usd"] > 0.0

    cloud_tariffs = [t for t in tariffs if t["billing_mode"] == "token_api"]
    assert cloud_tariffs, "Expected external token API sensitivity bands"
    for ct in cloud_tariffs:
        assert ct["tariff_status"] == "provisional_parametric_band"
        assert ct["requires_external_egress_clearance"] is True
        low_m, base_m, high_m = ct["range_summary"]["monthly_fleet_usd"]
        assert low_m <= base_m <= high_m

    out_csv = tmp_path / "fleet_50.csv"
    rc = economics_main(["--db", str(tmp_path / "missing.sqlite3"), "--output-csv", str(out_csv)])
    assert rc == 0
    with out_csv.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(tariffs) * 3


def test_t_rel_01_clean_repository_license_and_history_gate() -> None:
    """T-REL-01: Working tree and full Git history contain zero OEM manuals, derived indices, or banned packages."""
    res = run_license_and_hygiene_check(REPO_ROOT, check_git_history=True)
    assert res["passed"] is True, res
    assert res["findings_count"] == 0
    assert res["excluded_product_paths_present"] == []
    assert res["protected_manual_hashes_checked"] == 6


def test_t_rel_02_readme_and_operations_runbook_completeness() -> None:
    """T-REL-02: README.md and docs/OPERATIONS_RUNBOOK.md document startup, env mapping, policies, and ops."""
    res = run_docs_check(REPO_ROOT)
    assert res["passed"] is True, res["errors"]

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for ft in OFFICIAL_FAULT_TYPES:
        pattern = rf"\|\s*`?{re.escape(ft.code)}`?\s*\|.*\|\s*`?{re.escape(ft.base_urgency)}`?\s*\|"
        assert re.search(pattern, readme), f"README.md missing exact base_urgency row for {ft.code}={ft.base_urgency}"


def test_t_rel_03_demo_video_duration_cap_verification(tmp_path: Path) -> None:
    """T-REL-03: Demo video duration verifier enforces <= 180s cap and distinguishes omitted external gate."""
    ok_mp4 = tmp_path / "demo_145s.mp4"
    ok_mp4.write_bytes(_make_synthetic_mp4(145.0))
    ok_res = check_demo_video_duration(ok_mp4, max_seconds=180.0, required=True)
    assert ok_res["passed"] is True
    assert ok_res["status"] == "PASSED"
    assert ok_res["duration_seconds"] == pytest.approx(145.0, abs=0.05)

    too_long = tmp_path / "demo_185s.mp4"
    too_long.write_bytes(_make_synthetic_mp4(185.0))
    fail_res = check_demo_video_duration(too_long, max_seconds=180.0, required=True)
    assert fail_res["passed"] is False
    assert fail_res["status"] == "FAILED"
    assert fail_res["duration_seconds"] == pytest.approx(185.0, abs=0.05)

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not-a-video")
    corrupt_res = check_demo_video_duration(corrupt, max_seconds=180.0, required=True)
    assert corrupt_res["passed"] is False

    omitted_opt = check_demo_video_duration(None, required=False)
    assert omitted_opt["passed"] is True and omitted_opt["status"] == "SKIPPED_EXTERNAL_GATE"

    omitted_req = check_demo_video_duration(None, required=True)
    assert omitted_req["passed"] is False and omitted_req["status"] == "FAILED"


def test_t_aud_01_to_04_architecture_parity_routes_and_test_id_inventory(tmp_path: Path) -> None:
    """T-AUD-01, T-AUD-02, T-AUD-03, T-AUD-04: Architecture DAG, HTTP route contract, 149 MUST test IDs, hygiene."""
    audit = run_architecture_and_parity_audit(REPO_ROOT)
    assert audit["passed"] is True, audit["errors"]
    assert audit["cycles"] == []
    assert audit["canonical_env_vars_count"] == 37
    assert audit["official_manuals_count"] == 6
    assert audit["official_manuals_total_pages"] == 1743
    assert audit["official_fault_types_count"] == 14
    assert audit["session_states_count"] == 16
    assert audit["ports_count"] == 9
    assert len(TOIR_WIRE_ALLOWED_KEYS) == 8

    # Verify all 19 release test IDs and all 149 mandatory test IDs exist across repository tests.
    discovered = set(audit["discovered_test_ids"])
    missing_release = sorted(set(REQUIRED_RELEASE_TEST_IDS) - discovered)
    assert not missing_release, f"Missing release test IDs: {missing_release}"
    assert len(discovered) >= 149, f"Expected >= 149 mandatory test IDs, found {len(discovered)}"

    # Verify all 16 canonical MVP HTTP routes are mounted on FastAPI app.
    settings = Settings(
        _env_file=None,
        dm_vehicles_path=str(REPO_ROOT / "fixtures" / "vehicles_fixture.json"),
        dm_fault_types_path=str(REPO_ROOT / "fixtures" / "fault_types.json"),
        dm_index_dir=str(REPO_ROOT / "fixtures" / "index"),
        dm_sqlite_path=str(tmp_path / "routes.sqlite3"),
    )
    app = create_app(settings=settings)
    openapi_paths = app.openapi().get("paths", {})
    route_pairs: set[tuple[str, str]] = {
        (method.upper(), path)
        for path, ops in openapi_paths.items()
        if isinstance(ops, dict)
        for method in ops
        if method.lower() in {"get", "post", "put", "patch", "delete", "head", "options"}
    }
    expected_mvp_routes = {
        ("GET", "/"),
        ("GET", "/robots.txt"),
        ("GET", "/api/v1/health"),
        ("GET", "/api/v1/vehicles"),
        ("GET", "/api/v1/vehicles/{vehicle_id}/sessions"),
        ("GET", "/api/v1/fault-types"),
        ("POST", "/api/v1/chats"),
        ("GET", "/api/v1/chats/{chat_id}"),
        ("POST", "/api/v1/chats/{chat_id}/select"),
        ("POST", "/api/v1/chats/{chat_id}/diagnose"),
        ("POST", "/api/v1/chats/{chat_id}/messages"),
        ("POST", "/api/v1/chats/{chat_id}/cancel"),
        ("POST", "/api/v1/chats/{chat_id}/ticket-drafts"),
        ("PATCH", "/api/v1/chats/{chat_id}/ticket-drafts/{draft_id}"),
        ("POST", "/api/v1/chats/{chat_id}/ticket-drafts/{draft_id}/confirm"),
        ("GET", "/api/v1/manuals/{document_id}/pages/{pdf_page}"),
    }
    missing_routes = sorted(expected_mvp_routes - route_pairs)
    assert not missing_routes, f"Missing canonical MVP HTTP routes: {missing_routes}"


def test_t_e2e_playwright_script_syntax_cli_and_scenario_inventory() -> None:
    """T-E2E-01..T-E2E-10: Verify Playwright E2E script syntax, CLI help, scenario IDs, and G6 gate flag."""
    assert PLAYWRIGHT_SCRIPT.is_file(), f"Missing {PLAYWRIGHT_SCRIPT}"
    source = PLAYWRIGHT_SCRIPT.read_text(encoding="utf-8")
    for idx in range(1, 11):
        tid = f"T-E2E-{idx:02d}"
        assert tid in source, f"Missing {tid} runner in {PLAYWRIGHT_SCRIPT.name}"
    assert "gate_g6_satisfied" in source

    node_bin = shutil.which("node")
    assert node_bin, "Node.js is required to validate playwright_customer_e2e.mjs"
    chk = subprocess.run([node_bin, "--check", str(PLAYWRIGHT_SCRIPT)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, chk.stderr

    hlp = subprocess.run([node_bin, str(PLAYWRIGHT_SCRIPT), "--help"], capture_output=True, text=True, check=False)
    assert hlp.returncode == 0 and "--local-loopback" in hlp.stdout


@pytest.fixture(scope="module")
def http_semantic_qa_result() -> dict:
    return run_http_semantic_qa(timeout=30.0)


def test_t_e2e_01_to_04_and_07_to_10_http_semantics_cancel_restart_and_economics(
    http_semantic_qa_result: dict,
) -> None:
    """T-E2E-01..04, T-E2E-07..08, T-E2E-10: HTTP semantics, 0 unconfirmed POSTs, cancel, restart, economics."""
    checks = http_semantic_qa_result["checks"]
    for key in (
        "c1_c2_evidence_and_toir",
        "dispatch_prohibition_gate",
        "c3_impossible_injection_conflict",
        "inflight_cancellation",
        "restart_prep",
        "restart_and_orphan_recovery",
        "economics_ledger_report",
    ):
        assert checks[key]["passed"] is True, f"Semantic QA check '{key}' failed: {checks[key]}"
    assert http_semantic_qa_result["execution_mode"] == "local_mock_fixture"


def test_t_e2e_05_http_warning_ack_policy_strict(http_semantic_qa_result: dict) -> None:
    """T-E2E-05: Warning/low-confidence anomaly must yield NEEDS_ACK, 409 unacked (0 POSTs), and 201 acked."""
    check = http_semantic_qa_result["checks"]["warning_ack_policy"]
    assert check["passed"] is True, f"Warning+ACK semantic check failed: {check}"


def test_t_e2e_01_to_10_playwright_browser_local_loopback(tmp_path: Path) -> None:
    """T-E2E-01..T-E2E-10: Execute real headless Chromium Playwright E2E suite in local loopback mode."""
    node_bin = shutil.which("node")
    assert node_bin, "Node.js binary not found"
    out_json = tmp_path / "playwright_e2e_result.json"
    proc = subprocess.run(
        [
            node_bin,
            str(PLAYWRIGHT_SCRIPT),
            "--local-loopback",
            "--trials",
            "3",
            "--output-json",
            str(out_json),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=180,
    )
    assert out_json.is_file(), f"Playwright E2E did not produce report: stderr={proc.stderr} stdout={proc.stdout}"
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["execution_mode"] == "local_mock_fixture"
    assert data["gate_g6_satisfied"] is False
    assert data["summary"]["total"] == 10
    assert data["summary"]["toir_http_418"] == 0
    failed = [r for r in data["results"] if not r["passed"]]
    assert not failed, f"Playwright browser E2E failures ({len(failed)}/10): {json.dumps(failed, ensure_ascii=False)}"
    assert proc.returncode == 0
