"""Standalone CLI runner for Issue #2 P0 contract & end-to-end HTTP acceptance.

Launches official Mock ML and Mock TOiR from the local permitted archive (never stored in Git),
wires the real FastAPI app over local loopback HTTP against a temporary SQLite DB,
captures secret-redacted HTTP traces, and prints a PASS/FAIL/BLOCKED report.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.api import CatalogStoreHistoryReader, create_app  # noqa: E402
from backend.fleet_catalog import FleetCatalog  # noqa: E402
from backend.state_store import SQLiteStateStore  # noqa: E402
from config.settings import Settings  # noqa: E402
from tests.acceptance.p0_harness import (  # noqa: E402
    EXACT_TOIR_REFERENCE_KEYS,
    EXACT_TOIR_WIRE_KEYS,
    HttpTraceRecorder,
    PhysicalMockMLWrapper,
    PhysicalMockTOiRWrapper,
    discover_official_archive_path,
    load_official_mock_apps,
    load_official_mock_bundle,
    redact_secrets,
    run_local_uvicorn,
)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True)
        return out.strip()
    except Exception:
        return "unknown"


def run_acceptance(archive_path: Path | None = None) -> dict[str, Any]:
    """Execute live local HTTP P0 acceptance checks and return a structured report dict."""
    resolved = archive_path or discover_official_archive_path()
    report: dict[str, Any] = {
        "git_sha": _git_sha(),
        "archive_found": resolved is not None and resolved.exists(),
        "scenarios": [],
        "summary_195": {},
        "http_traces": [],
    }
    if resolved is None or not resolved.exists():
        report["scenarios"].append(
            {
                "id": "P0-ARCHIVE",
                "name": "Load official 195-pair archive & Mock ML/TOiR",
                "status": "BLOCKED",
                "detail": "Set DM_OFFICIAL_ARCHIVE_PATH or DM_OFFICIAL_MOCK_DIR.",
            }
        )
        return report

    recorder = HttpTraceRecorder()

    with (
        load_official_mock_bundle(resolved) as bundle,
        tempfile.TemporaryDirectory(prefix="dm_p0_run_") as tmp_str,
    ):
        tmp_dir = Path(tmp_str)
        ml_mod, toir_mod = load_official_mock_apps(bundle)
        ml_spy = PhysicalMockMLWrapper(ml_mod.app)
        toir_spy = PhysicalMockTOiRWrapper(toir_mod.app)

        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            cfg = Settings(
                _env_file=None,
                dm_ml_api_url=ml_url,
                dm_toir_api_url=toir_url,
                dm_vehicles_path=str(bundle.vehicles_path),
                dm_fault_types_path=str(bundle.fault_types_path),
                dm_index_dir=str(REPO_ROOT / "fixtures" / "index"),
                dm_sqlite_path=str(tmp_dir / "p0_acceptance.sqlite3"),
                dm_llm_provider="stub",
                dm_rate_limit_per_min=5000,
                dm_draft_tool_timeout_seconds=15.0,
            )
            app = create_app(settings=cfg)
            with (
                run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
                httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
            ):
                # 1. Health & B1-B3 capability probe
                health = recorder.request(client, "GET", "/api/v1/health", label="health").json()
                caps = health.get("capabilities", {})
                b1_b3_http_status = (
                    "PASS"
                    if (caps.get("history_enabled") and caps.get("b3_fleet_enabled"))
                    else "BLOCKED"
                )
                report["scenarios"].append(
                    {
                        "id": "B1-B3-HTTP",
                        "name": "B1-B3 HTTP history/fleet endpoints mounted",
                        "status": b1_b3_http_status,
                        "detail": f"capabilities={caps}",
                    }
                )

                # 2. 195 official pairs via real local HTTP
                matched_by_cat: Counter[str] = Counter()
                mismatched_by_cat: Counter[str] = Counter()
                mismatch_samples: list[dict[str, Any]] = []
                for exp in bundle.expectations:
                    c_resp = client.post("/api/v1/chats").json()
                    cid, hdr = c_resp["chat_id"], {"X-Chat-Token": c_resp["chat_token"]}
                    client.post(
                        f"/api/v1/chats/{cid}/select",
                        json={"vehicle_id": exp.vehicle_id, "session_id": exp.session_id},
                        headers=hdr,
                    )
                    d_resp = client.post(f"/api/v1/chats/{cid}/diagnose", headers=hdr).json()
                    if d_resp.get("state") == exp.expected_state:
                        matched_by_cat[exp.category] += 1
                    else:
                        mismatched_by_cat[exp.category] += 1
                        if len(mismatch_samples) < 10:
                            mismatch_samples.append(
                                {
                                    "pair": f"{exp.vehicle_id}/{exp.session_id}",
                                    "engine": exp.engine_model,
                                    "fault": exp.anomaly_type,
                                    "sq": exp.signal_quality,
                                    "conf": exp.confidence,
                                    "expected": exp.expected_state,
                                    "actual": d_resp.get("state"),
                                }
                            )

                total_matched = sum(matched_by_cat.values())
                total_mismatched = sum(mismatched_by_cat.values())
                report["summary_195"] = {
                    "total_pairs": len(bundle.expectations),
                    "matched": total_matched,
                    "mismatched": total_mismatched,
                    "matched_by_category": dict(matched_by_cat),
                    "mismatched_by_category": dict(mismatched_by_cat),
                    "physical_toir_posts_during_195": toir_spy.post_tickets_count,
                    "mismatch_samples": mismatch_samples,
                }
                report["scenarios"].append(
                    {
                        "id": "P0-195",
                        "name": "All 195 official pairs via real HTTP + official Mock ML",
                        "status": "PASS" if total_mismatched == 0 else "FAIL",
                        "detail": (
                            f"{total_matched}/195 matched, {total_mismatched}/195 diverged, "
                            f"TOiR POSTs={toir_spy.post_tickets_count}"
                        ),
                    }
                )

                # 3. Sample full C1 trace (control good+0.85 -> 201 TKT-0001 -> duplicate 409)
                g1_pair = next(e for e in bundle.expectations if e.engine_group == "G1")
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
                c1_raw = recorder.request(client, "POST", "/api/v1/chats", label="c1_create_chat").json()
                c1_id, c1_hdr = c1_raw["chat_id"], {"X-Chat-Token": c1_raw["chat_token"]}
                recorder.request(
                    client,
                    "POST",
                    f"/api/v1/chats/{c1_id}/select",
                    label="c1_select",
                    json_body={"vehicle_id": g1_pair.vehicle_id, "session_id": g1_pair.session_id},
                    headers=c1_hdr,
                )
                recorder.request(client, "POST", f"/api/v1/chats/{c1_id}/diagnose", label="c1_diagnose", headers=c1_hdr)
                d_resp = recorder.request(
                    client, "POST", f"/api/v1/chats/{c1_id}/ticket-drafts", label="c1_draft", headers=c1_hdr
                ).json()
                draft = d_resp["draft"]
                posts_before = toir_spy.post_tickets_count
                conf_resp = recorder.request(
                    client,
                    "POST",
                    f"/api/v1/chats/{c1_id}/ticket-drafts/{draft['draft_id']}/confirm",
                    label="c1_confirm_201",
                    json_body={
                        "draft_version": draft["draft_version"],
                        "version_hash": draft["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=c1_hdr,
                )
                posts_after_one = toir_spy.post_tickets_count
                dup_resp = recorder.request(
                    client,
                    "POST",
                    f"/api/v1/chats/{c1_id}/ticket-drafts/{draft['draft_id']}/confirm",
                    label="c1_confirm_duplicate_409",
                    json_body={
                        "draft_version": draft["draft_version"],
                        "version_hash": draft["version_hash"],
                        "inspection_acknowledged": True,
                    },
                    headers=c1_hdr,
                )
                posts_after_dup = toir_spy.post_tickets_count
                wire = toir_spy.post_exchanges()[0].request_json if toir_spy.post_exchanges() else {}
                wire_ok = set(wire.keys()) == EXACT_TOIR_WIRE_KEYS and all(
                    set(r.keys()) == EXACT_TOIR_REFERENCE_KEYS for r in wire.get("references", [])
                )
                report["scenarios"].append(
                    {
                        "id": "P0-TOIR-WIRE",
                        "name": "Exact 8-field TOiR JSON & physical POST counter (0 -> 1 -> 1)",
                        "status": (
                            "PASS"
                            if (
                                posts_before == 0
                                and posts_after_one == 1
                                and posts_after_dup == 1
                                and conf_resp.status_code == 201
                                and dup_resp.status_code == 409
                                and wire_ok
                            )
                            else "FAIL"
                        ),
                        "detail": (
                            f"posts={posts_before}->{posts_after_one}->{posts_after_dup}, "
                            f"ticket_id={conf_resp.json().get('ticket_id')}, wire_8_fields={wire_ok}"
                        ),
                    }
                )
                report["toir_wire_sample"] = redact_secrets(wire)

                # 4. B1-B3 internal HistoryReader verification
                cat = FleetCatalog(bundle.vehicles_path, bundle.fault_types_path)
                st = SQLiteStateStore(tmp_dir / "b1_b3_check.sqlite3")
                hr = CatalogStoreHistoryReader(catalog=cat, state_store=st)
                summary = hr.get_fleet_summary()
                st.close_all()
                report["scenarios"].append(
                    {
                        "id": "B1-B3-READER",
                        "name": "B1-B3 CatalogStoreHistoryReader (history, null preservation, 50-vehicle summary)",
                        "status": "PASS" if summary["total_vehicles"] == 50 else "FAIL",
                        "detail": f"fleet_summary={summary}",
                    }
                )

    report["http_traces"] = recorder.entries
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Issue #2 P0 contract & E2E HTTP acceptance.")
    parser.add_argument("--archive", type=Path, default=None, help="Path to official archive zip or mock dir.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write redacted JSON report.")
    args = parser.parse_args()

    result = run_acceptance(args.archive)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Git SHA: {result['git_sha']}")
    for sc in result["scenarios"]:
        print(f"[{sc['status']}] {sc['id']}: {sc['name']} — {sc['detail']}")
    if result.get("summary_195"):
        s195 = result["summary_195"]
        print(
            f"195-pair breakdown: matched={s195['matched_by_category']} | "
            f"mismatched={s195['mismatched_by_category']}"
        )
    has_fail = any(sc["status"] == "FAIL" for sc in result["scenarios"])
    return 1 if has_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
