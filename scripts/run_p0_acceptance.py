"""Standalone CLI runner for Issue #2 P0 contract & end-to-end HTTP acceptance.

Supports explicit `fixture` vs `official` index modes via `--mode`, `--index-dir`, and
`DM_OFFICIAL_INDEX_DIR`. Launches official Mock ML and Mock TOiR from the local permitted
archive (never stored in Git), wires the real FastAPI app over local loopback HTTP against
a temporary SQLite DB, records all quote-free mismatches, and emits redacted HTTP traces.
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
    OFFICIAL_CORPUS_TOTAL_PAGES,
    HttpTraceRecorder,
    PhysicalMockMLWrapper,
    PhysicalMockTOiRWrapper,
    build_safe_mismatch_record,
    discover_official_archive_path,
    inspect_index_dir,
    load_official_mock_apps,
    load_official_mock_bundle,
    redact_secrets,
    resolve_index_dir,
    run_local_uvicorn,
)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _flush_report(report: dict[str, Any], output_json: Path | None) -> None:
    """Atomically write the redacted JSON report so partial results are never lost."""
    if output_json is None:
        return
    output_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_json.with_suffix(output_json.suffix + ".tmp")
    tmp_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(output_json)


def run_acceptance(
    *,
    archive_path: Path | None = None,
    index_dir: Path | None = None,
    mode: str = "auto",
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Execute live local HTTP P0 acceptance checks and return a structured report dict."""
    resolved_archive = archive_path or discover_official_archive_path()
    report: dict[str, Any] = {
        "git_sha": _git_sha(),
        "requested_mode": mode,
        "effective_mode": mode,
        "archive_found": resolved_archive is not None and resolved_archive.exists(),
        "index_verification": {},
        "scenarios": [],
        "optional_checks": [],
        "summary_195": {},
        "http_traces": [],
    }
    if resolved_archive is None or not resolved_archive.exists():
        report["scenarios"].append(
            {
                "id": "P0-ARCHIVE",
                "name": "Load official 195-pair archive & Mock ML/TOiR",
                "status": "BLOCKED",
                "detail": "Set DM_OFFICIAL_ARCHIVE_PATH or DM_OFFICIAL_MOCK_DIR.",
            }
        )
        _flush_report(report, output_json)
        return report

    try:
        resolved_index_dir, effective_mode = resolve_index_dir(index_dir, mode=mode)
    except FileNotFoundError as exc:
        report["scenarios"].append(
            {
                "id": "P0-INDEX",
                "name": "Resolve official corpus index directory",
                "status": "BLOCKED",
                "detail": str(exc),
            }
        )
        _flush_report(report, output_json)
        return report

    report["effective_mode"] = effective_mode
    idx_info = inspect_index_dir(resolved_index_dir)
    report["index_verification"] = idx_info.to_dict()

    if effective_mode == "official":
        idx_ok = idx_info.is_official_complete
        report["scenarios"].append(
            {
                "id": "P0-INDEX-OFFICIAL",
                "name": f"Official corpus integrity & manifest check (6 SHA-256 & {OFFICIAL_CORPUS_TOTAL_PAGES} pages)",
                "status": "PASS" if idx_ok else "FAIL",
                "detail": (
                    f"integrity_verified={idx_info.integrity_verified}, "
                    f"matched_sha={idx_info.matched_sha_count}/6, "
                    f"manifest_pages={idx_info.manifest_total_pages}, "
                    f"docs_pages_sum={idx_info.documents_pages_sum}, "
                    f"total_chunks={idx_info.total_chunks}, "
                    f"indexed_unique_pages={idx_info.indexed_unique_pages}"
                ),
            }
        )
    else:
        report["scenarios"].append(
            {
                "id": "P0-INDEX-FIXTURE",
                "name": "Fixture index mode (non-official partial coverage)",
                "status": "FIXTURE_PARTIAL",
                "detail": (
                    f"index_version={idx_info.index_version}, matched_official_sha={idx_info.matched_sha_count}/6, "
                    f"total_chunks={idx_info.total_chunks}; full official 195-pair PASS is NOT claimed in fixture mode."
                ),
            }
        )

    recorder = HttpTraceRecorder()

    with (
        load_official_mock_bundle(resolved_archive) as bundle,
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
                dm_index_dir=str(resolved_index_dir),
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
                # 1. Health & optional B1-B3 HTTP capability probe (separate from mandatory P0)
                health = recorder.request(client, "GET", "/api/v1/health", label="health").json()
                caps = health.get("capabilities", {})
                b1_b3_http_status = (
                    "PASS"
                    if (caps.get("history_enabled") and caps.get("b3_fleet_enabled"))
                    else "OPTIONAL_NOT_MOUNTED"
                )
                report["optional_checks"].append(
                    {
                        "id": "B1-B3-HTTP",
                        "name": "Optional B1-B3 HTTP history/fleet endpoints mounted",
                        "status": b1_b3_http_status,
                        "detail": f"capabilities={caps}",
                    }
                )

                # 2. All 195 official pairs via real local HTTP (save ALL safe mismatches, zero manual quotes)
                matched_by_cat: Counter[str] = Counter()
                mismatched_by_cat: Counter[str] = Counter()
                mismatches_by_observed: Counter[str] = Counter()
                mismatches_by_cause: Counter[str] = Counter()
                all_mismatches: list[dict[str, Any]] = []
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
                        rec = build_safe_mismatch_record(exp, d_resp)
                        mismatches_by_observed[rec["observed_divergence"]] += 1
                        mismatches_by_cause[rec["suspected_cause"]] += 1
                        all_mismatches.append(rec)

                total_matched = sum(matched_by_cat.values())
                total_mismatched = sum(mismatched_by_cat.values())
                report["summary_195"] = {
                    "mode": effective_mode,
                    "total_pairs": len(bundle.expectations),
                    "matched": total_matched,
                    "mismatched": total_mismatched,
                    "matched_by_category": dict(matched_by_cat),
                    "mismatched_by_category": dict(mismatched_by_cat),
                    "mismatches_by_observed": dict(mismatches_by_observed),
                    "mismatches_by_cause": dict(mismatches_by_cause),
                    "physical_toir_posts_during_195": toir_spy.post_tickets_count,
                    "mismatches": all_mismatches,
                }

                has_control_or_unexpected_fail = (
                    mismatches_by_cause.get("control_policy_mismatch", 0) > 0
                    or mismatches_by_cause.get("other_state_mismatch", 0) > 0
                    or toir_spy.post_tickets_count != 0
                )
                if effective_mode == "official":
                    p0_195_status = (
                        "PASS"
                        if (
                            total_mismatched == 0
                            and idx_info.is_official_complete
                            and toir_spy.post_tickets_count == 0
                        )
                        else "FAIL"
                    )
                elif has_control_or_unexpected_fail:
                    p0_195_status = "FAIL"
                else:
                    # Never claim full official PASS in fixture mode.
                    p0_195_status = "FIXTURE_PARTIAL"

                report["scenarios"].append(
                    {
                        "id": "P0-195",
                        "name": f"All 195 official pairs via real HTTP ({effective_mode} mode)",
                        "status": p0_195_status,
                        "detail": (
                            f"{total_matched}/195 matched, {total_mismatched}/195 diverged "
                            f"(observed={dict(mismatches_by_observed)}, cause={dict(mismatches_by_cause)}), "
                            f"TOiR POSTs={toir_spy.post_tickets_count}"
                        ),
                    }
                )
                # Persist full 195-pair summary immediately so later stage failures never lose it.
                report["http_traces"] = list(recorder.entries)
                _flush_report(report, output_json)

                # 3. Sample full C1 trace (control good+0.85 -> 201 TKT-0001 -> duplicate 409)
                # Guard every HTTP status and JSON key so missing draft / 409 records an explicit FAIL without crashing.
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
                c1_chat_resp = recorder.request(client, "POST", "/api/v1/chats", label="c1_create_chat")
                c1_raw = c1_chat_resp.json() if c1_chat_resp.status_code == 201 else {}
                c1_id = str(c1_raw.get("chat_id", ""))
                c1_hdr = {"X-Chat-Token": str(c1_raw.get("chat_token", ""))}

                c1_sel_resp = recorder.request(
                    client,
                    "POST",
                    f"/api/v1/chats/{c1_id}/select",
                    label="c1_select",
                    json_body={"vehicle_id": g1_pair.vehicle_id, "session_id": g1_pair.session_id},
                    headers=c1_hdr,
                )
                c1_diag_resp = recorder.request(
                    client, "POST", f"/api/v1/chats/{c1_id}/diagnose", label="c1_diagnose", headers=c1_hdr
                )
                c1_diag_json = (
                    c1_diag_resp.json()
                    if c1_diag_resp.headers.get("content-type", "").startswith("application/json")
                    else {}
                )
                c1_draft_resp = recorder.request(
                    client, "POST", f"/api/v1/chats/{c1_id}/ticket-drafts", label="c1_draft", headers=c1_hdr
                )
                c1_draft_json = (
                    c1_draft_resp.json()
                    if c1_draft_resp.headers.get("content-type", "").startswith("application/json")
                    else {}
                )
                draft = c1_draft_json.get("draft") if isinstance(c1_draft_json, dict) else None

                if (
                    c1_chat_resp.status_code != 201
                    or c1_sel_resp.status_code != 200
                    or c1_diag_resp.status_code != 200
                    or c1_draft_resp.status_code != 200
                    or not isinstance(draft, dict)
                    or not draft.get("draft_id")
                ):
                    report["scenarios"].append(
                        {
                            "id": "P0-TOIR-WIRE",
                            "name": "Exact 8-field TOiR JSON & physical POST counter (0 -> 1 -> 1)",
                            "status": "FAIL",
                            "detail": (
                                f"C1 draft unavailable: select_http={c1_sel_resp.status_code}, "
                                f"diagnose_http={c1_diag_resp.status_code}, "
                                f"diagnose_state={c1_diag_json.get('state')}, "
                                f"draft_http={c1_draft_resp.status_code}, "
                                f"draft_error_code={c1_draft_json.get('code')}, "
                                f"toir_posts={toir_spy.post_tickets_count}"
                            ),
                        }
                    )
                    report["toir_wire_sample"] = None
                else:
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
                    conf_json = (
                        conf_resp.json()
                        if conf_resp.headers.get("content-type", "").startswith("application/json")
                        else {}
                    )
                    wire = toir_spy.post_exchanges()[0].request_json if toir_spy.post_exchanges() else {}
                    wire_ok = (
                        isinstance(wire, dict)
                        and set(wire.keys()) == EXACT_TOIR_WIRE_KEYS
                        and all(
                            isinstance(r, dict) and set(r.keys()) == EXACT_TOIR_REFERENCE_KEYS
                            for r in wire.get("references", [])
                        )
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
                                f"confirm_http={conf_resp.status_code}, dup_http={dup_resp.status_code}, "
                                f"ticket_id={conf_json.get('ticket_id')}, wire_8_fields={wire_ok}"
                            ),
                        }
                    )
                    report["toir_wire_sample"] = redact_secrets(wire)

                report["http_traces"] = list(recorder.entries)
                _flush_report(report, output_json)

                # 4. B1-B3 internal HistoryReader verification (optional criteria)
                cat = FleetCatalog(bundle.vehicles_path, bundle.fault_types_path)
                st = SQLiteStateStore(tmp_dir / "b1_b3_check.sqlite3")
                hr = CatalogStoreHistoryReader(catalog=cat, state_store=st)
                summary = hr.get_fleet_summary()
                st.close_all()
                report["optional_checks"].append(
                    {
                        "id": "B1-B3-READER",
                        "name": "B1-B3 CatalogStoreHistoryReader (history, null preservation, 50-vehicle summary)",
                        "status": "PASS" if summary["total_vehicles"] == 50 else "FAIL",
                        "detail": f"fleet_summary={summary}",
                    }
                )

    report["http_traces"] = recorder.entries
    _flush_report(report, output_json)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Issue #2 P0 contract & E2E HTTP acceptance.")
    parser.add_argument("--archive", type=Path, default=None, help="Path to official archive zip or mock dir.")
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Manual index directory (overrides DM_OFFICIAL_INDEX_DIR / fixtures/index).",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "fixture", "official"),
        default="auto",
        help="Index mode: 'fixture' (partial), 'official' (6 SHA-256 & 1743 pages), or 'auto'.",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to write redacted JSON report.")
    args = parser.parse_args()

    result = run_acceptance(
        archive_path=args.archive,
        index_dir=args.index_dir,
        mode=args.mode,
        output_json=args.output_json,
    )

    print(f"Git SHA: {result['git_sha']} | mode={result['effective_mode']}")
    for sc in result["scenarios"]:
        print(f"[{sc['status']}] {sc['id']}: {sc['name']} — {sc['detail']}")
    for opt in result["optional_checks"]:
        print(f"[OPTIONAL:{opt['status']}] {opt['id']}: {opt['name']} — {opt['detail']}")
    if result.get("summary_195"):
        s195 = result["summary_195"]
        print(
            f"195-pair breakdown: matched={s195['matched_by_category']} | "
            f"mismatched={s195['mismatched_by_category']} | "
            f"observed={s195['mismatches_by_observed']} | "
            f"cause={s195['mismatches_by_cause']} | "
            f"saved_mismatch_records={len(s195['mismatches'])}"
        )
    has_fail = any(sc["status"] == "FAIL" for sc in result["scenarios"])
    has_blocked = any(sc["status"] == "BLOCKED" for sc in result["scenarios"])
    if has_fail:
        return 1
    if has_blocked:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
