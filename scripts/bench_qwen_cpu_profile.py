"""Reproducible local CLI benchmark for Qwen3.5-4B CPU latency profile (Issue #2).

Compares the InstaBox 180s baseline (2 calls: unclosed <think> at 1021 tok + repair retry
at 704 tok -> silent extractive_fallback with HTTP 200) against the proposed single-call
non-thinking + tight-context profile (~44s projected on Qwen3.5-4B CPU).

Never touches shared InstaBox, never modifies runtime, never sends real TOiR tickets.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.api import create_app  # noqa: E402
from backend.state_store import SQLiteStateStore  # noqa: E402
from tests.acceptance.p0_harness import (  # noqa: E402
    PhysicalMockMLWrapper,
    PhysicalMockTOiRWrapper,
    discover_official_archive_path,
    load_official_mock_apps,
    load_official_mock_bundle,
    run_local_uvicorn,
)
from tests.acceptance.test_p0_qwen_latency_profile import (  # noqa: E402
    _find_g1_f02_chunk_id,
    _make_settings,
    _ProfiledQwenStubLLM,
    _start_chat,
)


def _run_scenario(
    *,
    name: str,
    bundle: Any,
    llm: _ProfiledQwenStubLLM,
    context_window: int,
    max_tokens: int,
) -> dict[str, Any]:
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

    with tempfile.TemporaryDirectory(prefix=f"dm_qwen_bench_{name}_") as td:
        tmp_dir = Path(td)
        db_path = tmp_dir / "bench.sqlite3"
        with (
            run_local_uvicorn(ml_spy, health_path="/health") as ml_url,
            run_local_uvicorn(toir_spy, health_path="/health") as toir_url,
        ):
            cfg = _make_settings(
                tmp_dir=tmp_dir,
                bundle=bundle,
                ml_url=ml_url,
                toir_url=toir_url,
                db_path=db_path,
                context_window=context_window,
                max_tokens=max_tokens,
            )
            app = create_app(settings=cfg, llm_provider=llm)
            with (
                run_local_uvicorn(app, health_path="/api/v1/health") as app_url,
                httpx.Client(base_url=app_url, timeout=20.0, trust_env=False) as client,
            ):
                cid, hdr = _start_chat(client)
                client.post(
                    f"/api/v1/chats/{cid}/select",
                    json={"vehicle_id": g1_pair.vehicle_id, "session_id": g1_pair.session_id},
                    headers=hdr,
                )
                diag = client.post(f"/api/v1/chats/{cid}/diagnose", headers=hdr)
                dj = diag.json()

        store = SQLiteStateStore(db_path)
        attempts = store.list_attempts()
        store.close_all()
        step_kinds = [a.step_kind for a in attempts]
        return {
            "scenario": name,
            "http_status": diag.status_code,
            "state": dj.get("state"),
            "manual_checks_count": len((dj.get("sections") or {}).get("manual_checks") or []),
            "citations_count": len((dj.get("sections") or {}).get("citations") or []),
            "llm_calls": len(llm.calls),
            "retry_corrections": step_kinds.count("retry_correction"),
            "fallback_used": "fallback_execution" in step_kinds,
            "http_exposes_fallback_used": "fallback_used" in dj,
            "toir_posts": toir_spy.post_tickets_count,
            "projected_cpu_seconds": round(sum(c.projected_cpu_s for c in llm.calls), 2),
            "calls": [
                {
                    "call": c.call_index,
                    "prompt_tokens": c.prompt_tokens_reported,
                    "completion_tokens": c.completion_tokens_reported,
                    "projected_cpu_s": c.projected_cpu_s,
                    "has_repair_suffix": c.has_repair_suffix,
                }
                for c in llm.calls
            ],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Qwen3.5-4B CPU latency profiles locally.")
    parser.add_argument("--archive", type=Path, default=None, help="Path to official archive zip or mock dir.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    archive = args.archive or discover_official_archive_path()
    if archive is None or not archive.exists():
        print("BLOCKED: Official archive not found. Set DM_OFFICIAL_ARCHIVE_PATH.", file=sys.stderr)
        return 2

    chunk_id = _find_g1_f02_chunk_id()
    grounded_json = json.dumps(
        {
            "summary": (
                "По данным ML зафиксировано подозрение на низкое давление масла (F02) "
                "на двигателе ЯМЗ-236М2; требуется проверка давления по руководству."
            ),
            "manual_checks": [
                {
                    "text": (
                        "На прогретом двигателе ЯМЗ-236М2 проверить давление масла в системе смазки: "
                        "на номинальной частоте вращения давление составляет 4,0–7 кгс/см², "
                        "на минимальной частоте холостого хода не менее 1,0 кгс/см²."
                    ),
                    "chunk_ids": [chunk_id],
                }
            ],
            "manual_repair_actions": [],
            "engineering_hypotheses": [],
            "limitations": [],
            "cited_chunk_ids": [chunk_id],
        },
        ensure_ascii=False,
    )

    with load_official_mock_bundle(archive) as bundle:
        baseline = _run_scenario(
            name="instabox_baseline_unclosed_think",
            bundle=bundle,
            llm=_ProfiledQwenStubLLM(
                [
                    ("<think>Анализирую данные ML по давлению масла ЯМЗ-236М2...", 4002, 1021),
                    ("<think>Повторная попытка сформировать JSON...", 571, 704),
                ]
            ),
            context_window=8192,
            max_tokens=1024,
        )
        optimized = _run_scenario(
            name="proposed_non_thinking_tight_ctx",
            bundle=bundle,
            llm=_ProfiledQwenStubLLM([(grounded_json, 1800, 320)]),
            context_window=3072,
            max_tokens=512,
        )

    speedup = round(baseline["projected_cpu_seconds"] / max(0.1, optimized["projected_cpu_seconds"]), 2)
    summary = {
        "baseline": baseline,
        "optimized": optimized,
        "projected_speedup_x": speedup,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
