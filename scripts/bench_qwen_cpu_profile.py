"""Reproducible local CLI benchmark for Qwen3.5-4B CPU latency profiles (Issue #2).

Distinguishes:
  1. Observed InstaBox G1 F02 failure (`NON_ACTIONABLE_ITEM` x2 -> `extractive_fallback` -> HTTP 200),
     separating `total_prompt_tokens` (4002 / 4057) from `kv_prefill_tokens` (4002 / 571).
  2. Separate synthetic `unclosed_think` regression (NOT the observed InstaBox cause).
  3. Single-call actionable JSON target (synthetic token-rate projection, NOT a live Qwen measurement).

Never touches shared InstaBox, never modifies runtime, never sends real TOiR tickets.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.acceptance.p0_harness import (  # noqa: E402
    discover_official_archive_path,
    load_official_mock_bundle,
)
from tests.acceptance.test_p0_qwen_latency_profile import (  # noqa: E402
    _find_g1_f02_chunk_id,
    _ProfiledQwenStubLLM,
    _run_g1_f02_profile,
)


def _run_scenario(
    *,
    name: str,
    kind: str,
    bundle: Any,
    llm: _ProfiledQwenStubLLM,
    context_window: int,
    max_tokens: int,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"dm_qwen_bench_{name}_") as td:
        diag, attempts, toir_posts = _run_g1_f02_profile(
            tmp_path=Path(td),
            bundle=bundle,
            llm=llm,
            db_name="bench.sqlite3",
            context_window=context_window,
            max_tokens=max_tokens,
        )
    dj = diag.json()
    step_kinds = [a.step_kind for a in attempts]
    ver_errors = [a.error_code for a in attempts if a.step_kind == "evidence_verification" and not a.succeeded]
    return {
        "scenario": name,
        "kind": kind,
        "http_status": diag.status_code,
        "state": dj.get("state"),
        "manual_checks_count": len((dj.get("sections") or {}).get("manual_checks") or []),
        "citations_count": len((dj.get("sections") or {}).get("citations") or []),
        "llm_calls": len(llm.calls),
        "retry_corrections": step_kinds.count("retry_correction"),
        "verifier_error_codes": ver_errors,
        "fallback_used": "fallback_execution" in step_kinds,
        "http_exposes_fallback_used": "fallback_used" in dj,
        "toir_posts": toir_posts,
        "projected_cpu_seconds_synthetic": round(sum(c.projected_cpu_s for c in llm.calls), 2),
        "calls": [
            {
                "call": c.call_index,
                "total_prompt_tokens": c.total_prompt_tokens,
                "kv_prefill_tokens": c.kv_prefill_tokens,
                "completion_tokens": c.completion_tokens_reported,
                "projected_cpu_s_synthetic": c.projected_cpu_s,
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
    non_actionable_json = json.dumps(
        {
            "summary": "Обнаружен признак снижения давления масла в системе смазки ЯМЗ-236М2.",
            "manual_checks": [
                {
                    "text": "Давление масла в системе смазки ЯМЗ-236М2 составляет 4,0–7 кгс/см².",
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
    actionable_json = json.dumps(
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
        observed_non_actionable = _run_scenario(
            name="instabox_observed_non_actionable_item",
            kind="reproduces_observed_instabox_g1_f02",
            bundle=bundle,
            llm=_ProfiledQwenStubLLM(
                [
                    (non_actionable_json, 4002, 4002, 1021),
                    (non_actionable_json, 4057, 571, 704),
                ]
            ),
            context_window=8192,
            max_tokens=1024,
        )
        synthetic_unclosed_think = _run_scenario(
            name="synthetic_unclosed_think_regression",
            kind="synthetic_regression_not_observed_instabox_cause",
            bundle=bundle,
            llm=_ProfiledQwenStubLLM(
                [
                    ("<think>Анализирую данные ML по давлению масла ЯМЗ-236М2...", 4002, 4002, 1021),
                    ("<think>Повторная попытка сформировать JSON...", 4057, 571, 704),
                ]
            ),
            context_window=8192,
            max_tokens=1024,
        )
        projected_single_call = _run_scenario(
            name="projected_single_call_actionable_json",
            kind="synthetic_token_rate_projection_not_live_measurement",
            bundle=bundle,
            llm=_ProfiledQwenStubLLM([(actionable_json, 1800, 1800, 320)]),
            context_window=3072,
            max_tokens=512,
        )

    summary = {
        "note": "All CPU seconds are synthetic token-rate projections; live A/B on real Qwen is required.",
        "observed_non_actionable_baseline": observed_non_actionable,
        "synthetic_unclosed_think_regression": synthetic_unclosed_think,
        "projected_single_call_target": projected_single_call,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
