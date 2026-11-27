"""Machine-readable (JSON/CSV) and human-readable (4-table Markdown) economics reporting."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .redaction import TelemetrySanitizer

_SAFE_REPORTING_METRIC_KEY_RE = re.compile(
    r"^(?:"
    r"(?:input|output|embedding|total)_tokens_per_check"
    r"|embedding_tokens_per_search_query"
    r"|index_embedding_tokens"
    r"|token_scale_(?:low|base|high)"
    r"|estimated_fallback_(?:input|output)_tokens"
    r"|observed_tokens_complete"
    r"|total_observed_tokens_exact"
    r")$",
    re.IGNORECASE,
)
_SAFE_TARIFF_ID_VALUE_RE = re.compile(r"^token_api_[a-z0-9_]+$")


def render_human_report_markdown(
    *,
    fleet_report: Mapping[str, Any],
    measured_scenarios: Sequence[Mapping[str, Any]] = (),
    live_local_benchmark: Mapping[str, Any] | None = None,
    title: str = "Digital Mechanic — Full-Cycle Economics & Telemetry Report",
) -> str:
    """Render auditable Markdown report with 4 cost tables separating recurring vs one-time costs."""
    a = fleet_report["assumptions"]
    fx = fleet_report["fx_rub_per_usd"]
    one_time = fleet_report["one_time_ingestion_separate"]
    pg = fleet_report["policy_gate_savings"]

    sec_no = 1

    def _hdr(heading: str) -> str:
        nonlocal sec_no
        out = f"## {sec_no}. {heading}"
        sec_no += 1
        return out

    lines: list[str] = [
        f"# {TelemetrySanitizer.redact_text(title)}",
        "",
        _hdr("Executive Summary & Workload Profile"),
        "",
        (
            f"- **Pricing Config Version:** `{fleet_report['pricing_config_version']}` "
            f"(FX: `{fx:.1f} RUB/USD`, status: `{fleet_report['fx_status']}`)"
        ),
        (
            f"- **Fleet Workload:** `{a['vehicles_count']}` vehicles, 1 check every "
            f"`{a['check_interval_days']:.0f}` days (`{a['monthly_checks_fleet']:.2f}` checks/month, "
            f"`{a['annual_checks_fleet']:.1f}` checks/year), "
            f"`{a['questions_per_check_low']:.0f}–{a['questions_per_check_high']:.0f}` follow-up questions/check "
            f"(base `{a['questions_per_check_base']:.1f}`)."
        ),
        (
            f"- **Outcome Mix:** `{a['share_normal'] * 100:.2f}%` normal / "
            f"`{a['share_anomaly'] * 100:.2f}%` anomaly / `{a['share_check_failed'] * 100:.2f}%` check_failed."
        ),
        (
            f"- **Query Embeddings:** `{a['embedding_mode']}` "
            "(`0` embedding tokens / `$0.00` for lexical BM25+ retrieval)."
        ),
        (
            f"- **Policy Gate Cost Avoidance:** `{pg['llm_calls_avoided_percent']:.1f}%` fewer LLM calls vs "
            f"ungated anomaly flow (`{pg['gated_fleet_weighted_llm_calls_base']:.2f}` vs "
            f"`{pg['ungated_full_anomaly_llm_calls_base']:.2f}` calls/check)."
        ),
        "",
    ]

    if live_local_benchmark is not None:
        lines.extend(
            [
                _hdr("Measured Local Inference Benchmark"),
                "",
                f"- **Mode:** `{TelemetrySanitizer.redact_text(str(live_local_benchmark.get('mode', 'unknown')))}`",
                f"- **Model:** `{TelemetrySanitizer.redact_text(str(live_local_benchmark.get('model', 'unknown')))}`",
                "",
                (
                    "| Scenario | Status | LLM Calls | Observed In/Out Tok | Query Emb Tok | "
                    "Monotonic Duration (ms) | Actual Cost (USD / RUB) | Upper Bound (USD) | Accounting Complete |"
                ),
                "| --- | --- | ---: | --- | ---: | ---: | --- | ---: | :---: |",
            ]
        )
        for sc in live_local_benchmark.get("scenarios", ()):
            c = sc["costs"]
            t = sc["tokens"]
            cnt = sc["counts"]
            act_str = (
                f"${c['total_actual_cost_usd']:.6f} ({c['total_actual_cost_rub']:.4f} RUB)"
                if c["total_actual_cost_usd"] is not None
                else f"UNKNOWN (LB ${c['known_lower_bound_cost_usd']:.6f})"
            )
            ub_str = f"${c['upper_bound_cost_usd']:.6f}" if c["upper_bound_cost_usd"] is not None else "UNKNOWN"
            emb_tok = t["query_embedding_tokens"] if t["query_embedding_tokens"] is not None else "UNKNOWN"
            lines.append(
                f"| `{sc['scenario_kind']}` | `{sc['final_status']}` | {cnt['llm_attempts_dispatched']} | "
                f"{t['observed_input_tokens']} / {t['observed_output_tokens']} | {emb_tok} | "
                f"{sc['timing']['total_duration_ms']} | {act_str} | {ub_str} | "
                f"{'YES' if sc['accounting']['accounting_complete'] else 'NO'} |"
            )
        lines.append("")

    if measured_scenarios:
        lines.extend(
            [
                _hdr("Recorded Scenario Ledger Runs"),
                "",
                (
                    "| Scenario ID | Kind | Mode | Dispatched LLM | Observed Tok (In/Out) | "
                    "Unknown/Partial Att | Actual Cost (USD) | Upper Bound (USD) | Complete |"
                ),
                "| --- | --- | --- | ---: | --- | ---: | --- | --- | :---: |",
            ]
        )
        for sc in measured_scenarios:
            ctx = sc["context"]
            cnt = sc["counts"]
            t = sc["tokens"]
            c = sc["costs"]
            unk_cnt = (
                cnt["partial_usage_attempts"]
                + cnt["unknown_missing_usage_attempts"]
                + cnt["unknown_invalid_usage_attempts"]
            )
            act = f"${c['total_actual_cost_usd']:.6f}" if c["total_actual_cost_usd"] is not None else "UNKNOWN"
            ub = f"${c['upper_bound_cost_usd']:.6f}" if c["upper_bound_cost_usd"] is not None else "UNKNOWN"
            lines.append(
                f"| `{ctx['scenario_id']}` | `{sc['scenario_kind']}` | `{ctx['data_mode']}` | "
                f"{cnt['llm_attempts_dispatched']} | {t['observed_input_tokens']} / {t['observed_output_tokens']} | "
                f"{unk_cnt} | {act} | {ub} | {'YES' if sc['accounting']['accounting_complete'] else 'NO'} |"
            )
        lines.append("")

    # Table 1: Per-step breakdown for a full anomaly workflow
    local_anom = fleet_report["single_anomaly_scenario_by_tariff_base"][0]
    lines.extend(
        [
            _hdr("Per-Step Breakdown — Full Anomaly Scenario (Base)"),
            "",
            (
                "| Stage | Step Description | Expected Calls | Input Tokens | Output Tokens | "
                "Embedding Tokens | Latency (ms) | Marginal Cost (USD) | Cost (RUB) |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for st in local_anom["step_breakdown"]:
        lines.append(
            f"| `{st['stage']}` | {st['label']} | {st['expected_calls']:.2f} | "
            f"{st['input_tokens']:.0f} | {st['output_tokens']:.0f} | {st['embedding_tokens']:.0f} | "
            f"{st['latency_ms']:.0f} | ${st['duty_cycle_or_var_cost_usd']:.6f} | "
            f"{st['duty_cycle_or_var_cost_rub']:.4f} RUB |"
        )
    lines.extend(
        [
            (
                f"| **TOTAL** | **Full anomaly scenario (incl. retries)** | "
                f"**{local_anom['expected_llm_calls_per_check']:.2f} LLM** | "
                f"**{local_anom['input_tokens_per_check']:.0f}** | "
                f"**{local_anom['output_tokens_per_check']:.0f}** | "
                f"**{local_anom['embedding_tokens_per_check']:.0f}** | "
                f"**{local_anom['total_latency_ms_per_check']:.0f}** | "
                f"**${local_anom['duty_cycle_marginal_llm_usd']:.6f}** | "
                f"**{local_anom['recurring_per_check_rub']:.2f} RUB** |"
            ),
            "",
        ]
    )

    # Table 2: Recurring fleet operating cost across deployment tariffs
    lines.extend(
        [
            _hdr("Recurring Fleet Operating Cost — 50 Vehicles Biweekly + 2–3 Questions/Check"),
            "",
            (
                "| Deployment Profile | Tariff Status | External Egress | "
                "Per Check (Low / Base / High, USD) | Per Vehicle / Mo (Low / Base / High, RUB) | "
                "Fleet Monthly (Low / Base / High, USD) | Fleet Monthly Base (RUB) |"
            ),
            "| --- | --- | :---: | --- | --- | --- | ---: |",
        ]
    )
    for item in fleet_report["recurring_fleet_costs_by_tariff"]:
        rs = item["range_summary"]
        eg = "REQUIRED" if item["requires_external_egress_clearance"] else "Local / Safe"
        pc = f"${rs['per_check_usd'][0]:.4f} / ${rs['per_check_usd'][1]:.4f} / ${rs['per_check_usd'][2]:.4f}"
        pv = (
            f"{rs['per_vehicle_month_rub'][0]:.1f} / {rs['per_vehicle_month_rub'][1]:.1f} / "
            f"{rs['per_vehicle_month_rub'][2]:.1f} RUB"
        )
        fm = (
            f"${rs['monthly_fleet_usd'][0]:.2f} / ${rs['monthly_fleet_usd'][1]:.2f} / "
            f"${rs['monthly_fleet_usd'][2]:.2f}"
        )
        lines.append(
            f"| {item['display_name']} | `{item['tariff_status']}` | {eg} | "
            f"{pc} | {pv} | {fm} | {rs['monthly_fleet_rub'][1]:.2f} RUB |"
        )
    lines.append("")

    # Table 3: Separate one-time corpus ingestion, OCR, indexing & storage cost line
    lines.extend(
        [
            _hdr("One-Time PDF Ingestion, OCR, Indexing & Initial Storage (Separate from Recurring)"),
            "",
            f"- **Corpus:** {one_time['corpus_description']}",
            (
                f"- **Index Mode:** `{one_time['retrieval_index_mode']}` "
                f"(`index_embedding_tokens = {one_time['index_embedding_tokens']}`, `$0.00` embedding cost)"
            ),
            f"- **OCR Measurement Status:** `{one_time['ocr_measurement_status']}`",
            "",
            (
                "| Band | Native Parse CPU (min) | OCR CPU (min) | Compute Cost (USD) | "
                "Embedding Cost (USD) | Initial Storage/Setup (USD) | "
                "Total One-Time (USD / RUB) | Info: 12-mo Amort / Mo (USD) |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for band in ("low", "base", "high"):
        b = one_time["bands"][band]
        lines.append(
            f"| `{band}` | {b['native_parse_cpu_minutes']:.1f} | {b['ocr_cpu_minutes']:.1f} | "
            f"${b['compute_cost']:.4f} | ${b['embedding_cost']:.4f} | ${b['storage_and_setup_cost']:.2f} | "
            f"${b['total_one_time_usd']:.2f} ({b['total_one_time_rub']:.2f} RUB) | "
            f"${b['informational_12m_amort_per_month_usd']:.4f} |"
        )
    lines.append("")

    # Table 4: 7-Day Demonstration Stand TCO
    lines.extend(
        [
            _hdr("7-Day Demonstration Stand TCO (168h, 100 Checks; Recurring vs One-Time Separated)"),
            "",
            (
                "| Deployment Profile | Tariff Status | Recurring 7d (USD / RUB) | "
                "One-Time Ingest (USD) | Combined 7d + One-Time (USD / RUB) |"
            ),
            "| --- | --- | --- | ---: | --- |",
        ]
    )
    for row in fleet_report["stand_7day_tco"]:
        lines.append(
            f"| {row['display_name']} | `{row['tariff_status']}` | "
            f"${row['recurring_7d_usd']:.2f} ({row['recurring_7d_rub']:.2f} RUB) | "
            f"${row['one_time_ingest_separate_usd']:.2f} | "
            f"${row['combined_7d_plus_onetime_usd']:.2f} ({row['combined_7d_plus_onetime_rub']:.2f} RUB) |"
        )
    lines.extend(
        [
            "",
            _hdr("Accounting Policy & Disclosures"),
            "",
            (
                "- **External Token APIs:** Provisional parametric sensitivity bands only; "
                "live external transmission of technical manuals requires explicit opt-in and authorization."
            ),
            (
                "- **Pre-Call Token Estimates:** Script-aware heuristic and calibrated estimates "
                "are not provable upper bounds without a matching exact tokenizer."
            ),
            (
                "- **Unknown Usage Policy:** Attempts with missing/invalid provider usage or missing tariffs "
                "are reported as `UNKNOWN` (`null` in JSON) with conservative upper-bound exposure, "
                "never coerced to `0`."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def write_fleet_csv(fleet_report: Mapping[str, Any], out_path: Path | str) -> Path:
    """Write flat CSV table of recurring fleet costs across tariffs and low/base/high bands."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "tariff_id",
        "display_name",
        "billing_mode",
        "tariff_status",
        "requires_external_egress_clearance",
        "band",
        "monthly_checks",
        "expected_llm_calls_per_check",
        "input_tokens_per_check",
        "output_tokens_per_check",
        "embedding_tokens_per_check",
        "llm_latency_ms_per_check",
        "llm_variable_per_check_usd",
        "query_embedding_per_check_usd",
        "llm_fixed_compute_monthly_usd",
        "infra_hosting_storage_monthly_usd",
        "recurring_per_check_usd",
        "recurring_per_check_rub",
        "recurring_per_vehicle_month_usd",
        "recurring_per_vehicle_month_rub",
        "recurring_monthly_fleet_usd",
        "recurring_monthly_fleet_rub",
        "recurring_annual_fleet_usd",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for item in fleet_report["recurring_fleet_costs_by_tariff"]:
            for band in ("low", "base", "high"):
                writer.writerow(item["bands"][band])
    return path


def write_json_artifact(data: Mapping[str, Any], out_path: Path | str) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sanitized = _sanitize_artifact_value(data)
    path.write_text(json.dumps(sanitized, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _sanitize_artifact_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return TelemetrySanitizer.redact_text(value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if TelemetrySanitizer.is_forbidden_content_key(key_str):
                out[key_str] = (
                    TelemetrySanitizer.REDACTED
                    if TelemetrySanitizer.is_secret_key(key_str)
                    else TelemetrySanitizer.STRIPPED_CONTENT
                )
            elif TelemetrySanitizer.is_secret_key(key_str):
                if key_str.lower() == "tokens" and isinstance(item, Mapping):
                    out[key_str] = _sanitize_artifact_value(item)
                elif _SAFE_REPORTING_METRIC_KEY_RE.match(key_str) and (
                    item is None or isinstance(item, (bool, int, float))
                ):
                    out[key_str] = item
                else:
                    out[key_str] = TelemetrySanitizer.REDACTED
            elif key_str.lower() == "tariff_id" and isinstance(item, str) and _SAFE_TARIFF_ID_VALUE_RE.match(item):
                out[key_str] = item
            else:
                out[key_str] = _sanitize_artifact_value(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_sanitize_artifact_value(item) for item in value]
    return value
