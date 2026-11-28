"""Machine-readable (JSON/CSV) and human-readable (4-table Markdown) economics reporting."""

from __future__ import annotations

import csv
import json
import re
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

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
            f"`{a['check_interval_days']:.0f}` days (`{a.get('nominal_checks_per_vehicle_per_year', 26)}` nominal "
            f"biweekly checks/vehicle/year -> `{a.get('nominal_annual_checks_fleet', a['vehicles_count'] * 26)}` "
            f"nominal / `{a['annual_checks_fleet']:.1f}` calendar-year checks/year; "
            f"`{a['monthly_checks_fleet']:.2f}` checks/month), "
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
            _hdr("Recurring Fleet Operating Cost — 50 Vehicles Biweekly (26/yr) + 2–3 Questions/Check"),
            "",
            (
                "| Deployment Profile | Tariff Status | External Egress | "
                "Per Check (Low / Base / High, USD) | Per Vehicle / Mo (Low / Base / High, RUB) | "
                "Fleet Monthly (Low / Base / High, USD) | Fleet Annual Base (USD / RUB) |"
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
        ann_usd = rs.get("annual_fleet_usd", [0.0, item["bands"]["base"]["recurring_annual_fleet_usd"], 0.0])[1]
        ann_rub = rs.get("annual_fleet_rub", [0.0, item["bands"]["base"]["recurring_annual_fleet_rub"], 0.0])[1]
        lines.append(
            f"| {item['display_name']} | `{item['tariff_status']}` | {eg} | "
            f"{pc} | {pv} | {fm} | ${ann_usd:.2f} ({ann_rub:.2f} RUB) |"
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
        "recurring_annual_fleet_rub",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for item in fleet_report["recurring_fleet_costs_by_tariff"]:
            for band in ("low", "base", "high"):
                writer.writerow(item["bands"][band])
    return path


def _excel_col_letter(idx: int) -> str:
    """Convert 1-based column index to Excel column letters (A, B, ..., AA)."""
    out = ""
    n = idx
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out


def _render_sheet_xml(rows: Sequence[Sequence[Any]]) -> str:
    row_chunks: list[str] = []
    for r_idx, row in enumerate(rows, start=1):
        cell_chunks: list[str] = []
        for c_idx, raw_val in enumerate(row, start=1):
            ref = f"{_excel_col_letter(c_idx)}{r_idx}"
            if raw_val is None:
                cell_chunks.append(f'<c r="{ref}" t="inlineStr"><is><t>UNKNOWN</t></is></c>')
            elif isinstance(raw_val, bool):
                cell_chunks.append(f'<c r="{ref}" t="inlineStr"><is><t>{"TRUE" if raw_val else "FALSE"}</t></is></c>')
            elif isinstance(raw_val, (int, float)):
                cell_chunks.append(f'<c r="{ref}"><v>{raw_val}</v></c>')
            else:
                safe_txt = xml_escape(TelemetrySanitizer.redact_text(str(raw_val)))
                cell_chunks.append(f'<c r="{ref}" t="inlineStr"><is><t>{safe_txt}</t></is></c>')
        row_chunks.append(f'<row r="{r_idx}">{"".join(cell_chunks)}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(row_chunks)}</sheetData>'
        "</worksheet>"
    )


def write_economics_xlsx(report: Mapping[str, Any], out_path: Path | str) -> Path:
    """Write a pure-stdlib 4-sheet OpenXML XLSX workbook (Scenario, Per-Step, Indexing, Fleet 50/26)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fleet_report = report["fleet_report"]
    t1 = report["table_1_full_scenario_cost"]
    t2 = report["table_2_per_step_breakdown"]
    one_time = report["table_3_one_time_indexing_cost"]
    a = fleet_report["assumptions"]

    sheet1_rows: list[list[Any]] = [
        [
            "scenario_id",
            "path_status",
            "total_steps",
            "succeeded_steps",
            "failed_steps",
            "llm_calls",
            "succeeded_llm_calls",
            "failed_llm_calls",
            "retry_calls",
            "prompt_tokens_total",
            "completion_tokens_total",
            "query_embedding_tokens",
            "query_embedding_cost_usd",
            "known_succeeded_cost_usd",
            "known_failed_cost_usd",
            "known_lower_bound_cost_usd",
            "total_actual_cost_usd",
            "total_actual_cost_rub",
            "accounting_complete",
        ]
    ]
    for sc in t1.get("recorded_scenarios", ()):
        sheet1_rows.append(
            [
                sc.get("scenario_id"),
                sc.get("scenario_path_status", "unknown"),
                sc.get("total_steps"),
                sc.get("succeeded_steps_count"),
                sc.get("failed_steps_count"),
                sc.get("llm_calls_count"),
                sc.get("succeeded_llm_calls_count"),
                sc.get("failed_llm_calls_count"),
                sc.get("retry_calls_count"),
                sc.get("prompt_tokens_total"),
                sc.get("completion_tokens_total"),
                sc.get("query_embedding_tokens"),
                sc.get("query_embedding_cost_usd"),
                sc.get("known_succeeded_cost_usd"),
                sc.get("known_failed_cost_usd"),
                sc.get("known_lower_bound_cost_usd"),
                sc.get("total_actual_cost_usd"),
                sc.get("total_actual_cost_rub"),
                sc.get("accounting_complete"),
            ]
        )

    sheet2_rows: list[list[Any]] = [
        [
            "step_kind",
            "attempts",
            "succeeded",
            "failed",
            "unknown_accounting_attempts",
            "prompt_tokens",
            "completion_tokens",
            "embedding_tokens",
            "latency_ms_total",
            "known_lower_bound_cost_usd",
            "actual_cost_usd",
            "actual_cost_rub",
            "accounting_complete",
        ]
    ]
    for row in t2.get("recorded_per_step", ()):
        sheet2_rows.append(
            [
                row.get("step_kind"),
                row.get("attempts"),
                row.get("succeeded"),
                row.get("failed"),
                row.get("unknown_accounting_attempts"),
                row.get("prompt_tokens"),
                row.get("completion_tokens"),
                row.get("embedding_tokens"),
                row.get("latency_ms_total"),
                row.get("known_lower_bound_cost_usd"),
                row.get("actual_cost_usd"),
                row.get("actual_cost_rub"),
                row.get("accounting_complete"),
            ]
        )

    sheet3_rows: list[list[Any]] = [
        ["parameter", "value"],
        ["corpus_description", one_time.get("corpus_description")],
        ["pdf_count", one_time.get("pdf_count")],
        ["total_pages", one_time.get("total_pages")],
        ["ocr_pages_estimate", one_time.get("ocr_pages_estimate")],
        ["retrieval_index_mode", one_time.get("retrieval_index_mode")],
        ["index_embedding_tokens", one_time.get("index_embedding_tokens")],
        ["index_embedding_cost_usd", one_time.get("index_embedding_cost")],
        ["ocr_measurement_status", one_time.get("ocr_measurement_status")],
        [],
        [
            "band",
            "native_parse_cpu_minutes",
            "ocr_cpu_minutes",
            "total_compute_minutes",
            "compute_cost_usd",
            "embedding_cost_usd",
            "storage_and_setup_cost_usd",
            "total_one_time_usd",
            "total_one_time_rub",
            "informational_12m_amort_per_month_usd",
        ],
    ]
    for band in ("low", "base", "high"):
        b = one_time["bands"][band]
        sheet3_rows.append(
            [
                band,
                b.get("native_parse_cpu_minutes"),
                b.get("ocr_cpu_minutes"),
                b.get("total_compute_minutes"),
                b.get("compute_cost"),
                b.get("embedding_cost"),
                b.get("storage_and_setup_cost"),
                b.get("total_one_time_usd"),
                b.get("total_one_time_rub"),
                b.get("informational_12m_amort_per_month_usd"),
            ]
        )

    sheet4_rows: list[list[Any]] = [
        ["assumption", "value"],
        ["pricing_config_version", fleet_report.get("pricing_config_version")],
        ["fx_rub_per_usd", fleet_report.get("fx_rub_per_usd")],
        ["fx_status", fleet_report.get("fx_status")],
        ["vehicles_count", a.get("vehicles_count")],
        ["check_interval_days", a.get("check_interval_days")],
        ["nominal_checks_per_vehicle_per_year", a.get("nominal_checks_per_vehicle_per_year", 26)],
        ["nominal_annual_checks_fleet", a.get("nominal_annual_checks_fleet", a["vehicles_count"] * 26)],
        ["calendar_annual_checks_fleet", a.get("annual_checks_fleet")],
        ["monthly_checks_fleet", a.get("monthly_checks_fleet")],
        [
            "questions_per_check_low_base_high",
            f"{a['questions_per_check_low']}/{a['questions_per_check_base']}/{a['questions_per_check_high']}",
        ],
        ["embedding_mode", a.get("embedding_mode")],
        [],
        [
            "tariff_id",
            "display_name",
            "billing_mode",
            "tariff_status",
            "requires_external_egress_clearance",
            "band",
            "expected_llm_calls_per_check",
            "recurring_per_check_usd",
            "recurring_per_check_rub",
            "recurring_per_vehicle_month_usd",
            "recurring_per_vehicle_month_rub",
            "recurring_monthly_fleet_usd",
            "recurring_monthly_fleet_rub",
            "recurring_annual_fleet_usd",
            "recurring_annual_fleet_rub",
        ],
    ]
    for item in fleet_report["recurring_fleet_costs_by_tariff"]:
        for band in ("low", "base", "high"):
            b = item["bands"][band]
            sheet4_rows.append(
                [
                    b.get("tariff_id"),
                    b.get("display_name"),
                    b.get("billing_mode"),
                    b.get("tariff_status"),
                    b.get("requires_external_egress_clearance"),
                    b.get("band"),
                    b.get("expected_llm_calls_per_check"),
                    b.get("recurring_per_check_usd"),
                    b.get("recurring_per_check_rub"),
                    b.get("recurring_per_vehicle_month_usd"),
                    b.get("recurring_per_vehicle_month_rub"),
                    b.get("recurring_monthly_fleet_usd"),
                    b.get("recurring_monthly_fleet_rub"),
                    b.get("recurring_annual_fleet_usd"),
                    b.get("recurring_annual_fleet_rub"),
                ]
            )

    sheets = (
        ("1_Full_Scenario", sheet1_rows),
        ("2_Per_Step", sheet2_rows),
        ("3_One_Time_Indexing", sheet3_rows),
        ("4_Fleet_50_Annual", sheet4_rows),
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        + "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        + "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<sheets>"
        + "".join(
            f'<sheet name="{xml_escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
            for i, (name, _) in enumerate(sheets, start=1)
        )
        + "</sheets></workbook>"
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(
            f'<Relationship Id="rId{i}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        + "</Relationships>"
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        for i, (_, rows) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", _render_sheet_xml(rows))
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
