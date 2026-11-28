"""CLI and reporting wrapper generating 4-table full-scenario and fleet economics reports."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent


def _delegate_if_shadowing_package() -> bool:
    """When invoked indirectly with scripts/ ahead of repo root on sys.path, load real economics/."""
    if __name__ != "economics":
        return False
    real_pkg_dir = _REPO_ROOT / "economics"
    real_init = real_pkg_dir / "__init__.py"
    self_mod = sys.modules.get("economics")
    if self_mod is None or not real_init.is_file():
        return False
    spec = importlib.util.spec_from_file_location(
        "economics",
        real_init,
        submodule_search_locations=[str(real_pkg_dir)],
    )
    if spec is None or spec.loader is None:
        return False
    self_mod.__file__ = str(real_init)
    self_mod.__path__ = [str(real_pkg_dir)]
    self_mod.__package__ = "economics"
    self_mod.__spec__ = spec
    spec.loader.exec_module(self_mod)
    return True


if not _delegate_if_shadowing_package():
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _SCRIPT_DIR]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

    from backend.state_store import SQLiteStateStore
    from config.settings import Settings
    from contracts.models import AttemptRecord
    from economics.fleet import (
        FleetScenarioAssumptions,
        build_unit_baselines_from_measurements,
        compute_fleet_economics,
    )
    from economics.pricing import (
        OneTimeIngestionSpec,
        PricingConfig,
        PricingRegistry,
        build_default_pricing_config,
    )
    from economics.redaction import TelemetrySanitizer
    from economics.reporting import (
        render_human_report_markdown,
        write_economics_xlsx,
        write_fleet_csv,
        write_json_artifact,
    )

    ATTEMPT_STEP_KINDS: tuple[str, ...] = (
        "ml_diagnosis",
        "policy_gate",
        "tool_selection",
        "rag_search",
        "query_embedding",
        "evidence_verification",
        "answer_generation",
        "ticket_drafting",
        "retry_correction",
        "fallback_execution",
        "toir_submission",
    )

    _LLM_STEP_KINDS: frozenset[str] = frozenset(
        {
            "tool_selection",
            "answer_generation",
            "ticket_drafting",
            "retry_correction",
            "fallback_execution",
        }
    )
    _UNKNOWN_USAGE_SOURCES: frozenset[str] = frozenset({"unknown_missing", "unknown_invalid"})

    def load_attempts_from_sqlite(
        db_path: Path | str,
        *,
        scenario_id: str | None = None,
    ) -> list[AttemptRecord]:
        """Load persisted AttemptRecord rows from SQLite, closing connections cleanly."""
        target = Path(db_path)
        if not target.is_file():
            return []
        settings = Settings(_env_file=None)
        store = SQLiteStateStore(target, token_secret=settings.dm_token_secret)
        try:
            return store.list_attempts(scenario_id=scenario_id)
        finally:
            store.close_all()

    def _is_llm_billed_attempt(attempt: AttemptRecord) -> bool:
        """Return True for LLM-backed steps, excluding deterministic zero-LLM lexical_zero steps."""
        return attempt.step_kind in _LLM_STEP_KINDS and attempt.usage_source != "lexical_zero"

    def _resolve_attempt_llm_cost(
        attempt: AttemptRecord,
        registry: PricingRegistry,
    ) -> tuple[float | None, bool]:
        """Return (cost_usd_or_none, cost_is_known) for an attempt without coercing unknown to 0."""
        if attempt.usage_source in _UNKNOWN_USAGE_SOURCES:
            return None, False

        if not _is_llm_billed_attempt(attempt):
            if not attempt.accounting_complete:
                return (float(attempt.llm_cost_usd), False) if attempt.llm_cost_usd is not None else (None, False)
            if attempt.llm_cost_usd is not None:
                return float(attempt.llm_cost_usd), True
            return 0.0, True

        if not attempt.accounting_complete:
            if attempt.llm_cost_usd is not None:
                return float(attempt.llm_cost_usd), False
            return None, False

        if attempt.llm_cost_usd is not None:
            return float(attempt.llm_cost_usd), True

        tariff = registry.resolve(provider_name=attempt.provider, model=attempt.model, strict=False)
        if tariff is None:
            tariff = registry.resolve(provider_name=None, model=attempt.model, strict=False)
        if tariff is None:
            return None, False

        priced, _ = registry.price_llm_attempt_usd(
            tariff=tariff,
            input_tokens=attempt.prompt_tokens,
            output_tokens=attempt.completion_tokens,
            cached_input_tokens=0,
            latency_ms=attempt.latency_ms,
            allow_partial_tokens=False,
        )
        if priced is None or not math.isfinite(priced):
            return None, False
        return float(priced), True

    def _resolve_attempt_embedding_cost(attempt: AttemptRecord) -> tuple[int | None, float | None, bool]:
        """Return (embedding_tokens, embedding_cost_usd, known) preserving NULL != 0."""
        if attempt.usage_source in _UNKNOWN_USAGE_SOURCES:
            return None, None, False
        if attempt.usage_source == "lexical_zero":
            tokens = 0 if attempt.embedding_tokens is None else int(attempt.embedding_tokens)
            cost = 0.0 if attempt.embedding_cost_usd is None else float(attempt.embedding_cost_usd)
            return tokens, cost, True
        if attempt.step_kind == "query_embedding":
            if (
                attempt.embedding_tokens is None
                or attempt.embedding_cost_usd is None
                or not attempt.accounting_complete
            ):
                return attempt.embedding_tokens, attempt.embedding_cost_usd, False
            return int(attempt.embedding_tokens), float(attempt.embedding_cost_usd), True
        if attempt.embedding_tokens is not None or attempt.embedding_cost_usd is not None:
            if attempt.embedding_tokens is None and attempt.embedding_cost_usd == 0.0:
                return 0, 0.0, True
            known = attempt.embedding_tokens is not None and attempt.embedding_cost_usd is not None
            return attempt.embedding_tokens, attempt.embedding_cost_usd, known
        return 0, 0.0, True

    def aggregate_recorded_scenarios(
        attempts: Sequence[AttemptRecord],
        registry: PricingRegistry,
    ) -> dict[str, Any]:
        """Aggregate recorded AttemptRecord rows by scenario and by canonical step_kind.

        Unknown token counts or unpriced/incomplete attempts remain None (rendered as UNKNOWN)
        and are never coerced to 0 or $0.00.
        """
        by_scenario: dict[str, list[AttemptRecord]] = {}
        by_step: dict[str, list[AttemptRecord]] = {kind: [] for kind in ATTEMPT_STEP_KINDS}
        for att in attempts:
            by_scenario.setdefault(att.scenario_id, []).append(att)
            by_step.setdefault(att.step_kind, []).append(att)

        scenarios_out: list[dict[str, Any]] = []
        for scenario_id in sorted(by_scenario):
            rows = by_scenario[scenario_id]
            llm_rows = [r for r in rows if _is_llm_billed_attempt(r)]
            retry_rows = [r for r in rows if r.step_kind == "retry_correction"]
            fallback_rows = [r for r in rows if r.step_kind == "fallback_execution"]

            known_prompt_tokens = 0
            known_completion_tokens = 0
            known_embedding_tokens = 0
            known_llm_cost_usd = 0.0
            known_embedding_cost_usd = 0.0
            known_succeeded_cost_usd = 0.0
            known_failed_cost_usd = 0.0
            unknown_attempts = 0
            failed_unknown_attempts = 0
            tokens_complete = True
            embedding_complete = True
            cost_complete = True
            providers: set[str] = set()
            models: set[str] = set()
            embedding_modes: set[str] = set()

            for row in rows:
                providers.add(row.provider)
                models.add(row.model)
                is_unknown_source = row.usage_source in _UNKNOWN_USAGE_SOURCES
                if is_unknown_source or not row.accounting_complete:
                    unknown_attempts += 1
                    if not row.succeeded:
                        failed_unknown_attempts += 1

                if _is_llm_billed_attempt(row):
                    if (
                        is_unknown_source
                        or not row.accounting_complete
                        or row.prompt_tokens is None
                        or row.completion_tokens is None
                    ):
                        tokens_complete = False
                if row.prompt_tokens is not None:
                    known_prompt_tokens += int(row.prompt_tokens)
                if row.completion_tokens is not None:
                    known_completion_tokens += int(row.completion_tokens)

                llm_cost, llm_cost_known = _resolve_attempt_llm_cost(row, registry)
                if llm_cost is not None:
                    known_llm_cost_usd += llm_cost
                if not llm_cost_known:
                    cost_complete = False

                emb_tok, emb_cost, emb_known = _resolve_attempt_embedding_cost(row)
                if row.step_kind == "query_embedding":
                    embedding_modes.add(row.usage_source)
                if emb_tok is not None:
                    known_embedding_tokens += emb_tok
                if emb_cost is not None:
                    known_embedding_cost_usd += emb_cost
                if not emb_known:
                    embedding_complete = False
                    cost_complete = False

                row_known_cost = (llm_cost or 0.0) + (emb_cost or 0.0)
                if row.succeeded:
                    known_succeeded_cost_usd += row_known_cost
                else:
                    known_failed_cost_usd += row_known_cost

            accounting_complete = (
                unknown_attempts == 0 and tokens_complete and embedding_complete and cost_complete
            )
            succeeded_steps_count = sum(1 for r in rows if r.succeeded)
            failed_steps_count = sum(1 for r in rows if not r.succeeded)
            succeeded_llm_calls_count = sum(1 for r in llm_rows if r.succeeded)
            failed_llm_calls_count = sum(1 for r in llm_rows if not r.succeeded)
            if failed_steps_count == 0:
                scenario_path_status = "succeeded"
            elif succeeded_steps_count == 0:
                scenario_path_status = "failed"
            else:
                scenario_path_status = "succeeded_with_retries_or_failures"

            known_total_cost_usd = round(known_llm_cost_usd + known_embedding_cost_usd, 8)
            total_actual_cost_usd: float | None = known_total_cost_usd if accounting_complete else None
            total_actual_cost_rub: float | None = (
                round(registry.config.from_usd(total_actual_cost_usd, "RUB"), 4)
                if total_actual_cost_usd is not None
                else None
            )
            known_lb_rub = round(registry.config.from_usd(known_total_cost_usd, "RUB"), 4)

            scenarios_out.append(
                {
                    "scenario_id": TelemetrySanitizer.sanitize_correlation_id(
                        scenario_id, fallback_prefix="scen"
                    ),
                    "chat_id": TelemetrySanitizer.sanitize_correlation_id(
                        rows[0].chat_id, fallback_prefix="chat"
                    ),
                    "providers": sorted(providers),
                    "models": sorted(models),
                    "scenario_path_status": scenario_path_status,
                    "total_steps": len(rows),
                    "succeeded_steps_count": succeeded_steps_count,
                    "failed_steps_count": failed_steps_count,
                    "llm_calls_count": len(llm_rows),
                    "succeeded_llm_calls_count": succeeded_llm_calls_count,
                    "failed_llm_calls_count": failed_llm_calls_count,
                    "retry_calls_count": len(retry_rows),
                    "fallback_calls_count": len(fallback_rows),
                    "unknown_accounting_attempts": unknown_attempts,
                    "failed_unknown_accounting_attempts": failed_unknown_attempts,
                    "prompt_tokens_total": known_prompt_tokens if tokens_complete else None,
                    "completion_tokens_total": known_completion_tokens if tokens_complete else None,
                    "known_prompt_tokens": known_prompt_tokens,
                    "known_completion_tokens": known_completion_tokens,
                    "query_embedding_mode": (
                        sorted(embedding_modes)[0]
                        if len(embedding_modes) == 1
                        else ("lexical_zero" if not embedding_modes else "mixed")
                    ),
                    "query_embedding_tokens": known_embedding_tokens if embedding_complete else None,
                    "query_embedding_cost_usd": round(known_embedding_cost_usd, 8) if embedding_complete else None,
                    "llm_cost_usd": round(known_llm_cost_usd, 8) if (accounting_complete or cost_complete) else None,
                    "known_succeeded_cost_usd": round(known_succeeded_cost_usd, 8),
                    "known_failed_cost_usd": round(known_failed_cost_usd, 8),
                    "known_lower_bound_cost_usd": known_total_cost_usd,
                    "known_lower_bound_cost_rub": known_lb_rub,
                    "total_actual_cost_usd": total_actual_cost_usd,
                    "total_actual_cost_rub": total_actual_cost_rub,
                    "total_latency_ms": sum(int(r.latency_ms) for r in rows),
                    "accounting_complete": accounting_complete,
                }
            )

        per_step_out: list[dict[str, Any]] = []
        for step_kind in ATTEMPT_STEP_KINDS:
            rows = by_step.get(step_kind, [])
            known_in = 0
            known_out = 0
            known_emb = 0
            known_cost_usd = 0.0
            unknown_cnt = 0
            tokens_complete = True
            cost_complete = True

            for row in rows:
                is_unknown = row.usage_source in _UNKNOWN_USAGE_SOURCES
                if is_unknown or not row.accounting_complete:
                    unknown_cnt += 1
                if _is_llm_billed_attempt(row):
                    if (
                        is_unknown
                        or not row.accounting_complete
                        or row.prompt_tokens is None
                        or row.completion_tokens is None
                    ):
                        tokens_complete = False
                if row.prompt_tokens is not None:
                    known_in += int(row.prompt_tokens)
                if row.completion_tokens is not None:
                    known_out += int(row.completion_tokens)

                llm_c, llm_known = _resolve_attempt_llm_cost(row, registry)
                emb_t, emb_c, emb_known = _resolve_attempt_embedding_cost(row)
                if llm_c is not None:
                    known_cost_usd += llm_c
                if emb_t is not None:
                    known_emb += emb_t
                if emb_c is not None:
                    known_cost_usd += emb_c
                if not llm_known or not emb_known:
                    cost_complete = False
                if step_kind == "query_embedding" and not emb_known:
                    tokens_complete = False

            step_complete = unknown_cnt == 0 and tokens_complete and cost_complete
            actual_cost: float | None = (
                round(known_cost_usd, 8) if (rows and step_complete) else (0.0 if not rows else None)
            )
            per_step_out.append(
                {
                    "step_kind": step_kind,
                    "attempts": len(rows),
                    "succeeded": sum(1 for r in rows if r.succeeded),
                    "failed": sum(1 for r in rows if not r.succeeded),
                    "unknown_accounting_attempts": unknown_cnt,
                    "prompt_tokens": known_in if (not rows or tokens_complete) else None,
                    "completion_tokens": known_out if (not rows or tokens_complete) else None,
                    "embedding_tokens": known_emb if (not rows or step_complete) else None,
                    "known_prompt_tokens": known_in,
                    "known_completion_tokens": known_out,
                    "known_embedding_tokens": known_emb,
                    "latency_ms_total": sum(int(r.latency_ms) for r in rows),
                    "known_lower_bound_cost_usd": round(known_cost_usd, 8),
                    "actual_cost_usd": actual_cost,
                    "actual_cost_rub": (
                        round(registry.config.from_usd(actual_cost, "RUB"), 4)
                        if actual_cost is not None
                        else None
                    ),
                    "accounting_complete": step_complete,
                }
            )

        overall_complete = all(s["accounting_complete"] for s in scenarios_out)
        overall_lb_usd = round(sum(s["known_lower_bound_cost_usd"] for s in scenarios_out), 8)
        overall_succeeded_usd = round(sum(s["known_succeeded_cost_usd"] for s in scenarios_out), 8)
        overall_failed_usd = round(sum(s["known_failed_cost_usd"] for s in scenarios_out), 8)
        overall_actual_usd: float | None = overall_lb_usd if (scenarios_out and overall_complete) else None

        return {
            "recorded_attempts_count": len(attempts),
            "recorded_scenarios_count": len(scenarios_out),
            "scenarios": scenarios_out,
            "per_step_breakdown": per_step_out,
            "totals": {
                "accounting_complete": overall_complete if scenarios_out else True,
                "succeeded_attempts_count": sum(1 for r in attempts if r.succeeded),
                "failed_attempts_count": sum(1 for r in attempts if not r.succeeded),
                "succeeded_llm_attempts_count": sum(1 for r in attempts if _is_llm_billed_attempt(r) and r.succeeded),
                "failed_llm_attempts_count": sum(1 for r in attempts if _is_llm_billed_attempt(r) and not r.succeeded),
                "known_succeeded_cost_usd": overall_succeeded_usd,
                "known_failed_cost_usd": overall_failed_usd,
                "known_lower_bound_cost_usd": overall_lb_usd,
                "known_lower_bound_cost_rub": round(registry.config.from_usd(overall_lb_usd, "RUB"), 4),
                "total_actual_cost_usd": overall_actual_usd,
                "total_actual_cost_rub": (
                    round(registry.config.from_usd(overall_actual_usd, "RUB"), 4)
                    if overall_actual_usd is not None
                    else None
                ),
                "unknown_accounting_attempts": sum(s["unknown_accounting_attempts"] for s in scenarios_out),
                "failed_unknown_accounting_attempts": sum(
                    s["failed_unknown_accounting_attempts"] for s in scenarios_out
                ),
            },
        }

    def _override_ocr_status(config: PricingConfig, ocr_measurement_status: str | None) -> PricingConfig:
        if not ocr_measurement_status:
            return config
        ing = config.one_time_ingestion
        updated_ing = OneTimeIngestionSpec(
            currency=ing.currency,
            corpus_description=ing.corpus_description,
            pdf_count=ing.pdf_count,
            total_pages=ing.total_pages,
            ocr_pages_estimate=ing.ocr_pages_estimate,
            raw_pdf_mib=ing.raw_pdf_mib,
            derived_index_mib=ing.derived_index_mib,
            retrieval_index_mode=ing.retrieval_index_mode,
            native_parse_cpu_minutes_low=ing.native_parse_cpu_minutes_low,
            native_parse_cpu_minutes_base=ing.native_parse_cpu_minutes_base,
            native_parse_cpu_minutes_high=ing.native_parse_cpu_minutes_high,
            ocr_cpu_minutes_low=ing.ocr_cpu_minutes_low,
            ocr_cpu_minutes_base=ing.ocr_cpu_minutes_base,
            ocr_cpu_minutes_high=ing.ocr_cpu_minutes_high,
            cpu_worker_hourly_rate=ing.cpu_worker_hourly_rate,
            index_embedding_tokens=ing.index_embedding_tokens,
            index_embedding_cost_per_1m=ing.index_embedding_cost_per_1m,
            initial_storage_and_setup_low=ing.initial_storage_and_setup_low,
            initial_storage_and_setup_base=ing.initial_storage_and_setup_base,
            initial_storage_and_setup_high=ing.initial_storage_and_setup_high,
            ocr_measurement_status=ocr_measurement_status,
            notes=ing.notes,
        )
        return PricingConfig(
            schema_version=config.schema_version,
            config_version=config.config_version,
            effective_date=config.effective_date,
            base_currency=config.base_currency,
            fx_rates_per_usd=dict(config.fx_rates_per_usd),
            fx_status=config.fx_status,
            fx_date=config.fx_date,
            models=config.models,
            infrastructure=config.infrastructure,
            one_time_ingestion=updated_ing,
            notes=config.notes,
        )

    def build_economics_report(
        *,
        db_path: Path | str | None = None,
        pricing_config_path: Path | str | None = None,
        scenario_id: str | None = None,
        assumptions: FleetScenarioAssumptions | None = None,
        ocr_measurement_status: str | None = None,
        attempts_override: Sequence[AttemptRecord] | None = None,
    ) -> dict[str, Any]:
        """Build complete 4-table JSON economics payload combining recorded SQLite attempts and fleet model."""
        config = build_default_pricing_config(pricing_config_path)
        config = _override_ocr_status(config, ocr_measurement_status)
        registry = PricingRegistry(config)

        if attempts_override is not None:
            attempts = list(attempts_override)
        elif db_path is not None:
            attempts = load_attempts_from_sqlite(db_path, scenario_id=scenario_id)
        else:
            attempts = []

        recorded = aggregate_recorded_scenarios(attempts, registry)
        unit_baselines = build_unit_baselines_from_measurements()
        fleet_report = compute_fleet_economics(
            registry=registry,
            unit_baselines=unit_baselines,
            assumptions=assumptions,
        )

        return {
            "schema_version": "dm.economics_report.v1",
            "pricing_config_version": config.config_version,
            "db_path": str(db_path) if db_path is not None else None,
            "table_1_full_scenario_cost": {
                "recorded_scenarios": recorded["scenarios"],
                "totals": recorded["totals"],
                "modeled_single_anomaly_by_tariff_base": fleet_report["single_anomaly_scenario_by_tariff_base"],
            },
            "table_2_per_step_breakdown": {
                "recorded_per_step": recorded["per_step_breakdown"],
                "modeled_anomaly_steps_base": fleet_report["single_anomaly_scenario_by_tariff_base"][0][
                    "step_breakdown"
                ],
            },
            "table_3_one_time_indexing_cost": fleet_report["one_time_ingestion_separate"],
            "table_4_fleet_extrapolation": {
                "assumptions": fleet_report["assumptions"],
                "policy_gate_savings": fleet_report["policy_gate_savings"],
                "recurring_fleet_costs_by_tariff": fleet_report["recurring_fleet_costs_by_tariff"],
                "stand_7day_tco": fleet_report["stand_7day_tco"],
            },
            "fleet_report": fleet_report,
            "recorded_summary": recorded,
        }

    def _fmt_opt_int(value: int | None, known_fallback: int | None = None) -> str:
        if value is not None:
            return str(value)
        if known_fallback is not None and known_fallback > 0:
            return f"UNKNOWN (known >= {known_fallback})"
        return "UNKNOWN"

    def _fmt_opt_usd(value: float | None, lower_bound: float | None = None) -> str:
        if value is not None:
            return f"${value:.6f}"
        if lower_bound is not None:
            return f"UNKNOWN (LB ${lower_bound:.6f})"
        return "UNKNOWN"

    def render_economics_markdown(report: Mapping[str, Any]) -> str:
        """Render auditable Markdown report covering all 4 mandatory economics tables."""
        t1 = report["table_1_full_scenario_cost"]
        t2 = report["table_2_per_step_breakdown"]
        fleet_report = report["fleet_report"]

        lines: list[str] = [
            "# Digital Mechanic — Economics Report (Full Scenario, Per-Step, Indexing & Fleet)",
            "",
            "## Table 1. Recorded Full Scenario Cost (`ML -> answer/ticket`, incl. Retries & Query Embeddings)",
            "",
        ]

        recorded_scenarios = t1["recorded_scenarios"]
        if recorded_scenarios:
            lines.extend(
                [
                    (
                        "| Scenario ID | Path | Steps (OK/Fail) | LLM Calls (OK/Fail) | Retries | "
                        "Prompt / Completion Tok | Query Emb Tok / Cost | Latency (ms) | "
                        "Actual Cost (USD) | Accounting Complete |"
                    ),
                    "| --- | --- | :---: | :---: | ---: | --- | --- | ---: | --- | :---: |",
                ]
            )
            for sc in recorded_scenarios:
                tok_str = (
                    f"{sc['prompt_tokens_total']} / {sc['completion_tokens_total']}"
                    if sc["prompt_tokens_total"] is not None and sc["completion_tokens_total"] is not None
                    else (
                        f"UNKNOWN (known {sc['known_prompt_tokens']} / {sc['known_completion_tokens']})"
                    )
                )
                emb_tok = _fmt_opt_int(sc["query_embedding_tokens"])
                emb_cost = _fmt_opt_usd(sc["query_embedding_cost_usd"])
                act_cost = _fmt_opt_usd(sc["total_actual_cost_usd"], sc["known_lower_bound_cost_usd"])
                lines.append(
                    f"| `{sc['scenario_id']}` | `{sc['scenario_path_status']}` | "
                    f"{sc['succeeded_steps_count']} / {sc['failed_steps_count']} | "
                    f"{sc['succeeded_llm_calls_count']} / {sc['failed_llm_calls_count']} | "
                    f"{sc['retry_calls_count']} | {tok_str} | {emb_tok} / {emb_cost} | "
                    f"{sc['total_latency_ms']} | {act_cost} | {'YES' if sc['accounting_complete'] else 'NO'} |"
                )
            lines.append("")
        else:
            lines.extend(
                [
                    "_No persisted `llm_attempts` rows were found in SQLite; modeled baseline tables are shown below._",
                    "",
                ]
            )

        lines.extend(
            [
                "## Table 2. Recorded Per-Step Breakdown (All 11 Pipeline Step Kinds)",
                "",
                (
                    "| Step Kind | Attempts | Succeeded / Failed | Unknown Usage | "
                    "Prompt / Completion Tok | Embedding Tok | Latency (ms) | Actual Cost (USD) |"
                ),
                "| --- | ---: | :---: | ---: | --- | ---: | ---: | --- |",
            ]
        )
        for row in t2["recorded_per_step"]:
            tok_str = (
                f"{row['prompt_tokens']} / {row['completion_tokens']}"
                if row["prompt_tokens"] is not None and row["completion_tokens"] is not None
                else f"UNKNOWN (known {row['known_prompt_tokens']} / {row['known_completion_tokens']})"
            )
            emb_str = _fmt_opt_int(row["embedding_tokens"], row["known_embedding_tokens"])
            cost_str = _fmt_opt_usd(row["actual_cost_usd"], row["known_lower_bound_cost_usd"])
            lines.append(
                f"| `{row['step_kind']}` | {row['attempts']} | {row['succeeded']} / {row['failed']} | "
                f"{row['unknown_accounting_attempts']} | {tok_str} | {emb_str} | "
                f"{row['latency_ms_total']} | {cost_str} |"
            )

        lines.append("")
        lines.append("---")
        lines.append("")
        lines.append(
            render_human_report_markdown(
                fleet_report=fleet_report,
                title="Modeled Full-Scenario Breakdown, One-Time Indexing & 50-Vehicle Fleet Extrapolation",
            ).rstrip()
        )
        return "\n".join(lines) + "\n"

    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Generate 4-table full-scenario, per-step, one-time indexing, and fleet economics reports."
        )
        default_db = Settings(_env_file=None).dm_sqlite_path
        parser.add_argument(
            "--db",
            type=Path,
            default=Path(default_db),
            help="Path to SQLite state database containing llm_attempts (optional if not yet created).",
        )
        parser.add_argument(
            "--scenario-id",
            type=str,
            default=None,
            help="Optional scenario_id filter for recorded SQLite llm_attempts.",
        )
        parser.add_argument(
            "--pricing-config",
            type=Path,
            default=None,
            help="Path to pricing configuration JSON (defaults to economics/pricing_config_v1.json).",
        )
        parser.add_argument(
            "--vehicles",
            type=int,
            default=50,
            help="Fleet size for recurring cost extrapolation (default: 50).",
        )
        parser.add_argument(
            "--check-interval-days",
            type=float,
            default=14.0,
            help="Days between acoustic checks per vehicle (default: 14.0).",
        )
        parser.add_argument(
            "--ocr-measurement-status",
            type=str,
            default=None,
            help="Override one-time OCR measurement status label (e.g. PARAMETERIZED_RANGE or MEASURED_LINUX_OCR).",
        )
        parser.add_argument(
            "--output-json",
            type=Path,
            default=None,
            help="Optional output path for sanitized JSON economics artifact.",
        )
        parser.add_argument(
            "--output-md",
            type=Path,
            default=None,
            help="Optional output path for Markdown 4-table economics report.",
        )
        parser.add_argument(
            "--output-csv",
            type=Path,
            default=None,
            help="Optional output path for flat fleet CSV table.",
        )
        parser.add_argument(
            "--output-xlsx",
            type=Path,
            default=None,
            help="Optional output path for 4-sheet OpenXML XLSX economics workbook (pure stdlib).",
        )
        parser.add_argument(
            "--stdout-format",
            choices=("markdown", "json"),
            default="markdown",
            help="Format emitted to stdout (default: markdown).",
        )
        return parser

    def main(argv: list[str] | None = None) -> int:
        args = build_parser().parse_args(argv)
        assumptions = FleetScenarioAssumptions(
            vehicles_count=args.vehicles,
            check_interval_days=args.check_interval_days,
        )
        report = build_economics_report(
            db_path=args.db,
            pricing_config_path=args.pricing_config,
            scenario_id=args.scenario_id,
            assumptions=assumptions,
            ocr_measurement_status=args.ocr_measurement_status,
        )
        markdown = render_economics_markdown(report)

        if args.output_json is not None:
            write_json_artifact(report, args.output_json)
        if args.output_md is not None:
            args.output_md.parent.mkdir(parents=True, exist_ok=True)
            args.output_md.write_text(markdown, encoding="utf-8")
        if args.output_csv is not None:
            write_fleet_csv(report["fleet_report"], args.output_csv)
        if args.output_xlsx is not None:
            write_economics_xlsx(report, args.output_xlsx)

        if args.stdout_format == "json":
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(markdown, end="")
        return 0

    if __name__ == "__main__":
        raise SystemExit(main())
