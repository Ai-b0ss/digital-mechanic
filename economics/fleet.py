"""Fleet operating-cost modeling separating recurring inference from one-time corpus indexing.

Default workload profile:
  - 50 vehicles
  - 1 acoustic check every 14 days (~108.71 checks/month, ~1,304.5 checks/year)
  - 2 to 3 mechanic follow-up questions per check (low=2.0, base=2.5, high=3.0)
  - Outcome mix across 195 fleet sessions: normal 111/195, anomaly 69/195, check_failed 15/195
  - Lexical BM25+ query embeddings accounted explicitly as 0 tokens / $0.00
  - One-time 6-manual ingestion/OCR/indexing reported on a separate cost line
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .pricing import ModelTariff, PricingConfig, PricingRegistry
from .types import require_finite_non_neg_float, require_non_bool_int


@dataclass(frozen=True)
class StepUnitBaseline:
    """Measured or parameterized per-call token and latency profile for one workflow stage."""

    stage: str
    description: str
    input_tokens: float
    output_tokens: float
    latency_ms: float
    provenance: str


@dataclass(frozen=True)
class FleetScenarioAssumptions:
    """Operational workload assumptions for 50-vehicle fleet cost extrapolation."""

    vehicles_count: int = 50
    check_interval_days: float = 14.0
    days_per_month: float = 30.4375
    questions_per_check_low: float = 2.0
    questions_per_check_base: float = 2.5
    questions_per_check_high: float = 3.0

    share_normal: float = 111.0 / 195.0
    share_anomaly: float = 69.0 / 195.0
    share_check_failed: float = 15.0 / 195.0
    mix_source_note: str = (
        "Fleet inspection distribution (50 vehicles, 195 sessions: "
        "111 normal / 69 anomaly / 15 check_failed)"
    )

    tool_selection_llm_per_question: float = 1.0
    draft_rate_given_anomaly: float = 0.85
    question_multiplier_normal: float = 0.50
    question_multiplier_anomaly: float = 1.00
    question_multiplier_check_failed: float = 0.20

    repair_prob_low: float = 0.00
    repair_prob_base: float = 0.15
    repair_prob_high: float = 0.30
    retry_multiplier_low: float = 1.00
    retry_multiplier_base: float = 1.08
    retry_multiplier_high: float = 1.25
    token_scale_low: float = 1.00
    token_scale_base: float = 1.15
    token_scale_high: float = 1.80
    latency_scale_low: float = 1.00
    latency_scale_base: float = 1.15
    latency_scale_high: float = 1.94

    embedding_mode: str = "lexical_zero"
    embedding_tokens_per_search_query: float = 0.0
    embedding_tariff_id: str = "lexical_bm25_zero_embedding"

    stand_hours: float = 168.0
    stand_checks: int = 100

    def validate(self) -> None:
        require_non_bool_int("vehicles_count", self.vehicles_count, min_value=1)
        cid = require_finite_non_neg_float("check_interval_days", self.check_interval_days)
        if cid <= 0.0:
            raise ValueError("check_interval_days must be > 0")
        mix_sum = self.share_normal + self.share_anomaly + self.share_check_failed
        if abs(mix_sum - 1.0) > 1e-6:
            raise ValueError(f"Outcome shares must sum to 1.0, got {mix_sum:.6f}")
        for name in ("questions_per_check_low", "questions_per_check_base", "questions_per_check_high"):
            require_finite_non_neg_float(name, getattr(self, name))
        if not (self.questions_per_check_low <= self.questions_per_check_base <= self.questions_per_check_high):
            raise ValueError("questions_per_check must satisfy low <= base <= high")

    @property
    def checks_per_vehicle_per_month(self) -> float:
        return self.days_per_month / self.check_interval_days

    @property
    def checks_per_vehicle_per_year_exact(self) -> float:
        return self.checks_per_vehicle_per_month * 12.0

    @property
    def nominal_checks_per_vehicle_per_year(self) -> int:
        return max(1, int(round(364.0 / self.check_interval_days)))

    @property
    def monthly_checks(self) -> float:
        return float(self.vehicles_count) * self.checks_per_vehicle_per_month

    @property
    def annual_checks(self) -> float:
        return self.monthly_checks * 12.0

    @property
    def nominal_annual_checks(self) -> int:
        return self.vehicles_count * self.nominal_checks_per_vehicle_per_year


def build_unit_baselines_from_measurements(
    *,
    tool_selection_in: float = 472.0,
    tool_selection_out: float = 79.0,
    tool_selection_ms: float = 2100.0,
    explain_in: float = 890.0,
    explain_out: float = 320.0,
    explain_ms: float = 5200.0,
    followup_qa_in: float = 740.0,
    followup_qa_out: float = 210.0,
    followup_qa_ms: float = 3900.0,
    draft_in: float = 950.0,
    draft_out: float = 240.0,
    draft_ms: float = 4800.0,
    provenance: str = "measured_local_inference",
) -> dict[str, StepUnitBaseline]:
    """Construct canonical per-stage unit profiles."""
    return {
        "ml_diagnosis": StepUnitBaseline("ml_diagnosis", "HTTP POST /diagnose (non-LLM)", 0.0, 0.0, 15.0, provenance),
        "rag_search": StepUnitBaseline(
            "rag_search", "Engine-locked lexical BM25+ search (non-LLM)", 0.0, 0.0, 12.0, provenance
        ),
        "query_embedding": StepUnitBaseline(
            "query_embedding", "Query embedding (0 tokens for lexical BM25+)", 0.0, 0.0, 0.0, "lexical_zero_verified"
        ),
        "tool_selection": StepUnitBaseline(
            "tool_selection", "LLM tool selection", tool_selection_in, tool_selection_out, tool_selection_ms, provenance
        ),
        "answer_generation_explain": StepUnitBaseline(
            "answer_generation", "LLM grounded diagnostic explanation", explain_in, explain_out, explain_ms, provenance
        ),
        "answer_generation_qa": StepUnitBaseline(
            "answer_generation",
            "LLM mechanic follow-up Q&A turn",
            followup_qa_in,
            followup_qa_out,
            followup_qa_ms,
            provenance,
        ),
        "ticket_drafting": StepUnitBaseline(
            "ticket_drafting", "Structured TOiR ticket draft preparation", draft_in, draft_out, draft_ms, provenance
        ),
        "retry_correction": StepUnitBaseline(
            "retry_correction",
            "Bounded schema/verifier correction retry",
            round(draft_in * 1.15, 1),
            draft_out,
            draft_ms,
            provenance,
        ),
        "toir_submission": StepUnitBaseline(
            "toir_submission", "Confirmed HTTP POST /tickets (non-LLM)", 0.0, 0.0, 20.0, provenance
        ),
    }


def _build_single_anomaly_scenario_steps(
    *,
    unit: Mapping[str, StepUnitBaseline],
    questions: float,
    repair_prob: float,
    retry_mult: float,
    token_scale: float,
    latency_scale: float,
    assumptions: FleetScenarioAssumptions,
) -> list[dict[str, Any]]:
    n_searches = 1.0 + questions
    sel_calls = (1.0 + questions * assumptions.tool_selection_llm_per_question) * retry_mult
    exp_calls = 1.0 * retry_mult
    qa_calls = questions * retry_mult
    draft_calls = 1.0 * retry_mult
    repair_calls = repair_prob * retry_mult
    qa_ctx_mult = 1.0 + 0.12 * max(0.0, (questions - 1.0) / 2.0)

    def _step(
        stage: str,
        label: str,
        calls: float,
        in_tok: float,
        out_tok: float,
        lat_ms: float,
        emb_tok: float = 0.0,
    ) -> dict[str, Any]:
        return {
            "stage": stage,
            "label": label,
            "expected_calls": round(calls, 3),
            "input_tokens": round(calls * in_tok, 1),
            "output_tokens": round(calls * out_tok, 1),
            "total_tokens": round(calls * (in_tok + out_tok), 1),
            "embedding_tokens": round(emb_tok, 1),
            "latency_ms": round(calls * lat_ms, 1),
        }

    return [
        _step("ml_diagnosis", "Get ML acoustic diagnosis (/diagnose)", 1.0, 0.0, 0.0, unit["ml_diagnosis"].latency_ms),
        _step(
            "tool_selection",
            "LLM tool selection / routing",
            sel_calls,
            unit["tool_selection"].input_tokens * token_scale,
            unit["tool_selection"].output_tokens * token_scale,
            unit["tool_selection"].latency_ms * latency_scale,
        ),
        _step("rag_search", "Engine-locked lexical BM25+ search", n_searches, 0.0, 0.0, unit["rag_search"].latency_ms),
        _step(
            "query_embedding",
            f"Query embeddings ({assumptions.embedding_mode})",
            n_searches,
            0.0,
            0.0,
            unit["query_embedding"].latency_ms,
            emb_tok=n_searches * assumptions.embedding_tokens_per_search_query,
        ),
        _step(
            "answer_generation",
            "Initial diagnostic explanation",
            exp_calls,
            unit["answer_generation_explain"].input_tokens * token_scale,
            unit["answer_generation_explain"].output_tokens * token_scale,
            unit["answer_generation_explain"].latency_ms * latency_scale,
        ),
        _step(
            "answer_generation",
            f"Mechanic follow-up Q&A ({questions:.1f} questions)",
            qa_calls,
            unit["answer_generation_qa"].input_tokens * token_scale * qa_ctx_mult,
            unit["answer_generation_qa"].output_tokens * token_scale,
            unit["answer_generation_qa"].latency_ms * latency_scale,
        ),
        _step(
            "ticket_drafting",
            "Structured TOiR ticket draft",
            draft_calls,
            unit["ticket_drafting"].input_tokens * token_scale,
            unit["ticket_drafting"].output_tokens * token_scale,
            unit["ticket_drafting"].latency_ms * latency_scale,
        ),
        _step(
            "retry_correction",
            "Bounded schema/verifier correction retry",
            repair_calls,
            unit["retry_correction"].input_tokens * token_scale,
            unit["retry_correction"].output_tokens * token_scale,
            unit["retry_correction"].latency_ms * latency_scale,
        ),
        _step(
            "toir_submission", "Confirmed TOiR submission (/tickets)", 1.0, 0.0, 0.0, unit["toir_submission"].latency_ms
        ),
    ]


def _build_fleet_weighted_check_steps(
    *,
    unit: Mapping[str, StepUnitBaseline],
    questions_base: float,
    repair_prob: float,
    retry_mult: float,
    token_scale: float,
    latency_scale: float,
    assumptions: FleetScenarioAssumptions,
) -> list[dict[str, Any]]:
    p_an = assumptions.share_anomaly
    p_no = assumptions.share_normal
    p_bad = assumptions.share_check_failed

    q_expected = (
        p_an * (questions_base * assumptions.question_multiplier_anomaly)
        + p_no * (questions_base * assumptions.question_multiplier_normal)
        + p_bad * (questions_base * assumptions.question_multiplier_check_failed)
    )
    n_searches = p_an * 1.0 + q_expected
    sel_calls = (p_an * 1.0 + q_expected * assumptions.tool_selection_llm_per_question) * retry_mult
    exp_calls = p_an * 1.0 * retry_mult
    qa_calls = q_expected * retry_mult
    draft_calls = p_an * assumptions.draft_rate_given_anomaly * retry_mult
    repair_calls = draft_calls * repair_prob
    toir_calls = p_an * assumptions.draft_rate_given_anomaly
    qa_ctx_mult = 1.0 + 0.12 * max(0.0, (questions_base - 1.0) / 2.0)

    def _step(
        stage: str,
        label: str,
        calls: float,
        in_tok: float,
        out_tok: float,
        lat_ms: float,
        emb_tok: float = 0.0,
    ) -> dict[str, Any]:
        return {
            "stage": stage,
            "label": label,
            "expected_calls": round(calls, 4),
            "input_tokens": round(calls * in_tok, 1),
            "output_tokens": round(calls * out_tok, 1),
            "total_tokens": round(calls * (in_tok + out_tok), 1),
            "embedding_tokens": round(emb_tok, 1),
            "latency_ms": round(calls * lat_ms, 1),
        }

    return [
        _step("ml_diagnosis", "Get ML acoustic diagnosis (/diagnose)", 1.0, 0.0, 0.0, unit["ml_diagnosis"].latency_ms),
        _step("policy_gate", "Deterministic Policy Gate (0 LLM on normal/bad)", p_no + p_bad, 0.0, 0.0, 1.0),
        _step(
            "tool_selection",
            "LLM tool selection (anomalies + follow-up Q&A)",
            sel_calls,
            unit["tool_selection"].input_tokens * token_scale,
            unit["tool_selection"].output_tokens * token_scale,
            unit["tool_selection"].latency_ms * latency_scale,
        ),
        _step("rag_search", "Engine-locked lexical RAG search", n_searches, 0.0, 0.0, unit["rag_search"].latency_ms),
        _step(
            "query_embedding",
            f"Query embeddings ({assumptions.embedding_mode})",
            n_searches,
            0.0,
            0.0,
            unit["query_embedding"].latency_ms,
            emb_tok=n_searches * assumptions.embedding_tokens_per_search_query,
        ),
        _step(
            "answer_generation",
            "Initial anomaly explanation (anomaly share only)",
            exp_calls,
            unit["answer_generation_explain"].input_tokens * token_scale,
            unit["answer_generation_explain"].output_tokens * token_scale,
            unit["answer_generation_explain"].latency_ms * latency_scale,
        ),
        _step(
            "answer_generation",
            "Mechanic follow-up Q&A (weighted across checks)",
            qa_calls,
            unit["answer_generation_qa"].input_tokens * token_scale * qa_ctx_mult,
            unit["answer_generation_qa"].output_tokens * token_scale,
            unit["answer_generation_qa"].latency_ms * latency_scale,
        ),
        _step(
            "ticket_drafting",
            "Structured TOiR draft (anomaly * draft rate)",
            draft_calls,
            unit["ticket_drafting"].input_tokens * token_scale,
            unit["ticket_drafting"].output_tokens * token_scale,
            unit["ticket_drafting"].latency_ms * latency_scale,
        ),
        _step(
            "retry_correction",
            "Bounded draft/schema correction",
            repair_calls,
            unit["retry_correction"].input_tokens * token_scale,
            unit["retry_correction"].output_tokens * token_scale,
            unit["retry_correction"].latency_ms * latency_scale,
        ),
        _step(
            "toir_submission",
            "Confirmed TOiR submission (/tickets)",
            toir_calls,
            0.0,
            0.0,
            unit["toir_submission"].latency_ms,
        ),
    ]


def _price_steps_for_tariff(
    *,
    steps: Sequence[Mapping[str, Any]],
    tariff: ModelTariff,
    config: PricingConfig,
    monthly_checks: float,
    band: str,
    embedding_tariff: ModelTariff | None,
) -> dict[str, Any]:
    llm_stages = {"tool_selection", "answer_generation", "ticket_drafting", "retry_correction", "fallback_execution"}
    total_llm_calls = sum(float(s["expected_calls"]) for s in steps if s["stage"] in llm_stages)
    total_in = sum(float(s["input_tokens"]) for s in steps)
    total_out = sum(float(s["output_tokens"]) for s in steps)
    total_emb_tok = sum(float(s["embedding_tokens"]) for s in steps)
    total_llm_ms = sum(float(s["latency_ms"]) for s in steps if s["stage"] in llm_stages)
    total_all_ms = sum(float(s["latency_ms"]) for s in steps)

    emb_var_usd = 0.0
    if embedding_tariff is not None and embedding_tariff.billing_mode == "embedding_api" and total_emb_tok > 0:
        emb_native = (total_emb_tok / 1_000_000.0) * embedding_tariff.input_rate_per_1m
        emb_var_usd = config.to_usd(emb_native, embedding_tariff.currency)

    active_hours_per_check = (total_llm_ms / 1000.0) / 3600.0
    if tariff.billing_mode == "token_api":
        native_var = (
            (total_in / 1_000_000.0) * tariff.input_rate_per_1m
            + (total_out / 1_000_000.0) * tariff.output_rate_per_1m
        )
        llm_var_per_check_usd = config.to_usd(native_var, tariff.currency)
        llm_fixed_monthly_usd = 0.0
        duty_cycle_llm_usd = llm_var_per_check_usd
    elif tariff.billing_mode == "local_gpu_amortization_energy":
        llm_var_per_check_usd = config.to_usd(
            active_hours_per_check * tariff.incremental_active_hourly_native(), tariff.currency
        )
        llm_fixed_monthly_usd = config.to_usd(tariff.monthly_fixed_compute_native(), tariff.currency)
        duty_cycle_llm_usd = config.to_usd(
            active_hours_per_check * tariff.effective_active_hourly_native(), tariff.currency
        )
    elif tariff.billing_mode == "local_gpu_rental":
        llm_var_per_check_usd = 0.0
        llm_fixed_monthly_usd = config.to_usd(tariff.monthly_fixed_compute_native(), tariff.currency)
        duty_cycle_llm_usd = config.to_usd(
            active_hours_per_check * tariff.effective_active_hourly_native(), tariff.currency
        )
    else:
        llm_var_per_check_usd = 0.0
        llm_fixed_monthly_usd = 0.0
        duty_cycle_llm_usd = 0.0

    infra = config.infrastructure
    vps_native = {
        "low": infra.backend_vps_monthly_low,
        "base": infra.backend_vps_monthly_base,
        "high": infra.backend_vps_monthly_high,
    }[band]
    storage_native = {
        "low": infra.storage_and_backups_monthly_low,
        "base": infra.storage_and_backups_monthly_base,
        "high": infra.storage_and_backups_monthly_high,
    }[band]
    vps_monthly_usd = 0.0 if tariff.cohosts_backend else config.to_usd(vps_native, infra.currency)
    storage_monthly_usd = config.to_usd(storage_native, infra.currency)
    infra_monthly_usd = vps_monthly_usd + storage_monthly_usd

    llm_fixed_per_check_usd = llm_fixed_monthly_usd / monthly_checks
    infra_per_check_usd = infra_monthly_usd / monthly_checks

    recurring_per_check_usd = llm_var_per_check_usd + emb_var_usd + llm_fixed_per_check_usd + infra_per_check_usd
    recurring_monthly_usd = recurring_per_check_usd * monthly_checks
    recurring_annual_usd = recurring_monthly_usd * 12.0

    step_costs: list[dict[str, Any]] = []
    for s in steps:
        st_in = float(s["input_tokens"])
        st_out = float(s["output_tokens"])
        st_ms = float(s["latency_ms"])
        st_emb = float(s["embedding_tokens"])
        if s["stage"] == "query_embedding":
            st_cost = (
                config.to_usd((st_emb / 1_000_000.0) * embedding_tariff.input_rate_per_1m, embedding_tariff.currency)
                if (embedding_tariff and embedding_tariff.billing_mode == "embedding_api" and st_emb > 0)
                else 0.0
            )
        elif s["stage"] in llm_stages:
            if tariff.billing_mode == "token_api":
                st_native = (
                    (st_in / 1_000_000.0) * tariff.input_rate_per_1m
                    + (st_out / 1_000_000.0) * tariff.output_rate_per_1m
                )
                st_cost = config.to_usd(st_native, tariff.currency)
            else:
                st_hours = (st_ms / 1000.0) / 3600.0
                st_cost = config.to_usd(st_hours * tariff.effective_active_hourly_native(), tariff.currency)
        else:
            st_cost = 0.0
        step_costs.append(
            {
                **s,
                "duty_cycle_or_var_cost_usd": round(st_cost, 6),
                "duty_cycle_or_var_cost_rub": round(config.from_usd(st_cost, "RUB"), 4),
            }
        )

    return {
        "band": band,
        "tariff_id": tariff.tariff_id,
        "display_name": tariff.display_name,
        "billing_mode": tariff.billing_mode,
        "tariff_status": tariff.tariff_status,
        "requires_external_egress_clearance": tariff.requires_external_egress_clearance,
        "monthly_checks": round(monthly_checks, 2),
        "expected_llm_calls_per_check": round(total_llm_calls, 3),
        "input_tokens_per_check": round(total_in, 1),
        "output_tokens_per_check": round(total_out, 1),
        "total_tokens_per_check": round(total_in + total_out, 1),
        "embedding_tokens_per_check": round(total_emb_tok, 1),
        "llm_latency_ms_per_check": round(total_llm_ms, 1),
        "total_latency_ms_per_check": round(total_all_ms, 1),
        "duty_cycle_marginal_llm_usd": round(duty_cycle_llm_usd, 6),
        "llm_variable_per_check_usd": round(llm_var_per_check_usd, 6),
        "query_embedding_per_check_usd": round(emb_var_usd, 6),
        "llm_fixed_compute_monthly_usd": round(llm_fixed_monthly_usd, 2),
        "llm_fixed_compute_per_check_usd": round(llm_fixed_per_check_usd, 6),
        "infra_hosting_storage_monthly_usd": round(infra_monthly_usd, 2),
        "infra_hosting_storage_per_check_usd": round(infra_per_check_usd, 6),
        "recurring_per_check_usd": round(recurring_per_check_usd, 6),
        "recurring_per_check_rub": round(config.from_usd(recurring_per_check_usd, "RUB"), 4),
        "recurring_monthly_fleet_usd": round(recurring_monthly_usd, 2),
        "recurring_monthly_fleet_rub": round(config.from_usd(recurring_monthly_usd, "RUB"), 2),
        "recurring_annual_fleet_usd": round(recurring_annual_usd, 2),
        "recurring_annual_fleet_rub": round(config.from_usd(recurring_annual_usd, "RUB"), 2),
        "step_breakdown": step_costs,
    }


def compute_fleet_economics(
    *,
    registry: PricingRegistry,
    unit_baselines: Mapping[str, StepUnitBaseline],
    assumptions: FleetScenarioAssumptions | None = None,
    llm_tariff_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute recurring and one-time fleet economics across low/base/high bands."""
    cfg = registry.config
    a = assumptions or FleetScenarioAssumptions()
    a.validate()

    if llm_tariff_ids is None:
        tariffs = [
            t
            for t in registry.list_tariffs()
            if t.billing_mode in ("local_gpu_amortization_energy", "local_gpu_rental", "token_api")
        ]
    else:
        tariffs = [registry.get_by_id(tid) for tid in llm_tariff_ids]

    emb_tariff = registry.get_by_id(a.embedding_tariff_id) if a.embedding_tariff_id else None

    band_params = (
        (
            "low",
            a.questions_per_check_low,
            a.repair_prob_low,
            a.retry_multiplier_low,
            a.token_scale_low,
            a.latency_scale_low,
        ),
        (
            "base",
            a.questions_per_check_base,
            a.repair_prob_base,
            a.retry_multiplier_base,
            a.token_scale_base,
            a.latency_scale_base,
        ),
        (
            "high",
            a.questions_per_check_high,
            a.repair_prob_high,
            a.retry_multiplier_high,
            a.token_scale_high,
            a.latency_scale_high,
        ),
    )

    anomaly_steps_by_band = {
        band: _build_single_anomaly_scenario_steps(
            unit=unit_baselines,
            questions=q,
            repair_prob=rp,
            retry_mult=rm,
            token_scale=ts,
            latency_scale=ls,
            assumptions=a,
        )
        for band, q, rp, rm, ts, ls in band_params
    }

    fleet_steps_by_band = {
        band: _build_fleet_weighted_check_steps(
            unit=unit_baselines,
            questions_base=q,
            repair_prob=rp,
            retry_mult=rm,
            token_scale=ts,
            latency_scale=ls,
            assumptions=a,
        )
        for band, q, rp, rm, ts, ls in band_params
    }

    recurring_by_tariff: list[dict[str, Any]] = []
    anomaly_by_tariff_base: list[dict[str, Any]] = []

    for t in tariffs:
        bands_out: dict[str, Any] = {}
        for band, _, _, _, _, _ in band_params:
            priced = _price_steps_for_tariff(
                steps=fleet_steps_by_band[band],
                tariff=t,
                config=cfg,
                monthly_checks=a.monthly_checks,
                band=band,
                embedding_tariff=emb_tariff,
            )
            priced["recurring_per_vehicle_month_usd"] = round(
                priced["recurring_monthly_fleet_usd"] / a.vehicles_count, 4
            )
            priced["recurring_per_vehicle_month_rub"] = round(
                priced["recurring_monthly_fleet_rub"] / a.vehicles_count, 2
            )
            bands_out[band] = priced

        recurring_by_tariff.append(
            {
                "tariff_id": t.tariff_id,
                "display_name": t.display_name,
                "billing_mode": t.billing_mode,
                "tariff_status": t.tariff_status,
                "requires_external_egress_clearance": t.requires_external_egress_clearance,
                "source_note": t.source_note,
                "source_date": t.source_date,
                "bands": bands_out,
                "range_summary": {
                    "per_check_usd": [
                        bands_out["low"]["recurring_per_check_usd"],
                        bands_out["base"]["recurring_per_check_usd"],
                        bands_out["high"]["recurring_per_check_usd"],
                    ],
                    "per_check_rub": [
                        bands_out["low"]["recurring_per_check_rub"],
                        bands_out["base"]["recurring_per_check_rub"],
                        bands_out["high"]["recurring_per_check_rub"],
                    ],
                    "per_vehicle_month_usd": [
                        bands_out["low"]["recurring_per_vehicle_month_usd"],
                        bands_out["base"]["recurring_per_vehicle_month_usd"],
                        bands_out["high"]["recurring_per_vehicle_month_usd"],
                    ],
                    "per_vehicle_month_rub": [
                        bands_out["low"]["recurring_per_vehicle_month_rub"],
                        bands_out["base"]["recurring_per_vehicle_month_rub"],
                        bands_out["high"]["recurring_per_vehicle_month_rub"],
                    ],
                    "monthly_fleet_usd": [
                        bands_out["low"]["recurring_monthly_fleet_usd"],
                        bands_out["base"]["recurring_monthly_fleet_usd"],
                        bands_out["high"]["recurring_monthly_fleet_usd"],
                    ],
                    "monthly_fleet_rub": [
                        bands_out["low"]["recurring_monthly_fleet_rub"],
                        bands_out["base"]["recurring_monthly_fleet_rub"],
                        bands_out["high"]["recurring_monthly_fleet_rub"],
                    ],
                    "annual_fleet_usd": [
                        bands_out["low"]["recurring_annual_fleet_usd"],
                        bands_out["base"]["recurring_annual_fleet_usd"],
                        bands_out["high"]["recurring_annual_fleet_usd"],
                    ],
                    "annual_fleet_rub": [
                        bands_out["low"]["recurring_annual_fleet_rub"],
                        bands_out["base"]["recurring_annual_fleet_rub"],
                        bands_out["high"]["recurring_annual_fleet_rub"],
                    ],
                },
            }
        )

        anomaly_by_tariff_base.append(
            _price_steps_for_tariff(
                steps=anomaly_steps_by_band["base"],
                tariff=t,
                config=cfg,
                monthly_checks=a.monthly_checks,
                band="base",
                embedding_tariff=emb_tariff,
            )
        )

    one_time_raw = cfg.one_time_ingestion.compute_breakdown()
    one_time_bands_dual: dict[str, Any] = {}
    for band, vals in one_time_raw["bands"].items():
        tot_usd = cfg.to_usd(vals["total_one_time_cost"], cfg.one_time_ingestion.currency)
        one_time_bands_dual[band] = {
            **vals,
            "total_one_time_usd": round(tot_usd, 4),
            "total_one_time_rub": round(cfg.from_usd(tot_usd, "RUB"), 2),
            "informational_12m_amort_per_month_usd": round(tot_usd / 12.0, 4),
            "informational_12m_amort_per_check_usd": round(tot_usd / a.annual_checks, 6),
        }

    base_anomaly_llm_calls = sum(
        float(s["expected_calls"])
        for s in anomaly_steps_by_band["base"]
        if s["stage"] in {"tool_selection", "answer_generation", "ticket_drafting", "retry_correction"}
    )
    base_fleet_llm_calls = sum(
        float(s["expected_calls"])
        for s in fleet_steps_by_band["base"]
        if s["stage"] in {"tool_selection", "answer_generation", "ticket_drafting", "retry_correction"}
    )
    gate_avoided_pct = (
        round((1.0 - (base_fleet_llm_calls / base_anomaly_llm_calls)) * 100.0, 1)
        if base_anomaly_llm_calls > 0
        else 0.0
    )

    stand_frac = a.stand_hours / 730.0
    stand_rows: list[dict[str, Any]] = []
    base_one_time_usd = one_time_bands_dual["base"]["total_one_time_usd"]
    for item in recurring_by_tariff:
        b = item["bands"]["base"]
        var_100 = (b["llm_variable_per_check_usd"] + b["query_embedding_per_check_usd"]) * a.stand_checks
        fixed_7d = (b["llm_fixed_compute_monthly_usd"] + b["infra_hosting_storage_monthly_usd"]) * stand_frac
        rec_7d = var_100 + fixed_7d
        stand_rows.append(
            {
                "tariff_id": item["tariff_id"],
                "display_name": item["display_name"],
                "tariff_status": item["tariff_status"],
                "stand_hours": a.stand_hours,
                "assumed_checks": a.stand_checks,
                "recurring_7d_usd": round(rec_7d, 2),
                "recurring_7d_rub": round(cfg.from_usd(rec_7d, "RUB"), 2),
                "one_time_ingest_separate_usd": round(base_one_time_usd, 2),
                "combined_7d_plus_onetime_usd": round(rec_7d + base_one_time_usd, 2),
                "combined_7d_plus_onetime_rub": round(cfg.from_usd(rec_7d + base_one_time_usd, "RUB"), 2),
            }
        )

    return {
        "pricing_config_version": cfg.config_version,
        "fx_rub_per_usd": float(cfg.fx_rates_per_usd.get("RUB", 95.0)),
        "fx_status": cfg.fx_status,
        "assumptions": {
            **asdict(a),
            "checks_per_vehicle_per_month": round(a.checks_per_vehicle_per_month, 4),
            "checks_per_vehicle_per_year_exact": round(a.checks_per_vehicle_per_year_exact, 4),
            "nominal_checks_per_vehicle_per_year": a.nominal_checks_per_vehicle_per_year,
            "monthly_checks_fleet": round(a.monthly_checks, 2),
            "annual_checks_fleet": round(a.annual_checks, 2),
            "nominal_annual_checks_fleet": a.nominal_annual_checks,
        },
        "unit_baselines": {k: asdict(v) for k, v in unit_baselines.items()},
        "policy_gate_savings": {
            "ungated_full_anomaly_llm_calls_base": round(base_anomaly_llm_calls, 3),
            "gated_fleet_weighted_llm_calls_base": round(base_fleet_llm_calls, 3),
            "llm_calls_avoided_percent": gate_avoided_pct,
        },
        "single_anomaly_scenario_steps": anomaly_steps_by_band,
        "single_anomaly_scenario_by_tariff_base": anomaly_by_tariff_base,
        "fleet_weighted_check_steps": fleet_steps_by_band,
        "recurring_fleet_costs_by_tariff": recurring_by_tariff,
        "one_time_ingestion_separate": {
            **{k: v for k, v in one_time_raw.items() if k != "bands"},
            "bands": one_time_bands_dual,
        },
        "stand_7day_tco": stand_rows,
    }
