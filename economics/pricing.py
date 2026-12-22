"""Versioned pricing configuration, local GPU compute costing, and one-time ingestion specs.

Invariants:
  - Every price comes from an explicit versioned PricingConfig.
  - Local inference is never priced at $0; it models hardware amortization + power or GPU rental.
  - Tariffs are strictly scoped by (provider_name, model).
  - Missing tariffs or unknown usage fail closed as None (never $0.00).
  - One-time PDF ingestion/OCR/indexing is modeled separately from recurring operation costs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from .types import (
    BillingMode,
    CostBasis,
    CurrencyCode,
    PricingConfigError,
    TariffStatus,
    require_finite_non_neg_float,
    require_non_bool_int,
)

PRICING_CONFIG_SCHEMA_VERSION = "dm.pricing_config.v1"
DEFAULT_PRICING_CONFIG_PATH = Path(__file__).resolve().with_name("pricing_config_v1.json")


@dataclass(frozen=True)
class LocalHardwareSpec:
    """On-premise GPU workstation compute cost parameters (amortization plus electricity)."""

    hardware_description: str
    hardware_capex: float
    amortization_months: int
    hours_per_month: float = 730.0
    active_watts: float = 275.0
    idle_watts: float = 85.0
    electricity_rate_per_kwh: float = 0.075
    utilization_factor: float = 0.35
    power_measurement_basis: str = "workstation_tdp_plus_host_estimate"

    def __post_init__(self) -> None:
        if not self.hardware_description.strip():
            raise PricingConfigError("hardware_description must be non-empty")
        require_finite_non_neg_float("hardware_capex", self.hardware_capex)
        require_non_bool_int("amortization_months", self.amortization_months, min_value=1)
        hpm = require_finite_non_neg_float("hours_per_month", self.hours_per_month)
        if hpm <= 0.0:
            raise PricingConfigError("hours_per_month must be > 0")
        aw = require_finite_non_neg_float("active_watts", self.active_watts)
        iw = require_finite_non_neg_float("idle_watts", self.idle_watts)
        if iw > aw:
            raise PricingConfigError(f"idle_watts ({iw}) cannot exceed active_watts ({aw})")
        require_finite_non_neg_float("electricity_rate_per_kwh", self.electricity_rate_per_kwh)
        u = require_finite_non_neg_float("utilization_factor", self.utilization_factor)
        if not (0.0 < u <= 1.0):
            raise PricingConfigError(f"utilization_factor must be in (0, 1], got {u}")

    def monthly_amortization(self) -> float:
        return self.hardware_capex / float(self.amortization_months)

    def hourly_amortization(self) -> float:
        return self.monthly_amortization() / self.hours_per_month

    def active_electricity_per_hr(self) -> float:
        return (self.active_watts / 1000.0) * self.electricity_rate_per_kwh

    def idle_electricity_per_hr(self) -> float:
        return (self.idle_watts / 1000.0) * self.electricity_rate_per_kwh

    def incremental_active_electricity_per_hr(self) -> float:
        return (max(0.0, self.active_watts - self.idle_watts) / 1000.0) * self.electricity_rate_per_kwh

    def monthly_idle_electricity(self) -> float:
        return self.hours_per_month * self.idle_electricity_per_hr()

    def monthly_24x7_electricity(self) -> float:
        u = self.utilization_factor
        blended_kw = (u * self.active_watts + (1.0 - u) * self.idle_watts) / 1000.0
        return self.hours_per_month * blended_kw * self.electricity_rate_per_kwh

    def monthly_fixed_cost(self) -> float:
        return self.monthly_amortization() + self.monthly_idle_electricity()

    def blended_wall_clock_hourly(self) -> float:
        u = self.utilization_factor
        return (
            self.hourly_amortization()
            + u * self.active_electricity_per_hr()
            + (1.0 - u) * self.idle_electricity_per_hr()
        )

    def effective_active_hourly(self) -> float:
        return self.blended_wall_clock_hourly() / self.utilization_factor


@dataclass(frozen=True)
class ModelTariff:
    """Provider-and-model scoped tariff with unit, currency, and provenance metadata."""

    tariff_id: str
    provider_name: str
    model: str
    display_name: str
    billing_mode: BillingMode
    tariff_status: TariffStatus
    currency: CurrencyCode
    unit: str
    source_note: str
    source_date: str
    requires_external_egress_clearance: bool = False
    input_rate_per_1m: float = 0.0
    output_rate_per_1m: float = 0.0
    cached_input_rate_per_1m: float | None = None
    gpu_rental_hourly: float = 0.0
    gpu_hours_per_month: float = 730.0
    utilization_factor: float = 0.35
    hardware_spec: LocalHardwareSpec | None = None
    cohosts_backend: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.tariff_id.strip() or not self.provider_name.strip() or not self.model.strip():
            raise PricingConfigError("tariff_id, provider_name, and model must be non-empty")
        if self.currency not in ("USD", "RUB"):
            raise PricingConfigError(f"Unsupported currency: {self.currency!r}")
        require_finite_non_neg_float("input_rate_per_1m", self.input_rate_per_1m)
        require_finite_non_neg_float("output_rate_per_1m", self.output_rate_per_1m)
        if self.cached_input_rate_per_1m is not None:
            require_finite_non_neg_float("cached_input_rate_per_1m", self.cached_input_rate_per_1m)
        require_finite_non_neg_float("gpu_rental_hourly", self.gpu_rental_hourly)
        hpm = require_finite_non_neg_float("gpu_hours_per_month", self.gpu_hours_per_month)
        if hpm <= 0.0:
            raise PricingConfigError("gpu_hours_per_month must be > 0")
        u = require_finite_non_neg_float("utilization_factor", self.utilization_factor)
        if not (0.0 < u <= 1.0):
            raise PricingConfigError("utilization_factor must be in (0, 1]")

        if self.billing_mode == "local_gpu_amortization_energy":
            if self.hardware_spec is None:
                raise PricingConfigError(
                    f"Tariff '{self.tariff_id}' with local_gpu_amortization_energy requires hardware_spec."
                )
            if self.hardware_spec.effective_active_hourly() <= 0.0:
                raise PricingConfigError(
                    f"Tariff '{self.tariff_id}' local GPU cost must be > 0."
                )
        elif self.billing_mode == "local_gpu_rental":
            if self.gpu_rental_hourly <= 0.0:
                raise PricingConfigError(
                    f"Tariff '{self.tariff_id}' with local_gpu_rental requires gpu_rental_hourly > 0."
                )

    def effective_active_hourly_native(self) -> float:
        if self.billing_mode == "local_gpu_amortization_energy":
            assert self.hardware_spec is not None
            return self.hardware_spec.effective_active_hourly()
        if self.billing_mode == "local_gpu_rental":
            return self.gpu_rental_hourly / self.utilization_factor
        return 0.0

    def monthly_fixed_compute_native(self) -> float:
        if self.billing_mode == "local_gpu_amortization_energy":
            assert self.hardware_spec is not None
            return self.hardware_spec.monthly_fixed_cost()
        if self.billing_mode == "local_gpu_rental":
            return self.gpu_rental_hourly * self.gpu_hours_per_month
        return 0.0

    def incremental_active_hourly_native(self) -> float:
        if self.billing_mode == "local_gpu_amortization_energy":
            assert self.hardware_spec is not None
            return self.hardware_spec.incremental_active_electricity_per_hr()
        return 0.0


@dataclass(frozen=True)
class InfrastructureCostSpec:
    """Monthly recurring non-LLM hosting, storage, and backup cost bands."""

    currency: CurrencyCode = "USD"
    backend_vps_monthly_low: float = 0.0
    backend_vps_monthly_base: float = 15.0
    backend_vps_monthly_high: float = 30.0
    storage_and_backups_monthly_low: float = 0.50
    storage_and_backups_monthly_base: float = 1.50
    storage_and_backups_monthly_high: float = 4.00
    notes: str = ""

    def __post_init__(self) -> None:
        for name in (
            "backend_vps_monthly_low",
            "backend_vps_monthly_base",
            "backend_vps_monthly_high",
            "storage_and_backups_monthly_low",
            "storage_and_backups_monthly_base",
            "storage_and_backups_monthly_high",
        ):
            require_finite_non_neg_float(name, getattr(self, name))


@dataclass(frozen=True)
class OneTimeIngestionSpec:
    """One-time PDF ingestion, OCR, index build, and initial storage cost profile."""

    currency: CurrencyCode = "USD"
    corpus_description: str = "6 engine maintenance PDF manuals (1,743 physical pages, ~149 MiB raw)"
    pdf_count: int = 6
    total_pages: int = 1743
    ocr_pages_estimate: int = 36
    raw_pdf_mib: float = 149.08
    derived_index_mib: float = 25.0
    retrieval_index_mode: str = "lexical_bm25_plus"
    native_parse_cpu_minutes_low: float = 1.5
    native_parse_cpu_minutes_base: float = 3.0
    native_parse_cpu_minutes_high: float = 6.0
    ocr_cpu_minutes_low: float = 6.0
    ocr_cpu_minutes_base: float = 15.0
    ocr_cpu_minutes_high: float = 35.0
    cpu_worker_hourly_rate: float = 0.08
    index_embedding_tokens: int = 0
    index_embedding_cost_per_1m: float = 0.0
    initial_storage_and_setup_low: float = 0.50
    initial_storage_and_setup_base: float = 1.50
    initial_storage_and_setup_high: float = 5.00
    ocr_measurement_status: str = "PARAMETERIZED_RANGE"
    notes: str = ""

    def compute_breakdown(self) -> dict[str, Any]:
        emb_cost = (self.index_embedding_tokens / 1_000_000.0) * self.index_embedding_cost_per_1m
        out: dict[str, Any] = {
            "currency": self.currency,
            "corpus_description": self.corpus_description,
            "pdf_count": self.pdf_count,
            "total_pages": self.total_pages,
            "ocr_pages_estimate": self.ocr_pages_estimate,
            "raw_pdf_mib": self.raw_pdf_mib,
            "derived_index_mib": self.derived_index_mib,
            "retrieval_index_mode": self.retrieval_index_mode,
            "index_embedding_tokens": self.index_embedding_tokens,
            "index_embedding_cost": round(emb_cost, 6),
            "ocr_measurement_status": self.ocr_measurement_status,
            "notes": self.notes,
            "bands": {},
        }
        for band, p_min, o_min, setup in (
            ("low", self.native_parse_cpu_minutes_low, self.ocr_cpu_minutes_low, self.initial_storage_and_setup_low),
            (
                "base",
                self.native_parse_cpu_minutes_base,
                self.ocr_cpu_minutes_base,
                self.initial_storage_and_setup_base,
            ),
            (
                "high",
                self.native_parse_cpu_minutes_high,
                self.ocr_cpu_minutes_high,
                self.initial_storage_and_setup_high,
            ),
        ):
            total_min = p_min + o_min
            compute_cost = (total_min / 60.0) * self.cpu_worker_hourly_rate
            total_cost = compute_cost + emb_cost + setup
            out["bands"][band] = {
                "native_parse_cpu_minutes": p_min,
                "ocr_cpu_minutes": o_min,
                "total_compute_minutes": round(total_min, 2),
                "compute_cost": round(compute_cost, 6),
                "embedding_cost": round(emb_cost, 6),
                "storage_and_setup_cost": round(setup, 6),
                "total_one_time_cost": round(total_cost, 6),
            }
        return out


@dataclass(frozen=True)
class PricingConfig:
    """Versioned pricing catalog with FX rates and deployment cost specifications."""

    schema_version: str
    config_version: str
    effective_date: str
    base_currency: CurrencyCode
    fx_rates_per_usd: Mapping[str, float]
    fx_status: str
    fx_date: str
    models: tuple[ModelTariff, ...]
    infrastructure: InfrastructureCostSpec
    one_time_ingestion: OneTimeIngestionSpec
    notes: str = ""

    def __post_init__(self) -> None:
        if self.schema_version != PRICING_CONFIG_SCHEMA_VERSION:
            raise PricingConfigError(
                f"Unsupported pricing config schema_version={self.schema_version!r}, "
                f"expected {PRICING_CONFIG_SCHEMA_VERSION!r}"
            )
        if not self.config_version.strip():
            raise PricingConfigError("config_version must be non-empty")
        if "USD" not in self.fx_rates_per_usd or float(self.fx_rates_per_usd["USD"]) != 1.0:
            raise PricingConfigError("fx_rates_per_usd must include USD=1.0")
        for cur, rate in self.fx_rates_per_usd.items():
            r = require_finite_non_neg_float(f"fx_rates_per_usd[{cur}]", rate)
            if r <= 0.0:
                raise PricingConfigError(f"FX rate for {cur} must be > 0")

    def to_usd(self, amount: float, currency: CurrencyCode) -> float:
        safe_amt = require_finite_non_neg_float("amount", amount)
        if currency == "USD":
            return safe_amt
        rate = self.fx_rates_per_usd.get(currency)
        if rate is None or rate <= 0.0:
            raise PricingConfigError(f"Missing FX rate for currency {currency!r}")
        return safe_amt / float(rate)

    def from_usd(self, amount_usd: float, currency: CurrencyCode) -> float:
        safe_amt = require_finite_non_neg_float("amount_usd", amount_usd)
        if currency == "USD":
            return safe_amt
        rate = self.fx_rates_per_usd.get(currency)
        if rate is None or rate <= 0.0:
            raise PricingConfigError(f"Missing FX rate for currency {currency!r}")
        return safe_amt * float(rate)

    def pricing_age_days(self, reference_date: date | None = None) -> int | None:
        raw_date = self.fx_date.strip() or self.effective_date.strip()
        if not raw_date:
            return None
        try:
            parsed = date.fromisoformat(raw_date)
        except ValueError:
            return None
        ref = reference_date if reference_date is not None else date.today()
        return (ref - parsed).days

    def is_pricing_stale(
        self, *, max_age_days: int = 90, reference_date: date | None = None
    ) -> bool:
        age = self.pricing_age_days(reference_date=reference_date)
        return age is None or age > max_age_days

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PricingConfig:
        if not isinstance(data, Mapping):
            raise PricingConfigError("Pricing config root must be a JSON object")
        models_raw = data.get("models")
        if not isinstance(models_raw, list) or not models_raw:
            raise PricingConfigError("Pricing config must define a non-empty 'models' list")

        models: list[ModelTariff] = []
        for item in models_raw:
            if not isinstance(item, Mapping):
                raise PricingConfigError("Each model tariff entry must be a mapping")
            hw_raw = item.get("hardware_spec")
            hw_spec = LocalHardwareSpec(**hw_raw) if isinstance(hw_raw, Mapping) else None
            kwargs = {k: v for k, v in item.items() if k != "hardware_spec"}
            models.append(ModelTariff(**kwargs, hardware_spec=hw_spec))

        infra_raw = data.get("infrastructure") or {}
        ingest_raw = data.get("one_time_ingestion") or {}
        return cls(
            schema_version=str(data.get("schema_version", "")),
            config_version=str(data.get("config_version", "")),
            effective_date=str(data.get("effective_date", "")),
            base_currency=data.get("base_currency", "USD"),
            fx_rates_per_usd=dict(data.get("fx_rates_per_usd") or {"USD": 1.0, "RUB": 95.0}),
            fx_status=str(data.get("fx_status", "provisional_assumption")),
            fx_date=str(data.get("fx_date", data.get("effective_date", ""))),
            models=tuple(models),
            infrastructure=InfrastructureCostSpec(**infra_raw),
            one_time_ingestion=OneTimeIngestionSpec(**ingest_raw),
            notes=str(data.get("notes", "")),
        )

    @classmethod
    def from_json_file(cls, path: Path | str) -> PricingConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


class PricingRegistry:
    """Provider-and-model scoped pricing resolver built from a PricingConfig."""

    def __init__(self, config: PricingConfig) -> None:
        self.config = config
        self._by_pair: dict[tuple[str, str], ModelTariff] = {}
        self._by_id: dict[str, ModelTariff] = {}
        self._by_model: dict[str, list[ModelTariff]] = {}
        for tariff in config.models:
            self.register(tariff)

    def register(self, tariff: ModelTariff) -> None:
        self._by_pair[(tariff.provider_name, tariff.model)] = tariff
        self._by_id[tariff.tariff_id] = tariff
        lst = self._by_model.setdefault(tariff.model, [])
        lst[:] = [t for t in lst if t.provider_name != tariff.provider_name]
        lst.append(tariff)

    def get_by_id(self, tariff_id: str) -> ModelTariff:
        if tariff_id not in self._by_id:
            raise PricingConfigError(f"Unknown tariff_id: {tariff_id!r}")
        return self._by_id[tariff_id]

    def list_tariffs(self) -> tuple[ModelTariff, ...]:
        return tuple(self._by_id.values())

    def resolve(
        self,
        *,
        provider_name: str | None,
        model: str,
        strict: bool = False,
    ) -> ModelTariff | None:
        if provider_name is not None:
            exact = self._by_pair.get((provider_name, model))
            if exact is not None:
                return exact
            if strict:
                raise PricingConfigError(f"No pricing tariff for provider={provider_name!r}, model={model!r}")
            return None

        candidates = self._by_model.get(model, [])
        if len(candidates) == 1:
            return candidates[0]
        if strict:
            if len(candidates) > 1:
                raise PricingConfigError(
                    f"Ambiguous model {model!r} across multiple providers; pass provider_name explicitly"
                )
            raise PricingConfigError(f"No pricing tariff for model={model!r}")
        return None

    def price_llm_attempt_usd(
        self,
        *,
        tariff: ModelTariff | None,
        input_tokens: int | None,
        output_tokens: int | None,
        cached_input_tokens: int | None,
        latency_ms: int,
        allow_partial_tokens: bool = False,
    ) -> tuple[float | None, CostBasis]:
        """Price a single attempt in USD, keeping unknown usage or missing tariffs strictly None."""
        if tariff is None:
            return None, "unknown_missing_tariff"

        if tariff.billing_mode == "lexical_zero":
            return 0.0, "not_applicable_zero"

        if tariff.billing_mode in ("token_api", "embedding_api"):
            if input_tokens is None and output_tokens is None:
                return None, "unknown_unreported_usage"
            if (
                input_tokens is None or (tariff.billing_mode == "token_api" and output_tokens is None)
            ) and not allow_partial_tokens:
                return None, "unknown_unreported_usage"

            safe_in = require_non_bool_int("input_tokens", input_tokens or 0, min_value=0)
            safe_out = require_non_bool_int("output_tokens", output_tokens or 0, min_value=0)
            safe_cached = min(
                safe_in, require_non_bool_int("cached_input_tokens", cached_input_tokens or 0, min_value=0)
            )
            uncached_in = safe_in - safe_cached
            cached_rate = (
                tariff.cached_input_rate_per_1m
                if tariff.cached_input_rate_per_1m is not None
                else tariff.input_rate_per_1m
            )
            try:
                native_in = (uncached_in / 1_000_000.0) * tariff.input_rate_per_1m + (
                    safe_cached / 1_000_000.0
                ) * cached_rate
                native_out = (safe_out / 1_000_000.0) * tariff.output_rate_per_1m
                usd_total = self.config.to_usd(native_in + native_out, tariff.currency)
            except OverflowError as exc:
                raise PricingConfigError("Token cost calculation overflowed IEEE 754 float range") from exc
            if not math.isfinite(usd_total):
                raise PricingConfigError("Token cost calculation produced non-finite value")
            basis: CostBasis = (
                "partial_tokens_only"
                if (input_tokens is None or (tariff.billing_mode == "token_api" and output_tokens is None))
                else "observed_tokens"
            )
            return round(usd_total, 8), basis

        safe_lat = require_non_bool_int("latency_ms", latency_ms, min_value=0)
        if safe_lat <= 0:
            return None, "unknown_unreported_usage"
        eff_hourly_native = tariff.effective_active_hourly_native()
        try:
            native_cost = ((float(safe_lat) / 1000.0) / 3600.0) * eff_hourly_native
            usd_total = self.config.to_usd(native_cost, tariff.currency)
        except OverflowError as exc:
            raise PricingConfigError("Local compute cost calculation overflowed IEEE 754 float range") from exc
        if not math.isfinite(usd_total):
            raise PricingConfigError("Local compute cost calculation produced non-finite value")
        return round(usd_total, 8), "observed_latency_compute"


def build_default_pricing_config(path: Path | str | None = None) -> PricingConfig:
    """Load the versioned default pricing config JSON shipped in economics/pricing_config_v1.json."""
    target = Path(path) if path is not None else DEFAULT_PRICING_CONFIG_PATH
    return PricingConfig.from_json_file(target)
