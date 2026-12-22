from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

from economics.pricing import PricingConfig, build_default_pricing_config

CONFIG_PATH = Path(__file__).resolve().parent.parent / "economics" / "pricing_config_v1.json"


def _load_real_config() -> PricingConfig:
    return build_default_pricing_config(CONFIG_PATH)


def test_real_config_pricing_age_and_staleness_boundaries() -> None:
    cfg = _load_real_config()
    parsed = date.fromisoformat(cfg.fx_date.strip() or cfg.effective_date.strip())

    assert cfg.pricing_age_days(reference_date=parsed) == 0
    assert cfg.is_pricing_stale(reference_date=parsed) is False

    at_limit = parsed + timedelta(days=90)
    assert cfg.pricing_age_days(reference_date=at_limit) == 90
    assert cfg.is_pricing_stale(max_age_days=90, reference_date=at_limit) is False

    over_limit = parsed + timedelta(days=91)
    assert cfg.pricing_age_days(reference_date=over_limit) == 91
    assert cfg.is_pricing_stale(max_age_days=90, reference_date=over_limit) is True


def test_real_config_custom_max_age_and_future_reference() -> None:
    cfg = _load_real_config()
    parsed = date.fromisoformat(cfg.fx_date.strip() or cfg.effective_date.strip())

    assert cfg.is_pricing_stale(max_age_days=30, reference_date=parsed + timedelta(days=30)) is False
    assert cfg.is_pricing_stale(max_age_days=30, reference_date=parsed + timedelta(days=31)) is True

    earlier = parsed - timedelta(days=5)
    assert cfg.pricing_age_days(reference_date=earlier) == -5
    assert cfg.is_pricing_stale(reference_date=earlier) is False


def test_fallback_to_effective_date_when_fx_date_blank() -> None:
    cfg = replace(_load_real_config(), fx_date="   ", effective_date="2026-10-01")
    ref = date(2026, 10, 11)

    assert cfg.pricing_age_days(reference_date=ref) == 10
    assert cfg.is_pricing_stale(max_age_days=9, reference_date=ref) is True
    assert cfg.is_pricing_stale(max_age_days=10, reference_date=ref) is False


def test_invalid_or_missing_dates_treated_as_stale() -> None:
    base = _load_real_config()
    ref = date(2026, 12, 22)

    bad_fx = replace(base, fx_date="not-a-date", effective_date="2026-11-27")
    assert bad_fx.pricing_age_days(reference_date=ref) is None
    assert bad_fx.is_pricing_stale(reference_date=ref) is True

    both_empty = replace(base, fx_date="", effective_date="  ")
    assert both_empty.pricing_age_days(reference_date=ref) is None
    assert both_empty.is_pricing_stale(reference_date=ref) is True


def test_default_reference_date_matches_today() -> None:
    cfg = _load_real_config()
    parsed = date.fromisoformat(cfg.fx_date.strip() or cfg.effective_date.strip())
    expected_age = (date.today() - parsed).days

    assert cfg.pricing_age_days() == expected_age
    assert cfg.is_pricing_stale(max_age_days=90) is (expected_age > 90)
