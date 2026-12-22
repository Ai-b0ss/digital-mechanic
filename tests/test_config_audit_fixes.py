from __future__ import annotations

import pytest

from config.settings import DEFAULT_INSECURE_TOKEN_SECRET, Settings


def _make_settings(
    *,
    dm_token_secret: str = "prod-secret-value-0123456789",
    dm_min_ticket_confidence: float = 0.6,
    dm_max_llm_calls_per_turn: int = 2,
    dm_llm_timeout_seconds: float = 30.0,
    dm_turn_timeout_seconds: float = 120.0,
) -> Settings:
    return Settings(
        _env_file=None,
        dm_token_secret=dm_token_secret,
        dm_min_ticket_confidence=dm_min_ticket_confidence,
        dm_max_llm_calls_per_turn=dm_max_llm_calls_per_turn,
        dm_llm_timeout_seconds=dm_llm_timeout_seconds,
        dm_turn_timeout_seconds=dm_turn_timeout_seconds,
    )


def test_default_settings_report_all_production_safety_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "DM_TOKEN_SECRET",
        "DM_MIN_TICKET_CONFIDENCE",
        "DM_MAX_LLM_CALLS_PER_TURN",
        "DM_LLM_TIMEOUT_SECONDS",
        "DM_TURN_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)
    assert settings.worst_case_llm_budget_seconds() == 480.0
    assert settings.validate_production_safety() == [
        "INSECURE_DEFAULT_TOKEN_SECRET",
        "TICKET_CONFIDENCE_FLOOR_DISABLED",
        "LLM_BUDGET_EXCEEDS_TURN_TIMEOUT",
    ]


def test_safe_production_settings_have_no_warnings() -> None:
    settings = _make_settings()
    assert settings.validate_production_safety() == []


@pytest.mark.parametrize(
    "secret",
    ["", "   ", DEFAULT_INSECURE_TOKEN_SECRET, f"  {DEFAULT_INSECURE_TOKEN_SECRET}  "],
)
def test_insecure_token_secret_triggers_warning(secret: str) -> None:
    settings = _make_settings(dm_token_secret=secret)
    assert settings.validate_production_safety() == ["INSECURE_DEFAULT_TOKEN_SECRET"]


def test_ticket_confidence_floor_disabled_triggers_warning() -> None:
    disabled = _make_settings(dm_min_ticket_confidence=0.0)
    assert disabled.validate_production_safety() == ["TICKET_CONFIDENCE_FLOOR_DISABLED"]

    enabled = _make_settings(dm_min_ticket_confidence=0.01)
    assert enabled.validate_production_safety() == []


def test_worst_case_llm_budget_seconds_and_boundary() -> None:
    at_boundary = _make_settings(
        dm_max_llm_calls_per_turn=2,
        dm_llm_timeout_seconds=60.0,
        dm_turn_timeout_seconds=120.0,
    )
    assert at_boundary.worst_case_llm_budget_seconds() == 120.0
    assert at_boundary.validate_production_safety() == []

    over_budget = _make_settings(
        dm_max_llm_calls_per_turn=3,
        dm_llm_timeout_seconds=60.0,
        dm_turn_timeout_seconds=120.0,
    )
    assert over_budget.worst_case_llm_budget_seconds() == 180.0
    assert over_budget.validate_production_safety() == ["LLM_BUDGET_EXCEEDS_TURN_TIMEOUT"]
